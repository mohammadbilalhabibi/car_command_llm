"""The language model in PyTorch: own LoRA layers, saving and loading them, answers with a confidence.

Only training and one comparison use this file. In the car (and in the demo) the finished model runs in llama.cpp.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional

from car_llm.prompts import short_prompt
from car_llm.settings import write_json

BASE = "ibm-granite/granite-4.0-350m"
# The four projections of the attention and the two layers of the feed-forward part.
TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "input_linear", "output_linear")


class LoRA(nn.Module):
    """A frozen linear layer with a small trainable correction: W x + (alpha / rank) B A x (Hu et al. 2021).

    B starts with zeros, so at the beginning the model answers exactly like the original one. A and B are 32-bit numbers; on
    the graphics card the products are computed with 16 bits (autocast).
    """

    def __init__(self, base: nn.Linear, rank: int, alpha: float) -> None:
        super().__init__()
        self.base, self.factor = base, getattr(base, "factor", 1.0)
        self.scale = alpha / rank * self.factor
        self.lora_A = nn.Parameter(torch.empty(rank, base.in_features, device=base.weight.device))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank, device=base.weight.device))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, low = self.base(x), functional.linear(x, self.lora_A)
        return torch.addmm(out.flatten(0, -2), low.flatten(0, -2), self.lora_B.t(), alpha=self.scale).view_as(out)

    def merged(self) -> torch.Tensor:
        """The original weight matrix with the correction added to it."""
        return (self.base.weight.float() + self.scale * (self.lora_B.float() @ self.lora_A.float())) / self.factor


class Smaller(nn.Module):
    """An activation function whose result is multiplied with a constant."""

    def __init__(self, activation: nn.Module, factor: float) -> None:
        super().__init__()
        self.activation, self.factor = activation, factor

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.activation(x) * self.factor


def shrink_outputs(model: nn.Module, inside: float = 1 / 16) -> None:
    """Moves constant factors to other places, so that 16-bit numbers (they end at 65,504) do not overflow in the training.

    Every layer adds 0.263 * W x to its input, and one value of W x is about 39,000 in this model. (0.263 W) x is the same, but
    the largest value is about 10,000. The feed-forward part also multiplies two values with each other before W, and the
    training makes both of them larger. This product becomes 16 times smaller here, and W 16 times larger.
    """
    for layer in model.model.layers:
        mlp = layer.shared_mlp
        mlp.activation = Smaller(mlp.activation, inside)
        for linear, factor in ((layer.self_attn.o_proj, layer.residual_multiplier),
                               (mlp.output_linear, layer.residual_multiplier / inside)):
            linear.weight.data *= factor
            linear.factor = factor
        layer.residual_multiplier = 1.0


def add_lora(model: nn.Module, rank: int, alpha: float) -> dict[str, LoRA]:
    """Freezes the model and puts a LoRA layer around every target layer; returns them by name."""
    model.requires_grad_(False)
    found = [(name, layer) for name, layer in model.named_modules()
             if isinstance(layer, nn.Linear) and name.rsplit(".", 1)[-1] in TARGETS]
    layers = {}
    for name, layer in found:
        parent, _, child = name.rpartition(".")
        layers[name] = LoRA(layer, rank, alpha)
        setattr(model.get_submodule(parent), child, layers[name])
    return layers


def save_adapter(folder: Path, layers: dict[str, LoRA], rank: int, alpha: float) -> None:
    """Saves the corrections as 16-bit numbers in the file format of the PEFT library."""
    from safetensors.torch import save_file

    folder.mkdir(parents=True, exist_ok=True)
    tensors = {}
    for name, layer in layers.items():
        for part in ("lora_A", "lora_B"):
            tensors[f"base_model.model.{name}.{part}.weight"] = getattr(layer, part).detach().half().cpu().contiguous()
    save_file(tensors, str(folder / "adapter_model.safetensors"))
    config = {"peft_type": "LORA", "task_type": "CAUSAL_LM", "base_model_name_or_path": BASE, "r": rank, "lora_alpha": alpha,
              "target_modules": list(TARGETS), "lora_dropout": 0.0, "bias": "none", "inference_mode": True}
    write_json(folder / "adapter_config.json", config)


def load_adapter(model: nn.Module, folder: Path) -> dict[str, LoRA]:
    """Adds the LoRA layers of a saved adapter to the model."""
    from safetensors.torch import load_file

    config = json.loads((folder / "adapter_config.json").read_text(encoding="utf-8"))
    layers, tensors = add_lora(model, config["r"], config["lora_alpha"]), load_file(str(folder / "adapter_model.safetensors"))
    with torch.no_grad():
        for name, layer in layers.items():
            for part in ("lora_A", "lora_B"):
                getattr(layer, part).copy_(tensors.pop(f"base_model.model.{name}.{part}.weight"))
    assert not tensors, f"unknown tensors: {list(tensors)[:3]}"
    return layers


def load_model(folder: Path, device: str) -> tuple[nn.Module, object]:
    """The original model and its tokenizer; 16-bit numbers on the graphics card, 32-bit on the processor."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype = torch.float16 if device == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(folder, dtype=dtype).to(device)
    if device == "cuda":
        shrink_outputs(model)
    return model, AutoTokenizer.from_pretrained(folder)


def left_padded(rows: list[list[int]], pad: int, device: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Rows of different length as one block with the padding on the left, so that all answers end at the same place."""
    width = max(map(len, rows))
    ids = torch.tensor([[pad] * (width - len(row)) + row for row in rows], device=device)
    mask = torch.tensor([[0] * (width - len(row)) + [1] * len(row) for row in rows], device=device)
    return ids, mask


@torch.no_grad()
def answer(model: nn.Module, tokenizer: object, texts: list[str], batch: int = 16,
           longest: int = 64) -> list[tuple[str, list[float]]]:
    """The most likely answer to every sentence and the probability of each of its tokens."""
    device, end = next(model.parameters()).device.type, tokenizer.eos_token_id
    results: list[tuple[str, list[float]]] = []
    for start in range(0, len(texts), batch):
        rows = [tokenizer(short_prompt(t), add_special_tokens=False).input_ids for t in texts[start:start + batch]]
        ids, mask = left_padded(rows, tokenizer.pad_token_id, device)
        with torch.autocast(device, torch.float16, enabled=device == "cuda"):
            out = model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=longest, do_sample=False, output_scores=True,
                                 return_dict_in_generate=True, pad_token_id=tokenizer.pad_token_id, eos_token_id=end)
        new = out.sequences[:, ids.shape[1]:]
        chosen = torch.stack([torch.softmax(s.float(), -1).gather(1, new[:, i:i + 1])[:, 0] for i, s in enumerate(out.scores)], 1)
        for tokens, probabilities in zip(new.tolist(), chosen.tolist()):
            length = tokens.index(end) if end in tokens else len(tokens)
            results.append((tokenizer.decode(tokens[:length]), probabilities[:length + 1]))
    return results
