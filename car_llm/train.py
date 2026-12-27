"""Trains the LoRA layers on a small graphics card, in slices of time that continue each other.

    python -m car_llm.train --run main --epochs 2 --minutes 55

It ends with exit code 98 when the time is over; the same command then continues from the last checkpoint.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import time
from pathlib import Path

import torch
from torch.nn import functional

from car_llm.data.example import Example, read_jsonl
from car_llm.decision import ACT
from car_llm.lm import add_lora, load_model, save_adapter
from car_llm.prompts import END, short_prompt
from car_llm.settings import SEED, WORK, write_json

RANK, ALPHA = 16, 32


def batches(lengths: list[int], size: int, seed: int) -> list[list[int]]:
    """Random groups of sentences with a similar length: every group is one step of the training."""
    rng = random.Random(seed)
    order = list(range(len(lengths)))
    rng.shuffle(order)
    groups = []
    for start in range(0, len(order), 16 * size):
        part = sorted(order[start:start + 16 * size], key=lambda n: lengths[n])
        groups += [part[i:i + size] for i in range(0, len(part), size)]
    rng.shuffle(groups)
    return groups


def pieces(group: list[int], lengths: list[int], budget: int) -> list[list[int]]:
    """Cuts a group (sorted by length) into parts that fit into the memory of the graphics card, counted in tokens."""
    parts: list[list[int]] = [[]]
    for n in group:
        if parts[-1] and (len(parts[-1]) + 1) * lengths[n] > budget:
            parts.append([])
        parts[-1].append(n)
    return parts


def rate(step: int, total: int, highest: float, warmup: int) -> float:
    """Learning rate: a short warm-up, then half a cosine down to a tenth."""
    if step < warmup:
        return highest * (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return highest * (0.1 + 0.45 * (1 + math.cos(math.pi * progress)))


def answer_logits(model: torch.nn.Module, rows: list[tuple[list[int], int]], pad: int,
                  device: str) -> tuple[torch.Tensor, torch.Tensor]:
    """What the model expects at every place of the answers, and which tokens are right there.

    The padding is on the right. The model only looks to the left, so it needs no mask, and the expensive last layer is
    computed only where an answer token follows.
    """
    width = max(len(tokens) for tokens, _ in rows)
    ids = torch.tensor([tokens + [pad] * (width - len(tokens)) for tokens, _ in rows], device=device)
    where = torch.tensor([r * width + i for r, (tokens, answer) in enumerate(rows)
                          for i in range(len(tokens) - answer - 1, len(tokens) - 1)], device=device)
    with torch.autocast(device, torch.float16, enabled=device == "cuda"):
        hidden = model.model(input_ids=ids, use_cache=False).last_hidden_state.flatten(0, 1)[where]
        logits = model.lm_head(hidden).float() / model.config.logits_scaling
    return logits, ids.flatten()[where + 1]


def loss_of(model: torch.nn.Module, rows: list[tuple[list[int], int]], pad: int, device: str) -> torch.Tensor:
    """Sum of the cross entropy over the answer tokens; the sentence of the driver is given and not learned."""
    return functional.cross_entropy(*answer_logits(model, rows, pad, device), reduction="sum")


@torch.no_grad()
def check(model: torch.nn.Module, rows: list[tuple[list[int], int]], pad: int, device: str) -> dict[str, float]:
    """Loss per answer token of the development sentences, and the share of answers without any mistake.

    If the right token is the most likely one at every place, the model would write exactly the right answer.
    """
    rows, loss, right = sorted(rows, key=lambda r: len(r[0])), 0.0, 0
    for i in range(0, len(rows), 8):
        logits, wanted = answer_logits(model, rows[i:i + 8], pad, device)
        loss += functional.cross_entropy(logits, wanted, reduction="sum").item()
        good = logits.argmax(-1) == wanted
        right += sum(bool(part.all()) for part in good.split([answer for _, answer in rows[i:i + 8]]))
    return {"dev loss": round(loss / sum(answer for _, answer in rows), 4),
            "dev answers without mistake": round(right / len(rows), 4)}


def update(parameters: list[torch.Tensor], optimizer: torch.optim.Optimizer, scaler: torch.amp.GradScaler) -> bool:
    """Changes the trainable numbers once. False (and nothing changes) if every part of the step was left out."""
    if all(p.grad is None for p in parameters):
        return False                                      # the scaler would stop with an error here
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(parameters, 1.0)
    scaler.step(optimizer)
    scaler.update()
    optimizer.zero_grad(set_to_none=True)
    return True


def save_state(path: Path, state: dict) -> None:
    """Writes a new file first, so that a power cut never leaves half a checkpoint."""
    torch.save(state, path.with_suffix(".new"))
    path.with_suffix(".new").replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--model", type=Path, default=WORK / "models" / "granite-4.0-350m")
    parser.add_argument("--train", type=Path, default=WORK / "data" / "train.jsonl")
    parser.add_argument("--epochs", type=float, default=1)
    parser.add_argument("--rate", type=float, default=2e-4)
    parser.add_argument("--batch", type=int, default=16, help="sentences per step")
    parser.add_argument("--budget", type=int, default=400, help="tokens that go through the graphics card at the same time")
    parser.add_argument("--limit", type=int, help="only this many sentences, to see whether the model can learn them by heart")
    parser.add_argument("--act-only", action="store_true", help="ablation: leave out all ask and decline sentences")
    parser.add_argument("--minutes", type=float, default=55, help="stop (and save) after this time")
    parser.add_argument("--save-minutes", type=float, default=2)
    parser.add_argument("--check-every", type=int, default=400, help="steps between two checks on the development data")
    args = parser.parse_args()

    begin, folder = time.time(), WORK / "runs" / args.run
    folder.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Training on {torch.cuda.get_device_name() if device == 'cuda' else 'the processor: this is very slow'}", flush=True)
    torch.manual_seed(SEED)
    model, tokenizer = load_model(args.model, device)
    layers = add_lora(model, RANK, ALPHA)                 # there is no dropout, so training and testing are the same mode

    data = hashlib.sha256(args.train.read_bytes()).hexdigest()
    examples = read_jsonl(args.train)
    if args.act_only:
        examples = [e for e in examples if e.gold.kind == ACT]
    if args.limit:
        examples = random.Random(SEED).sample(examples, args.limit)
    dev = examples if args.limit else read_jsonl(WORK / "data" / "dev.jsonl")
    dev = random.Random(SEED).sample(dev, min(len(dev), 400))

    def encode(example: Example) -> tuple[list[int], int]:
        prompt = tokenizer(short_prompt(example.text), add_special_tokens=False).input_ids
        reply = tokenizer(example.gold.to_json() + END, add_special_tokens=False).input_ids
        return prompt + reply, len(reply)

    rows, dev_rows, pad = [encode(e) for e in examples], [encode(e) for e in dev], tokenizer.pad_token_id
    lengths = [len(tokens) for tokens, _ in rows]
    per_epoch = math.ceil(len(rows) / args.batch)
    total = max(1, round(args.epochs * per_epoch))
    parameters = [p for layer in layers.values() for p in (layer.lora_A, layer.lora_B)]
    optimizer = torch.optim.AdamW(parameters, lr=args.rate, weight_decay=0.0)
    scaler = torch.amp.GradScaler(device, init_scale=2.0**12, growth_interval=200, enabled=device == "cuda")
    step, spent, checkpoint = 0, 0.0, folder / "checkpoint.pt"
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location=device, weights_only=True)
        with torch.no_grad():
            for parameter, saved in zip(parameters, state["parameters"]):
                parameter.copy_(saved)
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        step, spent = state["step"], state["minutes"]
        assert state["data"] == data, "the training data is not the same as at the start of this run"
    print(f"{len(rows)} sentences, {sum(lengths) / len(rows):.1f} tokens each, {total} steps, start at {step}, "
          f"{sum(p.numel() for p in parameters) / 1e6:.2f} M trainable numbers", flush=True)

    def log(entry: dict) -> None:
        entry = {"step": step, "minutes": round(spent + (time.time() - begin) / 60, 1), **entry}
        print(json.dumps(entry), flush=True)
        with (folder / "log.jsonl").open("a", encoding="utf-8", newline="\n") as file:
            file.write(json.dumps(entry) + "\n")

    def save() -> None:
        save_adapter(folder / "adapter", layers, RANK, ALPHA)
        write_json(folder / "adapter" / "training.json", {"run": args.run, "step": step, "of": total, "training data": data})
        save_state(checkpoint, {"parameters": [p.detach() for p in parameters], "optimizer": optimizer.state_dict(), "step": step,
                                "scaler": scaler.state_dict(), "minutes": spent + (time.time() - begin) / 60, "data": data})

    warmup, saved, since = min(50, total // 10 + 1), time.time(), time.time()
    losses, counted, tokens = [], 0, 0
    while step < total:
        epoch, position = divmod(step, per_epoch)
        for group in batches(lengths, args.batch, SEED + epoch)[position:]:
            for setting in optimizer.param_groups:
                setting["lr"] = rate(step, total, args.rate, warmup)
            learned = sum(rows[n][1] for n in group)
            for part in pieces(group, lengths, args.budget):
                loss = loss_of(model, [rows[n] for n in part], pad, device) / learned
                if not torch.isfinite(loss):              # too large for 16-bit numbers: leave out only these sentences
                    log({"left out": [examples[n].id for n in part]})
                    continue
                scaler.scale(loss).backward()
                losses.append(loss.detach())
            tokens += sum(lengths[n] for n in group)
            update(parameters, optimizer, scaler)
            step += 1
            counted += 1
            if step % 25 == 0 or step == total:
                memory = torch.cuda.max_memory_allocated() / 1e9 if device == "cuda" else 0
                loss = round(sum(torch.stack(losses).tolist()) / counted, 4) if losses else None
                log({"loss": loss, "scale": scaler.get_scale(), "tokens per second": round(tokens / (time.time() - since)),
                     "GB": round(memory, 2)})
                losses, counted, tokens, since = [], 0, 0, time.time()
            if step % args.check_every == 0 or step == total:
                log(check(model, dev_rows, pad, device))
                since, tokens = time.time(), 0
            out_of_time = time.time() - begin > 60 * args.minutes
            if step == total or out_of_time or time.time() - saved > 60 * args.save_minutes:
                save()
                saved = time.time()
            if step == total:
                print("finished", flush=True)
            elif out_of_time:
                print(f"stopped at step {step} of {total}, call it again", flush=True)
                raise SystemExit(98)


if __name__ == "__main__":
    main()
