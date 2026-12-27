"""Puts the trained correction into the weights and makes the small model files for llama.cpp.

    python -m car_llm.export --adapter model/adapter --name car-350m        # f16, Q8_0 and Q4_K_M
    python -m car_llm.export --name granite-4.0-350m --types Q8_0           # the original model, for the comparison
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from car_llm.download import checksum
from car_llm.settings import RESULTS, SERVER, WORK, write_json

MODEL_FILES = RESULTS / "model_files.json"             # which training a model file comes from
CONVERTER = WORK / "tools" / "llama.cpp-b13710" / "convert_hf_to_gguf.py"


def merge(base: Path, adapter: Path, out: Path) -> int:
    """Writes the model with W + scale * B A instead of W, as 16-bit numbers; returns how many layers were changed."""
    config = json.loads((adapter / "adapter_config.json").read_text(encoding="utf-8"))
    corrections, tensors, changed = load_file(str(adapter / "adapter_model.safetensors")), {}, 0
    with safe_open(str(base / "model.safetensors"), "pt") as weights:
        for name in weights.keys():  # noqa: SIM118 (this is not a dict)
            tensor, layer = weights.get_tensor(name), f"base_model.model.{name.removesuffix('.weight')}"
            if f"{layer}.lora_A.weight" in corrections:
                a, b = (corrections[f"{layer}.lora_{part}.weight"].float() for part in "AB")
                tensor = tensor.float() + config["lora_alpha"] / config["r"] * (b @ a)
                changed += 1
            tensors[name] = tensor.to(torch.float16)
    assert 2 * changed == len(corrections), "some layers of the adapter do not exist in the model"
    out.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(out / "model.safetensors"), metadata={"format": "pt"})
    for file in base.glob("*"):
        if file.suffix in (".json", ".txt", ".jinja"):
            shutil.copy(file, out / file.name)
    return changed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=WORK / "models" / "granite-4.0-350m")
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--name", required=True)
    parser.add_argument("--types", nargs="*", default=["Q8_0", "Q4_K_M"])
    args = parser.parse_args()
    models, source = WORK / "models", args.base
    made_from = {"original model": args.base.name}
    if args.adapter:
        made_from = json.loads((args.adapter / "training.json").read_text(encoding="utf-8"))
        if made_from["step"] < made_from["of"]:
            raise SystemExit(f"this training is not finished: step {made_from['step']} of {made_from['of']}")
        made_from["adapter"] = checksum(args.adapter / "adapter_model.safetensors")
        source = models / f"{args.name}-merged"
        print(f"{merge(args.base, args.adapter, source)} layers changed", flush=True)
    full = models / f"{args.name}-f16.gguf"
    subprocess.run([sys.executable, str(CONVERTER), str(source), "--outfile", str(full), "--outtype", "f16"], check=True)
    quantize = SERVER.with_name(SERVER.name.replace("server", "quantize"))
    for kind in args.types:
        small = models / f"{args.name}-{kind}.gguf"
        subprocess.run([str(quantize), str(full), str(small), kind], check=True)
        print(f"{small.name}: {small.stat().st_size / 1e6:.0f} MB", flush=True)
    known = json.loads(MODEL_FILES.read_text(encoding="utf-8")) if MODEL_FILES.exists() else {}
    for file in (full, *(models / f"{args.name}-{kind}.gguf" for kind in args.types)):
        known[file.name] = {"bytes": file.stat().st_size, "sha256": checksum(file), **made_from}
    write_json(MODEL_FILES, known)


if __name__ == "__main__":
    main()
