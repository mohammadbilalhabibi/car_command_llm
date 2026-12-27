"""Do the exported model files answer like the model in PyTorch? Compares some answers and writes results/parity.json.

    python -m car_llm.parity --adapter model/adapter --name car-350m
"""

from __future__ import annotations

import argparse
import gc
import json
import random
from pathlib import Path

from car_llm.collect import MODELS, load
from car_llm.llama import server
from car_llm.prompts import short_prompt
from car_llm.settings import RESULTS, SEED, write_json

TYPES = ("f16", "Q8_0", "Q4_K_M")


def pytorch_answers(folder: Path, adapter: Path, texts: list[str]) -> list[tuple[str, list[float]]]:
    """The answers of the original model with the LoRA layers, computed with 32-bit numbers on the processor."""
    from car_llm.lm import answer, load_adapter, load_model

    model, tokenizer = load_model(folder, "cpu")
    load_adapter(model, adapter)
    found = answer(model.eval(), tokenizer, texts, batch=8)
    del model
    gc.collect()
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--adapter", type=Path, default=Path("model/adapter"))
    parser.add_argument("--name", default="car-350m")
    parser.add_argument("--sentences", type=int, default=50)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    texts = [e.text for e in random.Random(SEED).sample(load("dev"), args.sentences)]
    right = pytorch_answers(MODELS / "granite-4.0-350m", args.adapter, texts)
    found = {}
    for kind in TYPES:
        with server(MODELS / f"{args.name}-{kind}.gguf", args.threads, 1, 256) as running:
            given = [running.answer(short_prompt(text)) for text in texts]
        same = [a[0] == b[0] for a, b in zip(right, given)]
        gaps = [abs(p - q) for a, b, equal in zip(right, given, same) if equal for p, q in zip(a[1], b[2])]
        found[kind] = {"sentences": len(texts), "same answer": sum(same),
                       "largest difference of a probability": round(max(gaps), 4)}
        print(kind, json.dumps(found[kind]), flush=True)
    write_json(RESULTS / "parity.json", found)


if __name__ == "__main__":
    main()
