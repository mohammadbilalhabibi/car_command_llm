"""Baseline 2: sentence vectors of multilingual-e5-small and a logistic regression that picks the function.

It has one class per function and one for "decline". The arguments come from the searches of the rule baseline, so a missing
argument leads to a question. The confidence is the probability of the chosen class.

    python -m car_llm.embed          # trains the classifier (a few minutes, with the sentence vectors on the graphics card)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from car_llm.data.example import read_jsonl
from car_llm.decision import DECLINE, Decision
from car_llm.functions import FUNCTIONS
from car_llm.rules import fill
from car_llm.settings import SEED, WORK

CLASSES = (*(f.name for f in FUNCTIONS), "decline")
MODEL, WEIGHTS = WORK / "models" / "multilingual-e5-small", WORK / "models" / "e5-classifier.npz"


def vectors(texts: list[str], folder: Path = MODEL, batch: int = 64) -> np.ndarray:
    """One vector of length one per sentence: the mean over its tokens, as the authors of the model recommend."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer, model = AutoTokenizer.from_pretrained(folder), AutoModel.from_pretrained(folder).to(device).eval()
    order = sorted(range(len(texts)), key=lambda n: len(texts[n]))
    found = np.empty((len(texts), model.config.hidden_size), np.float32)
    with torch.inference_mode():
        for start in range(0, len(order), batch):
            part = order[start:start + batch]
            inputs = tokenizer([f"query: {texts[n]}" for n in part], padding=True, return_tensors="pt").to(device)
            mask = inputs.attention_mask[..., None]
            mean = (model(**inputs).last_hidden_state * mask).sum(1) / mask.sum(1)
            found[part] = torch.nn.functional.normalize(mean, dim=1).cpu().numpy()
    return found


def train() -> None:
    """Fits the classifier; the strength of its regularisation is chosen on the development sentences."""
    from sklearn.linear_model import LogisticRegression

    data = {name: read_jsonl(WORK / "data" / f"{name}.jsonl") for name in ("train", "dev")}
    x = {name: vectors([e.text for e in examples]) for name, examples in data.items()}
    y = {name: [CLASSES.index(e.gold.function or "decline") for e in examples] for name, examples in data.items()}
    best = (0.0, 0.0, None)
    for strength in (1, 10, 100, 1000):
        model = LogisticRegression(C=strength, max_iter=2000, random_state=SEED).fit(x["train"], y["train"])
        share = model.score(x["dev"], y["dev"])
        best = max(best, (share, strength, model), key=lambda b: b[0])
        print(f"C={strength}: {share:.4f} of the development sentences have the right function", flush=True)
    weight, bias = (v.astype(np.float32) for v in (best[2].coef_, best[2].intercept_))
    np.savez(WEIGHTS, weight=weight, bias=bias, classes=best[2].classes_)


def answers(texts: list[str]) -> list[tuple[Decision, float]]:
    """Decision and confidence for every sentence."""
    saved = np.load(WEIGHTS)
    logits = vectors(texts) @ saved["weight"].T + saved["bias"]
    probabilities = np.exp(logits - logits.max(1, keepdims=True))
    probabilities /= probabilities.sum(1, keepdims=True)
    found = []
    for text, row in zip(texts, probabilities):
        name = CLASSES[saved["classes"][row.argmax()]]
        found.append((Decision(DECLINE) if name == "decline" else fill(name, text), float(row.max())))
    return found


if __name__ == "__main__":
    train()
