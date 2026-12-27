"""Compares the labels of the challenge set T5 with the opinion of a person who does not see them.

    python -m car_llm.agreement --page check_t5.html       # makes a page with the sentences, without the labels
    python -m car_llm.agreement t5_check.csv               # reads the answers that the page has saved

The result is written to results/agreement.json; `python -m car_llm.readme` puts it into the README.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

from car_llm.data.frozen import load_test
from car_llm.functions import FUNCTIONS
from car_llm.settings import RESULTS, SEED, write_json

AGREEMENT = RESULTS / "agreement.json"
KINDS = ("act", "ask", "decline")


def make_page(path: Path) -> None:
    """One page that works without internet: the sentences in random order and three buttons."""
    examples = load_test("t5")
    random.Random(SEED).shuffle(examples)
    items = [{"id": e.id, "text": e.text} for e in examples]
    template = Path(__file__).with_name("page") / "check.html"
    text = template.read_text(encoding="utf-8").replace("/*SENTENCES*/[]", json.dumps(items, ensure_ascii=False))
    path.write_bytes(text.replace("<!--FUNCTIONS-->", "".join(f"<li>{f.about}</li>" for f in FUNCTIONS)).encode("utf-8"))


def compare(answers: dict[str, str]) -> dict:
    """Share of the sentences with the same decision, and the sentences where the person decided differently."""
    gold = {e.id: e for e in load_test("t5")}
    unknown = [name for name, kind in answers.items() if name not in gold or kind not in KINDS]
    if unknown or not answers:
        raise ValueError(f"these answers do not belong to T5: {unknown[:3]}")
    pairs = [(gold[name].gold.kind, kind) for name, kind in answers.items()]
    same = sum(a == b for a, b in pairs) / len(pairs)
    chance = sum(sum(a == k for a, _ in pairs) * sum(b == k for _, b in pairs) for k in KINDS) / len(pairs) ** 2
    return {"sentences": len(pairs), "same decision": round(same, 4),
            "kappa": round((same - chance) / (1 - chance), 3) if chance < 1 else None,
            "a person would act": sum(b == "act" for _, b in pairs),
            "different": [{"text": gold[name].text, "label": gold[name].gold.kind, "person": kind}
                          for name, kind in answers.items() if gold[name].gold.kind != kind]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("answers", type=Path, nargs="?")
    parser.add_argument("--page", type=Path)
    args = parser.parse_args()
    if args.page:
        make_page(args.page)
    if args.answers:
        with args.answers.open(encoding="utf-8-sig", newline="") as file:
            found = compare({row["id"]: row["decision"] for row in csv.DictReader(file)})
        write_json(AGREEMENT, found)
        print(json.dumps(found, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
