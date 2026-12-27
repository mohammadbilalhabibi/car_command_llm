"""Builds the training and development data and freezes the tests.

    python -m car_llm.data.build

The tests are written once. Afterwards the script only checks that they are still the same (SHA-256). The Bavarian sentences need
the password of their authors (see bavarian.py).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
from collections import Counter
from dataclasses import replace
from pathlib import Path

from car_llm.data.bavarian import PAGE, VARIABLE, read_bavarian, read_pairs
from car_llm.data.driver import read_driver_commands
from car_llm.data.example import Example, write_jsonl
from car_llm.data.frozen import freeze
from car_llm.data.generator import Grammar
from car_llm.data.home import read_home
from car_llm.data.massive import load_massive, load_without_argument
from car_llm.data.overlap import near_duplicates
from car_llm.decision import ASK, DECLINE, Decision
from car_llm.settings import RESULTS, SEED, WORK, write_json
from car_llm.text import normalise

LANGS = ("de", "en")
T1_PER_LANGUAGE, DEV_PER_LANGUAGE, DECLINES_PER_LANGUAGE = 1000, 500, 3500
OWN_TRAIN, OWN_DEV = 45, 6                       # sentences per block of the grammar
LIMIT = {"t5": 0.5}                               # T5 is my own set, so my own training sentences must be less similar to it


def _parallel(folder: Path, split: str, count: int, all_questions: bool = False) -> list[Example]:
    """The same random MASSIVE sentences in both languages; with `all_questions` also every other sentence with a gap."""
    by_lang = {lang: {e.id.split("-")[-1]: e for e in load_massive(folder, lang, split)[0]} for lang in LANGS}
    both = sorted(by_lang["de"].keys() & by_lang["en"].keys(), key=int)
    chosen = random.Random(SEED).sample(both, count)
    sample = [by_lang[lang][number] for lang in LANGS for number in chosen]
    rest = [e for lang in LANGS for number, e in by_lang[lang].items() if e.gold.kind == ASK and number not in set(chosen)]
    return sample + (rest if all_questions else [])


def read_challenge(path: Path) -> list[Example]:
    """T5: a table with language, category, function (only if something is missing) and sentence."""
    examples = []
    with path.open(encoding="utf-8", newline="") as file:
        for n, row in enumerate(csv.DictReader(file, delimiter="\t")):
            gold = Decision(ASK, row["function"]) if row["category"] == "missing" else Decision(DECLINE)
            examples.append(Example(f"t5-{n}", row["lang"], normalise(row["text"], row["lang"]), gold, row["category"]))
    return examples


def changed_labels() -> dict[str, list[dict]]:
    """Corrections from label_changes.tsv: id -> rows with what is changed, the new answer and the reason."""
    found: dict[str, list[dict]] = {}
    lines = Path(__file__).with_name("label_changes.tsv").read_text(encoding="utf-8").splitlines()
    for row in csv.DictReader((x for x in lines if not x.startswith("#")), delimiter="\t", quoting=csv.QUOTE_NONE):
        found.setdefault(row["id"], []).append(row)
    return found


def with_changes(example: Example, changes: dict[str, list[dict]]) -> Example:
    """The sentence with its corrected label; the sentence itself never changes."""
    for row in changes.get(example.id, []):
        if row["change"] == "accept":
            example = replace(example, accept=(*example.accept, row["answer"]))
        else:
            gold = Decision.from_json(row["answer"])
            assert gold is not None, row
            example = replace(example, gold=gold, accept=())
    return example


def build_tests() -> dict[str, list[Example]]:
    """All tests from their sources, with the corrected labels."""
    changes = changed_labels()
    tests = {name: [with_changes(e, changes) for e in examples] for name, examples in _tests_from_sources().items()}
    unknown = changes.keys() - {e.id for examples in tests.values() for e in examples}
    assert not unknown, f"label_changes.tsv has ids that are in no test: {unknown}"
    return tests


def _tests_from_sources() -> dict[str, list[Example]]:
    raw = WORK / "raw"
    massive, bavarian = raw / "massive", raw / "nalibasid" / "data.zip"
    in_car, at_home = read_home(raw / "ohf_intents.tar.gz")
    return {
        "t1": _parallel(massive, "test", T1_PER_LANGUAGE, all_questions=True),
        "t1b": load_without_argument(massive, Path(__file__).with_name("t1b_chosen.txt")),
        "t2": read_bavarian(bavarian),
        "t2b": read_pairs(bavarian, raw / "xsid" / "de.test.conll", massive),
        "t3": in_car,
        "t3b": at_home,
        "t4": read_driver_commands(raw / "multilingual_driver_commands.csv"),
        "t5": read_challenge(Path(__file__).with_name("t5_must_not_act.tsv")),
    }


def left_out_numbers() -> set[str]:
    """MASSIVE sentences with a label that contradicts other labels."""
    lines = Path(__file__).with_name("left_out.txt").read_text(encoding="utf-8").splitlines()
    return {number for line in lines for number in line.split("#")[0].split()}


def build_train() -> tuple[list[Example], list[Example], dict]:
    """Training and development sentences before the near-duplicates are removed, and what MASSIVE left out."""
    folder, train, left_out = WORK / "raw" / "massive", [], {}
    dev = _parallel(folder, "dev", DEV_PER_LANGUAGE)
    for lang in LANGS:
        examples, left_out[lang] = load_massive(folder, lang, "train")
        declines = [e for e in examples if e.gold.kind == DECLINE]
        train += [e for e in examples if e.gold.kind != DECLINE]
        train += random.Random(SEED).sample(declines, DECLINES_PER_LANGUAGE)
        own = Grammar(lang)
        train += own.sentences("train", OWN_TRAIN, SEED)
        dev += own.sentences("dev", OWN_DEV, SEED)
    wrong = left_out_numbers()
    train, dev = ([e for e in part if not (e.id.startswith("massive") and e.id.split("-")[-1] in wrong)] for part in (train, dev))
    once = {(e.lang, e.text): e for e in train}                 # the same sentence only once
    return list(once.values()), dev, left_out


def count(examples: list[Example]) -> dict[str, int]:
    """Number of sentences per language and kind of answer."""
    return dict(sorted(Counter(f"{e.lang} {e.gold.kind}" for e in examples).items()))


def without_near_duplicates(train: list[Example], tests: dict[str, list[Example]]) -> tuple[list[Example], dict]:
    """The training sentences that are not too close to a test, in random order, and how many were removed for which test."""
    removed = {}
    for name, examples in tests.items():
        close = near_duplicates(train, examples, LIMIT.get(name, 0.8))
        removed[name] = {"removed": len(close), "of these identical": sum(s == 1.0 for _, s in close.values())}
        train = [e for e in train if e.id not in close]
    random.Random(SEED).shuffle(train)
    return train, removed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--password", help=f"of the Bavarian sentences, see {PAGE}")
    if given := parser.parse_args().password:
        os.environ[VARIABLE] = given
    tests = build_tests()
    everything, dev, left_out = build_train()
    train, removed = without_near_duplicates(everything, {**tests, "dev": dev})
    write_jsonl(WORK / "data" / "train.jsonl", train)
    write_jsonl(WORK / "data" / "dev.jsonl", dev)
    freeze(tests)
    corrected = changed_labels()
    report = {
        "train": {"sentences": len(train), "before removing near-duplicates": len(everything),
                  "from MASSIVE": sum(e.id.startswith("massive") for e in train),
                  "own sentences": sum(e.id.startswith("own") for e in train), **count(train)},
        "dev": {"sentences": len(dev), **count(dev)},
        "tests": {name: {"sentences": len(examples), "labels corrected": sum(e.id in corrected for e in examples),
                         **count(examples)} for name, examples in tests.items()},
        "near-duplicates removed from the training data": removed,
        "sentences left out because the right answer is not clear": {
            "MASSIVE training split": {k: sum(v.values()) for k, v in left_out.items()},
            "MASSIVE test split": {lang: sum(load_massive(WORK / "raw" / "massive", lang, "test")[1].values()) for lang in LANGS},
            "with a wrong label, training and development": len(left_out_numbers())},
    }
    write_json(RESULTS / "data.json", report)
    print(json.dumps(report, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
