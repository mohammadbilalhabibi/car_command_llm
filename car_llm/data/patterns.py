"""How many test commands have the same pattern as a training sentence, for example "wake me up at _"?

    python -m car_llm.data.patterns

Such sentences are not duplicates, but they are easier than completely new ones. Words like "please" and "the" do not count, as in
overlap.py. This needs the marked names, titles, places and times. T2, T4 and the xSID part of T2b mark them by other rules or not
completely, so they are not counted. results/patterns.json also has the test sentences that occur in the development data, how
many MASSIVE sentences with the answer "decline" are left in the training data, and how many development commands have a new word.
The script also counts the training sentences with some words that explain mistakes in the tests: results/words.json.
"""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

from car_llm.data.example import Example, read_jsonl
from car_llm.data.frozen import TESTS, test_path
from car_llm.data.overlap import core
from car_llm.decision import ACT, DECLINE
from car_llm.functions import BY_NAME
from car_llm.settings import RESULTS, WORK, write_json
from car_llm.text import numbers

MARKED = {"t1": "", "t1b": "", "t2b": "t2b-m", "t3": ""}     # tests with marked words, and how the ids of these sentences begin
WORDS = {"playlist": r"playlist|wiedergabeliste", "auf der (bei)fahrerseite zu": r"auf der (bei)?fahrerseite zu\b"}


def pattern(example: Example) -> str:
    """The sentence with "_" instead of its numbers and instead of the names, titles, places and times of the right answer."""
    words = example.text.split()
    for _, start, end in numbers(example.text):
        words[start:end] = ["_"] * (end - start)
    texts = {a.name for a in BY_NAME[example.gold.function].args if a.kind == "text"} if example.gold.kind == ACT else set()
    for name in texts & example.gold.args.keys():
        value = str(example.gold.args[name]).split()
        for start in range(len(words) - len(value) + 1):
            if example.text.split()[start:start + len(value)] == value:
                words[start:start + len(value)] = ["_"] * len(value)
    return " ".join(w for n, w in enumerate(words) if w != "_" or n == 0 or words[n - 1] != "_")


def count(train: list[Example], test: list[Example]) -> dict[str, int]:
    """Commands of a test, and how many of them have the pattern of a training sentence."""
    known, commands = {core(pattern(e)) for e in train}, [e for e in test if e.gold.kind == ACT]
    return {"commands": len(commands), "pattern also in the training data": sum(core(pattern(e)) in known for e in commands)}


def also_in_dev(dev: list[Example]) -> dict[str, int]:
    """Test sentences that also occur in the development data."""
    known = {(e.lang, e.text) for e in dev}
    counts = {name: sum((e.lang, e.text) in known for e in read_jsonl(test_path(name)))
              for name in TESTS if test_path(name).exists()}
    return {name: n for name, n in counts.items() if n}


def with_a_new_word(train: list[Example], dev: list[Example]) -> dict[str, dict[str, int]]:
    """Commands of the development data with a word that is in no training sentence of the same language."""
    known = {(e.lang, word) for e in train for word in e.text.split()}
    commands = {"own sentences": [e for e in dev if e.gold.kind == ACT and e.id.startswith("own")],
                "written by people": [e for e in dev if e.gold.kind == ACT and not e.id.startswith("own")]}
    return {name: {"commands": len(found),
                   "with a new word": sum(any((e.lang, w) not in known for w in e.text.split()) for e in found)}
            for name, found in commands.items()}


def count_words(train: list[Example]) -> dict[str, dict[str, int]]:
    """For every expression: how many training sentences have it, and what is the right answer to them?"""
    return {name: dict(Counter(" ".join(filter(None, (e.gold.kind, e.gold.function))) for e in train
                               if re.search(expression, e.text)).most_common()) for name, expression in WORDS.items()}


def main() -> None:
    train, dev = (read_jsonl(WORK / "data" / f"{name}.jsonl") for name in ("train", "dev"))
    found = {}
    for name, start in MARKED.items():
        path: Path = test_path(name)
        if path.exists():                                                         # Bavarian has no patterns in the training data
            test = [e for e in read_jsonl(path) if e.id.startswith(start) and e.lang != "bar"]
            found[name + " (German sentences from MASSIVE)" * bool(start)] = count(train, test)
    declines = Counter(e.lang for e in train if e.id.startswith("massive") and e.gold.kind == DECLINE)
    write_json(RESULTS / "patterns.json", {
        "commands with the pattern of a training sentence": found,
        "sentences that also occur in the development data": also_in_dev(dev),
        "development commands with a word that is not in the training data": with_a_new_word(train, dev),
        "declines from MASSIVE in the training data": dict(declines)})
    write_json(RESULTS / "words.json", count_words(train))
    print(found)


if __name__ == "__main__":
    main()
