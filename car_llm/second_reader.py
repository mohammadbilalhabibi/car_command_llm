"""Does the demo ask better questions with the keyword rules as a second reader? Writes results/second_reader.json.

    python -m car_llm.second_reader     # after `python -m car_llm.collect tuned-q4 dev`

Compares the saved answers of the model in the demo with what reader.py makes of them, on the development sentences. I chose the
second reader with the same sentences, so this shows that it was a sensible choice, not how good it is on new ones. And the rules
were written for the words of my own grammar. So its sentences count separately from the ones that people have written.
"""

from __future__ import annotations

import json
from collections import Counter

from car_llm.car import Car
from car_llm.collect import answer_file, load
from car_llm.data.example import Example
from car_llm.decision import ACT, ASK, Decision
from car_llm.metrics import same_effect
from car_llm.reader import Reader
from car_llm.report import OURS
from car_llm.settings import RESULTS, write_json
from car_llm.validator import RUN, Verdict, check

FILE = RESULTS / "second_reader.json"
KINDS = ("own grammar", "people")               # who wrote the sentence: my patterns, or people (MASSIVE)
PARTS = ("uncertain", "declined", "certain")    # how the model alone ends


def right(example: Example, verdict: Verdict) -> bool:
    """Is it the command that the driver wanted? Titles, names, places and times are not compared."""
    gold = example.gold
    return gold.kind == ACT and gold.function == verdict.function and same_effect(gold.function, gold.args, verdict.args)


def count() -> dict[str, dict[str, dict[str, int]]]:
    """Every development sentence, once with the model alone and once with the second reader."""
    reader, found = Reader(None), {kind: {part: Counter() for part in PARTS} for kind in KINDS}
    saved = {row["id"]: row for row in map(json.loads, answer_file(OURS, "dev").read_text(encoding="utf-8").splitlines())}
    for example in load("dev"):
        uncertain, declined, certain = found[KINDS[not example.id.startswith("own")]].values()
        answer, sure = saved[example.id]["answer"], saved[example.id]["sure"][reader.kind]
        reader.saved = {example.text: {"answer": answer, "sure": sure, "ms": 0}}
        alone = check(Decision.from_json(answer), example.text, Car(), sure, reader.threshold)
        now = reader.read(example.text, example.lang, Car()).verdict
        names_one = now.function is not None and now.reason not in ("missing", "not_said", "other_place")
        if alone.reason in ("unsure", "not_said", "other_place"):
            uncertain["sentences"] += 1
            uncertain["right command, model alone"] += alone.reason == "unsure" and right(example, alone)
            uncertain["right command, with the second reader"] += names_one and right(example, now)
            uncertain["done at once, because both agree"] += now.reason == "both"
            uncertain["done at once, and it was wrong"] += now.reason == "both" and not right(example, now)
        elif alone.reason == "cannot":
            declined["sentences"] += 1
            declined["now a question or an answer"] += names_one
            declined["now the right command"] += names_one and right(example, now)
        elif alone.action == RUN:
            certain["sentences"] += 1
            certain["now a question"] += now.action == ASK
            certain["now a question, and the model was wrong"] += now.action == ASK and not right(example, alone)
    return {kind: {part: dict(numbers) for part, numbers in parts.items()} for kind, parts in found.items()}


if __name__ == "__main__":
    found = count()
    write_json(FILE, found)
    print(json.dumps(found, indent=1))
