"""Compares the numbers inside the sentences of README.md and MODEL_CARD.md with results/, not only the tables.

typed_numbers.tsv has one line for every phrase with numbers: the phrase, and where every number comes from, separated by " ; ".
"a : b" is the share a / b, and "-" is a number that was not measured (for example the 95 of "95 %"). `python -m car_llm.readme`
stops if a phrase is missing, if a number is different, or if a number with %, ms, MB or p has no line in the list. Other numbers
(for example "4 threads") are only checked if they are in the list. Only the parts of the
two files in SECTIONS are compared, not every section with results.
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path

from car_llm.collect import SETTINGS, answer_file
from car_llm.settings import RESULTS

LIST = Path(__file__).with_name("typed_numbers.tsv")
SECTIONS = (("**Short answer:**", "## Results"), ("### How the threshold was chosen", "### What I compare"),
            ("Both systems answer the same sentences.", "### Almost the same sentence"),
            ("### What I learned", "### What would a mistake do?"),
            ("### Which traps work?", "### Which part does what?"), ("### Speed and memory", "## How it works"),
            ("6. **Conversation, only in the demo.**", "<summary>All 24 functions</summary>"),
            ("- It needs the threshold:", "- It can be very sure and wrong."))
NUMBER = re.compile(r"(p < )?(\d+(?:,\d{3})*(?:\.\d+)?)( %)?")
MEASURED = re.compile(r"\d[\d.,]* ?(?:%|ms\b|MB\b)|p [<=] [\d.]+")


def rounded(value: float, digits: int = 1) -> str:
    """0.227488 -> 22.7; an exact half goes up."""
    return f"{100 * value + 1e-7:.{digits}f}"


def middle_values(speed: dict) -> dict[str, dict]:
    """For every system the middle one of the measured values, for each column alone."""
    return {name: {key: sorted(run[key] for run in runs)[len(runs) // 2] for key in runs[0]}
            for name, runs in speed["systems"].items()}


def _find(results: dict, path: str) -> float:
    first, _, second = path.partition(" : ")
    if second:
        return _find(results, first) / _find(results, second)
    value: object = results
    for key in path.split("/"):
        value = value[int(key)] if isinstance(value, list) else value[key]
    return value


def _same(match: re.Match, value: float) -> bool:
    """Is this the measured value, rounded once to the digits that the text shows?"""
    below, text, percent = match.groups()
    if below:
        return value < float(text)
    if percent:
        return text == rounded(value, len(text.partition(".")[2]))
    return text == (f"{value:,}" if isinstance(value, int) else f"{value:.2g}")


def _phrase(phrase: str) -> re.Pattern:
    """The phrase as whole words, so that "4.2 %" is not found in "14.2 %"."""
    return re.compile(r"(?<![\w.,])" + re.escape(phrase) + r"(?!\w)")


def problems(text: str, results: dict, lines: list[list[str]]) -> list[str]:
    """Everything that does not fit between the text, the list and the results."""
    text = " ".join(re.sub(r"<!-- (\w+):START -->.*?<!-- \1:END -->", "", text, flags=re.S).split())
    parts, found = [text[text.index(a):text.index(b, text.index(a))] for a, b in SECTIONS], []
    for phrase, paths in lines:
        numbers, sources = list(NUMBER.finditer(phrase)), paths.split(" ; ")
        if not any(_phrase(phrase).search(part) for part in parts):
            found.append(f"not in the text: {phrase}")
        elif len(numbers) != len(sources):
            found.append(f"{len(numbers)} numbers, but {len(sources)} sources: {phrase}")
        else:
            found += [f"{phrase}: {match[2]} should be {_find(results, path)}" for match, path in zip(numbers, sources)
                      if path != "-" and not _same(match, _find(results, path))]
    for part in parts:
        for phrase, _ in sorted(lines, key=lambda line: -len(line[0])):
            part = _phrase(phrase).sub(" | ", part)
        found += [f"this number is not in {LIST.name}: {number}" for number in MEASURED.findall(part)]
    return found


def check(text: str) -> None:
    """Stops with a list of all problems."""
    results = {name: json.loads((RESULTS / f"{name}.json").read_text(encoding="utf-8"))
               for name in ("scores", "speed", "words", "patterns", "stored_prompt", "second_reader")}
    results["load"] = [run["processor load by other programs"] for runs in results["speed"]["systems"].values() for run in runs]
    results["load"] = {"lowest": min(results["load"]), "highest": max(results["load"])}
    results["speed"] = middle_values(results["speed"])
    results["fixed"] = json.loads(SETTINGS.read_text(encoding="utf-8"))["systems"]
    results["sure"] = {row["id"]: row["sure"] for row in map(json.loads, answer_file("tuned-q4", "t3").read_text(
        encoding="utf-8").splitlines())}
    with LIST.open(encoding="utf-8", newline="") as file:
        lines = [line for line in csv.reader(file, delimiter="\t", quoting=csv.QUOTE_NONE) if line]
    if found := problems(text, results, lines):
        raise SystemExit("\n".join(["The numbers in the sentences do not fit to results/:", *found]))
