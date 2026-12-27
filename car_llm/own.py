"""Tests a system with your own sentences from a CSV file and shows every mistake.

    python -m car_llm.own examples/own_sentences.csv                      # the tuned model
    python -m car_llm.own examples/own_sentences.csv --system rules

Columns: text, language (de, en or bar), decision (act, ask or decline), function, arguments ("change=open; zone=driver").
The columns are separated by commas and the file is saved as UTF-8 ("CSV UTF-8" in Excel; a German Excel writes semicolons
between the columns, please replace them). Write the text as it was spoken, for example from a transcript; capital letters and
punctuation do not matter.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

from car_llm.collect import SETTINGS, ask
from car_llm.data.example import Example
from car_llm.decision import ACT, ASK, DECLINE, Decision
from car_llm.functions import BY_NAME
from car_llm.metrics import RIGHT, judge, summary
from car_llm.text import normalise
from car_llm.validator import RUN, check


def read_csv(path: Path) -> list[Example]:
    """The sentences with the right answers; stops with a clear message if a line does not make sense."""
    examples = []
    try:
        lines = path.read_text(encoding="utf-8-sig").splitlines()
    except UnicodeDecodeError:
        raise ValueError("please save the file as UTF-8") from None
    if missing := {"text", "language", "decision", "function", "arguments"} - set(next(csv.reader(lines), [])):
        raise ValueError(f"the first line has no column {', '.join(sorted(missing))}; the columns are separated by commas")
    for number, row in enumerate(csv.DictReader(lines), 2):
        if None in row:
            raise ValueError(f"line {number}: too many commas; write 21.5 instead of 21,5, and put a text with a comma in quotes")
        row = {k: (v or "").strip() for k, v in row.items()}
        language, kind, name = row["language"], row["decision"].lower(), row["function"]
        args: dict = {}
        if kind not in (ACT, ASK, DECLINE) or (kind != DECLINE and name not in BY_NAME):
            raise ValueError(f"line {number}: unknown decision or function: {kind} {name}")
        if kind == DECLINE and row["arguments"]:
            raise ValueError(f"line {number}: decline has no arguments")
        for part in filter(None, map(str.strip, row["arguments"].split(";"))):
            key, _, value = (p.strip() for p in part.partition("="))
            arg = BY_NAME[name].arg(key)
            if arg is None or (arg.choices and value not in arg.choices):
                raise ValueError(f"line {number}: {name} has no argument {part}")
            if arg.kind == "number" and not re.fullmatch(r"-?\d+(\.\d+)?", value):
                raise ValueError(f"line {number}: {value} is not a number")
            args[key] = float(value) if arg.kind == "number" else normalise(value, language) if arg.kind == "text" else value
        gold = Decision(DECLINE) if kind == DECLINE else Decision(kind, name, args)
        text = normalise(row["text"], "en" if language == "en" else "de")
        examples.append(Example(f"own-{number}", language, text, gold, ""))
    return examples


def main(command: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("file", type=Path)
    parser.add_argument("--system", default="tuned-q4")
    args = parser.parse_args(command)
    try:
        examples = read_csv(args.file)
    except ValueError as problem:
        raise SystemExit(f"{args.file}: {problem}") from None
    chosen = json.loads(SETTINGS.read_text(encoding="utf-8"))["systems"].get(args.system, {})
    sure, threshold, rows = chosen.get("confidence"), chosen.get("threshold", 0.0), []
    for example, answer in zip(examples, ask(args.system, examples)):
        confidence = answer["sure"][sure] if sure else 1.0
        verdict = check(Decision.from_json(answer["answer"]), example.text, confidence=confidence, threshold=threshold)
        result, exact = judge(example, verdict)
        rows.append({"kind": example.gold.kind, "acted": verdict.action == RUN, "result": result, "exact": exact,
                     "confidence": confidence})
        if result != RIGHT or exact is False:
            name = "right function, but other words" if result == RIGHT else result.upper() if verdict.action == RUN else result
            print(f"{name}: {example.text}\n    right: {example.gold.to_json()}\n"
                  f"    model: {answer['answer']} (sure: {confidence:.0%}, {verdict.reason})")
    print()
    for name, value in summary(rows).items():
        if value is not None:
            print(f"{name:36s} {value:.1%}" if isinstance(value, float) and "per 100" not in name else f"{name:36s} {value:g}")


if __name__ == "__main__":
    main()
