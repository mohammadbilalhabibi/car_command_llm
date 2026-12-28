"""Whole conversations with the demo (talks.txt). The answers of the model are real, but saved (talks.json).

    python tests/test_talks.py          # asks the model again and writes both files, after a new sentence in talks.txt

In talks.txt a line with ">" is the driver, "=" sets something in the car, and the other lines are what the car says. A note is
in round brackets, and the buttons under a question are in square brackets.
"""

import json
from pathlib import Path

import pytest

from car_llm.collect import MODELS, SYSTEMS, confidences
from car_llm.dialog import Dialog
from car_llm.functions import json_schema
from car_llm.llama import server
from car_llm.replies import CAN_DO
from car_llm.report import OURS

HERE = Path(__file__).parent
TALKS, ANSWERS = HERE / "talks.txt", HERE / "talks.json"


class SavedModel:
    """Gives the saved answers of the model. With a running model it also saves the ones that are missing."""

    def __init__(self, model=None):
        self.model, self.used = model, {}
        self.answers = json.loads(ANSWERS.read_text(encoding="utf-8")) if ANSWERS.exists() else {}

    def answer(self, prompt, schema, stored=True):
        key = ("" if schema == json_schema() else "second try: ") + prompt.split(">", 1)[1].rsplit("<", 1)[0]
        if self.model and key not in self.answers:
            answer, tokens, probabilities, _ = self.model.answer(prompt, schema, stored=stored)
            self.answers[key] = [json.loads(answer), round(confidences(tokens, probabilities)["choice"], 5)]
        self.used[key] = call, sure = self.answers[key]
        answer = json.dumps(call, ensure_ascii=False)
        return answer, [answer], [sure], 100.0


def talks():
    """The conversations, each one as a list of lines."""
    parts = TALKS.read_text(encoding="utf-8").split("\n\n")
    lines = [[line for line in part.splitlines() if not line.startswith("#")] for part in parts]
    return [talk for talk in lines if talk]


def replay(talk, model):
    """The same conversation with what the car says now."""
    dialog, lines = Dialog(model), []
    for line in talk:
        if line.startswith("= "):
            name, value = line[2:].split(" ", 1)
            setattr(dialog.car, name, json.loads(value))
        elif line.startswith("> "):
            answer = dialog.say(line[2:])
            notes = [f"({answer['note']})"] if answer.get("note") and answer["note"] not in CAN_DO else []
            buttons = f" [{'/'.join(answer['buttons'])}]" if answer.get("buttons") else ""
            lines += [line, *f"{answer.get('reply') or answer['error']}{buttons}".splitlines(), *notes]
            continue
        else:
            continue
        lines.append(line)
    return lines


@pytest.mark.parametrize("talk", talks(), ids=lambda talk: " ".join(line for line in talk if line[0] in ">="))
def test_talk(talk):
    assert replay(talk, SavedModel()) == talk


def record(model):
    """Writes what the car says now into talks.txt, and the answers of the model into talks.json."""
    saved, parts = SavedModel(model), TALKS.read_text(encoding="utf-8").strip("\n").split("\n\n")
    for number, part in enumerate(parts):
        lines = part.splitlines()
        heading = [line for line in lines if line.startswith("#")]
        parts[number] = "\n".join(heading + replay([line for line in lines if line not in heading], saved))
    TALKS.write_text("\n\n".join(parts) + "\n", encoding="utf-8", newline="\n")
    rows = (f"{json.dumps(key, ensure_ascii=False)}: {json.dumps(value, ensure_ascii=False, separators=(',', ':'))}"
            for key, value in sorted(saved.used.items()))
    ANSWERS.write_text("{\n" + ",\n".join(rows) + "\n}\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    with server(MODELS / SYSTEMS[OURS].file, context=1024) as running:
        record(running)
