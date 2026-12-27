"""One sentence with its right answer, and reading/writing files of them."""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

from car_llm.decision import Decision


@dataclass(frozen=True)
class Example:
    """A normalised sentence and the decision that would be right."""

    id: str
    lang: str                    # de, en or bar (Bavarian)
    text: str
    gold: Decision
    tag: str = ""                # intent or category in the source, for error analysis
    accept: tuple[str, ...] = field(default=())    # further functions, or complete answers, that also count as right
    block: str = ""              # sentences of one block have the same origin (a translation, a paraphrase)
    twin: str = ""               # id of the sentence that is the same except for one thing

    def to_row(self) -> dict:
        row = {"id": self.id, "lang": self.lang, "text": self.text, "gold": self.gold.to_json(), "tag": self.tag}
        more = {"accept": list(self.accept), "block": self.block, "twin": self.twin}
        return row | {name: value for name, value in more.items() if value}

    @classmethod
    def from_row(cls, row: dict) -> Example:
        gold = Decision.from_json(row["gold"])
        assert gold is not None, row
        return cls(row["id"], row["lang"], row["text"], gold, row.get("tag", ""), tuple(row.get("accept", ())),
                   row.get("block", ""), row.get("twin", ""))


def write_jsonl(path: Path, examples: Iterable[Example]) -> None:
    """One example per line; always "\\n", so that the checksum is the same on every computer."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(e.to_row(), ensure_ascii=False) + "\n" for e in examples]
    path.write_bytes("".join(lines).encode("utf-8"))


def read_jsonl(path: Path) -> list[Example]:
    """Reads a file written by `write_jsonl`."""
    return [Example.from_row(json.loads(line)) for line in path.read_text(encoding="utf-8").splitlines() if line]
