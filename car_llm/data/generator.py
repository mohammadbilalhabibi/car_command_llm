"""Makes sentences from the grammar files grammar_de.txt and grammar_en.txt (their first lines explain the format).

MASSIVE has no sentences for climate, windows, boot, phone and so on. The grammar gives the model a first
idea of them. Everything that is measured on these functions uses sentences from somewhere else.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass, field
from pathlib import Path

from car_llm.data.example import Example
from car_llm.decision import ACT, ASK, DECLINE, Decision
from car_llm.functions import BY_NAME
from car_llm.text import normalise

_BRACKET = re.compile(r"\(([^()\[\]]*)\)|\[([^()\[\]]*)\]")
_VALUE = re.compile(r"\{([a-z]+)(?::(\d+)-(\d+))?\}")

_DE_ONES = ("null eins zwei drei vier fünf sechs sieben acht neun zehn elf zwölf dreizehn vierzehn fünfzehn sechzehn "
            "siebzehn achtzehn neunzehn").split()
_DE_TENS = "zwanzig dreißig vierzig fünfzig sechzig siebzig achtzig neunzig".split()
_EN_ONES = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
            "seventeen eighteen nineteen").split()
_EN_TENS = "twenty thirty forty fifty sixty seventy eighty ninety".split()


def in_words(n: int, lang: str) -> str:
    """A number from 0 to 199 as a word: 21 -> "einundzwanzig" or "twenty one"."""
    ones, tens = (_DE_ONES, _DE_TENS) if lang == "de" else (_EN_ONES, _EN_TENS)
    if n >= 100:
        rest = "" if n == 100 else in_words(n - 100, lang)
        return ("hundert" + rest if lang == "de" else f"one hundred {rest}").strip()
    if n < 20:
        return ones[n]
    ten, one = tens[n // 10 - 2], n % 10
    if not one:
        return ten
    return f"{'ein' if one == 1 else ones[one]}und{ten}" if lang == "de" else f"{ten} {ones[one]}"


@dataclass
class Block:
    """Sentences with the same kind of answer."""

    kind: str
    function: str | None
    args: dict[str, str]
    size: int = 1
    templates: list[str] = field(default_factory=list)


class Grammar:
    """One grammar file. `sentences("train")` and `sentences("dev")` never share a wording or a new name."""

    def __init__(self, lang: str) -> None:
        self.lang = lang
        self.lists: dict[str, list[str]] = {}
        self.dev_lists: dict[str, list[str]] = {}
        self.blocks: list[Block] = []
        self._read(Path(__file__).with_name(f"grammar_{lang}.txt").read_text(encoding="utf-8"))

    def _read(self, text: str) -> None:
        target: list[str] = []
        for line in map(str.strip, text.splitlines()):
            if not line or line.startswith("#"):
                continue
            if line[0] == "=":
                words = line[1:].split()
                size = int(words.pop()[1:]) if words[-1][0] == "*" else 1
                args = dict(w.split("=", 1) for w in words if "=" in w)
                names = [w for w in words if "=" not in w]
                kind = names[0] if names[0] in (ASK, DECLINE) else ACT
                function = None if kind == DECLINE else names[-1]
                assert function is None or function in BY_NAME, line
                self.blocks.append(Block(kind, function, args, size))
                target = self.blocks[-1].templates
            elif line[0] == ":":
                name = line[1:].split()[-1]
                target = (self.dev_lists if line.startswith(":dev") else self.lists).setdefault(name, [])
            else:
                target.append(line)

    # --- one sentence ---------------------------------------------------------------------------------

    def _fill(self, template: str, rng: random.Random, used: dict[str, tuple[str, object]], dev: bool) -> str:
        """Chooses one of the alternatives in every bracket, then puts in the values.

        `used` collects for every list what was said and what it means: {"seat": ("vorne links", "driver")}.
        """
        while bracket := _BRACKET.search(template):
            options = (bracket[1] if bracket[1] is not None else bracket[2]).split("|")
            if bracket[1] is None:
                options += [""] * len(options)                     # [a|b]: nothing in half of the cases
            template = template[:bracket.start()] + rng.choice(options) + template[bracket.end():]
        return _VALUE.sub(lambda m: self._number(m, rng, used) if m[2] else self._entry(m[1], rng, used, dev), template)

    def _number(self, m: re.Match, rng: random.Random, used: dict[str, tuple[str, object]]) -> str:
        """{n:1-9} is any number, {t:10-90} a multiple of ten, {h:17-25} ends with one half."""
        low, high = int(m[2]), int(m[3])
        n: float = 10 * rng.randint(-(-low // 10), high // 10) if m[1] == "t" else rng.randint(low, high)
        half = m[1] == "h"
        if rng.random() < 0.4:
            said = f"{n}.5" if half else str(n)
        else:
            point = " komma fünf" if self.lang == "de" else rng.choice((" point five", " and a half"))
            said = in_words(int(n), self.lang) + (point if half else "")
        used[m[1]] = (said, n + 0.5 if half else n)
        return said

    def _entry(self, name: str, rng: random.Random, used: dict[str, tuple[str, object]], dev: bool) -> str:
        """One entry "said > meant" of a list; without "> meant" the words or the number themselves are meant."""
        extra = self.dev_lists.get(name, [])
        new = dev and bool(extra) and rng.random() < 0.7
        said, _, meant = rng.choice(extra if new else self.lists[name]).partition(" > ")
        inner: dict[str, tuple[str, object]] = {}
        text = self._fill(said, rng, inner, dev)
        if new or "new" in inner:
            used["new"] = ("", True)
        if not meant:
            alone = len(inner) == 1 and _VALUE.fullmatch(said)
            used[name] = (text, next(iter(inner.values()))[1] if alone else text)
        elif meant != "-":
            used[name] = (text, _VALUE.sub(lambda m: inner[m[1]][0], meant))
        return text

    def _decision(self, block: Block, used: dict[str, tuple[str, object]]) -> Decision:
        args: dict = {}
        for name, source in block.args.items():
            if source[0] != "{":
                args[name] = int(source) if source.isdigit() else source
            else:
                value = next((used[s][1] for s in source[1:-1].split("|") if s in used), None)
                if value is not None:
                    args[name] = value
        return Decision(block.kind, block.function, args)

    # --- many sentences -------------------------------------------------------------------------------

    def sentences(self, split: str, per_block: int, seed: int = 0) -> list[Example]:
        """About `per_block` different sentences per block; fewer if a block has fewer possibilities."""
        dev, examples, seen = split == "dev", [], set()
        for number, block in enumerate(self.blocks):
            rng = random.Random(f"{seed} {self.lang} {split} {number}")
            templates = [t for t in block.templates if dev or t[0] != "~"]
            made, tries = 0, 0
            while made < per_block * block.size and tries < 12 * per_block * block.size:
                tries += 1
                template, used = rng.choice(templates), {}
                text = self._fill(template.lstrip("~ "), rng, used, dev)
                if dev and template[0] != "~" and "new" not in used:
                    continue                                           # nothing in it is new
                gold = self._decision(block, used)
                before, after = rng.choice(self.lists["before"]), rng.choice(self.lists["after"])
                if block.kind != DECLINE and rng.random() < 0.15:
                    text = f"{before} {text}"
                elif block.kind != DECLINE and rng.random() < 0.1 and after not in text.split():
                    text = f"{text} {after}"
                text = normalise(text, self.lang).replace("eins grad", "ein grad").replace("eins prozent", "ein prozent")
                if text and text not in seen:
                    seen.add(text)
                    made += 1
                    tag = f"own_{block.function or 'must_not_act'}"
                    examples.append(Example(f"own-{self.lang}-{split}-{len(examples)}", self.lang, text, gold, tag))
        return examples
