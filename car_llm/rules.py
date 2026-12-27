"""Baseline 1: keywords and regular expressions, tuned with training and development sentences.

The first line of rules.txt that is found in the sentence decides the function; then small searches collect the arguments.
The second baseline (embed.py) uses the same searches for its arguments.
"""

from __future__ import annotations

import re
from pathlib import Path

from car_llm.decision import ACT, ASK, DECLINE, Decision
from car_llm.functions import BY_NAME
from car_llm.text import numbers

Table = tuple[tuple[str, re.Pattern], ...]

_LINES = [line.split("\t") for line in (Path(__file__).parent / "rules.txt").read_text(encoding="utf-8").splitlines()
          if line and not line.startswith("#")]


def _table(group: str) -> Table:
    """The patterns of one group; the group without a name contains the functions."""
    return tuple((name.partition(":")[2] or name, re.compile(pattern)) for name, pattern in _LINES
                 if (name.partition(":")[0] if ":" in name else "") == group)


_FUNCTIONS, _MOVES = _table(""), _table("move")
PARTS = {"front": {"driver", "passenger"}, "rear": {"rear_left", "rear_right"}}
_SEARCHES = {name: _table(name) for name in ("zone", "change", "item", "action", "kind")}
_WORDS = {function: _table(function) for function in BY_NAME}

_COLORS = {"rot": "red", "grün": "green", "blau": "blue", "gelb": "yellow", "orange": "orange", "lila": "purple",
           "violett": "purple", "pink": "pink", "rosa": "pink", "weiß": "white", "red": "red", "green": "green", "blue": "blue",
           "yellow": "yellow", "purple": "purple", "violet": "purple", "white": "white"}
_COLOR = re.compile(rf"\b({'|'.join(_COLORS)})(e[srnm]?)?\b")

_DAY = (r"heut\w*|morgen|morgig\w*|übermorgen|gestern|\w+tags?|mittwochs?|wochenende|wochen?|monat|früh|abends?|nachts?|"
        r"today|tonight|tomorrow|\w+days?|weekend|weeks?|month|year|morning|evening|afternoon|noon|night|"
        r"jan\w*|feb\w*|märz|march|april|ma[iy]|jun[ei]|jul[iy]|august|sep\w*|o[ck]t\w*|nov\w*|de[cz]\w*|"
        r"next|nächste[nrs]?|kommende[nrs]?|diese[nrs]?|this|jede[nrs]?|every|jetzt|now")
_CLOCK = (r"uhr|o'clock|a|p|m|am|pm|stunden?|minuten?|hours?|minutes?|halb|viertel|quarter|half|past|nach|vor|"
          r"\w+zig|\w+zehn|\w+(st|t)en")
_TIME_WORD = re.compile(f"({_DAY}|{_CLOCK})")
_IS_TIME = re.compile(rf"\b({_DAY}|uhr|o'clock|a m|p m|[ap]m|stunden?|minuten?|hours?|minutes?)\b")
_BETWEEN = re.compile("and|und|in|im|on|am|at|um|for|für|the|der|den|dem|of|from|von|einer|einem|an")
_LAST_WORDS = re.compile(
    r"\b(bitte|please|jetzt|now|danke|thanks|an|ab|abspielen|spielen|führen|bringen|fahren|navigieren|suchen|finden|eintragen|hinzufügen|"
    r"setzen|für mich|for me|nearby|near me|in (der|meiner|unserer) nähe|around here|in the area|sind|are|is|ist|von|from)\b.*$")
_FIRST_WORDS = re.compile(
    r"^((mir|me|uns|us|den|die|das|der|dem|ein|eine|einen|einem|the|a|an|my|mein|meine|meinen|some|etwas|mal|up|nach|next|nächste\w*|"
    r"bitte|please|bei)\s+)+")


def _first(table: Table, text: str, allowed: tuple[str, ...]) -> str | None:
    return next((name for name, pattern in table if name in allowed and pattern.search(text)), None)


def places(function: str, text: str) -> set[str]:
    """All places in the car that the sentence names, if the function has places at all (this is for the validator)."""
    arg = BY_NAME[function].arg("zone")
    said = {name for name, pattern in _SEARCHES["zone"] if arg and name in arg.choices and pattern.search(text)}
    if len(said) > 1:
        said.discard("all")
    return said - {area for area, parts in PARTS.items() if parts & said}            # "front left" is not the whole front


def when(text: str, clock: bool = False) -> str | None:
    """The longest part of the sentence that is made of words for days and times (with `clock` a number is enough)."""
    words, best, start = text.split(), (0, 0), None
    number = {n for _, i, j in numbers(text) for n in range(i, j)}
    is_time = [n in number or bool(_TIME_WORD.fullmatch(w)) for n, w in enumerate(words)] + [False, False]
    for n in range(len(words) + 1):
        if is_time[n]:
            start = n if start is None else start
        elif start is not None and not (n < len(words) and is_time[n + 1] and _BETWEEN.fullmatch(words[n])):
            best, start = max(best, (n - start, -start)), None
    found = " ".join(words[-best[1]:-best[1] + best[0]])
    return found if _IS_TIME.search(found) or (clock and found) else None


def _words_after(text: str, pattern: re.Pattern) -> str | None:
    """The words after a pattern, without articles at the beginning and polite words at the end."""
    if not (found := pattern.search(text)):
        return None
    return _FIRST_WORDS.sub("", _LAST_WORDS.sub("", text[found.end():]).strip() + " ").strip() or None


def _value(text: str) -> float | None:
    """The first number; "schalte es ein" and "a little" do not contain the number one."""
    words = [*text.split(), "", ""]
    unit = re.compile("grad|stufe|prozent|degree|percent|level")
    found = next((v for v, i, j in numbers(text) if v != 1 or words[i] == "1" or unit.match(words[j])), None)
    return int(found) if found is not None and found == int(found) else found


def arguments(function: str, text: str) -> dict:
    """Searches the arguments of one function in the sentence."""
    args: dict = {}
    if function == "set_seat_heating":
        text = re.sub(r"seat warmers?|sitzwärmer", "seat heating", text)          # it does not mean "make it warmer"
    if function == "set_trunk":
        text = re.sub(r"\bup\b", "open", re.sub(r"\bdown\b", "close", text))      # the other way round than a window
    value = _value(text)
    for arg in BY_NAME[function].args:
        if arg.name == "change" and function in ("set_window", "set_trunk"):
            found: object = _first(_MOVES, text, arg.choices)
        elif arg.name in _SEARCHES:
            found = _first(_SEARCHES[arg.name], text, arg.choices)
        elif arg.name == "value":
            found = value
        elif arg.name == "unit":
            found = "percent" if value is not None and re.search("prozent|percent", text) else None
        elif arg.name == "color":
            found = _COLORS[color[1]] if (color := _COLOR.search(text)) else None
        elif arg.name == "when":
            found = when(text, clock=function == "set_alarm")
        else:
            found = next((w for name, p in _WORDS[function] if name == arg.name and (w := _words_after(text, p))), None)
        if found is not None:
            args[arg.name] = found
    if "value" in args and "change" in args:
        by = re.search(r"\b(um|by)\b|er\b.*(grad|degrees)|(grad|degrees|prozent|percent) \w+er\b", text)
        if args["change"] not in ("up", "down") or (re.search(r"\b(auf|to|at|bei) \S+", text) and not by):
            del args["change"]                                                    # "turn it up to 40": 40 is the new value
    if "when" in args and "what" in args:
        args["what"] = " ".join(args["what"].replace(args["when"], "").split())
    return {name: found for name, found in args.items() if found != ""}


def fill(function: str, text: str) -> Decision:
    """A call of the function with everything that was found, or a question if the necessary part is missing."""
    args, needs = arguments(function, text), BY_NAME[function].needs
    return Decision(ASK, function) if needs and not any(n in args for n in needs) else Decision(ACT, function, args)


def decide(text: str) -> Decision:
    """The answer of the rules to one normalised sentence."""
    function = next((name for name, pattern in _FUNCTIONS if pattern.search(text)), "decline")
    return Decision(DECLINE) if function == "decline" else fill(function, text)
