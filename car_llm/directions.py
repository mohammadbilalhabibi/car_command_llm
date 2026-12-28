"""More or less, on or off: do the words of the sentence fit to the direction that the model has chosen?

The model takes "Zu viel Licht" (too much light) for "brighter", and it is sure. So this ordinary code looks for the words that
name a direction. If they name another one, or if there are none, the car asks first.
"""

from __future__ import annotations

import re

from car_llm.functions import BY_NAME
from car_llm.rules import arguments
from car_llm.text import numbers

_WISH = (r"\b(?:make|set|turn|put|get|change|keep|play|want|like|need|please|mach\w*|stell\w*|dreh\w*|schalt\w*|soll\w*|spiel\w*|"
         r"will|möchte|hätte|brauche|bitte)\b.*")
# What the keyword rules do not know. The first line that fits counts: the possible directions, the likely one first.
_WORDS = tuple((ways, re.compile(words)) for ways, words in (
    (("mute", "off"), r"\bshut (?:it )?up\b|\b(?:be quiet|silence|ruhe|klappe)\b"),
    (("down",), r"\b(?:mehr|more) (?:kühl|cool)\w*"),
    (("up",), r"\b(?:(?:zu|so) wenig|too little|not enough|nicht genug)\b"),
    (("down",), r"\b(?:(?:zu|so) viel|too much|(?:halb|half) (?:so viel|as much))\b|\b(?:genug|enough) \w+$|\breicht\b"),
    (("up", "max", "on"), rf"{_WISH}\b(?:high|warm|hot|bright|loud|strong|hoch|heiß|hell|laut|stark)\b"),
    (("down", "min", "mute", "off"), rf"{_WISH}\b(?:low|cold|cool|dark|dim|soft|weak|niedrig|kalt|kühl|leise|dunkel|schwach)\b"),
    (("ajar",), r"\b(?:etwas|bisschen|minimal|leicht|ein stück|a bit|a little|slightly|beinahe)\b|"
                r"\b(?:fast|almost|nearly) (?!all)"),
    (("max", "up"), r"\bmax\b|\bvolle? (?:pulle|power|kraft)\b"),
    (("min", "down"), r"\bmin(?:imum)?\b"),
    (("off", "mute"), r"\bab(?:$|(?= (?:bitte|jetzt)\b))|\bweg\b|"
                      r"\b(?:no|without|ohne|keine?n?) (?!(?:loud|quiet|soft|warm|cold|cool|bright|dark|high|low)er\b)"),
    (("on",), r"\b(?:heat|warm)(?: up)? (?:\w+ )*seats?\b|\b(?:mal|etwas|some|a bit of) (?:licht|light)\b|\b\w*haben$|"
              r"\w(?:heizen|wärmen)\b"),
    (("open",), r"\bauf(?:zu)?(?:gehen|fahren|springen)\b"),
    (("close",), r"\bzu(?:zu)?(?:gehen|fahren)\b"),
    (("close", "up"), r"\brauf\b"),
    (("up",), r"\bdreh\w*(?: .*)? auf(?=$| (?:bitte|jetzt|mal)$)"),
    (("down", "min"), r"\bleise\b|\bquiet music\b"),
))
# These only count if the sentence says nothing else: "It is too bright, turn a light off", and "I want the seat heating".
_OFF = re.compile(r"\b(?:off|aus(?:machen|schalten)?)\b")
_WANTS = re.compile(r"\b(?:will|möchte|hätte|brauche|want|need|would like)\b")


def directions(function: str, text: str) -> tuple[str, ...]:
    """The directions that the words of the sentence allow, the likely one first. Nothing: they do not say it."""
    words = re.sub(r"\bvielleicht\b", "", text).split()                     # it is no "leicht"
    for value, first, end in reversed(numbers(" ".join(words))):            # "um 20 15" would hide the "aus"
        if value != 1:                                                      # but the "ein" of "Schalte es ein" stays
            del words[first:end]
    allowed, named = BY_NAME[function].arg("change").choices, arguments(function, " ".join(words)).get("change")
    ways = next((ways for ways, pattern in _WORDS if pattern.search(text) and set(ways) & set(allowed)), ())
    also = "off" if _OFF.search(text) else "on" if not (ways or named) and _WANTS.search(text) else None
    return tuple(way for way in (*ways, named, also) if way in allowed)
