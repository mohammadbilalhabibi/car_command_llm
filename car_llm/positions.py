"""Sentences that only make sense with the state of the car: "open it a bit more", "close the window" if another one is open."""

from __future__ import annotations

import re

from car_llm.car import AREAS, SIDE_WINDOWS, Car
from car_llm.rules import PARTS, places

STEP = 20                                       # percent, for "a bit more"
_PERCENT = re.compile(r"(\d+) (?:prozent|percent)\b")
_FURTHER = re.compile(r"\b(?:noch|weiter|mehr|even|more|further)\b")
_A_BIT = re.compile(r"\b(?:bisschen|wenig|weniger|stück\w*|etwas|bit|little|less|slightly|tick)\b")
_CLOSES = re.compile(r"\b(?:zu(?! \d)|zumachen|schließ\w*|hoch|clos\w+|shut|weniger|less|up(?=$| a (?:bit|little)\b))\b")
_CLOSED_BY = re.compile(r"\bzu \d+ prozent (?:zu\w*|schließ\w*)|\b\d+ prozent (?:zu|zumachen)$|\bclosed? (?:by )?\d+ percent")
_ONE = {"set_window": re.compile(r"(?:\b(?:das|the)\s)?\b(?:fenster|window)\b", re.IGNORECASE),
        "set_seat_heating": re.compile(r"(?:\b(?:die|the)\s)?\b(?:sitzheizung|seat heat(?:ing|er))\b", re.IGNORECASE)}
_ONLY_PLACE = re.compile(
    r"(?:(?:the|on|in|and|only|just|das|die|der|den|dem|beim?|auf|im|am|und|nur|bitte|please)\s)*"
    r"(?:(?:vorne?|vorderen?|hinten|hinteren?|linke[ns]?|rechte[ns]?|links|rechts|(?:bei)?fahrer|front|rear|back|left|right|driver|"
    r"passenger)(?:'s)?\s?)+(?:\s?(?:ones?|windows?|side|seats?|fenster|seite|sitz\w*))?(?:\s(?:bitte|please))*|"
    r"(?:all|alle)(?: of them| windows| fenster)?")
_OFF = re.compile(r"\b(?:zu|zumachen|schließ\w*|clos\w+|shut|aus|ausschalten|ausmachen|off)\b")


def parts_of(function: str, zone: str) -> tuple[str, ...]:
    """The single windows or seats behind a place: "rear" are two windows, but one area for everything else."""
    windows = function == "set_window"
    if zone == "all":
        return SIDE_WINDOWS if windows else AREAS
    return tuple(sorted(PARTS[zone])) if zone == "front" or (windows and zone == "rear") else (zone,)


def places_of(function: str, parts: list[str]) -> list[str]:
    """The names for these parts: "the front windows" and not both of them one by one."""
    for zone in ("all", "front", "rear"):
        if set(parts_of(function, zone)) <= set(parts):
            parts = [zone, *(part for part in parts if part not in parts_of(function, zone))]
    return parts


def window_step(text: str, zone: str, car: Car) -> dict | None:
    """The call for "open it a bit more", "20 percent further" or "close it a bit". None: the sentence is something else.

    The model only knows "a little" (10 percent) and a position. So "a bit more" would close a window that is half open.
    """
    now = max(car.windows[window] for window in parts_of("set_window", zone))
    number, closes = _PERCENT.search(text), bool(_CLOSES.search(text))
    if _CLOSED_BY.search(text):                                             # "zu 80 Prozent schließen"
        value = 100 - int(number[1])
    elif not (now or closes) or not (_FURTHER.search(text) or (closes and _A_BIT.search(text))):
        return None
    else:
        value = now + (int(number[1]) if number else STEP) * (-1 if closes else 1)
    end = {"change": "open"} if value >= 100 else {"change": "close"} if value <= 0 else {"value": value}
    return {**end, "zone": zone}


def open_one(function: str, text: str, last: str | None, car: Car) -> str | None:
    """"Close the window" is about the one from before, or else the driver's. But if that is closed already: the open one."""
    values = car.windows if function == "set_window" else car.seat_heating
    if not _OFF.search(text) or places(function, text):
        return None
    if last != "sunroof" and last and any(values[area] for area in parts_of(function, last)):
        return last
    found = [area for area in parts_of(function, "all") if values[area]]
    return None if values["driver"] or not found else found[0] if len(found) == 1 else "all"


def only_a_place(text: str) -> bool:
    """"The rear left one", "hinten links", "all of them"."""
    return bool(_ONLY_PLACE.fullmatch(text))


def with_name(function: str, said: str, name: str) -> str:
    """The sentence with "the rear left window" instead of "the window"."""
    return _ONE[function].sub(lambda _: name, said, count=1)


def names_one(function: str, said: str) -> bool:
    """Is it about "the window" or "the seat heating", and not about "the windows"?"""
    return bool(_ONE[function].search(said)) and not re.search(r"\b(?:die fenster|alle)\b", said, re.IGNORECASE)
