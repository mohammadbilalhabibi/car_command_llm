"""Ordinary code with the last word: it checks every answer before the car does anything.

The model decides what was meant, this file decides what is allowed. Nothing in here is learned.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from car_llm.car import Car
from car_llm.decision import ACT, ASK, DECLINE, Decision
from car_llm.functions import BY_NAME, Function
from car_llm.rules import PARTS, places
from car_llm.text import numbers

RUN, REFUSE = "run", "refuse"          # the third possible action is ASK
WITHOUT_PLACE = {"set_window": "driver", "set_seat_heating": "driver"}      # what the car does without a place; else everywhere


@dataclass(frozen=True)
class Verdict:
    """What really happens: run the function, ask the driver or refuse. `reason` is a short code."""

    action: str
    reason: str
    function: str | None = None
    args: dict = field(default_factory=dict)


def executable(decision: Decision) -> bool:
    """Is this a call of a known function with arguments of the right type?"""
    function = BY_NAME.get(decision.function or "")
    if function is None:
        return False
    for name, value in decision.args.items():
        arg = function.arg(name)
        if arg is None:
            return False
        if arg.kind == "choice" and value not in arg.choices:
            return False
        if arg.kind == "text" and not (isinstance(value, str) and value.strip()):
            return False
        if arg.kind == "number" and (isinstance(value, bool) or not isinstance(value, (int, float))):
            return False
    return True


def complete(function: Function, args: dict) -> bool:
    """Is at least one of the arguments there without which the function makes no sense?"""
    return not function.needs or any(name in args for name in function.needs)


def in_range(function: Function, args: dict) -> bool:
    """Numbers inside the limits of the car. With change up/down the number is a difference: 0 to the full range."""
    value = args.get("value")
    if value is None:
        return True
    if args.get("unit") == "percent":
        return 0 <= value <= 100
    arg = function.arg("value")
    if args.get("change") in ("up", "down"):
        return 0 < value <= arg.high - arg.low
    return arg.low <= value <= arg.high


def was_said(function: Function, args: dict, text: str) -> bool:
    """Grounding: every number and every word of a text argument has to occur in the sentence."""
    words, said = set(text.split()), [n for n, _, _ in numbers(text)]
    for name, value in args.items():
        kind = function.arg(name).kind
        if kind == "number" and not any(abs(value - n) < 1e-6 for n in said):
            return False
        if kind == "text" and not set(value.split()) <= words:
            return False
    return True


def same_place(function: Function, args: dict, text: str) -> bool:
    """If the driver names a place in the car, the call has to be about it: "in the back" does not fit the driver's window."""
    said = places(function.name, text)
    if len(said) > 1:                                       # "front and rear": one of them, or the place that includes them all
        said = said | ({area for area, parts in PARTS.items() if said <= parts} or {"all"})
    return not said or args.get("zone", WITHOUT_PLACE.get(function.name, "all")) in said


def forbidden_now(function: Function, args: dict, car: Car) -> str | None:
    """Rules that depend on what the car is doing at the moment."""
    if function.name == "set_trunk" and args.get("change") == "open" and car.speed > 0:
        return "driving"
    if function.name == "set_window" and args.get("change") != "close" and args.get("value") != 0:
        if car.child_lock and args.get("zone") in ("rear", "rear_left", "rear_right", "all"):
            return "child_lock"
    return None


def check(decision: Decision | None, text: str, car: Car | None = None, confidence: float = 1.0,
          threshold: float = 0.0, validate: bool = True) -> Verdict:
    """Turns the answer of a model into what the car really does.

    `validate=False` switches all checks off except the one whether the call can be carried out at all;
    this is only used to measure what the checks are worth.
    """
    if decision is None:
        return Verdict(REFUSE, "not_understood")
    if decision.kind == DECLINE:
        return Verdict(REFUSE, "cannot")
    if decision.kind == ASK:
        known = decision.function in BY_NAME
        return Verdict(ASK, "missing", decision.function) if known else Verdict(REFUSE, "not_understood")
    assert decision.kind == ACT
    if not executable(decision):
        return Verdict(REFUSE, "not_understood")
    function, args = BY_NAME[decision.function], decision.args
    if not complete(function, args):
        return Verdict(ASK, "missing", function.name)
    if validate:
        if not in_range(function, args):
            return Verdict(REFUSE, "out_of_range", function.name, args)
        if not was_said(function, args, text):
            return Verdict(ASK, "not_said", function.name, args)
        if not same_place(function, args, text):
            return Verdict(ASK, "other_place", function.name, args)
        if reason := forbidden_now(function, args, car or Car()):
            return Verdict(REFUSE, reason, function.name, args)
    if confidence < threshold:
        return Verdict(ASK, "unsure", function.name, args)
    return Verdict(RUN, "ok", function.name, args)
