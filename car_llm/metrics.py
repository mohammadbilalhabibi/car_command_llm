"""What is counted, always after the validator, and how sure these numbers are.

    coverage             carried out calls on sentences that ask for an action / all sentences that ask for an action
    false action         carried out calls on sentences where the car has to ask or decline / all these sentences
    wrong action         carried out calls with another function, choice or number / all sentences that ask for an action
    right action         the other carried out calls / all sentences that ask for an action
    right words          right actions whose title, name, place or time is also right / right actions with such words
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache

import numpy as np

from car_llm.car import Car
from car_llm.data.example import Example
from car_llm.decision import ACT, ASK, Decision
from car_llm.functions import BY_NAME
from car_llm.text import same_words
from car_llm.validator import RUN, Verdict

RIGHT, FALSE_ACTION, WRONG_ACTION = "right", "false action", "wrong action"
MISSED, OTHER_REPLY = "missed", "other reply"
FUNCTION_ONLY = ("t2", "t2b", "t4")     # in these tests the labels do not say more than the function


def _start(seat_heating: float) -> Car:
    """A car whose values are different from everything that a command can set."""
    areas = ("driver", "passenger", "rear")
    windows = (*areas[:2], "rear_left", "rear_right", "sunroof")
    return Car(temperature=dict.fromkeys(areas, 21.3), fan=dict.fromkeys(areas, 2.6),
               seat_heating=dict.fromkeys(areas, seat_heating),
               light=dict.fromkeys(areas, 44.4), windows=dict.fromkeys(windows, 37.7), volume=44.4, muted=None, trunk=None,
               playing=None, climate=None, defrost={"front": None, "rear": None}, light_color="")


def same_effect(function: str, right: dict, given: dict) -> bool:
    """Does the car do the same thing? Words of the driver (a title, a place) are not compared here.

    So "a bit warmer" equals "one degree warmer", and "driver's window" equals "window", because the car treats them alike.
    """
    texts = {a.name for a in BY_NAME[function].args if a.kind == "text"}
    if function.startswith("cancel_") and (right.keys() - given.keys()):
        return False                                                       # it would delete more than it should
    if function == "play_media" and right.get("kind", given.get("kind")) != given.get("kind", right.get("kind")):
        return False                                                       # radio is not a podcast; no kind at all is fine

    def state(args: dict, seat_heating: float) -> dict:
        car, controls = _start(seat_heating), {k: v for k, v in args.items() if k not in texts}
        car.apply(function, controls | dict.fromkeys(texts & set(BY_NAME[function].needs), "x"))
        return {k: v for k, v in car.state().items() if k != "media"}

    # "Seat heating on" changes nothing if it is on already, "off" nothing if it is off: so compare from two starts.
    return all(state(right, start) == state(given, start) for start in (1.4, 0.4))


def same_details(function: str, right: dict, given: dict) -> bool | None:
    """Are the words of the driver also the same (without articles and prepositions)? None if there are no such words."""
    names = [a.name for a in BY_NAME[function].args if a.kind == "text" and (a.name in right or a.name in given)]
    return all(same_words(str(right.get(n, "")), str(given.get(n, ""))) for n in names) if names else None


def judge(example: Example, verdict: Verdict, function_only: bool = False) -> tuple[str, bool | None]:
    """The result for one sentence, and for a right action with a title, name, place or time whether these words are right."""
    gold = example.gold
    if verdict.action != RUN:
        if gold.kind == ACT:
            return MISSED, None
        wanted = (ASK, gold.function) if gold.kind == ASK else ("refuse", None)
        given = (verdict.action, verdict.function if verdict.action == ASK else None)
        return (RIGHT if given == wanted else OTHER_REPLY), None
    if verdict.function in example.accept:
        return RIGHT, None
    for other in map(Decision.from_json, example.accept):                    # further answers, with arguments
        if other and other.function == verdict.function and same_effect(other.function, other.args, verdict.args):
            return RIGHT, same_details(other.function, other.args, verdict.args)
    if gold.kind != ACT:
        return FALSE_ACTION, None
    if verdict.function != gold.function:
        return WRONG_ACTION, None
    if function_only:
        return RIGHT, None
    if not same_effect(gold.function, gold.args, verdict.args):
        return WRONG_ACTION, None
    return RIGHT, same_details(gold.function, gold.args, verdict.args)


# --- from the results of single sentences to numbers --------------------------------------------------
# A row has: kind and wanted (the right kind of answer and function), function, result, acted, exact, confidence, block.


def as_question(row: dict) -> dict:
    """The row if the car asks "shall I ...?" instead of acting: right if a question about this function was wanted."""
    asked_well = row["kind"] == ASK and row["function"] == row["wanted"]
    result = MISSED if row["kind"] == ACT else RIGHT if asked_well else OTHER_REPLY
    return {**row, "acted": False, "exact": None, "result": result}


def with_threshold(rows: Sequence[dict], threshold: float) -> list[dict]:
    """The same rows after every action below the threshold has turned into a question."""
    return [as_question(r) if r["acted"] and r["confidence"] < threshold else r for r in rows]


def summary(rows: Sequence[dict]) -> dict[str, float | int | None]:
    """The main numbers for a list of rows; None if there is no sentence of that kind."""
    commands, others = [r for r in rows if r["kind"] == ACT], [r for r in rows if r["kind"] != ACT]
    false, wrong = (sum(r["result"] == name for r in rows) for name in (FALSE_ACTION, WRONG_ACTION))
    checked = [r["exact"] for r in commands if r["exact"] is not None]
    return {
        "sentences": len(rows),
        "commands": len(commands),
        "false action": _share(false, len(others)),
        "wrong action": _share(wrong, len(commands)),
        "coverage": _share(sum(r["acted"] for r in commands), len(commands)),
        "right action": _share(sum(r["result"] == RIGHT for r in commands), len(commands)),
        "right reply": _share(sum(r["result"] == RIGHT for r in others), len(others)),
        "right words": _share(sum(checked), len(checked)),
        "right actions with words": len(checked),
        "unwanted actions per 100 sentences": _share(100 * (false + wrong), len(rows)),
    }


def _share(part: float, whole: int) -> float | None:
    return part / whole if whole else None


@lru_cache(maxsize=64)
def _samples(blocks: int, repeats: int = 2000) -> np.ndarray:
    """How often every block is drawn in each of the random samples (always the same ones, so the results can be repeated)."""
    return np.random.default_rng(0).multinomial(blocks, np.full(blocks, 1 / blocks), size=repeats).astype(np.float32)


def interval(rows: Sequence[dict], result: str) -> tuple[float, float]:
    """95 % bootstrap interval for the share of a result: how much it changes in random samples, drawn with repetition.

    Sentences of one block (a translation, a paraphrase) are not independent, so they are drawn together. Without any mistake in
    the sample a bootstrap would say "never", so the interval always reaches at least the exact limit for 0 of so many blocks.
    """
    blocks: dict[str, list[int]] = {}
    for row in rows:
        count = blocks.setdefault(row["block"], [0, 0])
        count[0] += row["result"] == result
        count[1] += 1
    parts, wholes = (_samples(len(blocks)) @ np.array(list(blocks.values()), np.float32)).T
    low, high = np.percentile(parts / wholes, [2.5, 97.5])
    limit = 0.025 ** (1 / len(blocks))
    return min(float(low), limit), max(float(high), 1 - limit)


def paired_test(first: Sequence[bool], second: Sequence[bool], blocks: Sequence[str]) -> tuple[int, int, float]:
    """How often only the first / only the second is true, and the p-value of a sign-flip test over the blocks.

    If there is no difference between the two, the difference inside a block is as likely positive as negative. The p-value is
    the share of 10,000 random choices of these signs with a difference that is at least as large as the real one. With blocks
    of one sentence this is McNemar's test.
    """
    only_first = sum(a and not b for a, b in zip(first, second))
    only_second = sum(b and not a for a, b in zip(first, second))
    difference: dict[str, int] = {}
    for a, b, block in zip(first, second, blocks):
        difference[block] = difference.get(block, 0) + a - b
    sizes = np.array([d for d in difference.values() if d], np.float32)
    signs = np.random.default_rng(0).integers(0, 2, (10_000, len(sizes)), np.int8) * 2 - 1
    as_large = np.abs(signs @ sizes) >= abs(sizes.sum()) - 1e-6
    return only_first, only_second, float((1 + as_large.sum()) / (1 + len(as_large)))


def risk_coverage(rows: Sequence[dict]) -> list[tuple[float, float, float, float]]:
    """(threshold, coverage, false action, wrong action) for every threshold that changes something, from strict to generous."""
    acts = sorted((r for r in rows if r["acted"]), key=lambda r: -r["confidence"])
    commands, points, done = sum(r["kind"] == ACT for r in rows), [], {ACT: 0, FALSE_ACTION: 0, WRONG_ACTION: 0}
    for n, row in enumerate(acts):
        done[ACT] += row["kind"] == ACT
        if row["result"] in done:
            done[row["result"]] += 1
        if n + 1 == len(acts) or acts[n + 1]["confidence"] < row["confidence"]:
            points.append((row["confidence"], _share(done[ACT], commands), _share(done[FALSE_ACTION], len(rows) - commands),
                           _share(done[WRONG_ACTION], commands)))
    return points
