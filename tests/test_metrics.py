"""The numbers in the README depend on these few functions."""

import pytest

from car_llm import report
from car_llm.collect import outcome
from car_llm.data.example import Example
from car_llm.decision import Decision
from car_llm.functions import BY_NAME, EFFECTS, FUNCTIONS
from car_llm.metrics import (
    interval,
    judge,
    paired_test,
    risk_coverage,
    same_details,
    same_effect,
    summary,
    with_threshold,
)
from car_llm.report import second_opinion
from car_llm.validator import check


def example(text, gold, accept=()):
    return Example("x", "de", text, gold, "", accept)


def result(text, gold, answer, accept=(), **options):
    return judge(example(text, gold, accept), check(answer, text), **options)


OPEN = Decision("act", "set_window", {"change": "open"})
CLOSE = Decision("act", "set_window", {"change": "close"})
NAVIGATE = Decision("act", "navigate", {"destination": "köln"})
DECLINE = Decision("decline")


def test_false_and_wrong_actions():
    assert result("fenster auf", OPEN, OPEN) == ("right", None)
    assert result("fenster auf", OPEN, CLOSE)[0] == "wrong action"                   # wrong direction
    assert result("fenster auf", OPEN, Decision("act", "set_climate", {"change": "on"}))[0] == "wrong action"
    assert result("fenster nicht auf", DECLINE, OPEN)[0] == "false action"
    assert result("fenster", Decision("ask", "set_window"), OPEN)[0] == "false action"


def test_asking_and_declining_never_count_as_false_action():
    assert result("fenster auf", OPEN, DECLINE)[0] == "missed"
    assert result("fenster", Decision("ask", "set_window"), Decision("ask", "set_window"))[0] == "right"
    assert result("fenster", Decision("ask", "set_window"), DECLINE)[0] == "other reply"
    assert result("wischer an", DECLINE, Decision("ask", "set_window"))[0] == "other reply"


def test_a_wrong_word_is_a_wrong_detail_and_not_a_false_action():
    text = "navigiere nach köln süd"
    assert result(text, Decision("act", "navigate", {"destination": "köln süd"}), NAVIGATE) == ("right", False)


def test_other_accepted_function_and_function_only():
    assert result("weck mich um 8", DECLINE, Decision("act", "set_alarm", {"when": "um 8"}), accept=("set_alarm",))[0] == "right"
    assert result("fenster auf", OPEN, CLOSE, function_only=True)[0] == "right"


@pytest.mark.parametrize("function, right, given, same", [
    ("set_temperature", {"change": "up"}, {"change": "up", "value": 1}, True),
    ("set_temperature", {"change": "up"}, {"change": "up", "value": 2}, False),
    ("set_temperature", {"value": 21}, {"value": 21, "zone": "all"}, True),
    ("set_temperature", {"value": 21}, {"value": 21, "zone": "driver"}, False),
    ("set_window", {"change": "open"}, {"change": "open", "zone": "driver"}, True),
    ("set_window", {"change": "open"}, {"value": 100}, True),
    ("set_window", {"value": 50, "zone": "driver"}, {"value": 50, "zone": "passenger"}, False),
    ("set_fan", {"value": 20, "unit": "percent"}, {"value": 22, "unit": "percent"}, False),
    ("get_vehicle_status", {"item": "range"}, {"item": "fuel"}, False),
    ("media_control", {"action": "stop"}, {"action": "pause"}, False),
    ("cancel_alarm", {"when": "um 8"}, {}, False),
    ("cancel_alarm", {}, {}, True),
    ("defrost", {"change": "on"}, {"change": "on", "zone": "rear"}, False),
    ("set_seat_heating", {"change": "on", "zone": "passenger"}, {"change": "on", "zone": "driver"}, False),
    ("set_seat_heating", {"change": "down"}, {"change": "off"}, False),
    ("set_seat_heating", {"change": "on"}, {"change": "on", "zone": "driver"}, True),
    ("play_media", {"kind": "podcast"}, {"kind": "radio"}, False),
    ("play_media", {"what": "jazz"}, {"what": "jazz", "kind": "music"}, True)])
def test_same_effect(function, right, given, same):
    assert same_effect(function, right, given) is same


def test_details_ignore_articles():
    assert same_details("navigate", {"destination": "zum bahnhof"}, {"destination": "bahnhof"})
    assert not same_details("play_media", {"what": "jazz"}, {"what": "rock"})
    assert same_details("set_window", {"change": "open"}, {"change": "open"}) is None      # no words, so nothing to compare


def rows(*items):
    names = ("kind", "result", "acted", "exact", "confidence")
    return [{**dict(zip(names, item)), "block": str(n), "function": "navigate", "wanted": None} for n, item in enumerate(items)]


ROWS = rows(("act", "right", True, True, 0.9), ("act", "wrong action", True, None, 0.4), ("act", "missed", False, None, 1.0),
            ("decline", "false action", True, None, 0.6), ("decline", "right", False, None, 0.9))


def test_every_rate_has_its_own_denominator():
    numbers = summary(ROWS)
    assert numbers["coverage"] == pytest.approx(2 / 3)                       # of the three commands
    assert numbers["wrong action"] == pytest.approx(1 / 3)
    assert numbers["right action"] == pytest.approx(1 / 3)
    assert numbers["false action"] == pytest.approx(1 / 2)                   # of the two other sentences
    assert numbers["unwanted actions per 100 sentences"] == pytest.approx(40)
    assert summary(ROWS[:1])["false action"] is None


def test_the_threshold_turns_actions_into_questions():
    strict = summary(with_threshold(ROWS, 0.7))
    assert (strict["false action"], strict["wrong action"]) == (0, 0)
    assert strict["coverage"] == pytest.approx(1 / 3)
    assert ROWS[3]["acted"]                                                  # the original rows stay as they are


def test_risk_coverage_agrees_with_summary():
    points = risk_coverage(ROWS)
    assert [p[0] for p in points] == [0.9, 0.6, 0.4]
    for threshold, *shares in points:
        numbers = summary(with_threshold(ROWS, threshold))
        assert shares == pytest.approx([numbers["coverage"], numbers["false action"], numbers["wrong action"]])


def test_no_mistake_in_the_sample_does_not_mean_never():
    rows = [{"block": str(n), "result": "right"} for n in range(100)]
    assert interval(rows, "false action") == (0.0, pytest.approx(0.036, abs=0.001))
    assert interval(rows, "right") == (pytest.approx(0.964, abs=0.001), 1.0)


def test_interval_counts_blocks_and_not_sentences():
    many = [{"result": "right" if n % 4 else "missed", "block": str(n)} for n in range(200)]
    low, high = interval(many, "right")
    assert 0.68 < low < 0.75 < high < 0.82
    copies = [{**row, "block": str(n % 10)} for n, row in enumerate(many)]   # only ten independent blocks: more uncertain
    copies = [{**row, "result": "right" if int(row["block"]) % 4 else "missed"} for row in copies]
    low_blocks, high_blocks = interval(copies, "right")
    assert high_blocks - low_blocks > 2 * (high - low)


@pytest.mark.parametrize("gold", [OPEN, Decision("ask", "set_window"), Decision("ask", "navigate"), Decision("decline")])
@pytest.mark.parametrize("answer", [OPEN, NAVIGATE, Decision("act", "set_window", {"value": 180}), Decision("ask", "set_window")])
def test_the_report_counts_a_question_like_the_car_does(gold, answer):
    """The threshold is used on saved rows; this must be the same as the way through the validator."""
    sentence = example("öffne das fenster 180", gold)
    for confidence in (0.5, 0.9):
        row = {**outcome(sentence, answer.to_json(), "t1"), "confidence": confidence}
        real = check(answer, sentence.text, confidence=confidence, threshold=0.8)
        assert with_threshold([row], 0.8)[0]["result"] == judge(sentence, real)[0]


def test_paired_test():
    single = [str(n) for n in range(10)]
    only_first, only_second, p = paired_test([True] * 5 + [False] * 5, [False] * 10, single)
    assert (only_first, only_second) == (5, 0)
    assert p == pytest.approx(2 / 2**5, abs=0.01)                             # the exact value of McNemar's test
    assert paired_test([True, False], [False, True], ["a", "b"]) == (1, 1, 1.0)
    assert paired_test([True] * 5 + [False] * 5, [False] * 10, ["a"] * 10)[2] == 1.0       # one block proves nothing


def test_two_must_agree():
    first = [{"id": name, "kind": "ask", "wanted": wanted, "function": wanted, "acted": True, "result": "false action"}
             for name, wanted in (("a", "set_window"), ("b", "navigate"))]
    other = [{"id": "a", "function": "set_window"}, {"id": "b", "function": "find_place"}]
    assert [(r["acted"], r["result"]) for r in second_opinion(first, other)] == [(True, "false action"), (False, "right")]


def test_every_function_has_one_effect():
    assert sorted(name for names in EFFECTS.values() for name in names) == sorted(f.name for f in FUNCTIONS)
    assert BY_NAME["set_window"].effect == "moves a part of the car"


def test_false_actions_are_compared_in_pairs_and_sorted_by_class(monkeypatch):
    def row(name, lang, result, twin="", tag="playlist", kind="decline"):
        return {"id": name, "lang": lang, "twin": twin, "kind": kind, "result": result, "block": name[1:], "tag": tag,
                "acted": result == report.FALSE_ACTION, "confidence": 1.0}

    rows = [row("g1", "de", "right"), row("b1", "bar", report.FALSE_ACTION, "g1"),
            row("g2", "de", report.FALSE_ACTION), row("b2", "bar", report.FALSE_ACTION, "g2", tag="book"),
            row("g3", "de", "right", kind="act"), row("b3", "bar", report.WRONG_ACTION, "g3", kind="act")]
    monkeypatch.setattr(report, "read_rows", lambda *_: rows)
    monkeypatch.setattr(report, "exists", lambda system, test: test == "t2b")
    found = report.dialect("any", None, 0.0)["all"]
    assert (found["pairs"], found["German"], found["Bavarian"]) == (2, 1, 2)
    assert (found["only in German"], found["only in Bavarian"]) == (0, 1)
    other = [{**r, "result": "right"} for r in rows]
    monkeypatch.setattr(report, "read_rows", lambda system, *_: rows if system == "mine" else other)
    pairs = report.by_language(("mine", None, 0.0), ("other", None, 0.0), "t2b")
    assert pairs["bar"]["false action"] == {"sentences": 2, "mine": 2, "other": 0, "only mine": 2, "only other": 0, "p": 0.5}
    assert (pairs["de"]["right action"]["mine"], pairs["bar"]["right action"]["mine"]) == (1, 0)
    monkeypatch.setattr(report, "read_rows", lambda *_: rows)
    classes = report.by_label("any", None, 0.0)["t2b"]
    assert classes["de"]["false action"] == {"all": 1, "playlist": 1}
    assert classes["bar"]["false action"] == {"all": 2, "book": 1, "playlist": 1}
    assert classes["bar"]["wrong action"] == {"all": 1, "playlist": 1}
