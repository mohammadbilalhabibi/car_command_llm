"""The numbers in the README are rounded only once, and also the ones inside sentences are compared with the results."""

import re

import pytest

from car_llm import readme as script
from car_llm.readme import percent
from car_llm.typed_numbers import SECTIONS, problems


@pytest.mark.parametrize("mistakes, sentences, shown", [
    (48, 211, "22.7 %"),                                    # 22.749 %; with 4 digits in the file it became 22.75 and then 22.8
    (6, 630, "1.0 %"), (3, 240, "1.3 %"), (0, 100, "0.0 %")])
def test_a_share_is_rounded_only_once(mistakes, sentences, shown):
    from car_llm.report import DIGITS
    assert percent(round(mistakes / sentences, DIGITS)) == shown


def readme(sentence):
    """A small README with this sentence in the short answer."""
    return " ".join(f"{start} {sentence if number == 0 else ''} {end}" for number, (start, end) in enumerate(SECTIONS))


def test_numbers_in_sentences_are_compared_with_the_results():
    results = {"a": {"share": 48 / 211, "count": 48, "all": 211, "p": 0.0004}}
    lines = [["it acts in 22.7 % of the cases (p < 0.001)", "a/count : a/all ; a/p"]]
    good = "Here it acts in 22.7 % of\nthe cases (p < 0.001)."
    assert problems(readme(good), results, lines) == []
    wrong = [[lines[0][0].replace("22.7", "22.8"), lines[0][1]]]
    assert re.search("22.8 should be 0.227", problems(readme(good.replace("22.7", "22.8")), results, wrong)[0])
    longer = problems(readme("Only 14.2 % and 3 more."), {"a": 0.042}, [["4.2 % and 3 more", "a ; -"]])
    assert longer[0].startswith("not in the text")                                                  # 14.2 is not 4.2
    assert problems(readme("It never acts."), results, lines)[0].startswith("not in the text")
    assert problems(readme(good + " And 5.0 % more."), results, lines) == ["this number is not in typed_numbers.tsv: 5.0 %"]


def test_check_does_not_write(monkeypatch):
    """`readme --check` only compares, so it must not touch the files."""
    before = [(path.stat().st_mtime_ns, path.read_bytes()) for path in (script.README, script.CARD)]
    monkeypatch.setattr("sys.argv", ["readme", "--check"])
    script.main()
    assert [(path.stat().st_mtime_ns, path.read_bytes()) for path in (script.README, script.CARD)] == before
