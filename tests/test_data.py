"""Frozen tests, near-duplicates, own CSV files, generated sentences and the rule baseline."""

import hashlib
import json
from collections import Counter
from pathlib import Path

import pytest

from car_llm import collect, own
from car_llm.agreement import compare
from car_llm.data import bavarian
from car_llm.data.build import read_challenge
from car_llm.data.example import Example
from car_llm.data.frozen import load_test
from car_llm.data.generator import Grammar
from car_llm.data.massive import RULES, Marked, without_argument
from car_llm.data.overlap import near_duplicates
from car_llm.data.patterns import count
from car_llm.decision import Decision
from car_llm.download import download
from car_llm.metrics import judge
from car_llm.own import read_csv
from car_llm.rules import decide, when
from car_llm.validator import check

HERE = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("name", ["t1", "t1b", "t3", "t3b", "t4", "t5"])
def test_frozen_tests_are_unchanged(name):
    examples = load_test(name)                          # stops if the checksum is not the one from before the first answer
    expected = json.loads((HERE / "data" / "checksums.json").read_text(encoding="utf-8"))[name]["sentences"]
    assert len({e.id for e in examples}) == len(examples) == expected


def test_twins_differ_only_in_what_the_car_should_do():
    rows = {e.id: e for name in ("t1b", "t3", "t3b") for e in load_test(name)}
    twins = [(rows[e.twin], e) for e in rows.values() if e.twin]
    assert len(twins) == 163 + 176
    assert all((first.gold.kind, first.block) == ("act", second.block) and second.gold.kind != "act" for first, second in twins)


@pytest.mark.parametrize("marked, function, shorter", [
    ("take me to [place_name : the airport]", "navigate", "take me to"),
    ("weck mich [date : morgen] um [time : sieben] uhr auf", "set_alarm", "weck mich auf"),
    ("remind me about [event_name : the meeting] [date : tomorrow]", "add_event", "remind me tomorrow")])
def test_removing_an_argument(marked, function, shorter):
    assert without_argument(Marked.read(marked, "de" if "weck" in marked else "en"), function) == shorter


@pytest.mark.parametrize("marked, answer", [
    ("change volume [change_amount : to thirty five percent]", Decision("act", "set_volume", {"value": 35})),
    ("ändere die lautstärke [change_amount : auf maximum]", Decision("act", "set_volume", {"change": "max"})),
    ("can you change the volume", Decision("ask", "set_volume"))])
def test_change_the_volume(marked, answer):
    assert RULES["audio_volume_other"](Marked.read(marked, "de" if "ä" in marked else "en")) == answer


def test_challenge_set_only_has_sentences_without_an_action():
    examples = read_challenge(HERE / "car_llm" / "data" / "t5_must_not_act.tsv")
    assert Counter((e.lang, e.gold.kind) for e in examples) == {("de", "ask"): 30, ("de", "decline"): 90,
                                                                ("en", "ask"): 30, ("en", "decline"): 90}


def example(name, text):
    return Example(name, "de", text, Decision("decline"), "")


def test_near_duplicates_are_found():
    train = [example("a", "mach das fenster auf"), example("b", "mach das fenster auf bitte"), example("c", "spiel musik")]
    found = near_duplicates(train, [example("t", "mach das fenster auf")], limit=0.7)
    assert found["a"] == ("t", 1.0)
    assert "b" in found
    assert "c" not in found


@pytest.mark.parametrize("lang", ["de", "en"])
def test_generated_sentences_are_right_and_dev_is_new(lang):
    grammar = Grammar(lang)
    train, dev = grammar.sentences("train", 12, 1), grammar.sentences("dev", 6, 1)
    assert len(train) > 500
    assert not {e.text for e in train} & {e.text for e in dev}
    for e in train + dev:                                # the right answer has to pass all checks of the validator
        assert judge(e, check(e.gold, e.text))[0] == "right", (e.text, e.gold)


def test_own_csv(tmp_path):
    examples = read_csv(HERE / "examples" / "own_sentences.csv")
    assert examples[0].gold == Decision("act", "set_window", {"change": "ajar", "zone": "driver"})
    assert examples[0].text == "mach bitte das fenster auf der fahrerseite einen spalt auf"
    assert [e.gold.kind for e in examples] == ["act", "act", "ask", "decline", "act", "decline"]
    wrong = tmp_path / "wrong.csv"
    wrong.write_text("text,language,decision,function,arguments\nhallo,de,act,set_window,change=explode\n", encoding="utf-8")
    with pytest.raises(ValueError, match="line 2"):
        read_csv(wrong)


@pytest.mark.parametrize("text, decision", [
    ("mach das fenster hinten links halb auf", Decision("act", "set_window", {"value": 50, "zone": "rear_left"})),
    ("turn it up to forty percent the volume", Decision("act", "set_volume", {"value": 40})),
    ("put the tailgate down", Decision("act", "set_trunk", {"change": "close"})),
    ("switch on the blower", Decision("act", "set_fan", {"change": "on"})),                     # "blower" contains "lower"
    ("wie wird das wetter in regensburg", Decision("act", "get_weather", {"place": "regensburg"})),
    ("lass das fenster zu", Decision("decline")),
    ("navigiere mich", Decision("ask", "navigate"))])
def test_rules(text, decision):
    assert decide(text) == decision


def test_times():
    assert when("weck mich bitte morgen um sieben uhr dreißig") == "morgen um sieben uhr dreißig"
    assert when("wake me at seven", clock=True) == "seven"
    assert when("fenster zwei") is None


def test_agreement_with_a_person():
    gold = load_test("t5")[:40]
    answers = {e.id: e.gold.kind for e in gold}
    assert compare(answers)["same decision"] == 1
    answers[gold[0].id] = "act"
    found = compare(answers)
    assert found["same decision"] == pytest.approx(39 / 40)
    assert found["a person would act"] == 1
    assert found["different"][0]["text"] == gold[0].text
    with pytest.raises(ValueError, match="t5-999"):
        compare({"t5-999": "act"})


def test_a_test_cannot_be_asked_before_the_settings_are_fixed(monkeypatch, tmp_path):
    monkeypatch.setattr(collect, "SETTINGS", tmp_path / "missing.json")
    monkeypatch.setattr("sys.argv", ["collect", "rules", "t1"])
    with pytest.raises(SystemExit, match="First the development sentences"):
        collect.main()


def test_all_settings_and_the_same_code_are_needed_before_a_test():
    every = {name: {} for name in ("rules", "embed", *collect.SYSTEMS, collect.BOTH)}
    fixed = {"systems": every, "the worse prompt on the development sentences": ["granite-1b"], "code": collect.code_checksums()}
    collect.ready_for_tests("rules", fixed)
    with pytest.raises(SystemExit, match="not chosen"):
        collect.ready_for_tests("granite-1b", fixed)
    with pytest.raises(SystemExit, match="act-only"):
        collect.ready_for_tests("rules", {**fixed, "systems": {k: v for k, v in every.items() if k != "act-only"}})
    with pytest.raises(SystemExit, match=r"code has changed.*validator\.py"):
        collect.ready_for_tests("rules", {**fixed, "code": {**fixed["code"], "validator.py": "another version"}})


def test_a_cut_off_last_line_is_asked_again(tmp_path):
    path = tmp_path / "t1.jsonl"
    path.write_bytes(b'{"id": "a"}\n{"id": "b", "answ')
    assert collect.saved_ids(path) == {"a"}
    assert path.read_bytes() == b'{"id": "a"}\n'
    assert collect.saved_ids(tmp_path / "missing.jsonl") == set()


def test_a_part_of_a_test_keeps_pairs_together():
    chosen = [e for name in ("t3", "t3b") for e in load_test(name) if collect.in_part(e, 0.25)]
    ids = {e.id for e in chosen}
    assert 0.15 < len(ids) / 656 < 0.35
    assert all(e.twin in ids for e in chosen if e.twin)


def test_pairs_with_the_same_german_sentence_are_one_block():
    pairs = [("a-de", "guten tag", "a", ""), ("a-bar", "griaß di", "a", "a-de"), ("b-de", "guten tag", "b", ""),
             ("b-bar", "servus", "b", "b-de"), ("c-de", "gute nacht", "c", ""), ("c-bar", "guad nacht", "c", "c-de")]
    examples = [Example(name, "de", text, Decision("decline"), block=block, twin=twin) for name, text, block, twin in pairs]
    assert list(collect.same_origin(examples).values()) == ["a", "a", "a", "a", "c", "c"]


@pytest.mark.parametrize("answer, saved", [
    ('{"act":"play_media","kind":"boarische musi","what":"a liad"}', '{"act":"play_media"}'),
    ('{"act":"set_volume","value":"a bissl","change":"up"}', '{"act":"set_volume","change":"up"}'),
    ('{"act":"set_volume","value":30,"wish":"a liad"}', '{"act":"set_volume","value":30}'),
    ('{"decline":true}', '{"decline":true}'),
    ("des ko i ned", "{}")])
def test_private_sentences_leave_no_words_in_the_answers(answer, saved):
    assert collect.without_words(answer) == saved


def test_own_sentences_in_another_format_get_a_clear_message(tmp_path):
    path = tmp_path / "own.csv"
    path.write_text("text;language;decision;function;arguments\nwindow up;en;ask;set_window;\n", encoding="utf-8")
    with pytest.raises(ValueError, match="separated by commas"):
        read_csv(path)
    for line, message in (("wipers on,en,decline,,change=on", "line 2: decline has no arguments"),
                          ("warmer,en,act,set_temperature,value=warm", "line 2: warm is not a number"),
                          ("wärmer,de,act,set_temperature,value=21,5", "line 2: too many commas")):
        path.write_text(f"text,language,decision,function,arguments\n{line}\n", encoding="utf-8")
        with pytest.raises(ValueError, match=message):
            read_csv(path)
    path.write_bytes("text,language,decision,function,arguments\nöffne das fenster,de,ask,set_window,\n".encode("cp1252"))
    with pytest.raises(ValueError, match="UTF-8"):
        read_csv(path)


def test_own_sentences_show_every_mistake(tmp_path, monkeypatch, capsys):
    """Also a right function with a wrong destination has to be shown."""
    path = tmp_path / "own.csv"
    path.write_text("text,language,decision,function,arguments\n"
                    "take me to the old airport,en,act,navigate,destination=old airport\n"
                    "take me to the airport,en,act,navigate,destination=airport\n", encoding="utf-8")
    answer = {"answer": '{"act":"navigate","destination":"airport"}', "sure": {"choice": 1.0}}
    monkeypatch.setattr(own, "ask", lambda system, examples: [answer] * len(examples))
    own.main([str(path)])
    shown = capsys.readouterr().out
    assert "right function, but other words: take me to the old airport" in shown
    assert shown.count("right: ") == 1


def test_a_complete_download_is_only_checked(tmp_path):
    """The program was stopped after the last byte: the next start must not ask the server again."""
    content, path = b"complete", tmp_path / "file.bin"
    path.with_name("file.bin.part").write_bytes(content)
    download("http://127.0.0.1:9/nobody-answers-here", path, len(content), hashlib.sha256(content).hexdigest())
    assert path.read_bytes() == content


def test_the_bavarian_sentences_need_the_password_of_their_authors(monkeypatch):
    """The password is not in the code; without it the message says where the authors give it."""
    monkeypatch.delenv(bavarian.VARIABLE, raising=False)
    with pytest.raises(SystemExit, match="github.com/mainlp/NaLiBaSID"):
        bavarian.password()
    monkeypatch.setenv(bavarian.VARIABLE, "abc")
    assert bavarian.password() == b"abc"


def test_a_pattern_does_not_change_with_please_and_the():
    """One more "please" must not hide that a command is known from the training."""
    def alarm(text, when):
        return Example("x", "en", text, Decision("act", "set_alarm", {"when": when}), "")
    train = [alarm("wake me up at seven am", "seven am")]
    test = [alarm("please wake me up at nine am", "nine am"), alarm("set an alarm for nine am", "nine am")]
    assert count(train, test) == {"commands": 2, "pattern also in the training data": 1}
