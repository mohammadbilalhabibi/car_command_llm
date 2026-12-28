"""The words of a calendar entry and of an alarm."""

import pytest

from car_llm.entries import (
    changed_time,
    day_and_clock,
    first_or_last,
    impossible,
    is_time,
    meant,
    names_kind,
    other_words,
    time_in,
    whole_entry,
    whole_time,
)


@pytest.mark.parametrize("time, text, whole", [
    ("tomorrow", "add a meeting with tom tomorrow at 10", "tomorrow at 10"),
    ("10", "trag morgen um 10 uhr zahnarzt ein", "morgen um 10 uhr"),
    ("friday", "add cinema on friday at 6 pm", "friday at 6 pm"), ("tomorrow", "meet tom tomorrow", "tomorrow"),
    ("one hour", "wake me up in one hour", "in one hour"), ("ten", "wake me up at ten", "at ten"),
    ("hour", "wake me up in half an hour", "in half an hour"), ("zwei wochen", "in zwei wochen zum tüv", "in zwei wochen"),
    ("tomorrow", "put the dentist in tomorrow at 10", "tomorrow at 10"), ("7", "7 uhr", "7 uhr"),
    ("two days", "put it in my calendar in two days", "in two days"),
    ("noon", "meet tom", "noon"),                                               # the model has invented it: nothing to add
    ("10", "trag am 5 januar um 10 zahnarzt ein", "5 januar um 10"), ("january", "on january 5th at 10", "january 5th at 10"),
    ("24th", "add dentist on the 24th of december at 10", "24th of december at 10"), ("at 9", "meet april at 9", "at 9"),
    ("um 9", "trag treffen mit jan um 9 ein", "um 9"),                          # both can be a name
    ("at 9", "add meeting with april at 9", "at 9"), ("9", "trag am 12.2 um 9 prüfung ein", "12.2 um 9"),
])
def test_the_whole_time(time, text, whole):
    assert whole_time(time, text) == whole


@pytest.mark.parametrize("args, text, whole", [
    ({"what": "meeting", "when": "tomorrow"}, "add a meeting with tom tomorrow at 10",
     {"what": "meeting with tom", "when": "tomorrow at 10"}),
    ({"what": "call"}, "remind me to call anna", {"what": "call anna"}),
    ({"what": "essen", "when": "morgen"}, "trag morgen essen mit lisa ein", {"what": "essen mit lisa", "when": "morgen"}),
    ({"what": "dentist", "when": "friday"}, "add a dentist appointment on friday", {"what": "dentist", "when": "friday"}),
    ({"what": "call", "when": "to call"}, "remind me to call anna", {"what": "call anna"}),
    ({"when": "seven"}, "wake me up tomorrow at seven", {"when": "tomorrow at seven"}),
    ({"what": "dentist"}, "add dentist at 10 a m", {"what": "dentist", "when": "at 10 a m"}),       # the model has no time at all
    ({"what": "call"}, "remind me to call the two kids", {"what": "call the two kids"}),
    ({"what": "essen"}, "trag um eins essen mit den kindern ein", {"what": "essen mit den kindern", "when": "um eins"}),
    ({"what": "lamp"}, "remind me of the lamp we looked at", {"what": "lamp"}),
    ({"what": "appointment dentist", "when": "friday"}, "add an appointment dentist on friday",
     {"what": "dentist", "when": "friday"}),
    ({"what": "zahnarzt morgen", "when": "10"}, "trag zahnarzt morgen um 10 ein", {"what": "zahnarzt", "when": "morgen um 10"}),
    ({"what": "appointment with tom"}, "add an appointment with tom", {"what": "appointment with tom"}),
    ({"what": "termin"}, "trag einen termin ein", {"what": "termin"}),
    ({"what": "call", "when": "anna"}, "remind me to call anna", {"what": "call anna"}),
    ({"what": "zahnarzt", "when": "5 januar um 10 zahnarzt"}, "trag am 5 januar um 10 zahnarzt ein",
     {"what": "zahnarzt", "when": "5 januar um 10"}),
    ({"what": "freitag um 10 zahnarzt"}, "trag am freitag um 10 zahnarzt ein", {"what": "zahnarzt", "when": "freitag um 10"}),
    ({"what": "meeting tomorrow", "when": "tomorrow"}, "add a meeting tomorrow", {"what": "meeting", "when": "tomorrow"}),
])
def test_the_whole_entry(args, text, whole):
    assert whole_entry(args, text) == whole


def test_the_day_and_the_clock_time():
    assert day_and_clock("tomorrow at 10") == ("tomorrow", "at 10")
    assert day_and_clock("um halb sieben am freitag") == ("am freitag", "um halb sieben")
    assert day_and_clock("morgen früh") == ("morgen früh", "")
    assert day_and_clock("at 8 am") == ("", "at 8 am")
    assert day_and_clock("8 am tomorrow") == ("tomorrow", "8 am")
    assert day_and_clock("um 8 am montag") == ("am montag", "um 8")         # here "am" is a German word
    assert day_and_clock("am 5 januar um 10") == ("am 5 januar", "um 10")
    assert day_and_clock("at 10 on the 24th of december") == ("on the 24th of december", "at 10")
    assert day_and_clock("may 3rd at 10") == ("may 3rd", "at 10")
    assert day_and_clock("am 24.12 um 8.30") == ("am 24.12", "um 8.30")
    assert day_and_clock("24.12 um 8.30") == ("24.12", "um 8.30") and day_and_clock("um 8.30") == ("", "um 8.30")


def test_a_time_in_a_sentence():
    assert time_in("on january 5th at 10") == "january 5th at 10" and time_in("add dentist at 10", clock=True) == "at 10"
    assert time_in("call anna") == time_in("add dentist at 10") == time_in("trag einen termin ein", clock=True) == ""


def test_the_first_or_the_last_entry():
    entries = ["a", "b", "c"]
    assert first_or_last(entries, "delete the first one") == first_or_last(entries, "lösch den ersten") == ["a"]
    assert first_or_last(entries, "delete the last one") == first_or_last(entries, "lösch den letzten") == ["c"]
    assert first_or_last(entries, "delete the dentist") == []


def test_the_kind_of_an_entry():
    assert names_kind("cancel the alarm") and names_kind("lösch den zahnarzttermin") and not names_kind("lösch den zahnarzt")


@pytest.mark.parametrize("old, answer, new", [
    ("7", "at 8", "at 8"), ("tomorrow at 7", "at 8", "tomorrow at 8"), ("tomorrow at 7", "on friday", "friday at 7"),
    ("morgen um 10 uhr", "am montag um 9", "montag um 9"), ("morgen", "um halb acht", "morgen um halb acht"),
    ("at 7", "8", "8"), ("", "um 7", "um 7"), ("5 januar um 10", "um 11", "5 januar um 11"),
    ("friday at 10", "on may 4th", "may 4th at 10"), ("tomorrow at 10", "on 5 january at 11", "5 january at 11"),
    ("", "in ten minutes", "in ten minutes"),
])
def test_an_answer_changes_only_its_part_of_the_time(old, answer, new):
    assert changed_time(old, answer) == new


def test_what_is_a_time():
    assert all(map(is_time, ("at 7", "tomorrow morning", "um halb sieben", "quarter to seven", "at noon", "um eins",
                             "in zehn minuten")))
    assert not any(map(is_time, ("dentist at 10", "anna", "at", "", "ein", "to the station")))


def test_times_that_do_not_exist():
    assert all(map(impossible, ("25 00", "7 75", "7 uhr 75", "13 pm", "um 25 uhr", "at 100", "gestern um 7", "yesterday at 10")))
    assert not any(map(impossible, ("7 30", "um 24 uhr", "0 00", "at 13 30", "12 pm", "in 90 minutes", "in 45 minuten",
                                    "24.12 um 8", "january 5th at 10", "half past seven", "tomorrow", "")))


ENTRIES = ["meeting with tom (monday)", "meeting with anna", "dentist (at 10)"]


@pytest.mark.parametrize("hit, wanted, text, found", [
    (ENTRIES[:2], "meeting", "cancel the meeting with anna", ENTRIES[1:2]), (ENTRIES[:2], "meeting", "cancel the meeting", []),
    ([], "dentist appointment", "delete the dentist appointment", ENTRIES[2:]), ([], "hairdresser", "delete the hairdresser", []),
    ([], "appointment", "delete the appointment", []),
])
def test_which_entry_is_meant(hit, wanted, text, found):
    assert meant(ENTRIES, hit, wanted, text) == found


def test_words_that_the_entry_does_not_have():
    assert other_words("cancel the meeting with anna", "meeting with tom") == {"anna"}
    assert other_words("can you please delete my dentist appointment", "dentist (at 10)") == set()
    assert other_words("lösch bitte den zahnarzttermin am montag", "zahnarzt (montag um 10)") == set()
