"""The words of a calendar entry and of an alarm."""

import re
from itertools import product

import pytest

from car_llm.entries import (
    changed_time,
    day_and_clock,
    each_time,
    first_or_last,
    impossible,
    is_time,
    is_times,
    last_time,
    meant,
    named_alarm,
    names_kind,
    only_alarms,
    other_words,
    time_in,
    whole_entry,
    whole_time,
    with_date,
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


@pytest.mark.parametrize("when, times", [
    ("at 7 and at 8", "at 7 | at 8"), ("at 7 and 8", "at 7 | at 8"), ("7 and 8", "7 | 8"), ("um 7 und 8 uhr", "um 7 | um 8 uhr"),
    ("um 7 und auf 8", "um 7 | um 8"), ("at 7 and at 7", "at 7"), ("noon and at 1", "noon | at 1"),
    ("um viertel nach 7 und um halb neun", "um viertel nach 7 | um halb neun"), ("um 7.30 und 8 15", "um 7.30 | um 8 15"),
    ("at seven thirty and eight fifteen", "at seven thirty | at eight fifteen"),
    # the day
    ("tomorrow at 7 and at 8", "tomorrow at 7 | tomorrow at 8"), ("at 7 and at 8 tomorrow", "at 7 tomorrow | at 8 tomorrow"),
    ("at 7 and tomorrow at 8", "at 7 | tomorrow at 8"), ("tomorrow at 7 and on friday at 8", "tomorrow at 7 | friday at 8"),
    ("montag und am dienstag um 7", "montag um 7 | dienstag um 7"), ("tomorrow and 7 and 8", "tomorrow 7 | tomorrow 8"),
    ("um 8 am montag und dienstag", "um 8 am montag | dienstag um 8"), ("may 3 at 7 and at 8", "may 3 at 7 | may 3 at 8"),
    ("jeden tag um 7 und um 8", "jeden tag um 7 | jeden tag um 8"), ("weekdays at 7 and 8", "weekdays at 7 | weekdays at 8"),
    ("tonight at 8 and tomorrow at 7", "tonight at 8 | tomorrow at 7"), ("7 and tomorrow 8 pm", "7 | tomorrow 8 pm"),
    # the part of the day
    ("at 6 in the morning and at 6 in the evening", "at 6 in the morning | at 6 in the evening"),
    ("tomorrow morning at 7 and at 8", "tomorrow morning at 7 | tomorrow morning at 8"),
    ("tomorrow morning at 7 and at 9 pm", "tomorrow morning at 7 | tomorrow at 9 pm"),
    ("morgen früh um 7 und um 20 uhr", "morgen früh um 7 | morgen um 20 uhr"), ("tonight at 11 and at 6", ""),
    ("monday morning and tuesday evening at 7", "monday morning at 7 | tuesday evening at 7"),
    ("monday and tuesday evening at 7", "monday evening at 7 | tuesday evening at 7"),
    ("tomorrow morning at 7 and on friday at 8", "tomorrow morning at 7 | friday at 8"),
    ("at 8 and at 7 tomorrow morning", "at 8 tomorrow | at 7 tomorrow morning"), ("at 7 and in the evening", ""),
    # "am" and "pm"
    ("7 and 8 pm", "7 pm | 8 pm"), ("at 12 and 1 p m", "at 12 p m | at 1 p m"), ("at 7 am and 8 pm", "at 7 am | at 8 pm"),
    ("at half past 7 and 8 pm", "at half past 7 pm | at 8 pm"), ("at 19 and 8 pm", "at 19 | at 8 pm"),
    ("at 11 and 1 pm", "at 11 | at 1 pm"), ("at 6 and at 8 pm", "at 6 | at 8 pm"),
    ("at 7 and 8 tomorrow morning", "at 7 tomorrow morning | at 8 tomorrow morning"),
    ("at 7 and 8 in the evening", "at 7 in the evening | at 8 in the evening"),
    ("at 7 am every day and at 8 pm", "at 7 am every day | at 8 pm every day"),                 # and "am" is also a German word
    ("um 8 am montag und um 9", "um 8 am montag | um 9 am montag"),
    ("um 8 am 24.12 und um 9", "um 8 am 24.12 | um 9 am 24.12"),
    ("every monday and wednesday at 7", ""),                                # is it every Wednesday?
    ("next monday and tuesday at 7", ""),
    ("every monday and every tuesday at 7", "every monday at 7 | every tuesday at 7"),
    ("every monday at 7 and at 8", "every monday at 7 | every monday at 8"),
    ("every morning at 7 and at 8", "every morning at 7 | every morning at 8"),
    ("today at 11 pm and at 6 am", ""),                                     # the next morning
    ("heute um 23 uhr und um 6 uhr", ""),
    ("every day at 11 pm and at 6 am", "every day at 11 pm | every day at 6 am"),
    ("tomorrow at 6 am and at 8 pm", "tomorrow at 6 am | tomorrow at 8 pm"),
    ("tomorrow at 1 pm and at 2", "tomorrow at 1 pm | tomorrow at 2"),
    ("nachmittags um 3 und um 5", "nachmittags um 3 | nachmittags um 5"),
    ("nachmittags um 3 und um 11", ""),
    ("um 7 und um 8 am montag und um 9 am dienstag", "um 7 am montag | um 8 am montag | um 9 am dienstag"),
    ("at 5 and 10 past 7", ""),
    ("at 5 and at 10 past 7", "at 5 | at 10 past 7"),
    ("um 7 und 8 an", "um 7 | um 8"),
    ("um 23 uhr und um 6 uhr morgen", ""),
    ("at 10 pm and at 7 tomorrow", ""),
    ("heute um mitternacht und um 6 uhr", ""),
    ("morgen um 8 uhr und um 7 uhr", "morgen um 8 uhr | morgen um 7 uhr"),
    # one time, or it is not clear what belongs together
    ("at 7", ""), ("monday and tuesday at 7 and at 8", ""), ("24 und 25 dezember um 8", ""), ("january 3 and 4 at 7", ""),
    ("um viertel vor und um viertel nach 7", ""), ("7 and a half", ""), ("in 5 and in 10 minutes", ""), ("at 7 and 30", ""),
    ("7 and call anna", ""), ("monday and tuesday", ""), ("at 6 at 7 and at 8", ""),
])
def test_more_than_one_time(when, times):
    assert each_time(when) == [time for time in times.split(" | ") if time]


def test_every_time_keeps_its_own_words():
    """Only one day and one part of the day for each of them, and nothing of what the driver said is lost."""
    days = ("", "tomorrow", "on friday", "every day", "tonight", "monday morning", "in the evening")
    times = [f"{day} at {hour}".strip() for day in days for hour in ("7", "8 pm", "19")]
    times += [f"at {hour} {day}".strip() for day in days for hour in ("6", "9 am")]
    for first, second in product(times, times):
        single = each_time(f"{first} and {second}")
        for time, own in zip(single, (first, second)) if len(single) == 2 else ():
            assert set(own.split()) - {"on"} <= set(time.split()), (first, second)
            assert len(re.findall("tomorrow|day", time)) <= 1 >= len(re.findall("tonight|morning|evening", time)), (first, second)


def test_two_alarms_can_be_deleted_by_their_days():
    assert each_time("monday and tuesday", only_days=True) == ["monday", "tuesday"]


def test_a_comma_can_belong_to_a_list():
    assert each_time("at 11 12 and 1", "at 11:12 and 1") == ["at 11 12", "at 1"]
    assert each_time("at 11 12 and 1", "at 11, 12 and 1") == each_time("at elf zwölf und eins", "um elf, zwölf und eins") == []


def test_the_time_at_the_end_of_a_command():
    assert last_time("wake me up tomorrow at 7") == "tomorrow at 7" and last_time("weck mich am montag um 7") == "montag um 7"
    assert last_time("weck mich am abend") == "am abend"
    assert last_time("wake me up") == last_time("tomorrow wake me up at 7") == ""


def test_only_words_about_alarms():
    assert only_alarms("wake me up at 7 and at 8") and only_alarms("stell bitte einen wecker um halb sieben")
    assert not any(map(only_alarms, ("i have meetings at 7 and at 8", "no alarm at 7 and at 8", "weck mich nicht um 7 und um 8")))
    assert is_times("at 7 at 8 and at 9") and is_times("um 7 und um 8 bitte") and not is_times("call anna at 7 and at 8")


def test_the_day_of_the_question_stays():
    assert with_date("tomorrow at 6", "at 7 and at 8") == "tomorrow at 7 and at 8" and with_date("", "at 7 and 8") == "at 7 and 8"
    assert with_date("tomorrow at 6", "on friday at 7 and at 8") == "on friday at 7 and at 8"
    assert with_date("morgen früh um 7", "um 8 und um 9") == "morgen früh um 8 und um 9"
    assert with_date("morgen früh um 7", "um 20 uhr und um 21 uhr") == "morgen um 20 uhr und um 21 uhr"
    assert with_date("tomorrow morning at 7", "at 8 pm and at 9 pm") == "tomorrow at 8 pm and at 9 pm"


@pytest.mark.parametrize("words, alarm", [
    ("um 7 uhr", "um 7"), ("um sieben", "um 7"), ("um 8", "um 8"), ("at 6", None), ("um halb 8", "um halb 8"),
    ("montag", "montag um 9"), ("um 9", "montag um 9"), ("", None), ("um 7 30", None),
])
def test_the_driver_names_one_alarm(words, alarm):
    assert named_alarm(words, ["um 7", "um halb 8", "um 8", "montag um 9"]) == alarm


def test_am_and_pm_are_two_alarms():
    assert named_alarm("at 7 am", ["at 7 am", "at 7 pm"]) == "at 7 am"
    assert named_alarm("at 7", ["at 7 am", "at 7 pm"]) is None
    assert named_alarm("at 7", ["at 7", "at 7 pm"]) == "at 7"
    assert named_alarm("um 8", ["um halb 8", "um 9"]) is None
    assert named_alarm("um 7 am montag", ["montag um 7", "um 8"]) == "montag um 7"
