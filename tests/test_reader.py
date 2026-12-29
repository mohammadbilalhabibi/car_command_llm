"""One sentence: what the demo does if the model is not sure, or if simple rules read something else."""

import json
import re

import pytest
from table import TableModel, act
from test_talks import ANSWERS, SavedModel

from car_llm import second_reader
from car_llm.car import Car
from car_llm.collect import answer_file
from car_llm.functions import json_schema
from car_llm.overlooked import at_clock, later, without
from car_llm.reader import Reader, only_words_of, read_by_rules
from car_llm.replies import TELLS
from car_llm.report import OURS

DECLINED = {"decline": True}


def read(said, answer, guess=None, language="en"):
    """The end of the turn: what the car does, why, and the call."""
    model = TableModel({said.lower(): answer}, {said.lower(): guess})
    verdict = Reader(model).read(said, language, Car()).verdict
    return verdict.action, verdict.reason, verdict.function, verdict.args


@pytest.mark.parametrize("said, answer, end", [
    ("Turn off the light", act("set_cabin_light", change="on"), ("ask", "disagree", "set_cabin_light", {"change": "off"})),
    ("Open the rear window", act("set_window", change="close", zone="rear"),
     ("ask", "disagree", "set_window", {"change": "open", "zone": "rear"})),
    ("Turn off the radio", act("play_media", kind="radio"), ("ask", "disagree", "media_control", {"action": "stop"})),
    ("Turn on the radio", act("media_control", action="stop"), ("ask", "disagree", "play_media", {"kind": "radio"})),
    ("Stop the radio", act("media_control", action="stop"), ("run", "ok", "media_control", {"action": "stop"})),
    ("Turn on the light", act("set_cabin_light", change="up"), ("run", "said_on", "set_cabin_light", {"change": "on"})),
    ("What about the sunroof", act("set_window", change="open", zone="sunroof"),
     ("ask", "question", "set_window", {"change": "open", "zone": "sunroof"})),
    ("Are any windows open", act("set_window", change="open"), ("run", "meant", "get_vehicle_status", {"item": "windows"})),
    ("Remind me to close the windows", act("set_window", change="close"),
     ("ask", "disagree", "add_event", {"what": "close the windows"})),
    ("To the station", act("play_media", kind="radio"), ("ask", "disagree", "navigate", {"destination": "station"})),
    ("A bit darker", act("set_volume", change="down"), ("ask", "disagree", "set_cabin_light", {"change": "down"})),
    ("Remind me to turn off the light", act("set_cabin_light", change="off"),
     ("ask", "disagree", "add_event", {"what": "turn off the light"})),
    ("Too much light", act("set_cabin_light", change="up"), ("ask", "disagree", "set_cabin_light", {"change": "down"})),
    ("Just a crack", act("set_volume", change="up"), ("ask", "no_direction", "set_volume", {"change": "up"})),
    ("Open the window slightly", act("set_window", change="open"), ("run", "said_on", "set_window", {"change": "ajar"})),
    ("Close the window almost completely", act("set_window", change="close"),
     ("run", "said_on", "set_window", {"change": "ajar"})),
    ("A bit more light please", act("set_cabin_light", change="up"), ("run", "ok", "set_cabin_light", {"change": "up"})),
    ("The volume to 20 percent", act("set_volume", value=20), ("run", "ok", "set_volume", {"value": 20})),
    ("Open the window", act("set_window", change="open"), ("run", "ok", "set_window", {"change": "open"})),
    ("To the airport", act("navigate", destination="airport"), ("run", "ok", "navigate", {"destination": "airport"})),
    ("Turn on the next song", act("media_control", action="next"), ("run", "ok", "media_control", {"action": "next"})),
    ("Stop the music on the radio", act("media_control", action="stop"), ("run", "ok", "media_control", {"action": "stop"})),
    ("Carry on with the music", act("media_control", action="resume"), ("run", "ok", "media_control", {"action": "resume"})),
])
def test_the_rules_can_contradict_a_sure_model(said, answer, end):
    assert read(said, answer) == end


@pytest.mark.parametrize("said, answer, end", [
    ("Open the sunroof", (DECLINED, 0.6), ("ask", "rules", "set_window", {"change": "open", "zone": "sunroof"})),
    ("Open the sunroof", (DECLINED, 0.99), ("refuse", "cannot", None, {})),                                 # sure enough
    ("Open the boot", act("set_window", 0.6, change="open"), ("ask", "rules", "set_trunk", {"change": "open"})),
    ("Do something nice", act("set_cabin_light", 0.6, change="on"), ("ask", "unsure", "set_cabin_light", {"change": "on"})),
    ("Play me the song hello", act("play_media", 0.6, what="hello"), ("ask", "unsure", "play_media", {"what": "hello"})),
    ("Take me to the airport", (DECLINED, 0.6), ("ask", "rules", "navigate", {"destination": "airport"})),
    ("Do I need an umbrella", act("get_weather", 0.6), ("run", "meant", "get_weather", {})),                # it only tells
    ("Turn on the seat heating in the back", act("set_seat_heating", change="on", zone="driver"),
     ("ask", "disagree", "set_seat_heating", {"change": "on", "zone": "rear"})),
    ("Lock the doors", (DECLINED, 0.6), ("refuse", "cannot", None, {})),                                    # it has no locks
    ("Navigate", ({"ask": "navigate"}, 0.99), ("ask", "missing", "navigate", {})),
    ("Find me a place", ({"ask": "find_place"}, 0.99), ("run", "meant", "find_place", {})),                 # it cannot search
    ("Navigate to the airport", ({"ask": "navigate"}, 0.99), ("ask", "missing", "navigate", {})),           # the model is sure
    ("Navigate to the airport", ({"ask": "navigate"}, 0.6), ("ask", "rules", "navigate", {"destination": "airport"})),
    ("Open the sunroof", act("set_window", 0.6, change="open", zone="sunroof"),                             # both read the same
     ("run", "both", "set_window", {"change": "open", "zone": "sunroof"})),
    ("Open the sunroof", act("set_window", 0.6, change="ajar", zone="sunroof"),                             # not quite the same
     ("ask", "rules", "set_window", {"change": "open", "zone": "sunroof"})),
    ("Set a timer for ten minutes", act("set_alarm", 0.6, when="ten minutes"),                              # it has no timer
     ("ask", "unsure", "set_alarm", {"when": "ten minutes"})),
    ("Do something nice", act("set_cabin_light", 0.4, change="on"), ("refuse", "not_understood", None, {})),      # only a guess
])
def test_the_rules_help_an_unsure_model(said, answer, end):
    assert read(said, answer) == end


@pytest.mark.parametrize("said, answer, end", [
    ("Open the right window", act("set_window", change="open"),
     ("ask", "disagree", "set_window", {"change": "open", "zone": "passenger"})),
    ("Open the window right now", act("set_window", change="open"), ("run", "ok", "set_window", {"change": "open"})),
    ("Make the light brown", act("set_cabin_light", color="red"), ("ask", "colors", "set_cabin_light", {})),
    ("Turn on the headlights", act("set_cabin_light", change="on"), ("refuse", "has_not", "set_cabin_light", {})),
    ("Turn on the wipers", (DECLINED, 0.99), ("refuse", "has_not", None, {})),
    ("Open all windows except mine", act("set_window", change="open", zone="all"), ("refuse", "exception", "set_window", {})),
    ("Set it to 21 or 22 degrees", act("set_temperature", value=21), ("ask", "question", "set_temperature", {"value": 21})),
    ("Play right now", act("play_media", what="right now"), ("run", "ok", "play_media", {"what": "right now"})),
    ("Play Headlights", act("play_media", what="headlights"), ("run", "ok", "play_media", {"what": "headlights"})),
    ("Turn up the music on the left", act("set_volume", change="up"), ("run", "ok", "set_volume", {"change": "up"})),
    ("Defrost the left window", act("defrost", change="on", zone="front"),
     ("run", "ok", "defrost", {"change": "on", "zone": "front"})),
    ("Turn on the light on the right in the front", act("set_cabin_light", change="on", zone="front"),
     ("run", "ok", "set_cabin_light", {"change": "on", "zone": "front"})),
    ("Play music but no rap", act("play_media", kind="music", what="rap"), ("refuse", "exception", "play_media", {})),
    ("Open the windows without the rear ones", act("set_window", change="open", zone="rear"),
     ("refuse", "exception", "set_window", {})),
    ("Play anything but country", act("play_media", what="country"), ("refuse", "exception", "play_media", {})),
    ("Play some music that isn't jazz", act("play_media", kind="music", what="jazz"), ("refuse", "exception", "play_media", {})),
    ("Call everyone but Anna", act("call_contact", name="anna"), ("refuse", "exception", "call_contact", {})),
    ("Navigate not to Ulm", act("navigate", 0.6, destination="ulm"), ("refuse", "exception", "navigate", {})),
    ("Navigate not to Ulm but to Bonn", act("navigate", destination="bonn"), ("ask", "not", "navigate", {"destination": "bonn"})),
    ("Open all the windows but the rear ones", act("set_window", change="open", zone="rear"),
     ("refuse", "exception", "set_window", {})),
    ("Mach alle Fenster ohne hinten auf", act("set_window", change="open", zone="rear"),
     ("refuse", "exception", "set_window", {})),
    ("Play Everything But the Girl", act("play_media", what="everything but the girl"),
     ("run", "ok", "play_media", {"what": "everything but the girl"})),
    ("Play music without the vocals", act("play_media", kind="music"), ("ask", "not", "play_media", {"kind": "music"})),
    ("Play Without Me", act("play_media", what="without me"), ("run", "ok", "play_media", {"what": "without me"})),
    ("Turn on the light but no music", act("set_cabin_light", change="on"), ("ask", "not", "set_cabin_light", {"change": "on"})),
    ("Turn on the seat heating back left", act("set_seat_heating", change="on", zone="rear"),
     ("run", "ok", "set_seat_heating", {"change": "on", "zone": "rear"})),
    ("Turn on the light outside", act("set_cabin_light", change="on"), ("refuse", "has_not", "set_cabin_light", {})),
    ("Make the screen darker", act("set_cabin_light", change="down"), ("refuse", "has_not", "set_cabin_light", {})),
    ("Display the oil level", act("get_vehicle_status", item="oil"), ("run", "ok", "get_vehicle_status", {"item": "oil"})),
    ("Turn off the heating in the back", act("set_climate", change="off"), ("ask", "left_out", "set_climate", {"change": "off"})),
    ("Open the window on the other side", act("set_window", change="open"),
     ("ask", "left_out", "set_window", {"change": "open"})),
    ("Call Tim and Lisa", act("call_contact", name="tim"), ("ask", "left_out", "call_contact", {"name": "tim"})),
    ("Put the dentist at 10 and lunch at 12 in the calendar", act("add_event", what="dentist lunch", when="10 and 12"),
     ("ask", "left_out", "add_event", {"what": "dentist lunch", "when": "10 and 12"})),
    ("Set the light to red and 80 percent", act("set_cabin_light", color="red"),
     ("run", "ok", "set_cabin_light", {"color": "red", "value": 80})),
    ("Set an alarm for 25 00", act("set_alarm", when="25 00"), ("ask", "missing", "set_alarm", {})),
    ("Add a meeting yesterday at 10", act("add_event", what="meeting", when="yesterday at 10"),
     ("ask", "left_out", "add_event", {"what": "meeting", "when": "yesterday at 10"})),
    ("The left window", ({"ask": "set_window"}, 0.99), ("ask", "missing", "set_window", {})),
])
def test_what_the_model_overlooks(said, answer, end):
    """It is sure, but the call has no place for a side, a colour or an exception that the driver named."""
    assert read(said, answer) == end


@pytest.mark.parametrize("said, answer, end", [
    ("Don't wake me up at 7", act("set_alarm", when="7"), ("ask", "not")),
    ("You don't need to wake me up at 7", act("set_alarm", when="7"), ("ask", "not")),
    ("We need no light", act("set_cabin_light", change="on"), ("ask", "not")),
    ("Play Don't Stop Me Now", act("play_media", what="don't stop me now"), ("run", "ok")),
    ("Is the window not closed", act("get_vehicle_status", item="windows"), ("run", "ok")),
    ("We don't need the AC any more switch it off", act("set_climate", change="off"), ("run", "ok")),
    ("Wir brauchen die Klimaanlage nicht mehr mach sie aus", act("set_climate", change="off"), ("run", "ok")),
    ("Ich brauche es nicht wärmer", act("set_temperature", change="up"), ("ask", "not")),
    ("Hör auf die Musik lauter zu machen", act("set_volume", change="up"), ("ask", "not")),
    ("Hör auf mit der Musik", act("media_control", action="stop"), ("run", "ok")),
    ("Can't you turn on the light", act("set_cabin_light", change="on"), ("run", "ok")),
    ("Warum nicht das Licht anmachen", act("set_cabin_light", change="on"), ("ask", "question")),
    ("Lässt sich das Licht anmachen", act("set_cabin_light", change="on"), ("ask", "question")),
    ("I should call Anna", act("call_contact", name="anna"), ("ask", "question")),
    ("I could call Anna", act("call_contact", name="anna"), ("ask", "question")),
    ("I just turned on the light", act("set_cabin_light", change="on"), ("ask", "question")),
    ("How do I get to Ulm", act("navigate", destination="ulm"), ("run", "ok")),
    ("Always turn on the light", act("set_cabin_light", change="on"), ("ask", "only_now")),
    ("Turn off the music soon", act("media_control", action="stop"), ("ask", "only_now")),
    ("Wake me up every morning at 7", act("set_alarm", when="every morning at 7"), ("run", "ok")),
    ("Wake me up between 7 and 8", act("set_alarm", when="7 and 8"), ("ask", "left_out")),
    ("Open the windows but only in the front", act("set_window", change="open", zone="front"), ("ask", "left_out")),
])
def test_a_small_word_can_turn_a_command_around(said, answer, end):
    """A sure model does not see that it is something else. So the car asks if a word like "not" or "always" is left over."""
    assert read(said, answer, language="de" if re.search("nicht|Hör|sich", said) else "en")[:2] == end


@pytest.mark.parametrize("before", ["But", "Hey", "So", "Excuse me", "Quick question"])
def test_a_question_with_a_word_in_front(before):
    assert read(f"{before} can I open the sunroof", act("set_window", zone="sunroof", change="open"))[:2] == ("ask", "question")


@pytest.mark.parametrize("said, shorter", [
    ("Turn off the light in 5 minutes", "turn off the light"), ("When we arrive, turn off the light", "turn off the light"),
    ("Turn off the light tomorrow", "turn off the light"),
])
def test_the_car_cannot_plan_anything(said, shorter):
    """The model reads the sentence without the time, and the car asks if it should do it now."""
    off = act("set_cabin_light", change="off")
    model = TableModel({said.lower().replace(",", ""): act("set_cabin_light", value=5), shorter: off})
    verdict = Reader(model).read(said, "en", Car()).verdict
    assert (verdict.action, verdict.reason, verdict.args) == ("ask", "only_now", {"change": "off"})


def test_a_time_and_something_that_is_missing():
    model = TableModel({"navigate me tomorrow": ({"ask": "navigate"}, 0.99), "navigate me": ({"ask": "navigate"}, 0.99)})
    verdict = Reader(model).read("Navigate me tomorrow", "en", Car()).verdict
    assert (verdict.action, verdict.reason) == ("refuse", "only_now")


@pytest.mark.parametrize("said, function, args, time", [
    ("turn off the light at 8", "set_cabin_light", {"change": "off", "value": 8}, "at 8"),
    ("open the window at 9", "set_window", {"value": 9}, "at 9"), ("light on at 50", "set_cabin_light", {"value": 50}, ""),
    ("turn on the fan at 5", "set_fan", {"value": 5}, ""), ("turn off the fan at 5", "set_fan", {"value": 5}, "at 5"),
    ("set the volume at 10", "set_volume", {"value": 10}, ""), ("mach das licht um 8 an", "set_cabin_light", {}, "um 8"),
    ("wake me up at 8", "set_alarm", {"when": "8"}, ""), ("open the window if it rains", "set_window", {}, "if it rains"),
    ("turn it off in half an hour", "set_climate", {}, "in half an hour"), ("schalte es später aus", "set_climate", {}, "später"),
    ("open the boot in 5 min", "set_trunk", {}, "in 5 min"), ("mach es in 10min aus", "set_climate", {}, "in 10min"),
    ("open the boot in ten mins", "set_trunk", {}, "in ten mins"), ("turn the fan in the back to min", "set_fan", {}, ""),
    ("call anna next week", "call_contact", {}, "next week"), ("mach abends das licht an", "set_cabin_light", {}, "abends"),
    ("turn on the light in the evening", "set_cabin_light", {}, "in the evening"),
    ("mach am montag die heizung an", "set_climate", {}, "am montag"),
    ("open the window in case it gets hot", "set_window", {}, "in case it gets hot"),
    ("mach das fenster auf wenns warm wird", "set_window", {}, "wenns warm wird"),
    ("mach das fenster auf wenn's geht", "set_window", {}, ""), ("drive as long as possible", "navigate", {}, ""),
    ("mach das licht an wenn es dir nichts ausmacht", "set_cabin_light", {}, ""),
    ("set the light at 20", "set_cabin_light", {"value": 20}, ""),
    ("turn off the light at 8 30", "set_cabin_light", {"change": "off"}, "at 8 30"),
    ("turn off the light at quarter past eight", "set_cabin_light", {"value": 8}, "at quarter past eight"),
    ("mach das licht um halb neun aus", "set_cabin_light", {"value": 50}, "um halb neun"),
    ("mach das licht in zehn aus", "set_cabin_light", {"value": 10}, "in zehn"),
    ("mach das fenster auf es sei denn es regnet", "set_window", {}, "es sei denn es regnet"),
    ("turn on the light every time i open the door", "set_cabin_light", {}, "every time i open the door"),
    ("turn on the light in a bit", "set_cabin_light", {}, "in a bit"),
    ("turn on the seat heating just in case", "set_seat_heating", {}, ""),
    ("turn on the radio at 8", "play_media", {"kind": "radio", "what": "8"}, "at 8"),
    ("set the volume at 8", "set_volume", {"value": 8}, ""), ("set the volume at 8 30", "set_volume", {"value": 8}, "at 8 30"),
    ("play radio 8", "play_media", {"kind": "radio", "what": "8"}, ""),
    ("play music tomorrow morning", "play_media", {"kind": "music", "what": "tomorrow morning"}, "tomorrow morning"),
    ("mach freitags das radio an", "play_media", {"kind": "radio", "what": "freitags"}, "freitags"),
    ("play the best songs of this week", "play_media", {"kind": "music"}, ""),
    ("play the daily podcast", "play_media", {"kind": "podcast"}, ""),
    ("navigate to the store in front of h m", "navigate", {"destination": "store"}, ""),
    ("how far can i drive when we arrive", "get_vehicle_status", {"item": "range"}, ""),
])
def test_a_number_can_be_a_time_or_a_value(said, function, args, time):
    assert later(said, function, args) == time


def test_a_clock_time_in_the_middle_of_a_sentence():
    assert at_clock("kannst du das fenster um acht weiter öffnen") == "um acht"
    assert at_clock("open the window at half past 8 a bit more") == "at half past 8"
    for said in ("mach das fenster um 20 prozent weiter auf", "set the volume at half", "turn it down by half", "um die hälfte"):
        assert at_clock(said) == ""


@pytest.mark.parametrize("said, time, rest", [
    ("Can you turn on the light in 5 minutes?", "in 5 minutes", "Can you turn on the light?"),
    ("When we arrive, can you turn on the light?", "when we arrive can you turn on the light", "turn on the light?"),
])
def test_the_sentence_without_its_time(said, time, rest):
    assert without(said, time) == rest


@pytest.mark.parametrize("text, function, args", [
    ("mach heller", "set_cabin_light", {"change": "up"}), ("spiel heller tag", "play_media", {"what": "heller tag"}),
    ("timer zehn minuten", "set_alarm", {"when": "zehn minuten"}),
    ("play final countdown", "play_media", {"what": "final countdown"}),
    ("trag morgen friseur ein", "add_event", {"what": "friseur", "when": "morgen"}), ("trag einen termin ein", "add_event", {}),
    ("play the last song", "media_control", {"action": "previous"}), ("call the last one", "call_contact", {"name": "last one"}),
    ("what was the last song", "play_media", {"kind": "music"}), ("less music", "set_volume", {"change": "down"}),
    ("remind me to reduce the music", "add_event", {"what": "reduce the music"}),
])
def test_what_the_demo_adds_to_the_rules(text, function, args):
    """The rules themselves are a part of the comparison, so they must not change any more."""
    found = read_by_rules(text)
    assert (found.function, found.args) == (function, args)


def test_the_last_song_is_the_one_before():
    music, previous = act("play_media", kind="music"), {"action": "previous"}
    assert read("Play the last song", music) == ("ask", "disagree", "media_control", previous)
    assert read("Play the last song", ({"act": "media_control", **previous}, 0.6))[:2] == ("run", "both")
    assert read("Play the last song of the evening", act("play_media", what="last song of the evening"))[:2] == ("run", "ok")


@pytest.mark.parametrize("said", ["No music", "Keine Musik bitte", "Ich will keine Musik mehr", "No more songs",
                                  "Kill the radio"])
def test_no_music(said):
    """For the keyword rules "music" is enough to play some."""
    assert read(said, act("media_control", 0.6, action="stop")) == ("run", "both", "media_control", {"action": "stop"})
    assert read(said, (DECLINED, 0.6)) == ("ask", "rules", "media_control", {"action": "stop"})


@pytest.mark.parametrize("said, change", [
    ("Reduce the music", "down"), ("Weniger Musik bitte", "down"), ("Mach die Musik weniger", "down"),
    ("Lower the radio", "down"), ("Increase the music", "up"), ("Erhöhe die Musik", "up"),
])
def test_music_that_should_be_louder_or_quieter(said, change):
    assert read(said, act("set_volume", 0.6, change=change)) == ("run", "both", "set_volume", {"change": change})
    assert read(said, act("play_media", 0.6, kind="music")) == ("ask", "rules", "set_volume", {"change": change})


@pytest.mark.parametrize("said, end", [
    ("Can I open the sunroof", ("ask", "question")), ("Kann man das Schiebedach öffnen", ("ask", "question")),
    ("Should we open the sunroof", ("ask", "question")), ("Where can I open the sunroof", ("ask", "question")),
    ("Can we open the sunroof", ("run", "ok")), ("Can you open the sunroof", ("run", "ok")),
    ("Can I open the sunroof please", ("run", "ok")), ("Könnten wir das Schiebedach öffnen", ("run", "ok")),
])
def test_a_question_and_a_polite_command(said, end):
    assert read(said, act("set_window", zone="sunroof", change="open"))[:2] == end


@pytest.mark.parametrize("said, end", [
    ("How do I open the sunroof", ("ask", "question")), ("May I open the sunroof", ("ask", "question")),
    ("Is it possible to open the sunroof", ("ask", "question")), ("Darf ich das Schiebedach öffnen", ("ask", "question")),
    ("Can the sunroof be opened", ("ask", "question")), ("Muss ich das Schiebedach öffnen", ("ask", "question")),
    ("Can we open the sunroof", ("run", "both")), ("Would you open the sunroof", ("run", "both")),
])
def test_a_question_is_also_no_command_if_both_readers_agree(said, end):
    assert read(said, act("set_window", 0.6, zone="sunroof", change="open"))[:2] == end


def test_can_i_hear_some_jazz():
    assert read("Can I hear some jazz", act("play_media", what="jazz"))[:2] == ("run", "ok")
    assert read("Hey can I hear some jazz", act("play_media", what="jazz"))[:2] == ("run", "ok")
    assert read("What about some jazz", act("play_media", what="jazz"))[:2] == ("ask", "question")


def test_the_weather_has_nothing_to_do_with_the_windows():
    weather = act("get_weather")
    assert read("Should we close the windows", weather) == ("ask", "disagree", "set_window", {"change": "close", "zone": "all"})
    assert read("Do we need an umbrella", weather)[2] == "get_weather"


def test_play_something_is_no_title():
    assert read("Play something", (DECLINED, 0.6), {"act": "play_media", "what": "play something"})[3] == {"what": "something"}


def test_a_time_that_belongs_to_the_command():
    assert read("Wake me up in 5 minutes", act("set_alarm", when="in 5 minutes"))[:2] == ("run", "ok")
    assert read("Play tomorrow never knows", act("play_media", what="tomorrow never knows"))[:2] == ("run", "ok")
    assert read("Turn on the light if you can", act("set_cabin_light", change="on"))[:2] == ("run", "ok")


@pytest.mark.parametrize("said, function, args", [
    ("Fahr nach Ulm", "navigate", {"destination": "ulm"}),
    ("Bitte fahr mich zum Flughafen", "navigate", {"destination": "flughafen"}),
    ("Trag morgen Friseur ein", "add_event", {"what": "friseur", "when": "morgen"}),
])
def test_sentences_that_the_model_has_not_learned(said, function, args):
    """The model is sure that they are no commands. So the car asks."""
    assert read(said, (DECLINED, 0.99), language="de") == ("ask", "disagree", function, args)


@pytest.mark.parametrize("said", ["Fahr nicht nach Ulm", "Fahr den Sitz nach vorne", "Füge Tom zu den Kontakten hinzu"])
def test_here_the_model_is_right(said):
    assert read(said, (DECLINED, 0.99), language="de") == ("refuse", "cannot", None, {})


def test_the_second_try_finds_words_of_the_sentence():
    guess = {"act": "call_contact", "name": "peter"}
    assert read("Call Peter", act("call_contact", name="anna"), guess) == ("ask", "second_try", "call_contact", {"name": "peter"})
    guess = {"act": "add_event", "what": "dentist", "when": "please"}                                       # "please" is no time
    assert read("Put the dentist down please", act("add_event", what="doctor"), guess)[3] == {"what": "dentist"}
    guess = {"act": "add_event", "what": "dentist", "when": "tomorrow at 10"}
    assert read("Put the dentist down tomorrow at 10", act("add_event", what="doctor"), guess)[3]["when"] == "tomorrow at 10"
    guess = {"act": "navigate", "destination": "station"}                       # another function than the rules
    assert read("Play the station", (DECLINED, 0.6), guess)[1:3] == ("rules", "play_media")
    guess, first = {"act": "call_contact", "name": "peter"}, act("call_contact", 0.4, name="anna")          # first a guess
    assert read("I want to speak to Peter", first, guess) == ("ask", "second_try", "call_contact", {"name": "peter"})
    where = {"destination": "station"}                                          # the second try has no destination
    assert read("Navigate to the station", (DECLINED, 0.6), {"act": "navigate"}) == ("ask", "rules", "navigate", where)


def test_the_second_try_can_only_use_words_of_the_sentence():
    call = next(c for c in only_words_of("play rock and roll")["anyOf"] if c["properties"]["act"]["const"] == "play_media")
    assert {"rock and roll", "rock", "play rock and roll"} <= set(call["properties"]["what"]["enum"])
    assert "roll and rock" not in call["properties"]["what"]["enum"]
    assert only_words_of("play rock") != json_schema()


def test_words_that_the_model_has_left_out():
    answer = act("add_event", what="meeting", when="tomorrow")
    assert read("Add a meeting with Tom tomorrow at 10", answer) == \
        ("ask", "left_out", "add_event", {"what": "meeting with tom", "when": "tomorrow at 10"})
    assert read("Remind me to buy milk", act("add_event", what="buy milk"))[:2] == ("run", "ok")
    assert read("Wake me up in one hour", act("set_alarm", when="one hour"))[::3] == ("run", {"when": "in one hour"})
    assert read("Please wake me up at", act("set_alarm", when="at"))[:2] == ("ask", "missing")
    assert read("Wake me up tomorrow at 7", act("set_alarm", when="7"))[:2] == ("ask", "left_out")


def test_what_ordinary_code_understands_does_not_go_to_the_model():
    reader = Reader(TableModel({}))
    assert reader.read("Is the light on?", "en", Car()).verdict.reason == "looked"
    assert reader.read("Mir ist kalt", "de", Car()).verdict.reason == "feeling"
    assert not reader.model.asked


def test_the_car_never_does_something_that_the_model_has_not_said():
    """With the saved, real answers of the model: what only the rules have found is a question, or it only tells something."""
    sentences = json.loads(ANSWERS.read_text(encoding="utf-8"))
    reader, acts = Reader(SavedModel()), 0
    for sentence in (text for text in sentences if not text.startswith("second try: ")):
        verdict = reader.read(sentence, "en", Car()).verdict
        if verdict.action == "run" and verdict.function not in TELLS:
            assert verdict.function == sentences[sentence][0].get("act"), sentence
            acts += 1
    assert acts > 50


def test_the_time_of_both_tries_counts():
    model = TableModel({"play it": act("play_media", 0.5, what="hello")}, {"play it": {"act": "play_media", "what": "it"}})
    reader = Reader(model)
    reader.read("Play it", "en", Car())
    assert (len(reader.model.asked), reader.ms) == (2, 200)


def test_without_a_model_only_saved_answers():
    reader = Reader(None)
    assert reader.read("a sentence that nobody has saved", "en", Car()) is None
    assert reader.read("Play some jazz", "en", Car()).verdict.function == "play_media"


@pytest.mark.skipif(not answer_file(OURS, "dev").exists(), reason="the saved answers to the development sentences are not in git")
def test_the_counts_of_the_second_reader():
    assert second_reader.count() == json.loads(second_reader.FILE.read_text(encoding="utf-8"))
