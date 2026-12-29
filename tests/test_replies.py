"""What the car says: whole and correct sentences for every possible function call."""

from datetime import datetime
from functools import partial
from itertools import product

import pytest

from car_llm.car import Car
from car_llm.facts import told
from car_llm.functions import FUNCTIONS
from car_llm.replies import CAN_DO, as_written, i_do, reply, shall_i, state_of, your
from car_llm.validator import Verdict, complete

NOW = datetime(2026, 12, 28, 9, 5)
WORDS = {"what": "Pizza", "place": "Rosenheim", "when": "morgen um 7 Uhr", "destination": "München", "name": "Anna"}


def test_every_call_becomes_a_sentence():
    for function in FUNCTIONS:
        values = [[None, *(arg.choices or ([WORDS[arg.name]] if arg.kind == "text" else [arg.low, 1, arg.high]))]
                  for arg in function.args]
        for chosen in product(*values):
            args = {arg.name: value for arg, value in zip(function.args, chosen) if value is not None}
            if not complete(function, args):
                continue
            for german in (True, False):
                question, answer = shall_i(function.name, args, german), i_do(function.name, args, german)
                assert question.startswith("Soll ich " if german else "Shall I ") and question.endswith("?"), question
                assert answer.startswith("Okay, ich " if german else "Okay, I'll ") and answer.endswith("."), answer
                assert not any(part in question + answer for part in ("None", "{", "-", "  ", " .", " ?")), question + answer


@pytest.mark.parametrize("function, args, question, answer, english", [
    ("set_window", {"zone": "sunroof", "change": "open"}, "Soll ich das Schiebedach öffnen?", "Okay, ich öffne das Schiebedach.",
     "Okay, I'll open the sunroof."),
    ("set_window", {"value": 0}, "Soll ich das Fahrerfenster schließen?", "Okay, ich schließe das Fahrerfenster.",
     "Okay, I'll close the driver's window."),
    ("set_climate", {"change": "on"}, "Soll ich die Klimaanlage einschalten?", "Okay, ich schalte die Klimaanlage ein.",
     "Okay, I'll turn on the climate control."),
    ("set_temperature", {"value": 22.5, "zone": "driver"}, "Soll ich die Temperatur beim Fahrer auf 22,5 Grad stellen?",
     "Okay, ich stelle die Temperatur beim Fahrer auf 22,5 Grad.",
     "Okay, I'll set the temperature to 22.5 degrees for the driver."),
    ("set_fan", {"change": "up", "value": 2, "zone": "rear"}, "Soll ich die Lüftung hinten um 2 Stufen stärker stellen?",
     "Okay, ich stelle die Lüftung hinten um 2 Stufen stärker.", "Okay, I'll turn up the fan by 2 levels in the back."),
    ("set_seat_heating", {"change": "on", "value": 3}, "Soll ich die Sitzheizung beim Fahrer auf Stufe 3 stellen?",
     "Okay, ich stelle die Sitzheizung beim Fahrer auf Stufe 3.", "Okay, I'll set the seat heating to level 3 for the driver."),
    ("set_fan", {"change": "max"}, "Soll ich die Lüftung auf das Maximum stellen?",
     "Okay, ich stelle die Lüftung auf das Maximum.", "Okay, I'll set the fan to the maximum."),
    ("set_cabin_light", {"change": "on", "color": "blue"}, "Soll ich das Innenlicht auf Blau stellen?",
     "Okay, ich stelle das Innenlicht auf Blau.", "Okay, I'll set the cabin light to blue."),
    ("call_contact", {"name": "Anna-Lena"}, "Soll ich Anna-Lena anrufen?", "Okay, ich rufe Anna-Lena an.",
     "Okay, I'll call Anna-Lena."),
    ("navigate", {"destination": "München"}, "Soll ich die Navigation starten: München?",
     "Okay, ich starte die Navigation: München.", "Okay, I'll start the navigation: München."),
])
def test_exact_sentences(function, args, question, answer, english):
    assert (shall_i(function, args, True), i_do(function, args, True), i_do(function, args, False)) == (question, answer, english)


def test_a_window_that_is_open_too_far():
    """"Close it a bit" - "Okay, I'll open it to 30 percent" would sound wrong."""
    def said(action, reason, german, closes=True):
        return reply(Verdict(action, reason, "set_window", {"value": 30}), "", {}, german, NOW, closes)[0]

    assert said("run", "ok", False) == "Okay, I'll set the driver's window to 30 percent."
    assert said("run", "ok", False, closes=False) == "Okay, I'll open the driver's window to 30 percent."
    assert said("ask", "rules", False) == "Shall I set the driver's window to 30 percent?"
    assert said("run", "ok", True) == "Okay, ich stelle das Fahrerfenster auf 30 Prozent."
    assert said("ask", "rules", True) == "Soll ich das Fahrerfenster auf 30 Prozent stellen?"
    ajar = Verdict("run", "ok", "set_window", {"change": "ajar"}), "", {}
    assert reply(*ajar, False, NOW, True)[0] == "Okay, I'll close the driver's window almost completely."
    assert reply(*ajar, True, NOW, True)[0] == "Okay, ich schließe das Fahrerfenster bis auf einen Spalt."
    assert reply(*ajar, True, NOW)[0] == "Okay, ich öffne das Fahrerfenster einen Spalt."


def test_words_come_back_as_they_were_written():
    assert as_written("st. anna", "Fahr zur Klinik ST. Anna bitte") == "ST. Anna"
    assert as_written("rock and roll", "Play Rock  and Roll!") == "Rock  and Roll"
    assert as_written("anna", "Ruf Annabell an") == "anna"                      # not a part of another word
    assert as_written("dentist at 10", "Dentist tomorrow at 10") == "Dentist at 10"
    assert as_written("um 7", "Um 7") == "um 7"                                 # only the first word of a sentence


def test_my_is_your_when_the_car_says_it():
    assert your("mein Bruder, meine Oma und My Way") == "dein Bruder, deine Oma und Your Way"
    assert your("my brother, Meinen Chef, Myanmar") == "your brother, Deinen Chef, Myanmar"


def ask(item, german=False, **changes):
    return told("get_vehicle_status", {"item": item} if item else {}, {**Car().state(), **changes}, german, NOW)


def test_the_car_answers_questions_about_itself():
    assert ask("fuel") == ("The tank is 60 percent full.", "A fixed value, because the car is only simulated.")
    assert ask("speed", speed=50) == ("You are driving at 50 km/h.", "")
    assert ask("speed", german=True)[0] == "Das Auto steht."
    assert ask("windows", german=True)[0] == "Alle Fenster und das Schiebedach sind zu."
    half = {**Car().state()["windows"], "rear_left": 50}
    assert ask("windows", windows=half)[0] == "Open: the rear left window (50 %)."
    assert ask("inside_temperature", german=True, temperature={"driver": 22.5, "passenger": 21, "rear": 20})[0] == \
        "Beim Fahrer sind es 22,5 Grad, beim Beifahrer 21 und hinten 20."
    assert "Das Auto steht." in ask(None, german=True)[0]


DIFFERENT = {"driver": 3, "passenger": 0, "rear": 1.5}


@pytest.mark.parametrize("item, changes, german, english", [
    ("boot", {"trunk": True}, "Der Kofferraum ist offen.", "The boot is open."),
    ("doors", {}, "Alle Türen sind zu. Der Kofferraum ist zu.", "All doors are closed. The boot is closed."),
    ("closed", {}, "Alle Fenster und das Schiebedach sind zu. Alle Türen sind zu. Der Kofferraum ist zu.",
     "All windows and the sunroof are closed. All doors are closed. The boot is closed."),
    ("inside_temperature", {}, "Innen sind es 21 Grad.", "It is 21 degrees inside."),
    ("light", {"light": dict.fromkeys(DIFFERENT, 50), "light_color": "red"},
     "Das Innenlicht steht auf 50 Prozent. Die Farbe ist Rot.", "The cabin light is at 50 percent. The colour is red."),
    ("light", {"light": dict.fromkeys(DIFFERENT, 0)}, "Das Innenlicht ist aus.", "The cabin light is off."),
    ("fan", {"fan": DIFFERENT}, "Die Lüftung: beim Fahrer Stufe 3, beim Beifahrer aus, hinten Stufe 1,5.",
     "The fan: driver level 3, passenger off, back level 1.5."),
    ("seat_heating", {"seat_heating": dict.fromkeys(DIFFERENT, 2)}, "Die Sitzheizung steht auf Stufe 2.",
     "The seat heating is at level 2."),
    ("climate", {"climate": True}, "Die Klimaanlage ist an.", "The climate control is on."),
    ("climate", {"climate": False}, "Die Klimaanlage ist aus.", "The climate control is off."),
    ("defrost", {"defrost": {"front": True, "rear": False}},
     "Die Heizung der Frontscheibe ist an, die der Heckscheibe ist aus.",
     "The windscreen heating is on, and the rear window heating is off."),
    ("media", {"playing": False}, "Gerade läuft nichts.", "Nothing is playing right now."),
    ("media", {"playing": True, "media": "podcast"}, "Gerade läuft ein Podcast.", "Playing now: a podcast."),
    ("media", {"playing": True, "media": "Queen"}, "Gerade läuft Queen.", "Playing now: Queen."),
    ("volume", {"muted": True}, "Der Ton ist stumm.", "The sound is muted."),
    ("volume", {"volume": 40}, "Die Lautstärke ist 40 Prozent.", "The volume is at 40 percent."),
    ("navigation", {"destination": ""}, "Es ist kein Ziel eingestellt.", "No destination is set."),
    ("navigation", {"destination": "Ulm"}, "Das Ziel der Navigation: Ulm.", "The destination is: Ulm."),
    ("phone", {"call": ""}, "Gerade läuft kein Anruf.", "There is no call right now."),
    ("phone", {"call": "Anna"}, "Der Anruf geht an: Anna.", "The call goes to: Anna."),
    ("child_lock", {"child_lock": True}, "Die Kindersicherung ist an.", "The child lock is on."),
    ("child_lock", {"child_lock": False}, "Die Kindersicherung ist aus.", "The child lock is off."),
])
def test_what_the_page_shows_in_words(item, changes, german, english):
    assert (ask(item, True, **changes)[0], ask(item, False, **changes)[0]) == (german, english)


@pytest.mark.parametrize("function, args, german, english", [
    ("set_fan", {"zone": "driver"}, "Die Lüftung beim Fahrer steht auf Stufe 3.", "The fan for the driver is at level 3."),
    ("set_fan", {"zone": "rear"}, "Die Lüftung hinten steht auf Stufe 1,5.", "The fan in the back is at level 1.5."),
    ("set_fan", {}, "Die Lüftung: beim Fahrer Stufe 3, beim Beifahrer aus, hinten Stufe 1,5.",
     "The fan: driver level 3, passenger off, back level 1.5."),
    ("set_fan", {"zone": "front"}, "Die Lüftung: beim Fahrer Stufe 3, beim Beifahrer aus, hinten Stufe 1,5.",
     "The fan: driver level 3, passenger off, back level 1.5."),                                        # two different values
    ("set_seat_heating", {}, "Die Sitzheizung beim Fahrer ist aus.", "The seat heating for the driver is off."),
    ("set_temperature", {"zone": "rear"}, "Hinten sind es 21 Grad.", "It is 21 degrees in the back."),
    ("set_cabin_light", {"zone": "front"}, "Das Innenlicht vorne ist aus.", "The cabin light in the front is off."),
    ("set_cabin_light", {"zone": "front", "color": "red"}, "Das Innenlicht ist aus.", "The cabin light is off."),
    ("set_volume", {"change": "up"}, "Die Lautstärke ist 40 Prozent.", "The volume is at 40 percent."),
    ("set_window", {}, "Das Fahrerfenster ist zu 50 Prozent offen.", "The driver's window is 50 percent open."),
    ("set_window", {"zone": "rear"}, "Die hinteren Fenster sind zu.", "The rear windows are closed."),
    ("set_window", {"zone": "sunroof"}, "Das Schiebedach ist offen.", "The sunroof is open."),
    ("set_window", {"zone": "all"}, "Offen: das Fahrerfenster (50 %), das Schiebedach (100 %).",
     "Open: the driver's window (50 %), the sunroof (100 %)."),
    ("set_trunk", {"change": "close"}, "Der Kofferraum ist zu.", "The boot is closed."),
])
def test_how_it_is_already(function, args, german, english):
    """Only the place that the driver has named, if everything there is the same."""
    car = Car().state()
    car = {**car, "fan": DIFFERENT, "volume": 40, "windows": {**car["windows"], "driver": 50, "sunroof": 100}}
    assert [state_of(function, args, car, language, NOW) for language in (True, False)] == [german, english]


def test_more_than_one_alarm():
    assert i_do("set_alarm", {"when": "Monday and Tuesday at 7:30"}, False) == (
        "Okay, I'll set two alarms: Monday at 7:30 and Tuesday at 7:30.")
    assert shall_i("cancel_alarm", {"when": "um 7, um 8 und um 9"}, True) == "Soll ich den Wecker löschen: um 7, um 8 und um 9?"
    assert shall_i("cancel_alarm", {"when": "um 7 und um 8 und um 9"}, True) == (
        "Soll ich drei Wecker löschen: um 7, um 8 und um 9?")
    assert i_do("set_alarm", {"when": "at 11, 12 and 1"}, False) == "Okay, I'll set an alarm: at 11, 12 and 1."
    assert i_do("set_alarm", {"when": "at 7 and 7:30 pm"}, False) == "Okay, I'll set two alarms: at 7 pm and at 7:30 pm."


def test_time_alarms_and_calendar():
    car = Car().state()
    assert told("get_time", {}, car, True, NOW)[0] == "Es ist 09:05 Uhr, Montag, der 28. Dezember 2026."
    assert told("get_time", {}, car, False, NOW)[0] == "It is 09:05 on Monday, 28 December 2026."
    assert told("get_time", {"place": "Tokyo"}, car, False, NOW)[0].startswith('I do not know the time in "Tokyo". Here: It is')
    assert told("list_alarms", {}, car, True, NOW)[0] == "Es ist kein Wecker gestellt."
    assert told("list_alarms", {}, {**car, "alarms": ["um sieben"]}, True, NOW)[0] == "Deine Wecker: um sieben."
    full = {**car, "events": ["Zahnarzt (morgen um 10)", "Pizza essen (heute)"]}
    assert told("list_events", {"when": "Morgen"}, full, True, NOW)[0] == "Im Kalender steht: Zahnarzt (morgen um 10)."
    everything = "Dein ganzer Kalender: Zahnarzt (morgen um 10), Pizza essen (heute)."
    assert told("list_events", {"when": "Freitag"}, full, True, NOW)[0] == everything          # it cannot compare days
    assert told("list_events", {}, car, False, NOW)[0] == "Your calendar is empty."
    days = {**car, "events": ["Kino (Freitagabend)", "Zahnarzt (übermorgen)", "Friseur (morgen)"]}
    assert told("list_events", {"when": "Freitag"}, days, True, NOW)[0] == "Im Kalender steht: Kino (Freitagabend)."
    assert told("list_events", {"when": "morgen"}, days, True, NOW)[0] == "Im Kalender steht: Friseur (morgen)."


@pytest.mark.parametrize("verdict, said, words", [
    (Verdict("run", "ok", "get_weather"), "How is the weather?", "You want me to look up the weather. That does not work here"),
    (Verdict("refuse", "cannot"), "Who won the World Cup?", "I do not know that."),
    (Verdict("refuse", "cannot"), "Make me a coffee", "I do nothing."),
    (Verdict("refuse", "out_of_range", "set_volume", {"value": 300}), "Volume 300", "That only works from 0 to 100."),
])
def test_when_the_car_cannot_help(verdict, said, words):
    assert reply(verdict, said, Car().state(), False, NOW)[0].startswith(words)


def test_the_car_says_what_it_can_do_if_it_did_not_understand():
    say = partial(reply, said="What?", car=Car().state(), now=NOW)
    assert say(Verdict("refuse", "cannot"), german=False)[1] == CAN_DO[1]
    assert say(Verdict("refuse", "cannot"), german=True, said="Koch Kaffee")[1] == CAN_DO[0]
    assert say(Verdict("refuse", "nothing_there"), german=False) == ("I found nothing to delete.", "")
    assert say(Verdict("refuse", "child_lock"), german=True) == ("Die Kindersicherung ist an.", "")


@pytest.mark.parametrize("function, args, german, english", [
    ("get_vehicle_status", {"item": "speed"}, "Falls du die Geschwindigkeit meinst: Das Auto steht.",
     "If you mean the speed: The car is standing still."),
    ("list_alarms", {}, "Falls du die Wecker meinst: Es ist kein Wecker gestellt.", "If you mean the alarms: No alarm is set."),
    ("find_place", {}, "Falls du einen Ort suchst: Das geht hier nicht, denn diese Demo arbeitet ohne Internet.",
     "If you are looking for a place: That does not work here, because this demo runs without the internet."),
])
def test_an_answer_that_is_only_a_guess_says_so(function, args, german, english):
    verdict = Verdict("run", "meant", function, args)
    assert [reply(verdict, "", Car().state(), language, NOW)[0] for language in (True, False)] == [german, english]
