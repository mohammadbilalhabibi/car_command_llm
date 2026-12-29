"""The conversation and the simulated car. What the car says in whole conversations is in talks.txt."""

import json
from itertools import product
from time import perf_counter

import pytest
from table import TableModel, act

from car_llm.dialog import EXAMPLES, LONGEST, Dialog
from car_llm.reader import Turn
from car_llm.validator import Verdict

UNSURE = {"decline": True}, 0.6                  # the keyword rules read these commands, so the car asks
MODEL = {
    "open the window to 200 percent": act("set_window", value=200), "close it again": act("set_window", change="close"),
    "close the sunroof again": act("set_window", change="close", zone="sunroof"),
    "make it blue": act("set_cabin_light", color="blue"),
    "are the headlights on": act("get_vehicle_status", item="battery"),
    "turn the fan up by 50 percent": act("set_fan", change="up", value=50, unit="percent"),
    "open the sunroof": UNSURE, "öffne das schiebedach": UNSURE, "open the window": UNSURE, "open the boot": UNSURE,
    "the driver's window only a bit": act("set_window", change="ajar", zone="driver"),
    "did you close the window": act("set_window", change="close"), "the light": ({"ask": "set_cabin_light"}, 0.99),
    "open all the windows": act("set_window", change="open", zone="all"),
    "open all the windows except the broken one": act("set_window", change="open", zone="all"),
    "set the temperature to 22": act("set_temperature", value=22), "set the temperature to 23": act("set_temperature", value=23),
    "play music": act("play_media", what="music"),
    "open the rear window": UNSURE, "open the front windows": UNSURE, "open the rear windows": UNSURE,
    "close the window": act("set_window", change="close"), "open the passenger's window": act("set_window", 0.6, zone="passenger",
                                                                                              change="open"),
    "turn off the radio": act("media_control", action="stop"), "mach das licht an": act("set_cabin_light", change="on"),
    "turn on the light": act("set_cabin_light", change="on"), "make it warmer": act("set_temperature", change="up"),
    "make it 10 degrees warmer": act("set_temperature", change="up", value=10),
    "navigiere mich": ({"ask": "navigate"}, 0.99), "navigiere mich nach münchen": act("navigate", destination="münchen"),
    "navigate to the airport": act("navigate", destination="airport"), "to the station": act("navigate", destination="station"),
    "change the temperature": ({"ask": "set_temperature"}, 0.99),
    "set the temperature to 30 degrees": act("set_temperature", value=30),
    "call anna": UNSURE, "call peter": act("call_contact", name="peter"),
    "play coldplay": UNSURE, "play some jazz": act("play_media", what="jazz"),
    "wake me up at seven": act("set_alarm", when="seven"), "wake me up at eight": act("set_alarm", when="eight"),
    "delete the alarm": act("cancel_alarm"), "delete all alarms": act("cancel_alarm"),
    "delete the alarm at seven": act("cancel_alarm", when="seven"),
    "set the alarm to eight instead": act("set_alarm", when="eight"), "wake me up": ({"ask": "set_alarm"}, 0.99),
    "turn off the cabin light in the front": act("set_cabin_light", change="off", zone="front"),
    "turn on the seat heating": act("set_seat_heating", change="on"), "louder": act("set_volume", change="up"),
    "turn down the volume": act("set_volume", change="down"),
    "turn the seat heating in the front off": act("set_seat_heating", change="off", zone="front"),
    "darf ich das schiebedach öffnen": ({"ask": "set_window"}, 0.99),
    "cancel the meeting": act("cancel_event", what="meeting"),
    "cancel the meeting with anna": act("cancel_event", what="meeting"),
}
BOTH = ["at seven", "at eight"]
SECOND_TRIES = {"play coldplay": {"act": "play_media", "what": "coldplay"}}


@pytest.fixture
def dialog():
    return Dialog(TableModel(MODEL, SECOND_TRIES))


def talk(dialog, *sentences):
    """Says all sentences and returns the last reply."""
    return [dialog.say(sentence) for sentence in sentences][-1]


# --- more than one alarm --------------------------------------------------------------------------------

def test_two_alarms_only_if_the_model_reads_an_alarm():
    """This code finds the two times, but what the sentence is about is still the model's decision."""
    alarm = act("set_alarm", when="at 7")
    for said, first, call, alarms in (("Wake me up at 7 and at 8", "wake me up at 7", alarm, ["at 7", "at 8"]),
                                      ("Wake me up at 7 and at 8", "wake me up at 7", act("set_volume", value=7), []),
                                      ("At 7 and at 8", "at 7", alarm, [])):
        dialog = Dialog(TableModel({first: call}))
        dialog.say(said)
        assert dialog.car.alarms == alarms


def test_two_times_after_a_calendar_entry_are_no_alarms():
    dialog = Dialog(TableModel({"add a meeting at 7": act("add_event", what="meeting", when="at 7"),
                                "wake me up at 8": act("set_alarm", when="at 8")}))
    talk(dialog, "Add a meeting at 7", "No, at 8 and at 9", "Yes")
    assert not dialog.car.alarms


# --- a question of the car ------------------------------------------------------------------------------

def test_nothing_happens_before_the_yes(dialog):
    question = dialog.say("Open the sunroof!")
    assert (question["action"], question["reason"], question["buttons"]) == ("ask", "rules", ("Yes", "No"))
    assert question["car"]["windows"]["sunroof"] == 0
    yes = dialog.say("Yes")
    assert (yes["action"], yes["reason"], yes["buttons"], yes["car"]["windows"]["sunroof"]) == ("run", "said_yes", (), 100)
    assert dialog.say("Yes")["reason"] == "small_talk"                          # the question is gone


def test_nothing_happens_after_a_no(dialog):
    no = talk(dialog, "Öffne das Schiebedach", "Nein")
    assert (no["action"], no["reason"], no["reply"]) == ("refuse", "said_no", "Okay, dann mache ich nichts.")
    assert talk(dialog, "Ja")["car"]["windows"]["sunroof"] == 0


def test_a_changed_command_needs_a_new_yes(dialog):
    question = talk(dialog, "Open the sunroof", "Only half")
    assert (question["reason"], question["buttons"], question["car"]["windows"]["sunroof"]) == ("changed", ("Yes", "No"), 0)
    assert dialog.say("yes")["car"]["windows"]["sunroof"] == 50
    assert talk(dialog, "Call Anna", "No, Peter")["car"]["call"] == ""
    assert dialog.say("yes")["car"]["call"] == "Peter"


def test_a_yes_and_something_more(dialog):
    both = talk(dialog, "Open the sunroof", "Yes, and turn off the radio")
    assert (both["reason"], both["car"]["windows"]["sunroof"], both["car"]["playing"]) == ("two_commands", 100, False)
    only_the_new_one = talk(dialog, "Open the window", "No, turn off the radio")
    assert (only_the_new_one["action"], only_the_new_one["car"]["windows"]["driver"]) == ("run", 0)


@pytest.mark.parametrize("said, reply, changed", [
    ("Open all the windows except the broken one, no, the light", "How should the light be?", {}),
    ("Turn on the light and set the temperature to 22, no, 23",
     "Okay, I'll turn on the cabin light.\nShall I set the temperature to 23 degrees?", {"light"}),
    ("Open all the windows but not the dirty one, no, only the sunroof",
     "I do nothing. That was not a command, or I cannot do it.", {}),
    ("Turn on the light at 8 and hang up", "There is no call right now.\nI cannot plan anything, I can only do it right now. "
     "Shall I turn on the cabin light?", {}),
    ("Turn on the light and play music, no, wait", "Okay, then I do nothing.", {}),
    ("Turn on the light. No, wait", "Okay, then I do nothing.", {}),
    ("Turn on the light, no", "Okay, then I do nothing.", {}),
])
def test_a_change_of_mind_in_the_same_sentence(dialog, said, reply, changed):
    before = dialog.start()
    answer = dialog.say(said)
    assert answer["reply"] == reply
    assert {name for name, value in answer["car"].items() if value != before[name]} == set(changed)


def test_an_answer_about_something_else(dialog):
    assert talk(dialog, "Change the temperature", "The boot")["reply"] == "How warm should it be?"


def test_a_question_without_anything_to_say_yes_to(dialog):
    asked = dialog.act(Turn("The window", "the window", Verdict("ask", "unsure", "set_window", {})))
    assert (asked.verdict.reason, dialog.words(asked)[0]) == ("missing", "Open or close the window?")


def test_a_yes_that_changes_something(dialog):
    """The car opens the window once and only a little, not first the whole window."""
    answer = talk(dialog, "Open the window", "Yes, but only a bit")
    assert (answer["reply"], answer["car"]["windows"]["driver"]) == ("Okay, I'll open the driver's window a little.", 10)


def test_a_new_command_ends_the_question(dialog):
    assert talk(dialog, "Navigiere mich", "Mach das Licht an")["car"]["light"]["driver"] > 0
    assert dialog.say("Ja")["reason"] == "small_talk" and not dialog.car.destination


@pytest.mark.parametrize("first, again, reason, alarms", [
    ("Don't wake me up at nine", "I said don't wake me up at nine", "said_no", []),
    ("Can you wake me up at nine tomorrow?", "How can I wake up at nine?", "question", []),
    ("How can I wake up at nine?", "How can I wake up at nine?", "question", []),
    ("How can I wake up at nine?", "Wake me up at nine", "said_yes", ["at nine"]),
    ("How can I wake up at nine?", "Would you wake me up at nine?", "said_yes", ["at nine"]),
])
def test_only_a_command_is_a_yes(first, again, reason, alarms):
    """The same call once more is a yes. But not if the driver refuses it again, or asks again how it works."""
    dialog = Dialog(TableModel(dict.fromkeys((
        "don't wake me up at nine", "i said don't wake me up at nine", "how can i wake up at nine", "wake me up at nine",
        "would you wake me up at nine"), act("set_alarm", when="at nine"))))
    dialog.say(first)
    assert (dialog.say(again)["reason"], dialog.car.alarms) == (reason, alarms)


def test_the_missing_part(dialog):
    question = dialog.say("Navigiere mich")
    assert (question["reason"], question["buttons"]) == ("missing", ())         # "yes" is no answer to "where?"
    done = dialog.say("nach München")
    assert (done["heard"], done["car"]["destination"]) == ("navigiere mich nach münchen", "München")
    number = talk(dialog, "Change the temperature", "22")
    assert (number["reason"], number["buttons"], number["car"]["temperature"]["driver"]) == ("answered", (), 22)


def test_a_value_that_does_not_work_can_be_corrected(dialog):
    wrong = dialog.say("Set the temperature to 30 degrees")
    assert (wrong["action"], wrong["reason"], wrong["car"]["temperature"]["driver"]) == ("refuse", "out_of_range", 21)
    assert dialog.say("25")["car"]["temperature"]["driver"] == 25 and not dialog.questions


def test_the_second_try_only_asks(dialog):
    question = dialog.say("Play Coldplay")
    assert (question["reason"], question["reply"], question["car"]["media"]) == ("second_try", "Shall I play Coldplay?", "radio")
    assert json.loads(question["second"]) == SECOND_TRIES["play coldplay"]
    assert dialog.say("yes")["car"]["media"] == "Coldplay"


def test_one_question_at_a_time(dialog):
    first = dialog.say("Open the front and the rear windows")
    assert (first["reply"], first["note"]) == ("Shall I open the front windows?", "After that I will go on with the rest.")
    second = dialog.say("yes")
    assert second["reply"].splitlines() == ["Okay, I'll open the front windows.", "Shall I open the rear windows?"]
    assert second["buttons"] == ("Yes", "No") and not second["note"]
    windows = dialog.say("no")["car"]["windows"]
    assert [name for name, value in windows.items() if value] == ["driver", "passenger"]


def test_only_a_command_waits_for_the_question_about_the_same_thing(dialog):
    asks = dialog.say("Open the sunroof and close it again")
    assert (asks["reply"], dialog.say("yes")["car"]["windows"]["sunroof"]) == ("Shall I open the sunroof?", 0)
    both = dialog.say("Open the window and open the window to 200 percent")
    assert both["reply"].splitlines() == ["That only works from 0 to 100.", "Shall I open the driver's window?"]


@pytest.mark.parametrize("forget", [Dialog.start, lambda dialog: dialog.set_car(reset=True)], ids=["reload", "start again"])
def test_a_new_page_forgets_the_question(dialog, forget):
    dialog.say("Open the sunroof")
    forget(dialog)
    assert dialog.say("yes")["reply"].startswith("I did not ask anything")


def test_a_correction_after_the_car_has_acted(dialog):
    talk(dialog, "Navigate to the airport", "No, to the station")
    assert dialog.car.destination == "airport"                                  # the car asks first
    assert dialog.say("yes")["car"]["destination"] == "station"
    assert talk(dialog, "Wake me up at seven", "No, at eight")["car"]["alarms"] == ["at seven"]
    assert dialog.say("yes")["car"]["alarms"] == ["at eight"]                   # the wrong one is gone
    assert talk(dialog, "Wake me up at seven", "No")["reply"] == "Sorry. What should I do instead?"


def test_a_moved_alarm_takes_the_place_of_the_old_one(dialog):
    talk(dialog, "Wake me up at seven", "Turn on the light", "Set the alarm to eight instead")
    assert dialog.car.alarms == ["eight"]
    assert talk(dialog, "Wake me up at seven")["car"]["alarms"] == ["eight", "at seven"]             # this one is new


def test_only_there(dialog):
    """"Only in the back" ends it in the front. Where nothing is on, it is something else."""
    lights = talk(dialog, "Turn on the light", "Only in the back")["car"]["light"]
    assert lights == {"driver": 0, "passenger": 0, "rear": 50}
    assert talk(dialog, "Is the light on?", "Only in the back")["action"] == "refuse"


def test_short_words_about_what_the_car_has_just_done(dialog):
    seats = talk(dialog, "Turn on the seat heating", "Turn both off")["car"]["seat_heating"]
    assert set(seats.values()) == {0}
    question = talk(dialog, "Turn on the seat heating", "That's too hot")
    assert question["reply"] == "Shall I turn down the seat heating for the driver?"
    assert talk(dialog, "Turn on the seat heating", "Too hot in here")["reply"] == "Shall I turn down the temperature?"
    volume = dialog.car.volume
    assert talk(dialog, "Louder", "Too much")["car"]["volume"] == volume


def test_a_complaint_is_an_answer(dialog):
    """It agrees with the question of the car, and a word alone can be the missing part."""
    warmer = talk(dialog, "I'm cold", "It's not warm enough")
    assert (warmer["reason"], warmer["car"]["temperature"]["driver"]) == ("said_yes", 22)
    assert talk(dialog, "Change the temperature", "Warm")["car"]["temperature"]["driver"] == 23
    dialog.set_car(reset=True)
    assert talk(dialog, "Zu laut", "Nicht so laut")["reason"] == "said_yes"     # this "nicht" is no "no"


def test_the_same_reply_once_more(dialog):
    again = talk(dialog, "Open the sunroof", "What?")
    assert (again["reply"], again["buttons"]) == ("Shall I open the sunroof?", ("Yes", "No"))
    assert talk(dialog, "yes", "Say that again")["reply"] == "Okay, I'll open the sunroof."
    for new_page in (dialog.start, lambda: dialog.set_car(reset=True)):
        new_page()
        assert dialog.say("Say that again")["reply"].startswith("I do nothing")                         # nothing said yet


def test_a_question_about_the_page_is_no_answer(dialog):
    both = talk(dialog, "Wake me up", "Darf ich das Schiebedach öffnen? Und ist das Licht an?")
    assert both["reply"].splitlines() == ["Das Innenlicht ist aus.", "Soll ich das Fenster öffnen oder schließen?"]


# --- the rules of the car -------------------------------------------------------------------------------

def test_both_readers_find_the_same_command(dialog):
    """The model is not sure enough, but the keyword rules read exactly the same. So the car does it without a question."""
    answer = dialog.say("Open the passenger's window")
    assert (answer["action"], answer["reason"], answer["car"]["windows"]["passenger"]) == ("run", "both", 100)


# --- one step back, and what does not change anything ----------------------------------------------------

def test_undo_goes_back_step_by_step(dialog):
    talk(dialog, "Turn on the light", "Play some jazz", "Make it warmer")
    dialog.set_car(speed=30)
    light_on = dialog.say("Undo that")
    assert (light_on["reason"], light_on["car"]["temperature"]["driver"], light_on["car"]["media"]) == ("undone", 21, "jazz")
    assert dialog.say("undo")["car"]["media"] == "radio"
    before = dialog.say("Undo")["car"]
    assert (before["light"]["driver"], before["speed"]) == (0, 30)              # the controls of the page stay as they are
    assert dialog.say("Undo that")["reason"] == "not_undone"


def test_undo_everything(dialog):
    before = dialog.start()
    assert talk(dialog, "Turn on the light", "Play some jazz", "Make it warmer", "Undo everything")["car"] == before
    assert dialog.say("Undo that")["reason"] == "not_undone"


def test_undo_also_brings_back_what_was_deleted(dialog):
    talk(dialog, "Wake me up at seven", "Wake me up at eight", "Delete all alarms")
    assert dialog.car.alarms == []
    assert dialog.say("Undo")["car"]["alarms"] == ["at seven", "at eight"]


def test_a_question_or_small_talk_is_no_step_to_undo(dialog):
    talk(dialog, "Turn on the light", "Is the light on?", "Thanks")
    assert dialog.say("Undo that")["car"]["light"]["driver"] == 0


def test_a_question_about_a_command_is_no_step_to_undo(dialog):
    """"Did you close the window?" gets the answer "It is like that already", but the car has done nothing."""
    talk(dialog, "Turn on the light", "Did you close the window?")
    assert dialog.say("Undo that")["car"]["light"]["driver"] == 0


def test_undo_after_an_offer(dialog):
    """The car offers something, or asks what it should do instead: only then there is still something to undo."""
    kept = talk(dialog, "Turn on the light", "Open the sunroof", "No, the window", "Undo that")
    assert (kept["reason"], kept["car"]["light"]["driver"]) == ("said_no", 50)
    undone = talk(dialog, "Turn on the light", "No", "Undo that")
    assert (undone["reason"], undone["car"]["light"]["driver"]) == ("undone", 50)


def test_a_command_that_changes_nothing_is_a_step_to_undo(dialog):
    """Otherwise the driver would lose the alarm: "Undo that" is about the command before."""
    kept = talk(dialog, "Wake me up at seven", "Close the window", "Undo that")
    assert (kept["reason"], kept["car"]["alarms"], dialog.say("Undo that")["car"]["alarms"]) == ("undone", ["at seven"], [])


def test_undo_after_a_question_only_ends_the_question(dialog):
    no = talk(dialog, "Turn on the light", "Open the sunroof", "Undo")
    assert (no["reason"], no["car"]["light"]["driver"] > 0) == ("said_no", True)
    assert dialog.say("Undo")["car"]["light"]["driver"] == 0


def test_the_car_forgets_what_it_cannot_undo_any_more(dialog):
    dialog.say("Turn on the light")
    dialog.set_car(reset=True)
    assert dialog.say("Undo that")["reason"] == "not_undone"
    assert dialog.say("Turn it off")["reply"].startswith("I do nothing")        # and it does not know any more what "it" was


def test_the_end_of_a_call_and_of_the_navigation(dialog):
    assert dialog.say("Hang up")["reply"] == "There is no call right now."
    ended = talk(dialog, "Call Peter", "Navigate to the airport", "Hang up")
    assert (ended["reason"], ended["car"]["call"], ended["car"]["destination"]) == ("call_ended", "", "airport")
    assert dialog.say("Stop the navigation")["car"]["destination"] == ""
    assert talk(dialog, "Call Peter", "Stop")["car"]["call"] == ""              # "stop" is about what the car has just done
    assert talk(dialog, "Turn on the light", "Stop")["reply"] == "Sorry. What should I do instead?"


def test_the_car_says_if_nothing_changes(dialog):
    closed = dialog.say("Close the window")
    assert (closed["action"], closed["reason"]) == ("tell", "already")
    assert closed["reply"] == "It is like that already: The driver's window is closed."
    assert dialog.say("Turn the fan up by 50 percent")["reason"] == "ok"         # these are no levels
    limit = dialog.say("Make it 10 degrees warmer")
    assert (limit["action"], limit["reason"], limit["car"]["temperature"]["driver"]) == ("run", "limit", 28)
    assert dialog.say("Make it warmer")["reply"] == "That is the limit: It is 28 degrees inside."


def test_the_rules_of_the_car_also_count_after_a_yes(dialog):
    dialog.say("Open the boot")
    dialog.set_car(speed=50)
    answer = dialog.say("yes")
    assert (answer["reason"], answer["car"]["trunk"]) == ("driving", False)
    dialog.say("Open the rear window")
    dialog.set_car(child_lock=True)
    answer = dialog.say("yes")
    assert (answer["reason"], answer["car"]["windows"]["rear_left"]) == ("child_lock", 0)


def test_the_controls_of_the_page(dialog):
    assert [dialog.set_car(speed=speed)["speed"] for speed in (50, "60", 999, -3)] == [50, 60, 200, 0]
    dialog.set_car(speed=30)
    assert [dialog.set_car(speed=speed)["speed"] for speed in ("fast", None, [1], float("inf"), float("nan"))] == [30] * 5
    assert dialog.set_car(child_lock=True)["child_lock"]
    assert dialog.set_car(speed=0)["child_lock"]                                # not mentioned: it stays as it was
    assert not dialog.set_car(child_lock=False)["child_lock"]
    dialog.set_car(speed=80, child_lock=True)
    new = dialog.set_car(reset=True)
    assert (new["speed"], new["child_lock"], new["media"]) == (0, False, "radio")


# --- deleting -------------------------------------------------------------------------------------------

def test_the_right_alarm_is_deleted(dialog):
    assert dialog.say("Delete the alarm")["reason"] == "nothing_there"
    talk(dialog, "Wake me up at seven", "Wake me up at eight")
    assert dialog.say("Delete the alarm at seven")["car"]["alarms"] == ["at eight"]
    dialog.say("Wake me up at seven")
    question = dialog.say("Delete the alarm")
    assert (question["reason"], question["car"]["alarms"]) == ("several", ["at eight", "at seven"])
    assert dialog.say("no")["car"]["alarms"] == ["at eight", "at seven"]
    assert dialog.say("Delete all alarms")["car"]["alarms"] == []               # "all" was said, so no question


@pytest.mark.parametrize("answer, reason, alarms", [
    ("Only the one at seven", "said_yes", ["at eight"]), ("Yes, the first one", "said_yes", ["at eight"]),
    ("Yes, delete those", "said_yes", []), ("All alarms", "said_yes", []), ("Yes, and turn on the light", "two_commands", []),
    ("Yes, but keep the one at eight", "exception", BOTH), ("No, keep them", "said_no", BOTH), ("One of them", "several", BOTH),
    ("All but the one at seven", "exception", BOTH), ("All of them except eight", "exception", BOTH),
    ("Yes, the nice one", "several", BOTH), ("Which ones?", "two_commands", BOTH), ("Turn on the light", "ok", BOTH),
])
def test_all_of_them_or_only_one(dialog, answer, reason, alarms):
    """After "Shall I delete all of them?" nothing is deleted that the driver did not mean."""
    talk(dialog, "Wake me up at seven", "Wake me up at eight", "Delete the alarm")
    assert (dialog.say(answer)["reason"], dialog.car.alarms) == (reason, alarms)


def test_the_car_names_the_entry_before_it_deletes_another_one(dialog):
    dialog.car.events = ["meeting with tom"]
    question = dialog.say("Cancel the meeting with Anna")
    assert (question["reason"], question["reply"]) == ("left_out", "Shall I delete from the calendar: meeting with tom?")
    assert question["car"]["events"] == ["meeting with tom"]
    dialog.set_car(reset=True)
    dialog.car.events = ["meeting with tom", "meeting with anna"]
    assert dialog.say("Cancel the meeting with Anna")["car"]["events"] == ["meeting with tom"]
    dialog.car.events = ["meeting with tom", "meeting with anna", "dentist"]
    assert dialog.say("Cancel the meeting")["reason"] == "several"
    assert dialog.say("yes")["car"]["events"] == ["dentist"]


# --- everything else ------------------------------------------------------------------------------------

def test_words_come_back_as_they_were_written(dialog):
    talk(dialog, "Navigiere mich", "nach München")
    assert dialog.start()["destination"] == "München"
    assert dialog.car.destination == "münchen"                                  # the model reads small letters


def test_small_talk_and_questions_about_the_page_do_not_need_the_model(dialog):
    assert talk(dialog, "Open the sunroof", "yes", "Danke!")["reply"] == "Gern geschehen."
    dialog.reader.model.asked.clear()
    help_ = dialog.say("What can you do?")
    assert (help_["action"], help_["reason"], help_["ms"]) == ("tell", "small_talk", 0)
    assert help_["note"].startswith("I can do: climate")
    assert dialog.say("Is the light on?")["reason"] == "looked"
    assert not dialog.reader.model.asked and not dialog.say("Thanks")["note"]


def test_the_words_of_the_driver_if_the_model_does_not_know_the_whole_command(dialog):
    """The code makes "make the light blue" out of it. The table does not have this sentence, but it has the short one."""
    assert talk(dialog, "Turn on the light", "Make it blue")["car"]["light_color"] == "blue"


def test_what_the_car_does_not_have_is_no_answer(dialog):
    missing = dialog.say("Are the headlights on?")
    assert (missing["action"], missing["reply"]) == ("refuse", "This simulated car does not have that.")


def test_small_talk_does_not_end_the_question(dialog):
    asks = talk(dialog, "Open the sunroof", "Hello")
    assert asks["reply"].splitlines() == ["Hello! What can I do for you?", "Shall I open the sunroof?"]
    assert (asks["action"], asks["buttons"], asks["note"], asks["answer"]) == ("ask", ("Yes", "No"), "", '{"decline": true}')
    assert dialog.say("yes")["car"]["windows"]["sunroof"] == 100


def test_the_same_sentence_always_gets_the_same_answer(dialog):
    """With the stored beginning of the last prompt, the confidence would depend a little on the sentence before."""
    talk(dialog, "Play Coldplay", "Open the front and the rear windows", "Navigiere mich", "nach München")
    assert dialog.reader.model.asked and not any(stored for _, _, stored in dialog.reader.model.asked)


def test_long_and_empty_sentences(dialog):
    assert dialog.say("?!")["error"] == dialog.say("")["error"] == dialog.say("👍")["error"] == "I cannot read any words in this."
    dialog.say("no way " * 100)
    dialog.say("open " * 100)
    assert len(dialog.reader.model.asked[-1][0]) <= LONGEST
    assert talk(dialog, "Open the sunroof", "...")["error"]
    assert dialog.say("yes")["car"]["windows"]["sunroof"] == 100                # it still waits for the yes


@pytest.mark.parametrize("words", [
    "open ", "open it a bit more ", "and in the back ", "please turn it up again ", "mach es bitte wieder zu ", "no, not ",
    "nein, ", "at 8 ", "20 percent ", "in the back on the left ", "except the ", "the light and the music ", "ja und ", "ok ",
])
def test_no_sentence_takes_long(dialog, words):
    """A search for a pattern can take very long if a sentence repeats the same words. No sentence may block the page."""
    talk(dialog, "Turn on the light")
    start = perf_counter()
    for end in ("", "banana"):
        dialog.say((words * 40)[:LONGEST - 8] + end)
        dialog.say("Open the sunroof")
        dialog.say((words * 40)[:LONGEST - 8] + end)
    assert perf_counter() - start < 5


def test_without_a_model_the_examples_work_in_every_order():
    """Two examples one after the other, with everything that somebody can click or write between them."""
    examples = [e for group in json.loads(EXAMPLES.read_text(encoding="utf-8")).values() for e in group]
    dialog = Dialog(None)
    for first, answer, second in product(examples, ("Yes", "Nein", "No, at 8", "22", "And something else"), examples):
        dialog.set_car(reset=True)
        for sentence in (first, answer, second):
            found = dialog.say(sentence)
            assert found.get("reply") or found["error"].startswith("The model is not running")
        assert found.get("reply"), (first, answer, second)
    dialog.set_car(reset=True)
    assert talk(dialog, "Navigiere mich", "Where is the moon")["error"].startswith("The model is not running")
