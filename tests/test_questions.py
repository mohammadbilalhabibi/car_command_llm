"""Sentences that ordinary code understands without the model."""

import pytest

from car_llm.facts import KNOWN
from car_llm.questions import asked_about, ends, feels, fine


@pytest.mark.parametrize("text, topic", [
    ("is the light on", "light"), ("ist das licht noch an", "light"), ("what color is the light", "light"),
    ("welche farbe hat das licht", "light"), ("can you tell me how high the fan is", "fan"), ("how high is the fan", "fan"),
    ("auf welcher stufe ist die lüftung", "fan"), ("kannst du mir sagen wie hoch die lüftung ist", "fan"),
    ("läuft die klimaanlage", "climate"), ("is the heating on", "climate"), ("ist die sitzheizung an", "seat_heating"),
    ("ist die heckscheibenheizung an", "defrost"), ("is the boot open", "boot"),
    ("habe ich den kofferraum offen gelassen", "boot"),
    ("is the child lock on", "child_lock"), ("ist die kindersicherung aktiv", "child_lock"), ("is everything closed", "closed"),
    ("ist alles zu", "closed"), ("is the car locked", "locked"), ("did i leave a window open", "windows"),
    ("welche fenster und türen sind offen", "closed"), ("are any doors or windows open", "closed"),
    ("wie weit ist das fenster offen", "windows"), ("did i leave the door open", "doors"), ("how loud is the music", "volume"),
    ("wie laut ist es", "volume"), ("is the radio still playing", "media"), ("what am i listening to", "media"),
    ("welches lied ist das", "media"), ("was läuft gerade", "media"), ("where are we going", "navigation"),
    ("wohin fahren wir", "navigation"), ("what is the destination", "navigation"), ("who are you calling", "phone"),
    ("wen rufst du an", "phone"), ("how warm is it in here", "inside_temperature"),
    ("wie warm ist es hinten", "inside_temperature"), ("what is the temperature", "inside_temperature"),
    ("hey car is the light on", "light"), ("what is the seat heating set to", "seat_heating"),
    ("wie ist die lüftung eingestellt", "fan"), ("worauf steht die sitzheizung", "seat_heating"),
    ("wann sind wir da", "arrival"), ("when will we arrive", "arrival"), ("are we there yet", "arrival"),
    ("wie lange dauert die fahrt noch", "arrival"), ("how long does it take", "arrival"), ("wie weit ist es noch", "arrival"),
    ("how far is it to berlin", "arrival"), ("wie weit ist berlin entfernt", "arrival"), ("what's our eta", "arrival"),
])
def test_questions_about_the_car(text, topic):
    assert asked_about(text) == topic
    assert topic in KNOWN


@pytest.mark.parametrize("text", [
    "turn on the light", "mach das licht an", "is the light in the kitchen on", "ist das licht zu hause an",
    "can you open the boot", "should i turn on the light", "how warm is it outside", "wie warm wird es morgen",
    "how do i open the boot", "what time is it", "who won the world cup", "play some music",
    "where is the nearest gas station", "wo ist die nächste tankstelle", "how far can i drive", "wie weit komme ich noch",
    "wie lange dauert der film", "when do we have a meeting", "what is a seat heating", "",
])
def test_everything_else_goes_to_the_model(text):
    assert (asked_about(text), feels(text)) == (None, None)


@pytest.mark.parametrize("text, function, change", [
    ("i am cold", "set_temperature", "up"), ("mir ist kalt", "set_temperature", "up"),
    ("mir ist immer noch zu warm", "set_temperature", "down"), ("it is getting too hot in here", "set_temperature", "down"),
    ("ich friere", "set_temperature", "up"), ("it is too dark", "set_cabin_light", "on"),
    ("zu dunkel hier", "set_cabin_light", "on"), ("the light is too bright", "set_cabin_light", "down"),
    ("die musik ist zu laut", "set_volume", "down"), ("i can't hear anything", "set_volume", "up"),
    ("die scheibe ist beschlagen", "defrost", "on"), ("the windshield is foggy", "defrost", "on"),
    ("it's stuffy in here", "set_window", "open"), ("is it too cold", "set_temperature", "up"),
    ("aber jetzt ist es zu kalt", "set_temperature", "up"), ("nicht so laut", "set_volume", "down"),
    ("zu laut", "set_volume", "down"), ("weniger kalt", "set_temperature", "up"), ("my back is cold", "set_temperature", "up"),
])
def test_how_the_driver_feels(text, function, change):
    assert feels(text) == (function, {"change": change})


@pytest.mark.parametrize("text, function, change", [
    ("ganz schön warm hier", "set_temperature", "down"), ("a bit loud", "set_volume", "down"), ("laut", "set_volume", "down"),
    ("boah ist das heiß", "set_temperature", "down"), ("pretty dark in here", "set_cabin_light", "on"),
    ("it doesn't have to be so loud", "set_volume", "down"), ("i don't need it so bright", "set_cabin_light", "down"),
    ("not warm enough", "set_temperature", "up"), ("not loud enough", "set_volume", "up"), ("weniger leise", "set_volume", "up"),
    ("frische luft bitte", "set_window", "open"), ("i need some fresh air", "set_window", "open"),
    ("kühle luft", "set_temperature", "down"), ("the fan is too strong", "set_fan", "down"),
    ("die lüftung ist zu schwach", "set_fan", "up"), ("zu laut ist das", "set_volume", "down"),
    ("es muss nicht so laut sein", "set_volume", "down"),
])
def test_a_complaint_without_it_is(text, function, change):
    """The model takes "A bit loud" for "louder", and it is sure."""
    assert feels(text) == (function, {"change": change})


def test_what_is_fine_needs_no_help():
    assert all(map(fine, ("loud enough", "nice and warm", "schön warm hier", "das ist hell genug")))
    assert not any(map(fine, ("not loud enough", "is it warm enough", "warm", "a bit loud", "make it warm", "")))


@pytest.mark.parametrize("text, call", [
    ("my wife is cold", {"change": "up", "zone": "passenger"}), ("the kids are cold", {"change": "up", "zone": "rear"}),
    ("hinten ist es zu kalt", {"change": "up", "zone": "rear"}),
])
def test_who_feels_it(text, call):
    assert feels(text) == ("set_temperature", call)


@pytest.mark.parametrize("text, done, what", [
    ("hang up", None, "call"), ("leg bitte auf", None, "call"), ("anruf beenden", None, "call"),
    ("end the call please", None, "call"), ("navigation aus", None, "destination"),
    ("stop the navigation", None, "destination"), ("ziel löschen", None, "destination"),
    ("stop", "navigate", "destination"), ("cancel", "navigate", "destination"), ("stop", "call_contact", "call"),
    ("stop", "play_media", None), ("stop", None, None), ("stop the music", "navigate", None), ("call anna", None, None),
    ("leg nicht auf", "call_contact", None),
])
def test_the_end_of_a_call_and_of_the_navigation(text, done, what):
    """The model has no function for this."""
    assert ends(text, done) == what


def test_a_driver_who_does_not_like_the_song():
    said = ("i hate this song", "i don't really like the music", "ich mag das lied gar nicht", "die musik nervt",
            "the song is so boring", "das lied gefällt mir überhaupt nicht")
    assert all(feels(text) == ("media_control", {"action": "next"}) for text in said)
    assert not any(map(feels, ("i like this song", "ich mag das lied", "die musik gefällt mir", "i don't like the traffic")))


def test_a_bored_driver_can_have_music():
    assert feels("mir ist langweilig") == feels("i'm so bored") == ("play_media", {"kind": "music"})


@pytest.mark.parametrize("text", [
    "leise", "quiet", "warm bitte", "loud please", "louder", "it is cold outside", "is it cold", "i am hungry", "make it warmer",
    "weniger laut", "ist es draußen zu kalt", "is it too cold outside", "warm enough", "schön warm hier"])
def test_a_wish_is_no_feeling(text):
    assert feels(text) is None
