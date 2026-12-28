"""Two commands in one sentence, and what a sentence leaves out."""

import pytest

from car_llm.commands import (
    by_how_much,
    change_of_mind,
    complete,
    exception,
    find_command,
    goes_on,
    how_much,
    names_nothing,
    place_last,
    two_commands,
    wants_more,
    whole_command,
    with_noun,
    with_thing,
)


@pytest.mark.parametrize("said, parts", [
    ("Close the window and turn off the radio", ["Close the window", "turn off the radio"]),
    ("Mach das Licht und die Musik aus", ["Mach das Licht aus", "Mach die Musik aus"]),
    ("Turn off the radio and the light", ["Turn off the radio", "Turn off the light"]),
    ("Turn the light and the radio off please", ["Turn the light off", "Turn the radio off"]),
    ("Schalte die Sitzheizung ein und das Licht aus", ["Schalte die Sitzheizung ein", "Schalte das Licht aus"]),
    ("Licht und Radio an", ["Licht an", "Radio an"]),
    ("Make it warmer and brighter", ["Make it warmer", "Make it brighter"]),
    ("Open the front and the rear windows", ["Open the front windows", "Open the rear windows"]),
    ("Mach die Fenster vorne und hinten auf", ["Mach die Fenster vorne auf", "Mach die Fenster hinten auf"]),
    ("Set the driver and passenger temperature to 22", ["Set the driver temperature to 22", "Set passenger temperature to 22"]),
    ("Turn on the light, open the window and play some music", ["Turn on the light", "open the window", "play some music"]),
    ("Is the light and the radio off?", ["Is the light off", "Is the radio off"]),
    ("Close both the window and the sunroof", ["Close the window", "Close the sunroof"]),
    ("Hallo, mach das Licht an", ["mach das Licht an"]), ("Good morning, open the window", ["open the window"]),
    ("Great, and the music", ["and the music"]), ("Super! Und jetzt das Radio an", ["das Radio an"]),
    ("Yes, next", ["next"]), ("Ja, und das Licht aus", ["das Licht aus"]), ("Yes we can", ["Yes we can"]),
    ("What time is it and how far can I drive", ["What time is it", "how far can I drive"]),
    ("Tell me the range and the battery", ["Tell me the range", "Tell me the battery"]),
    ("Erinnere mich um 8 an Anna und mach das Licht an", ["Erinnere mich um 8 an Anna", "mach das Licht an"]),
    ("Licht aus Musik an", ["Licht aus", "Musik an"]),
    ("Increase the volume, the temperature and the fan", ["Increase the volume", "Increase the temperature", "Increase the fan"]),
    ("Erhöhe bitte die Lautstärke und die Temperatur hinten",
     ["Erhöhe bitte die Lautstärke", "Erhöhe bitte die Temperatur hinten"]),
    ("I want the light and the radio on", ["I want the light on", "I want the radio on"]),
    ("Ich will das Licht und das Radio an haben", ["Ich will das Licht an haben", "Ich will das Radio an haben"]),
    ("Fahr die Fenster und das Dach hoch", ["Fahr die Fenster hoch", "Fahr das Dach hoch"]),
    ("Roll up the windows and the sunroof", ["Roll up the windows", "Roll up the sunroof"]),
    ("Get the light and the radio off", ["the light off", "the radio off"]),
    ("Mehr Licht und Musik", ["Mehr Licht", "Mehr Musik"]),
    ("Warum sind das Licht und die Musik an", ["Warum sind das Licht an", "Warum sind die Musik an"]),
    ("Close everything", ["close all windows", "close the sunroof", "close the boot"]),
    ("Mach alles auf", ["open all windows", "open the sunroof", "open the boot"]),
    ("Musik aus, dann Anna anrufen, dann nach Berlin navigieren", ["Musik aus", "Anna anrufen", "nach Berlin navigieren"]),
    ("First close the window then turn on the AC", ["close the window", "turn on the AC"]),
    ("Erst Licht an, danach Fenster auf", ["Licht an", "Fenster auf"]),
    ("Turn on the seat heating for me and the passenger",
     ["Turn on the seat heating for the driver", "Turn on the seat heating for the passenger"]),
    ("Mach die Sitzheizung für mich und den Beifahrer an",
     ["Mach die Sitzheizung beim Fahrer an", "Mach die Sitzheizung beim Beifahrer an"]),
    ("Turn everything off, please", ["turn off the light", "turn off the music", "turn off the seat heating on all seats",
                                     "turn off the climate control"]),
])
def test_a_sentence_with_two_commands(said, parts):
    assert two_commands(said) == parts


@pytest.mark.parametrize("said, second", [
    ("Temperatur auf 22 und beim Beifahrer 24", "Temperatur beim Beifahrer auf 24"),
    ("Set the temperature to 22 in the front and 20 in the back", "Set the temperature to 20 in the back"),
    ("Set the light to 50 percent in the front and 20 in the back", "Set the light to 20 percent in the back"),
    ("Mach das Licht vorne rot und hinten blau", "Mach das Licht hinten blau"),
    ("Mach das Licht vorne rot und hinten aus", "Licht hinten aus"),
    ("Make the light in the front red and off in the back", "light in the back off"),
    ("Turn on the light in the front and red in the back", "light in the back red"),
    ("Licht vorne aus und hinten rot", "Licht hinten rot"), ("Licht vorne an, hinten aus", "Licht hinten aus"),
    ("Light blue in the front, red in the back", "Light red in the back"),
    ("Fenster vorne halb auf und hinten zu", "Fenster hinten zu"),
    ("Fenster vorne auf und hinten nur halb", "Fenster hinten nur halb auf"),
    ("Open the front windows halfway and close the rear ones", "close the rear windows"),
    ("Open the front windows halfway and the rear ones completely", "Open the rear windows completely"),
    ("Open the rear left window and the right one halfway", "Open the rear right window halfway"),
    ("Mach das linke Fenster zu und das rechte auf", "Mach das rechte Fenster auf"),
    ("Mach das linke Fenster auf und mach das rechte zu", "mach das rechte Fenster zu"),
    ("Sitzheizung Fahrer 3 und Beifahrer aus", "Sitzheizung Beifahrer aus"),
    ("Fan in the front on 3 and off in the back", "Fan in the back off"),
    ("Fan 3 in the front and 1 in the back", "Fan 1 in the back"),
    ("Turn off the light and turn the one in the back red", "turn the light in the back red"),
    ("Vorne Fenster auf, hinten zu", "Fenster hinten zu"),
    ("In the back turn off the light and in the front make it red", "make it red in the front"),
])
def test_two_places_with_different_wishes(said, second):
    """Nothing of the first wish may stay in the second one."""
    assert two_commands(said)[1:] == [second]


@pytest.mark.parametrize("sentence, whole", [
    ("In the back turn off the light", "turn off the light in the back"), ("Hinten das Licht aus", "das Licht hinten aus"),
    ("Beim Beifahrer die Sitzheizung an", "die Sitzheizung beim Beifahrer an"), ("Vorne Fenster auf", "Fenster vorne auf"),
    ("The rear windows down", "The rear windows down"), ("In the back", "In the back"), ("Hinten zu", "Hinten zu"),
    ("Hinten mach es aus", "mach es hinten aus"), ("Hinten mach wärmer", "mach wärmer hinten"),
])
def test_a_place_at_the_beginning(sentence, whole):
    assert place_last(sentence) == whole


@pytest.mark.parametrize("said", [
    "Play rock and roll", "Navigate to the Fox and Hound", "Ruf Max und Moritz an", "Remind me to call Anna and close the window",
    "Erinnere mich daran, Milch und Brot zu kaufen", "Lass das Licht und die Musik an", "Mach nicht das Licht und die Musik aus",
    "What is the exchange rate between the dollar and the euro", "Turn on the light", "Hello", "and", "Great",
    "Cool down the car", "Nice weather today", "Alles zurücksetzen", "When we arrive, turn on the light and open the window",
    "Play the red album and the blue one", "Leave the light and the radio on", "Navigate to the museum of light and sound art",
    "Remind me to turn off the light and the radio", "Do not increase the volume and the temperature",
    "Tell me the range and a joke", "Turn on the light and louder", "Remind me to call Anna and turn on the light",
    "Light on or radio on", "Licht an oder Fenster auf", "Play Then I Kissed Her", "If it rains then close the window",
    "Remind me to call Anna then buy milk",
])
def test_the_sentence_stays_whole(said):
    assert two_commands(said) == [said]


@pytest.mark.parametrize("said, thing, whole", [
    ("Turn it off again", "the light", "Turn the light off again"),
    ("Wieder zu", "das Fenster hinten links", "das Fenster hinten links Wieder zu"),
    ("Mach es wieder zu", "das Fahrerfenster", "Mach das Fahrerfenster wieder zu"),
    ("Even higher", "the seat heating", "the seat heating Even higher"),
    ("Turn off", "the radio", "Turn the radio off"), ("Close", "the sunroof", "Close the sunroof"),
    ("Close them all", "all windows", "Close all windows"), ("Alle wieder zu", "alle Fenster", "alle Fenster wieder zu"),
    ("Wieder zumachen", "das Fahrerfenster", "das Fahrerfenster Wieder zumachen"),
    ("Ausschalten", "das Licht", "das Licht Ausschalten"), ("Cancel that", "the alarm", "Cancel the alarm"),
    ("Nur ein bisschen", "das Fahrerfenster", "das Fahrerfenster Nur ein bisschen"), ("Half", "the sunroof", "the sunroof Half"),
    ("A bit less", "the volume", "the volume A bit less"), ("Rot bitte", "das Licht", "das Licht Rot bitte"),
    ("Make it blue", "the light", "Make the light blue"), ("No, turn it on", "the light", "turn the light on"),
    ("Just a crack", "the driver's window", "the driver's window Just a crack"), ("Voll", "die Lüftung", "die Lüftung Voll"),
    ("Max", "the seat heating", "the seat heating Max"), ("Full power", "the fan", "the fan Full power"),
])
def test_it_is_the_thing_from_before(said, thing, whole):
    assert with_thing(said, thing) == whole


@pytest.mark.parametrize("said, thing", [
    ("Make it warmer", "the light"), ("Turn it up", "the driver's window"), ("Close it", "the light"),
    ("It is open", "the sunroof"), ("Turn on the radio", "the light"), ("Tell me a joke", "the light"), ("Zumachen", "das Licht"),
    ("50", "the boot"), ("That is open", "the sunroof"), ("Weiter", "das Fahrerfenster"), ("Blue", "the radio"),
])
def test_other_sentences_do_not_need_the_thing(said, thing):
    assert with_thing(said, thing) == said


@pytest.mark.parametrize("said, more", [
    ("A bit more", True), ("Noch mehr!", True), ("Noch ein bisschen, bitte", True), ("Even more", True), ("Again", True),
    ("Noch weiter auf", True), ("Und noch mal", True), ("Do that again please", True), ("Weiter auf", True), ("A lot more", True),
    ("Weiter", False), ("A bit", False), ("Louder", False), ("More jazz", False), ("Noch eine Pizza", False), ("", False),
])
def test_the_same_once_more(said, more):
    assert wants_more(said) is more


@pytest.mark.parametrize("said, much", [
    ("A bit", "more"), ("Ein bisschen", "more"), ("Etwas, bitte", "more"), ("A lot more", "more"), ("Much", "more"),
    ("Only a bit", "only"), ("Nur ein wenig", "only"), ("And just a tiny bit please", "only"),
    ("A bit louder", ""), ("A bit less", ""), ("Ein bisschen Musik", ""), ("Only the driver", ""), ("Not much", ""), ("", ""),
])
def test_how_much_without_a_direction(said, much):
    assert how_much(said) == much


@pytest.mark.parametrize("text, number", [
    ("by two degrees", 2), ("um 10 prozent", 10), ("um 2.5 grad bitte", 2.5), ("only by 3", 3), ("und um 20", 20),
    ("um 7 uhr", None), ("two degrees", None), ("by bus", None), ("um 7 oder 8", None), ("by", None), ("", None),
])
def test_by_how_much(text, number):
    assert by_how_much(text) == number


@pytest.mark.parametrize("said, before, whole", [
    ("And in the back too", "Turn on the light", "Turn on the light in the back"),
    ("Hinten bitte auch", "Mach die Sitzheizung an", "Mach die Sitzheizung hinten an"),
    ("For the passenger", "Make it warmer for the driver.", "Make it warmer for the passenger"),
    ("Und hinten auf 20", "Stell die Temperatur auf 22 Grad", "Stell die Temperatur hinten auf 20"),
    ("And in the front to 20", "Set the fan in the back to 3", "Set the fan in the front to 20"),
    ("The right one too", "Open the rear left window", "Open the rear right window"),
    ("And the radio", "Turn on the light", "Turn on the radio"), ("Das Radio auch", "Mach das Licht aus", "Mach Das Radio aus"),
    ("And the boot?", "Is the light on?", "Is the boot on"),
    ("Beim Beifahrer 24", "Stell die Temperatur auf 22", "Stell die Temperatur beim Beifahrer auf 24"),
    ("Off in the back", "Turn on the light", "light in the back Off"), ("Hinten 3", "Mach die Lüftung an", "Lüftung hinten 3"),
    ("And in the back off", "Turn on the light", "light in the back off"),
    ("Hinten zu", "Fenster vorne halb auf", "Fenster hinten zu"),
    ("Close the rear ones", "Open the front windows", "Close the rear windows"),
    ("Mach das rechte zu", "Mach das linke Fenster auf", "Mach das rechte Fenster zu"),
    ("On the right", "Open the window on the left or on the right", "Open the window on the right"),
    ("And on the right", "Turn on the light", "Turn on the light on the right"),
    ("And on the right", "Turn on the light in the back", "Turn on the light on the right"),
    ("Blue in the back", "Set the light to 50 percent in the front", "light in the back Blue"),
])
def test_a_part_goes_on_with_the_command_before(said, before, whole):
    assert goes_on(said, before) == whole


@pytest.mark.parametrize("said", ["And turn on the radio", "The radio", "And Peter", "Me too", "Louder please",
                                  "Back to the start", "And what time is it?", "On the right side of the street"])
def test_these_sentences_do_not_go_on(said):
    assert goes_on(said, "Turn on the light") == said


def test_only_words_of_the_sentence_itself_need_a_noun():
    assert with_noun("the red one", "Open the window") == "the red one"
    assert with_noun("Close the rear door", "Open the front windows") == "Close the rear door"


@pytest.mark.parametrize("said, command, but", [
    ("Open all windows except the driver's", "Open all windows", "the driver's"),
    ("Close all windows except mine", "Close all windows", "my window"),
    ("Mach die Fenster vorne auf, aber hinten nicht", "Mach die Fenster vorne auf", "hinten "),
    ("Open all windows", "Open all windows", ""),
])
def test_an_exception(said, command, but):
    assert exception(said) == (command, but)


@pytest.mark.parametrize("said, command, rest", [
    ("Set it to 22, no, 23", "Set it to 22", "23"), ("Wake me up at 7, sorry, at 8", "Wake me up at 7", "at 8"),
    ("Fahr nach Ulm, nein, nach Bonn", "Fahr nach Ulm", "nach Bonn"), ("Set it to 22 no 23", "Set it to 22 no 23", ""),
    ("No, Peter", "No, Peter", ""), ("Open the window. No, wait", "Open the window", "No, wait"),
    ("Call Dr. No", "Call Dr. No", ""), ("Spiel Nein Mann", "Spiel Nein Mann", ""),
    ("Navigate to Bonn, actually", "Navigate to Bonn, actually", ""),
])
def test_a_change_of_mind_in_one_sentence(said, command, rest):
    assert change_of_mind(said) == (command, rest)


def test_the_command_behind_something_else():
    assert find_command("When we arrive, turn on the light") == "turn on the light"
    assert find_command("When we arrive") == "When we arrive"


def test_words_that_fit_to_every_thing():
    assert all(map(names_nothing, ("Close it a bit", "20 percent further", "Wieder zu")))
    assert not any(map(names_nothing, ("Close the boot", "Banana", "")))


def test_a_number_alone_needs_a_thing_that_takes_one():
    assert with_thing("23", "the temperature", takes_number=True) == "the temperature 23"
    assert with_thing("Auf 20 Prozent bitte", "den Ton", takes_number=True) == "den Ton Auf 20 Prozent bitte"
    assert with_thing("Track 20", "the volume", takes_number=True) == "Track 20"


def test_what_is_complete():
    assert all(map(complete, ("Open the window", "Licht aus", "Can you call Anna", "Wie spät ist es", "Bitte mach das Licht an")))
    assert not any(map(complete, ("The window", "Peter", "To Munich", "Higher", "Um 7")))


def test_another_song():
    said = ("Another one", "Not this song", "Something else", "Was anderes!", "Ein anderes Lied", "Nicht das Lied", "Other music")
    assert {whole_command(s, music=True) for s in said} == {"Next song"}
    assert whole_command("Something else", music=False) == "Something else"
    assert whole_command("Another day", music=True) == "Another day"


@pytest.mark.parametrize("said, whole", [
    ("Open the window two thirds", "Open the window 66 percent"), ("Fenster zu einem Drittel auf", "Fenster zu 33 Prozent auf"),
    ("Dim the light to a quarter", "Dim the light to 25 percent"),
    ("Wake me up at a quarter past eight", "Wake me up at a quarter past eight"),
    ("Fenster zu zwei Dritteln öffnen", "Fenster zu 66 Prozent öffnen"), ("Set a third alarm for 9", "Set a third alarm for 9"),
    ("Halfway is enough", "Halfway"), ("50 Prozent reicht", "50 Prozent"), ("The money is enough", "The money is enough"),
    ("Fahr mich bitte heim", "Fahr mich bitte nach Hause"), ("Home", "Navigate home"), ("Heim", "Nach Hause"),
])
def test_words_that_the_model_does_not_know(said, whole):
    """Parts, "is enough" and "heim". But "a quarter past eight" is a time."""
    assert whole_command(said, music=False) == whole


def test_play_alone_is_no_title():
    said = ("Play", "Spiel!", "Play Queen", "Zurück", "Next", "Next one")
    assert [whole_command(s, music=True) for s in said] == ["Play music", "Spiel Musik", "Play Queen", "Vorheriges Lied",
                                                             "Next song", "Next song"]
    assert whole_command("Back", music=False) == "Back"                         # after "Navigate to Ulm" it means something else
