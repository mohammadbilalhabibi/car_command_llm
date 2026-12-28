"""Yes and no, small talk, and which of the two languages a sentence has."""

import pytest

from car_llm import words
from car_llm.words import ALL_THE_WAY, HOW_MUCH, answer_first, short_answer, small_talk, spelled, spoken, with_umlauts


@pytest.mark.parametrize("sentence, before, language", [
    ("Mach das Fenster auf", "en", "de"), ("Open the window", "de", "en"), ("Lauter", "en", "de"), ("Louder", "de", "en"),
    ("München", "en", "de"), ("Anna", "de", "de"), ("Anna", "en", "en"), ("22", "de", "de"), ("Wie spät ist es?", "en", "de"),
    ("What time is it?", "de", "en"), ("Fenster zu", "en", "de"), ("Play some jazz", "de", "en"),
    ("Navigate to München", "de", "en"), ("Spiel All you need is love", "en", "de"), ("Stop die Musik", "en", "de"),
    ("Stop the music", "de", "en"), ("Radio an", "en", "de"), ("Oh, mir ist kalt", "en", "de"), ("Hi", "de", "de"),
    ("Hi", "en", "en"), ("Ziemlich laut", "en", "de"), ("Leise", "en", "de"), ("Pretty dark", "de", "en"),
    ("Quiet", "de", "en"),
])
def test_language_of_a_sentence(sentence, before, language):
    assert spoken(sentence, before) == language


def test_a_name_with_an_umlaut_does_not_change_the_language():
    assert spoken("Müller", "en", answer=True) == "en"                          # "Who should I call?" - "Müller"
    assert spoken("Müller", "en") == "de"


@pytest.mark.parametrize("text, replies", [
    ("hello", words.HELLO), ("hallo auto", words.HELLO), ("hi car", words.HELLO), ("hi how are you", words.FINE),
    ("thank you very much", words.WELCOME), ("danke das war's", words.WELCOME), ("no thanks", words.WELCOME),
    ("tschüss", words.GOODBYE), ("what can you do", words.WHO), ("bist du ein roboter", words.WHO),
    ("do you speak german", words.LANGUAGES), ("ja", words.NOT_ASKED), ("that's enough", words.ENOUGH),
    ("das reicht danke", words.WELCOME), ("besser", words.ENOUGH), ("auto", None), ("hello open the window", None), ("", None),
    ("thank you so much", words.WELCOME), ("oh hello", words.HELLO), ("reicht", words.ENOUGH),
])
def test_small_talk(text, replies):
    assert small_talk(text) == replies


SUNROOF = f"open the sunroof shall i open the sunroof {ALL_THE_WAY}"
DACH = f"öffne das schiebedach soll ich das schiebedach öffnen {ALL_THE_WAY}"
WARMER = f"it is cold shall i turn up the temperature {HOW_MUCH}"
LEISER = f"zu laut soll ich den ton leiser stellen {HOW_MUCH}"


@pytest.mark.parametrize("answer, asked, yes", [
    ("yes", SUNROOF, True), ("yes please", SUNROOF, True), ("sure thing", SUNROOF, True), ("open it", SUNROOF, True),
    ("the sunroof", SUNROOF, True), ("ja mach mal", DACH, True), ("jawoll", DACH, True), ("ja das schiebedach", DACH, True),
    ("no", SUNROOF, False), ("no thank you", SUNROOF, False), ("not the sunroof", SUNROOF, False), ("no cancel", SUNROOF, False),
    ("nah", SUNROOF, False), ("stop", SUNROOF, False), ("lieber doch nicht", DACH, False), ("warte", DACH, False),
    ("warte mal kurz", DACH, False), ("hang on", SUNROOF, False), ("wait a second", SUNROOF, False),
    ("yes but not now", SUNROOF, False), ("ich weiß es noch nicht", DACH, False), ("that's fine", SUNROOF, True),
    ("or rather not", SUNROOF, False), ("oder doch nicht", DACH, False), ("genug", DACH, False),
    ("yes a bit", WARMER, True), ("just a little bit", WARMER, True), ("yes by a lot", WARMER, True), ("not much", WARMER, False),
    ("ja ein bisschen", LEISER, True), ("nur etwas", LEISER, True), ("ja deutlich leiser", LEISER, True),
    ("nein nicht viel", LEISER, False), ("a bit warmer", WARMER, None), ("ein bisschen lauter", LEISER, None),
    ("yes all the way", SUNROOF, True), ("ja ganz", DACH, True), ("a bit", SUNROOF, None), ("ein bisschen", DACH, None),
    ("yes in five minutes", SUNROOF, None), ("the window", SUNROOF, None), ("das fenster", DACH, None), ("the", SUNROOF, None),
    ("anna", SUNROOF, None), ("", SUNROOF, None),
])
def test_short_answers(answer, asked, yes):
    assert short_answer(answer, asked) is yes


def test_words_that_are_only_sometimes_a_no():
    assert (short_answer("stop", function="media_control"), short_answer("stop", function="set_window")) == (None, False)
    assert short_answer("stop", "shall i stop the music", "media_control") is True
    assert short_answer("yes cancel it", "shall i delete the alarm", "cancel_alarm") is True
    assert short_answer("cancel", "shall i delete the alarm", "cancel_alarm") is False
    assert short_answer("yes cancel it", SUNROOF, "set_window") is False
    assert short_answer("put it in", "shall i add to the calendar dentist", "add_event") is True
    assert short_answer("schreib es nicht auf", "soll ich in den kalender eintragen friseur", "add_event") is None
    assert short_answer("put it in", SUNROOF, "set_window") is None


@pytest.mark.parametrize("text, what", [
    ("undo", words.UNDO), ("undo that", words.UNDO), ("mach das rückgängig", words.UNDO), ("change it back", words.UNDO),
    ("wie vorher", words.UNDO), ("put it back please", words.UNDO), ("cancel that", words.CANCEL),
    ("lösch das wieder", words.CANCEL), ("storniere es bitte", words.CANCEL), ("delete the alarm", None), ("back", None),
])
def test_the_way_back(text, what):
    assert [pattern for pattern in (words.UNDO, words.CANCEL) if pattern.fullmatch(text)] == [what] * bool(what)


@pytest.mark.parametrize("said, written", [
    ("Oeffne das Fenster", "Öffne das Fenster"), ("Mach es waermer", "Mach es wärmer"), ("Mir ist heiss", "Mir ist heiß"),
    ("Schliesse das Dach", "Schließe das Dach"), ("Fahr nach Goettingen", "Fahr nach Goettingen"),
    ("Ruf Mueller an", "Ruf Mueller an"),
    ("Play blues by Aerosmith", "Play blues by Aerosmith"), ("Make it blue", "Make it blue"),
])
def test_german_letters_on_another_keyboard(said, written):
    """Only known words change, names stay as they were written."""
    assert with_umlauts(said) == written


@pytest.mark.parametrize("said, written", [
    ("Thats too loud", "That's too loud"), ("Im cold", "I'm cold"), ("Dont do it", "Don't do it"), ("Im Auto", "Im Auto"),
    ("Open the drivers window", "Open the driver's window"), ("Two drivers", "Two drivers"),
])
def test_a_missing_apostrophe(said, written):
    assert spelled(said) == written


def test_nich_is_nicht():
    """The training data does not have it. Without this, the model turns the volume up after "Nich so laut"."""
    assert spelled("Nich so laut, und mach es nich waermer") == "Nicht so laut, und mach es nicht wärmer"


@pytest.mark.parametrize("said, left", [
    ("Turn on the light, if you don't mind", "Turn on the light"), ("If possible, turn on the light", "turn on the light"),
    ("Mach das Licht an, wenn es dir nichts ausmacht", "Mach das Licht an"), ("Mach es an, wenn's geht", "Mach es an"),
    ("Falls möglich, mach es an", "mach es an"), ("Mach es an, wenn du so nett bist", "Mach es an"),
    ("Turn on the light if you can see the sign", "Turn on the light if you can see the sign"), ("If you like", "If you like"),
    ("Mach das Licht an, wenn es dunkel ist", "Mach das Licht an, wenn es dunkel ist"),
])
def test_an_if_that_is_only_polite(said, left):
    """Without this, the model turns the light off after "wenn es dir nichts ausmacht"."""
    assert spelled(said) == left


@pytest.mark.parametrize("said, written", [
    ("Put the fan in the back on min", "Put the fan in the back on minimum"), ("Lüftung auf min!", "Lüftung auf minimum!"),
    ("Wake me up in 5 min", "Wake me up in 5 min"), ("Turn it off in a min", "Turn it off in a min"),
])
def test_min_is_the_minimum_or_a_minute(said, written):
    assert spelled(said) == written


@pytest.mark.parametrize("text, answer", [
    ("yes please turn on the light", (True, "yes please")), ("nein danke mach das licht an", (False, "nein danke")),
    ("no", (False, "no")), ("north", (None, "")), ("turn on the light", (None, "")), ("please turn on the light", (None, "")),
])
def test_a_yes_or_no_at_the_beginning(text, answer):
    assert answer_first(text) == answer
