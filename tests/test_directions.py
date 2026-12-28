"""More or less, on or off: which directions the words of a sentence allow."""

import pytest

from car_llm.directions import directions


@pytest.mark.parametrize("function, text, ways", [
    ("set_cabin_light", "too much light", ("down",)), ("set_cabin_light", "zu viel licht", ("down",)),
    ("set_cabin_light", "zu wenig licht", ("up",)), ("set_cabin_light", "not enough light in here", ("up",)),
    ("set_cabin_light", "genug licht", ("down",)), ("set_cabin_light", "a bit of light please", ("on",)),
    ("set_cabin_light", "it's too bright in here turn a light off", ("down", "off")),
    ("set_temperature", "make it nice and warm", ("up", "max")), ("set_temperature", "make it cool", ("down", "min")),
    ("set_temperature", "mach es mehr kühl", ("down", "up")),                   # the rules only see the "mehr"
    ("set_window", "just a crack", ("ajar",)), ("set_window", "etwas fenster auf", ("ajar", "open")),
    ("set_window", "almost close the window", ("ajar", "close")), ("set_window", "almost all windows open", ("open",)),
    ("set_window", "fahr das fenster rauf", ("close",)), ("set_trunk", "lass die heckklappe aufgehen", ("open",)),
    ("set_seat_heating", "heat my seat", ("on",)), ("set_seat_heating", "die sitze hinten beheizen", ("on",)),
    ("set_seat_heating", "ich möchte die sitzheizung", ("on",)), ("set_seat_heating", "no seat heating please", ("off",)),
    ("set_volume", "dreh die musik auf", ("up",)), ("set_volume", "dreh die musik auf 20 prozent", ()),
    ("set_volume", "shut up", ("mute", "up")), ("set_volume", "mach es leise", ("down", "min", "mute")),
    ("set_volume", "no louder please", ("up",)), ("set_volume", "the volume", ()),
    ("set_climate", "heizung weg", ("off",)), ("set_climate", "schalte die heizung ein", ("on",)),
    ("set_climate", "schalte die heizung um 20 15 aus", ("off", "off")), ("set_climate", "vielleicht die heizung", ()),
])
def test_the_directions_of_a_sentence(function, text, ways):
    """The likely one is the first. An empty tuple: no word says it, so the car has to ask."""
    assert directions(function, text) == ways
