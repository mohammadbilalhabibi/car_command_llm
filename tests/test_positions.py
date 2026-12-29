"""Sentences that need the state of the car: how far a window is open, and which one."""

import pytest

from car_llm.car import Car
from car_llm.positions import half_of, names_one, only_a_place, open_one, parts_of, places_of, plain, window_step, with_name


def car(**windows):
    """A car in which only these windows are open."""
    found = Car()
    found.windows.update(windows)
    return found


@pytest.mark.parametrize("text, zone, call", [
    ("a bit more", "driver", {"value": 70}), ("noch 20 prozent weiter auf", "driver", {"value": 70}),
    ("close it a bit", "driver", {"value": 30}), ("noch weiter auf", "sunroof", {"change": "open"}),
    ("noch 60 prozent weiter zu", "driver", {"change": "close"}), ("zu 80 prozent schließen", "driver", {"value": 20}),
    ("even further", "front", {"value": 70}), ("window up a bit", "driver", {"value": 30}),
    ("open the window", "driver", None), ("a bit more", "rear", None),              # not a step, and a closed window
])
def test_a_step_from_the_position_of_the_window(text, zone, call):
    assert window_step(text, zone, car(driver=50, sunroof=90)) == (call and {**call, "zone": zone})


@pytest.mark.parametrize("windows, last, one", [
    ({"rear_left": 100}, None, "rear_left"), ({"rear_left": 100, "rear_right": 50}, None, "all"),
    ({"driver": 100, "passenger": 100}, None, None), ({}, None, None), ({"passenger": 100}, "passenger", "passenger"),
    ({"passenger": 100}, "sunroof", "passenger"),
])
def test_the_window_that_is_open(windows, last, one):
    assert open_one("set_window", "close the window", last, car(**windows)) == one


def test_it_only_looks_for_an_open_window_if_the_sentence_closes_one():
    assert open_one("set_window", "open the window", None, car(rear_left=100)) is None
    assert open_one("set_window", "close the rear left window", None, car(passenger=100)) is None


def test_the_seat_heating_that_is_on():
    warm = Car()
    warm.seat_heating["passenger"] = 2
    assert open_one("set_seat_heating", "turn off the seat heating", None, warm) == "passenger"


@pytest.mark.parametrize("text, place", [
    ("the rear left one", True), ("hinten links", True), ("all of them", True), ("on the right", True), ("links bitte", True),
    ("beim beifahrer", True), ("das fenster", False), ("at home", False), ("the red one", False), ("", False),
])
def test_only_a_place(text, place):
    assert only_a_place(text) is place


def test_the_parts_behind_a_place():
    assert parts_of("set_window", "rear") == ("rear_left", "rear_right")
    assert parts_of("set_cabin_light", "rear") == ("rear",)                     # the light has only one area there
    assert parts_of("set_fan", "front") == ("driver", "passenger")
    assert parts_of("set_window", "sunroof") == ("sunroof",)
    assert "sunroof" not in parts_of("set_window", "all")


def test_one_name_for_more_places():
    assert places_of("set_window", ["driver", "passenger", "rear_left"]) == ["front", "rear_left"]
    assert places_of("set_cabin_light", ["driver", "passenger", "rear"]) == ["all"]
    assert places_of("set_window", ["rear_right"]) == ["rear_right"]


def test_the_name_of_the_window():
    assert with_name("set_window", "Close the window please", "the rear left window") == "Close the rear left window please"
    assert names_one("set_window", "Mach das Fenster zu") and not names_one("set_window", "Mach die Fenster zu")
    assert not names_one("set_seat_heating", "Mach das Fenster zu")


@pytest.mark.parametrize("text, value", [
    ("half the volume", 15), ("die lautstärke halbieren", 15), ("halbe lautstärke", 15), ("turn the volume down by half", 15),
    ("cut the volume in half", 15), ("set the volume to half", None), ("die musik um die hälfte lauter", None),
    ("hast du die lautstärke halbiert", None), ("half the brightness", None),   # the light is off
    ("halve the volume and the brightness", None),
])
def test_half_of_the_volume(text, value):
    assert half_of(text, Car()) == (value and ("set_volume", {"value": value}))


def test_half_of_what_was_said_before():
    lit = Car()
    lit.light["rear"] = 40
    assert half_of("turn it down by half", lit) == half_of("mach es um die hälfte leiser", lit, "play_media")
    assert half_of("turn it down by half", lit) == ("set_volume", {"value": 15})
    assert half_of("turn it down by half", lit, "set_cabin_light") == ("set_cabin_light", {"value": 20, "zone": "rear"})
    assert half_of("turn it down by half", lit, "set_seat_heating") is None
    assert half_of("turn it down by half the seat heating", lit) is None
    assert half_of("turn the volume down by half past eight", lit) is None
    assert half_of("auf die hälfte", lit) is None                           # of what?


def test_only_the_words_of_a_command():
    assert all(map(plain, ("can you please open the other window a bit more", "mach das andere fenster 20 prozent weiter auf")))
    assert not any(map(plain, ("tell anna to open the other window", "don't open the other window", "das fenster klemmt",
                               "remind me to halve the volume", "is the other window open")))


def test_half_of_the_light():
    car = Car()
    assert half_of("halve the brightness", car) is None                     # all lamps are off
    car.light["rear"] = 20
    for text in ("halve the brightness", "licht hinten halbieren"):         # the other lamps stay off
        assert half_of(text, car) == ("set_cabin_light", {"value": 10, "zone": "rear"})
    car.light["driver"] = 100
    assert half_of("halve the brightness", car) is None                     # half of what?
    car.light["passenger"] = 100
    assert half_of("halve the brightness", car) is None                     # now all lamps are on, but one is darker
    car.light.update(driver=20, passenger=20)
    assert half_of("halve the brightness", car) == ("set_cabin_light", {"value": 10})
    assert half_of("das licht hinten zur hälfte an", car) is None
