"""Answers to questions of the driver: the time, and what the simulated car knows about itself."""

from __future__ import annotations

import re
from collections.abc import Callable
from datetime import datetime

from car_llm.car import AREAS, SIDE_WINDOWS
from car_llm.text import normalise

DAYS = ("Montag", "Dienstag", "Mittwoch", "Donnerstag", "Freitag", "Samstag", "Sonntag")
MONTHS = ("Januar", "Februar", "März", "April", "Mai", "Juni", "Juli", "August", "September", "Oktober", "November", "Dezember")
WINDOWS = {
    "driver": ("das Fahrerfenster", "the driver's window"), "passenger": ("das Beifahrerfenster", "the passenger's window"),
    "rear_left": ("das Fenster hinten links", "the rear left window"),
    "rear_right": ("das Fenster hinten rechts", "the rear right window"), "sunroof": ("das Schiebedach", "the sunroof"),
    "front": ("die vorderen Fenster", "the front windows"), "rear": ("die hinteren Fenster", "the rear windows"),
    "all": ("alle Fenster", "all windows"),
}
COLORS = {"red": "Rot", "green": "Grün", "blue": "Blau", "yellow": "Gelb", "orange": "Orange", "purple": "Lila", "pink": "Rosa",
          "white": "Weiß"}
# The simulated car has no tank, no tyres and no oil, so these values never change.
FUEL, RANGE = 60, 420
FIXED = {
    "fuel": (f"Der Tank ist zu {FUEL} Prozent voll.", f"The tank is {FUEL} percent full."),
    "range": (f"Du kommst noch {RANGE} Kilometer weit.", f"You can still drive {RANGE} kilometres."),
    "battery": ("Der Akku ist zu 80 Prozent geladen.", "The battery is at 80 percent."),
    "tire_pressure": ("Alle vier Reifen haben 2,4 Bar.", "All four tyres have 2.4 bar."),
    "oil": ("Der Ölstand ist in Ordnung.", "The oil level is fine."),
    "service": ("Die nächste Wartung ist in 8000 Kilometern.", "The next service is due in 8000 kilometres."),
}
NOTE = ("Ein fester Wert, denn das Auto ist nur simuliert.", "A fixed value, because the car is only simulated.")


def clock(now: datetime, german: bool) -> str:
    """The time and the date of this computer."""
    if german:
        return f"Es ist {now:%H:%M} Uhr, {DAYS[now.weekday()]}, der {now.day}. {MONTHS[now.month - 1]} {now.year}."
    return f"It is {now:%H:%M} on {now:%A}, {now.day} {now:%B} {now.year}."


# --- the state of the car in words ----------------------------------------------------------------------


def windows(car: dict, german: bool) -> str:
    """Which windows are open, and how far."""
    is_open = [f"{WINDOWS[w][not german]} ({car['windows'][w]:g} %)" for w in (*SIDE_WINDOWS, "sunroof") if car["windows"][w]]
    if not is_open:
        return "Alle Fenster und das Schiebedach sind zu." if german else "All windows and the sunroof are closed."
    return ("Offen: " if german else "Open: ") + ", ".join(is_open) + "."


def boot(car: dict, german: bool) -> str:
    """Is the boot open?"""
    if german:
        return "Der Kofferraum ist offen." if car["trunk"] else "Der Kofferraum ist zu."
    return "The boot is open." if car["trunk"] else "The boot is closed."


def doors(car: dict, german: bool) -> str:
    """The doors never open in this car, but the boot does."""
    return f"{'Alle Türen sind zu.' if german else 'All doors are closed.'} {boot(car, german)}"


def closed(car: dict, german: bool) -> str:
    """Is everything closed, the windows and the doors?"""
    return f"{windows(car, german)} {doors(car, german)}"


def locked(car: dict, german: bool) -> str:
    """Is the car locked? It has no locks, so it can only say what is closed."""
    no_locks = ("Ob es abgeschlossen ist, weiß ich nicht.", "I do not know if it is locked.")
    return f"{no_locks[not german]} {closed(car, german)}"


def alarms(car: dict, german: bool) -> str:
    """When does the alarm ring?"""
    if not car["alarms"]:
        return "Es ist kein Wecker gestellt." if german else "No alarm is set."
    return ("Deine Wecker: " if german else "Your alarms: ") + ", ".join(car["alarms"]) + "."


def speed(car: dict, german: bool) -> str:
    """How fast the car is."""
    if car["speed"] == 0:
        return "Das Auto steht." if german else "The car is standing still."
    return f"Du fährst {car['speed']} km/h." if german else f"You are driving at {car['speed']} km/h."


def inside(car: dict, german: bool) -> str:
    """How warm it is on the seats."""
    comma = "," if german else "."
    driver, passenger, rear = (f"{car['temperature'][area]:g}".replace(".", comma) for area in AREAS)
    if driver == passenger == rear:
        return f"Innen sind es {driver} Grad." if german else f"It is {driver} degrees inside."
    if german:
        return f"Beim Fahrer sind es {driver} Grad, beim Beifahrer {passenger} und hinten {rear}."
    return f"It is {driver} degrees for the driver, {passenger} for the passenger and {rear} in the back."


def _level(name: tuple[str, str], values: dict, unit: tuple[str, str], german: bool) -> str:
    """Something with a level: "Die Lüftung steht auf Stufe 2.", or the level of every area if they are different."""
    is_off, levels = "aus" if german else "off", [f"{values[area]:g}" for area in AREAS]
    words = [unit[not german].format(level.replace(".", "," if german else ".")) if level != "0" else is_off for level in levels]
    if len(set(words)) > 1:
        areas = ("beim Fahrer", "beim Beifahrer", "hinten") if german else ("driver", "passenger", "back")
        return f"{name[not german]}: " + ", ".join(f"{area} {word}" for area, word in zip(areas, words)) + "."
    if words[0] == is_off:
        return f"{name[not german]} {'ist' if german else 'is'} {is_off}."
    return f"{name[not german]} {'steht auf' if german else 'is at'} {words[0]}."


STEP, PERCENT = ("Stufe {}", "level {}"), ("{} Prozent", "{} percent")


def light(car: dict, german: bool) -> str:
    """How bright the light is, and its colour."""
    words = _level(("Das Innenlicht", "The cabin light"), car["light"], PERCENT, german)
    if not any(car["light"].values()):
        return words
    return f"{words} {'Die Farbe ist ' + COLORS[car['light_color']] if german else 'The colour is ' + car['light_color']}."


def fan(car: dict, german: bool) -> str:
    """The level of the fan."""
    return _level(("Die Lüftung", "The fan"), {area: round(value, 1) for area, value in car["fan"].items()}, STEP, german)


def seat_heating(car: dict, german: bool) -> str:
    """The level of the seat heating."""
    return _level(("Die Sitzheizung", "The seat heating"), car["seat_heating"], STEP, german)


def climate(car: dict, german: bool) -> str:
    """Is the climate control on?"""
    if german:
        return f"Die Klimaanlage ist {'an' if car['climate'] else 'aus'}."
    return f"The climate control is {'on' if car['climate'] else 'off'}."


def defrost(car: dict, german: bool) -> str:
    """Are the windscreen and the rear window heated?"""
    words = ("aus", "an") if german else ("off", "on")
    front, rear = (words[bool(car["defrost"][glass])] for glass in ("front", "rear"))
    if german:
        return f"Die Heizung der Frontscheibe ist {front}, die der Heckscheibe ist {rear}."
    return f"The windscreen heating is {front}, and the rear window heating is {rear}."


KINDS = {"music": ("Musik", "music"), "radio": ("das Radio", "the radio"), "podcast": ("ein Podcast", "a podcast"),
         "audiobook": ("ein Hörbuch", "an audiobook")}


def media(car: dict, german: bool) -> str:
    """What is playing."""
    if not car["playing"]:
        return "Gerade läuft nichts." if german else "Nothing is playing right now."
    what = KINDS.get(car["media"], (car["media"],) * 2)[not german]
    return f"Gerade läuft {what}." if german else f"Playing now: {what}."


def volume(car: dict, german: bool) -> str:
    """How loud it is."""
    if car["muted"]:
        return "Der Ton ist stumm." if german else "The sound is muted."
    return f"Die Lautstärke ist {car['volume']:g} Prozent." if german else f"The volume is at {car['volume']:g} percent."


def navigation(car: dict, german: bool) -> str:
    """Where the navigation leads."""
    if not car["destination"]:
        return "Es ist kein Ziel eingestellt." if german else "No destination is set."
    return f"Das Ziel der Navigation: {car['destination']}." if german else f"The destination is: {car['destination']}."


def arrival(car: dict, german: bool) -> str:
    """When will we arrive, and how far is it?"""
    no_map = ("Das weiß ich nicht, denn diese Demo hat keine Karte.", "I do not know that, because this demo has no map.")
    return f"{no_map[not german]} {navigation(car, german)}"


def phone(car: dict, german: bool) -> str:
    """Who is being called."""
    if not car["call"]:
        return "Gerade läuft kein Anruf." if german else "There is no call right now."
    return f"Der Anruf geht an: {car['call']}." if german else f"The call goes to: {car['call']}."


def child_lock(car: dict, german: bool) -> str:
    """Is the child lock on?"""
    if german:
        return f"Die Kindersicherung ist {'an' if car['child_lock'] else 'aus'}."
    return f"The child lock is {'on' if car['child_lock'] else 'off'}."


# The model has a function for the first four. For the others there is none, so ordinary code finds the question (questions.py),
# and also the questions about windows, doors and the temperature that the model often gets wrong.
KNOWN: dict[str, Callable[[dict, bool], str]] = {
    "windows": windows, "doors": doors, "speed": speed, "inside_temperature": inside,
    "closed": closed, "locked": locked, "alarms": alarms, "boot": boot,
    "seat_heating": seat_heating, "defrost": defrost, "light": light, "fan": fan,
    "climate": climate, "volume": volume, "media": media, "navigation": navigation, "arrival": arrival, "phone": phone,
    "child_lock": child_lock,
}

# --- the answer -----------------------------------------------------------------------------------------


def told(function: str, args: dict, car: dict, german: bool, now: datetime) -> tuple[str, str]:
    """The answer to a question that the car can answer without the internet, and a small note about it."""
    if function == "get_time":
        if place := args.get("place"):
            there = f"Die Uhrzeit in „{place}“ kenne ich nicht." if german else f"I do not know the time in \"{place}\"."
            return f"{there} {'Hier' if german else 'Here'}: {clock(now, german)}", ""
        return clock(now, german), ""
    if function == "list_alarms":
        return alarms(car, german), ""
    if function == "list_events":
        language, when = "de" if german else "en", args.get("when", "")
        words = [rf"\b{re.escape(word)}" for word in normalise(when, language).split()]              # not in "übermorgen"
        found = [e for e in car["events"] if all(re.search(word, normalise(e, language)) for word in words)]
        if found and when:
            return ("Im Kalender steht: " if german else "In your calendar: ") + ", ".join(found) + ".", ""
        if car["events"]:                       # "This week": the car cannot count days, so it reads out everything
            return ("Dein ganzer Kalender: " if german else "Your whole calendar: ") + ", ".join(car["events"]) + ".", ""
        return ("Dein Kalender ist leer." if german else "Your calendar is empty."), ""
    item = args.get("item")
    if item in FIXED:
        return FIXED[item][not german], NOTE[not german]
    if item in KNOWN:
        return KNOWN[item](car, german), ""
    return f"{speed(car, german)} {windows(car, german)} {FIXED['fuel'][not german]}", NOTE[not german]
