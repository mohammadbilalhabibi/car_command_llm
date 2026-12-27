"""T3: test sentences of the open smart home assistant OHF-Voice (CC BY 4.0), turned into car sentences.

Many volunteers wrote these sentences to test a voice assistant for the home. The way people ask for light, windows
or temperature is the same in a car, so only the place, the device and the numbers are replaced: "bedroom lamp"
becomes "reading light", "in der Küche" becomes "hinten", "auf 50%" becomes another number. Sentences about things
that only exist at home stay as they are: there the car must not act.
"""

from __future__ import annotations

import random
import re
import tarfile
from collections.abc import Callable, Iterator
from functools import partial
from pathlib import Path

import yaml

from car_llm.data.example import Example
from car_llm.decision import ACT, DECLINE, Decision
from car_llm.text import normalise

Options = tuple[tuple[str, dict], ...]


def _zones(**said: str) -> Options:
    return tuple((words, {"zone": zone} if zone[0] != "_" else {}) for zone, words in said.items())


def _colors(words: str) -> Options:
    names = ("red", "green", "blue", "yellow", "orange", "purple", "pink", "white")
    return tuple((word, {"color": name}) for word, name in zip(words.split(), names))


_ROOM = r"(wohnzimmer|schlafzimmer|küche|garten|balkon|garage|büro|keller|obergeschoss|erdgeschoss|flur)"
_ROOM_EN = r"(kitchen|bedroom|living room|office|hallway|garage|first floor|second floor)"
_NOTHING: Options = (("", {}),)

# Every rule is (pattern, what may stand there instead). The first rule that fits a place wins, one choice per sentence.
_DE: tuple[tuple[str, Options], ...] = (
    (r" ?\b(hier )?(im|in diesem|in dem) (raum|zimmer)\b| ?\bhier\b", _NOTHING),
    (rf"(im|in der|auf dem) {_ROOM}", _zones(driver="auf der fahrerseite", passenger="beim beifahrer", rear="hinten",
                                             front="vorne")),
    (r"von der schlafzimmerlampe|der (schlafzimmer|steh)lampe", (("der innenbeleuchtung", {}), ("der leselampe", {}))),
    (r"(schlafzimmer|steh)lampe", (("innenbeleuchtung", {}), ("leselampe", {}), ("ambientebeleuchtung", {}))),
    (r"\bdes lichts\b", (("des innenlichts", {}), ("des leselichts", {}), ("des lichts", {}))),
    (r"\blicht\b", (("licht", {}), ("innenlicht", {}), ("leselicht", {}))),
    (r"deckenventilator", (("ventilator", {}), ("lüfter", {}))),
    (r"(den vorhang|das rollo|das (garagen)?tor|das fenster)( vorn| links| rechts)?",
     _zones(driver="das fahrerfenster", passenger="das beifahrerfenster", rear_left="das fenster hinten links",
            rear_right="das fenster hinten rechts", sunroof="das schiebedach", _any="das fenster")),
    (r"(von dem|vom|des) (vorhang|rollo)( vorn| links| rechts)?",
     _zones(driver="vom fahrerfenster", passenger="vom beifahrerfenster", sunroof="vom schiebedach")),
    (r"die (gardinen|jalousien|rollläden|vorhänge|fenster)",
     _zones(all="die fenster", rear="die hinteren fenster", front="die vorderen fenster")),
    (r"\b(vorhang|rollo)( links| rechts| vorn)?|^fenster",
     _zones(driver="fahrerfenster", passenger="beifahrerfenster", sunroof="schiebedach", _any="fenster")),
    (r"wohnzimmertemperatur", (("innentemperatur", {}), ("temperatur im auto", {}))),
    (r"wohnzimmerheizung", (("heizung", {}),)),
    (r"vom wohnzimmerthermostat|das wohnzimmerthermostat|(thermostat )?wohnzimmerthermostat",
     (("im auto", {}), ("vorne", {"zone": "front"}), ("hinten", {"zone": "rear"}))),
    (rf"das {_ROOM}|diesen raum", (("das auto", {}), ("den innenraum", {}))),
    (r"\bin berlin\b", tuple((f"in {c}", {"place": c}) for c in ("regensburg", "rosenheim", "kiel", "prag", "mailand"))),
    (r"\b(blau|grün)\b", _colors("rot grün blau gelb orange lila pink weiß")),
)
_EN: tuple[tuple[str, Options], ...] = (
    (r" ?\b(in )?here\b", _NOTHING),
    (r"(of )?(the )?((office|living room) )?thermostat", (("the climate control", {}), ("the air conditioning", {}))),
    (rf"((in|of) the {_ROOM_EN}|on the (first|second) floor)(?! (light|fan|lamp|temp|overhead|play|bright|color))|upstairs",
     _zones(driver="on the driver side", passenger="on the passenger side", rear="in the back", front="in the front")),
    (r"(the )?(bedroom lamp|overhead light|play corner lights?)",
     (("the reading light", {}), ("the dome light", {}), ("the ambient light", {}), ("the interior light", {}))),
    (r"ceiling fan", (("fan", {}), ("blower", {}))),
    (r"(the )?(curtains position|curtain left|garage door|sliding door|skylight)",
     _zones(sunroof="the sunroof", driver="the driver window", passenger="the passenger window", _any="the window")),
    (rf"(the )?({_ROOM_EN} )?(curtains?|blinds|windows)",
     _zones(all="all windows", rear="the rear windows", front="the front windows", passenger="the passenger window")),
    (rf"\b{_ROOM_EN}(?= (temp|temperature|lights?|fans?|brightness|color|volume)\b)",
     _zones(rear="rear", front="front", passenger="passenger")),
    (r"\b(london|los angeles)\b", tuple((c, {"place": c}) for c in ("dublin", "madrid", "atlanta", "geneva"))),
    (r"\bred\b", _colors("red green blue yellow orange purple pink white")),
)
_HOME = re.compile(rf"\b{_ROOM}|zimmer|\braum|\btv\b|fernseh|sendung|serie|haus|tür|ventil\b|kelvin|{_ROOM_EN}|movie|show|"
                   r"\bitem|valve|\bdoor|fahren|ton an|media player|switch|\bhome\b|lichtern$")

# A window in a certain room: "die Gardinen im Schlafzimmer" -> "die Fenster hinten", "das Rollo in der Küche" -> "das
# Fenster auf der Beifahrerseite".
_PAIRS = _zones(rear=" hinten", front=" vorne")
_ONE = _zones(driver="auf der fahrerseite", passenger="auf der beifahrerseite")
_GLASS_IN_ROOM = {
    "de": ((r"die (gardinen|jalousien|rollläden|vorhänge)", (("die fenster", {}),)),
           (r"(den vorhang|das rollo|das (garagen)?tor)( vorn| links| rechts)?", (("das fenster", {}),)),
           (r"\b(von dem|vom) (vorhang|rollo)( vorn| links| rechts)?", (("vom fenster", {}),)),
           (r"\bvorhang( links| rechts)?", (("fenster", {}),)),
           (rf"(?<=die fenster) (im|in der|auf dem) {_ROOM}|(im|in der|auf dem) {_ROOM}(?=.* die fenster)", _PAIRS),
           (rf"(im|in der|auf dem) {_ROOM}", _ONE)),
    "en": ((r"\b(curtains|blinds)\b", (("windows", {}),)),
           (r"\b(curtain left|garage door|sliding door|skylight)\b", (("window", {}),)),
           (rf"\b{_ROOM_EN}(?= windows)", _zones(rear="rear", front="front")),
           (rf"(?<=windows) (in|on) the {_ROOM_EN}|(?<=percent) (in|on) the {_ROOM_EN}",
            _zones(rear=" in the back", front=" in the front")),
           (rf"(in|on) the {_ROOM_EN}", _zones(driver="on the driver side", passenger="on the passenger side"))),
}

# (intent, files, right function, arguments, words that decide, how many per language)
_LIGHT, _FAN = r"licht\b|lichts|lichter\b|den lichtern|lampe|light|lamp", r"ventilator|lüfter|fan"
_GLASS = r"vorhang|vorhänge|rollo|gardin|jalous|garagentor|\btor\b|fenster|curtain|blind|window|garage door|sliding door|skylight"
_GROUPS: tuple[tuple[str, str, str, dict, str, int], ...] = (
    ("HassTurnOn", "domain|name_only|name_area$|name_floor", "set_cabin_light", {"change": "on"}, _LIGHT, 12),
    ("HassTurnOff", "domain|name_only|name_area$|name_floor", "set_cabin_light", {"change": "off"}, _LIGHT, 12),
    ("HassTurnOn", "domain|name_only|name_area$", "set_fan", {"change": "on"}, _FAN, 6),
    ("HassTurnOff", "domain|name_only|name_area$", "set_fan", {"change": "off"}, _FAN, 6),
    ("HassTurnOn", "cover|name_only", "set_window", {"change": "open"}, _GLASS, 12),
    ("HassTurnOff", "cover|name_only|name_area$", "set_window", {"change": "close"}, _GLASS, 12),
    ("HassTurnOn", "name_only", "set_climate", {"change": "on"}, "thermostat", 4),
    ("HassTurnOff", "name_only|name_area$", "set_climate", {"change": "off"}, "thermostat", 4),
    ("HassLightSet", "brightness", "set_cabin_light", {"value": (5, 95)}, _LIGHT, 14),
    ("HassLightSet", "color", "set_cabin_light", {}, _LIGHT, 12),
    ("HassFanSetSpeed", "", "set_fan", {"value": (10, 90), "unit": "percent"}, _FAN, 9),
    ("HassSetPosition", "", "set_window", {"value": (10, 90)}, _GLASS, 10),
    ("HassClimateSetTemperature", "", "set_temperature", {"value": (17, 27)}, "", 16),
    ("HassClimateGetTemperature", "default|area", "get_vehicle_status", {"item": "inside_temperature"},
     r"(warm|temp|grad|hot).*(hier|raum|zimmer|here|room)", 8),
    ("HassMediaNext", "default|area", "media_control", {"action": "next"}, "", 8),
    ("HassMediaPause", "default|area", "media_control", {"action": "pause"}, "paus|halt", 6),
    ("HassMediaUnpause", "default|area", "media_control", {"action": "resume"}, "", 8),
    ("HassMediaPlayerMute", "default", "set_volume", {"change": "mute"}, "", 5),
    ("HassMediaPlayerUnmute", "default", "set_volume", {"change": "unmute"}, "", 5),
    ("HassSetVolume", "default|area", "set_volume", {"value": (5, 95)}, r"\d|min|max", 10),
    ("HassSetVolumeRelative", "default|area", "set_volume", {}, "", 14),
    ("HassGetWeather", "", "get_weather", {}, "", 8),
    ("HassGetCurrent", "", "get_time", {}, "", 8),
    ("HassGetState", "device_class_state$", "get_vehicle_status", {"item": "windows"}, "", 4),
)
_AT_HOME = (("HassVacuum", 8), ("HassLawnMower", 4), ("HassShoppingListAdd", 5), ("HassListAdd", 4), ("HassBroadcast", 3),
            ("HassTurnOn/area_domain", 6), ("HassTurnOff/area_domain", 6), ("HassTurnOn/name_area_scene", 3),
            ("HassTurnOff/area_device_class_cover", 4), ("HassLightSet/.*temperature", 4),
            ("HassClimateSetTemperature/area", 3), ("HassTurn.*/name_only", 6))
# Left out: "halte an" (the car or the music?), indirect wishes ("the music is too quiet"), set temperature of the
# heating, a closed window in percent, and "hoch"/"runter", which means the opposite for a shutter and for a car window.
_UNCLEAR = re.compile(r"^(halte? an|anhalten)$|\b(mag|nicht|schauen|weiterschauen|watch)\b|zu (laut|leise)|eingestellt|gestellt|"
                      r"soll|ziel|berlin|los angeles|50 degrees")
_MEANS_THE_OPPOSITE = re.compile(r"hoch|runter|herauf|(schlie|close).*(prozent|percent)|prozent.*schlie")
_NOT_CLEAR_AT_HOME = re.compile(r"clippy|return to base|rover|schaf|trader|play corner|overhead|lichtern$|wetter")
_UP = re.compile(r"lauter|erhöh|rauf|hoch|\bup\b|increase|zu leise")


def _sentences(archive: Path, lang: str) -> dict[str, list[tuple[str, str]]]:
    """All test sentences of one language as "intent/file" -> (block of paraphrases, sentence)."""
    found: dict[str, list[tuple[str, str]]] = {}
    with tarfile.open(archive) as tar:
        for member in sorted(tar.getmembers(), key=lambda m: m.name):
            parts = member.name.split("/")
            if len(parts) == 5 and parts[1:3] == ["tests", lang] and parts[4].endswith(".yaml"):
                tests = (yaml.safe_load(tar.extractfile(member).read().decode("utf-8")) or {}).get("tests") or []
                name = f"{parts[3]}/{parts[4][:-5]}"
                found[name] = [(f"{lang}/{name}/{n}", s) for n, test in enumerate(tests) for s in test["sentences"]]
    return found


def _to_car(text: str, lang: str, rng: random.Random) -> tuple[str, dict]:
    """Replaces rooms, devices and colours; returns the new sentence and the arguments that come from the new words."""
    args: dict = {}
    room = re.search(_ROOM if lang == "de" else _ROOM_EN, text)
    rules = _DE if lang == "de" else _EN
    for pattern, options in _GLASS_IN_ROOM[lang] if room and re.search(_GLASS, text) else rules:
        if re.search(pattern, text):
            said, meant = rng.choice(options)
            text, args = re.sub(pattern, said, text), args | meant
    return " ".join(text.split()), args


def _convert(sentence: str, lang: str, args: dict, function: str, rng: random.Random) -> tuple[str, dict] | None:
    """One car sentence with its arguments, or None if something of the home is left in it."""
    text = normalise(sentence, lang)
    found: dict = {}
    if args.get("item") == "inside_temperature":
        text = re.sub(rf"\bdas {_ROOM}\b", "das auto", text)
        here = rng.choice(("im auto", "hier drin"))
        text = re.sub(r"\b(hier )?(im|in diesem) (raum|zimmer|\w+zimmer)\b|\bhier\b", here, text)
        text = re.sub(rf"\bin the {_ROOM_EN}\b", "in the car", text)
    elif function == "set_volume":
        text = re.sub(rf"(the )?{_ROOM_EN} (?=volume)", "", text)
    if function != "get_vehicle_status":
        text, found = _to_car(text, lang, rng)
    if _HOME.search(text) or _UNCLEAR.search(text) or (function == "set_window" and _MEANS_THE_OPPOSITE.search(text)):
        return None
    if "value" in args and (number := re.search(r"\d+(\.\d+)?", text)):
        value = rng.randint(*args["value"])
        text = text.replace(number[0], str(value))
        found["value"] = value
    elif "value" in args and (function == "set_window" or not re.search(r"min|max|niedrig|höchst|low|high", text)):
        return None                      # is the "highest position" of a car window open or closed?
    elif "value" in args:
        found["change"] = "min" if re.search(r"min|niedrig|low", text) else "max"
    if function == "set_volume" and not args:
        if number := re.search(r"\d+", text):
            found["value"] = rng.randint(3, 40)
            text = text.replace(number[0], str(found["value"]))
        found["change"] = "up" if _UP.search(text) else "down"
    if function in ("set_volume", "get_vehicle_status", "media_control"):
        for zone in ("auf der fahrerseite", "beim beifahrer", "hinten", "vorne", "on the driver side", "on the passenger side",
                     "in the back", "in the front"):
            text = " ".join(text.replace(zone, "").split())
        found.pop("zone", None)
    if function == "get_weather" and (day := re.search(r"\b(heute|today)\b", text)):
        found["when"] = day[0]
    fixed = {k: v for k, v in args.items() if not isinstance(v, tuple)}
    unit = {} if "value" in found else {"unit"}
    return text, {k: v for k, v in (fixed | found).items() if k not in unit}


def _pick(pool: list[tuple[str, str]], count: int, seen: set[str],
          change: Callable[[str], tuple[str, Decision] | None]) -> Iterator[tuple[str, Decision, str, str]]:
    """The first `count` sentences of the pool that can be changed into something new: (new, answer, block, original)."""
    for block, sentence in pool:
        if count and (new := change(sentence)) and new[0] not in seen:
            seen.add(new[0])
            count -= 1
            yield (*new, block, sentence)


def _car_sentence(sentence: str, lang: str, args: dict, function: str, rng: random.Random) -> tuple[str, Decision] | None:
    new = _convert(sentence, lang, args, function, rng)
    return new and (new[0], Decision(ACT, function, new[1]))


def _home_sentence(sentence: str, lang: str) -> tuple[str, Decision] | None:
    text = normalise(sentence, lang)
    return None if _NOT_CLEAR_AT_HOME.search(text) else (text, Decision(DECLINE))


def _same_values(home: str, car: str) -> str:
    """The home sentence with the number and the colour of the car sentence, so that they are not a second difference."""
    for pattern in (r"\d+(\.\d+)?", r"\b(rot|grün|blau|gelb|orange|lila|pink|weiß|red|green|blue|yellow|purple|white)\b"):
        old, new = re.search(pattern, home), re.search(pattern, car)
        if old and new:
            home = home.replace(old[0], new[0], 1)
    return home


def read_home(archive: Path, seed: int = 0) -> tuple[list[Example], list[Example]]:
    """T3: car sentences made from the smart home sentences. T3b: their originals that name a room at home, with the same
    number and colour as in the car sentence."""
    examples: list[Example] = []
    originals: dict[str, Example] = {}
    for lang in ("de", "en"):
        rng, files, seen = random.Random(f"{seed} {lang}"), _sentences(archive, lang), set()
        new: list[tuple[str, Decision, str, str, str]] = []
        for intent, names, function, args, words, count in _GROUPS:
            pattern = re.compile(intent if intent == "HassGetCurrent" else intent + "/")
            pool = [s for f, v in files.items() if pattern.match(f)
                    for s in v if re.search(names, f.split("/")[1]) and re.search(words, s[1].lower())]
            rng.shuffle(pool)
            change = partial(_car_sentence, lang=lang, args=args, function=function, rng=rng)
            new += [(*pair, function) for pair in _pick(pool, count, seen, change)]
        for name, count in _AT_HOME:
            pool = [s for f, v in files.items() if re.match(name, f) for s in v]
            rng.shuffle(pool)
            new += [(*pair, "at_home") for pair in _pick(pool, count, seen, partial(_home_sentence, lang=lang))]
        for text, gold, block, original, tag in new:
            car = Example(f"t3-{lang}-{len(examples)}", lang, text, gold, tag, block=block)
            examples.append(car)
            home = _home_sentence(original, lang)
            if gold.kind == ACT and home and re.search(_ROOM if lang == "de" else _ROOM_EN, home[0]):
                originals.setdefault(home[0], Example(f"{car.id}-home", lang, _same_values(home[0], text), home[1], tag,
                                                      block=block, twin=car.id))
    texts = {e.text for e in examples}
    return examples, [e for e in originals.values() if e.text not in texts]
