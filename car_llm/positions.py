"""Sentences that only make sense with the state of the car: "open it a bit more", "close the window" if another one is open."""

from __future__ import annotations

import re

from car_llm.car import AREAS, SIDE_WINDOWS, Car
from car_llm.directions import directions
from car_llm.rules import PARTS, places
from car_llm.text import numbers

STEP = 20                                       # percent, for "a bit more"
_PERCENT = re.compile(r"(\d+) (?:prozent|percent)\b")
_FURTHER = re.compile(r"\b(?:noch|weiter|mehr|even|more|further)\b")
_A_BIT = re.compile(r"\b(?:bisschen|wenig|weniger|stück\w*|etwas|bit|little|less|slightly|tick)\b")
_CLOSES = re.compile(r"\b(?:zu(?! \d)|zumachen|schließ\w*|hoch|clos\w+|shut|weniger|less|up(?=$| a (?:bit|little)\b))\b")
_OPENS = re.compile(r"\b(?:auf(?! \d)|aufmachen|öffne\w*|open|down)\b")
_CLOSED_BY = re.compile(r"\bzu \d+ prozent (?:zu\w*|schließ\w*)|\b\d+ prozent (?:zu|zumachen)$|\bclosed? (?:by )?\d+ percent")
_ONE = {"set_window": re.compile(r"(?:\b(?:das|the)\s)?\b(?:fenster|window)\b", re.IGNORECASE),
        "set_seat_heating": re.compile(r"(?:\b(?:die|the)\s)?\b(?:sitzheizung|seat heat(?:ing|er))\b", re.IGNORECASE)}
HALF_OF = re.compile(
    r"\b(?:halve|halbier(?:en?)?|(?:um|auf) die hälfte|halb so (?:laut|hell)|half as (?:loud|bright))\b|"
    r"\bhalbe (?:lautstärke|helligkeit)\b|"
    r"^(?:(?:only|just|please|now|ok|okay|hey) )*half (?:of )?the (?:current )?\w+(?: (?:please|now|thanks))*$|"
    r"\b(?:down|lower|reduce|decrease|cut|dim|quieter|softer|darker|dimmer)\b.*"
    r"\b(?:by|to|in) half\b(?! an? | past )")
_HALVES = {"set_volume": re.compile(r"laut|loud|leise|quiet|soft|volume|sound|\bton\b|musi[ck]|radio"),
           "set_cabin_light": re.compile(r"hell|bright|dunk|dark|dim|licht|light")}
_NOT_HALVED = ("set_temperature", "set_fan", "set_seat_heating", "set_window")      # after these, "it" is not the volume
_NO_VOLUME = re.compile(r"fenster|window|dach|roof|scheibe|sitz|seat|hei[zß]|heat|hot|warm|wärm|kalt|kält|cool|cold|wind|fan\b")
ASKS_FOR = re.compile(r"\b(?:(?:can|could|would|will|why don't) you|(?:i want|i need|i would like|i'd like)(?: you)?|"
                       r"ich (?:will|möchte|brauche|hätte gerne?))\b")
# The words of a command about the light, the volume, a window or a seat.
_PLAIN = set("""a again all alle also an and andere anderem anderen anderer anderes as auch auf aufmachen aufmachst aus
              ausmachen ausschalten auto away back bei beide beiden beifahrer beifahrerfenster beifahrerscheibe beifahrerseite
              beim bisschen bit bitte both bright brightness bring by cabin car close closed completely cooler cut dach danke
              dankeschön dann das decrease degrees dem den der die dim dimm dimme dimmen do doch down dreh drehe drehen driver
              driver's du dunkler ein einen einmal einschalten es etwas even fahr fahre fahrer fahrerfenster fahrerscheibe
              fahrerseite fenster for front fully further für ganz grad halb halbe halbier halbiere halbieren half halfway hallo
              halve heat heater heating hell helligkeit hello herunter hey hi hinten hintere hinteren hoch hotter hälfte höher
              im immediately in innenlicht interior it jetzt just kannst klein kleinen kleines komplett kälter könntest lass
              laut lautstärke left leiser less let level licht light lights linke linken links little lot loud lower mach mach's
              mache machen machs machst make mal me mehr mein meine meinem meinen mir more much music musik my noch nochmal
              nochmals now nur of off ok okay on once one ones only open other passenger passenger's percent please prozent put
              quickly radio raise rear rechte rechten rechts reduce reduzier reduziere reduzieren right roll roof runter schalt
              schalte scheibe scheiben schiebedach schließ schließe schließen schnell seat seats seitenscheibe senk senke senken
              set shut side sie sitz sitze sitzheizung slightly so sofort some sound spalt stell stelle stellen still straight
              stufe stück stückchen sunroof switch thank thanks that the them then tick tiefer tiny to ton too turn um und up
              viel volume vom von vordere vorderen vorn vorne warmer way weiter well wenig weniger wide wieder wind window
              windows wärmer würdest you zu zumachen zumachst öffne öffnen""".split())
# The other one of two: "Open the window" - "And the other one".
OTHER = {"driver": "passenger", "passenger": "driver", "rear_left": "rear_right", "rear_right": "rear_left"}
_ONLY_PLACE = re.compile(
    r"(?:(?:the|on|in|and|only|just|das|die|der|den|dem|beim?|auf|im|am|und|nur|bitte|please)\s)*"
    r"(?:(?:vorne?|vorderen?|hinten|hinteren?|linke[ns]?|rechte[ns]?|links|rechts|(?:bei)?fahrer|front|rear|back|left|right|driver|"
    r"passenger)(?:'s)?\s?)+(?:\s?(?:ones?|windows?|side|seats?|fenster|seite|sitz\w*))?(?:\s(?:bitte|please))*|"
    r"(?:all|alle)(?: of them| windows| fenster)?")
_OFF = re.compile(r"\b(?:zu|zumachen|schließ\w*|clos\w+|shut|aus|ausschalten|ausmachen|off)\b")


def plain(text: str) -> bool:
    """Only words of a command, so not "Tell Anna to open the other window" and not "Remind me to halve the volume"?"""
    words = ASKS_FOR.sub("", text)
    known = {n for _, first, after in numbers(words) for n in range(first, after)}
    return all(word in _PLAIN or n in known for n, word in enumerate(words.split()))


def parts_of(function: str, zone: str) -> tuple[str, ...]:
    """The single windows or seats behind a place: "rear" are two windows, but one area for everything else."""
    windows = function == "set_window"
    if zone == "all":
        return SIDE_WINDOWS if windows else AREAS
    return tuple(sorted(PARTS[zone])) if zone == "front" or (windows and zone == "rear") else (zone,)


def places_of(function: str, parts: list[str]) -> list[str]:
    """The names for these parts: "the front windows" and not both of them one by one."""
    for zone in ("all", "front", "rear"):
        if set(parts_of(function, zone)) <= set(parts):
            parts = [zone, *(part for part in parts if part not in parts_of(function, zone))]
    return parts


def window_step(text: str, zone: str, car: Car) -> dict | None:
    """The call for "open it a bit more", "20 percent further" or "close it a bit". None: the sentence is something else.

    The model only knows "a little" (10 percent) and a position. So "a bit more" would close a window that is half open.
    """
    now = max(car.windows[window] for window in parts_of("set_window", zone))
    number, closes = _PERCENT.search(text), bool(_CLOSES.search(text))
    if _CLOSED_BY.search(text):                                             # "zu 80 Prozent schließen"
        value = 100 - int(number[1])
    elif not (now or closes) or not (_FURTHER.search(text) or (closes and _A_BIT.search(text))):
        return None
    else:
        value = now + (int(number[1]) if number else STEP) * (-1 if closes else 1)
    end = {"change": "open"} if value >= 100 else {"change": "close"} if value <= 0 else {"value": value}
    return {**end, "zone": zone}


def against(text: str, zone: str, args: dict, car: Car) -> bool:
    """"Close it halfway" for a window that is almost closed would open it, and the other way round."""
    end = 10 if args.get("change") == "ajar" else args.get("value")
    now = [car.windows[window] for window in parts_of("set_window", zone)]
    if end is None or not (_CLOSES.search(text) or _OPENS.search(text)):
        return False
    return min(now) < end if _CLOSES.search(text) else max(now) > end


def open_one(function: str, text: str, last: str | None, car: Car) -> str | None:
    """"Close the window" is about the one from before, or else the driver's. But if that is closed already: the open one."""
    values = car.windows if function == "set_window" else car.seat_heating
    if not _OFF.search(text) or places(function, text):
        return None
    if last != "sunroof" and last and any(values[area] for area in parts_of(function, last)):
        return last
    found = [area for area in parts_of(function, "all") if values[area]]
    return None if values["driver"] or not found else found[0] if len(found) == 1 else "all"


def half_of(text: str, car: Car, before: str | None = None) -> tuple[str, dict] | None:
    """"Half the volume", "Licht hinten halbieren": the model takes it for 50 percent, but at 30 percent the driver means 15.

    "Turn it down by half" is about the function of the command before, or about the volume.
    """
    about = [function for function, words in _HALVES.items() if words.search(text)]
    if not about and re.search(r"\b(?:it|es)\b", text) and before not in _NOT_HALVED and not _NO_VOLUME.search(text):
        about = [before if before in _HALVES else "set_volume"]
    if len(about) != 1 or not HALF_OF.search(text):
        return None
    function, ways = about[0], directions(about[0], text)
    now, zone = car.volume, {}
    if function == "set_cabin_light":
        lit = places_of(function, [area for area in AREAS if car.light[area]])                          # the lamps that are on
        named = places(function, text) or lit
        zone = named.pop() if len(named) == 1 else ""
        values = {car.light[area] for area in parts_of(function, zone)} if zone else {}
        if len(values) != 1:                                                # some are brighter than others
            return None
        now, zone = values.pop(), {"zone": zone} if zone != "all" or places(function, text) else {}
    if ways and "down" not in ways:                                         # "um die Hälfte lauter" is something else
        return None
    return function, {"value": round(now / 2), **zone}


def only_a_place(text: str) -> bool:
    """"The rear left one", "hinten links", "all of them"."""
    return bool(_ONLY_PLACE.fullmatch(text))


def with_name(function: str, said: str, name: str) -> str:
    """The sentence with "the rear left window" instead of "the window"."""
    return _ONE[function].sub(lambda _: name, said, count=1)


def names_one(function: str, said: str) -> bool:
    """Is it about "the window" or "the seat heating", and not about "the windows"?"""
    return bool(_ONE[function].search(said)) and not re.search(r"\b(?:die fenster|alle)\b", said, re.IGNORECASE)
