"""MASSIVE 1.1 (CC BY 4.0): sentences that people wrote for a voice assistant, in German and English.

Its 60 intents are mapped to the functions of the car. The arguments are the words that the MASSIVE
annotators marked, so no right answer is invented here. Three rules:

1. Act when the car has a function for the intent, decline when it has none.
2. Ask when the argument that the function needs is missing AND the sentence has no other content.
3. Leave a sentence out when its right answer is not clear (`None` below); the number is reported.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

from car_llm.data.example import Example
from car_llm.decision import ACT, ASK, DECLINE, Decision
from car_llm.text import normalise, numbers

LOCALES = {"de": "de-DE", "en": "en-US"}
_SLOT = re.compile(r"\[\s*([a-z_]+)\s*:([^\]]*)\]")

# A pause between two marked parts that still belong together: "[freitag] um [fünf uhr]".
_CONNECT = set("um am im in an auf für von bis und zu der die das den dem at on for the from to and of by".split())
_CLOCK = set("uhr o'clock morgens früh vormittags mittags nachmittags abends nachts".split())
_LEAD = set("um am im at on the den der die das dem für for auf".split())

_WHEN = ("date", "time", "timeofday", "general_frequency")
_MEDIA = ("artist_name", "song_name", "music_genre", "playlist_name", "music_descriptor", "music_album", "movie_name",
          "radio_name", "podcast_name", "podcast_descriptor", "audiobook_name", "audiobook_author", "person")

# Words without content. A sentence made only of these really lacks the argument that the function needs.
_PLAIN = set("""
    bitte kannst könntest könnten würdest du sie mir mich für ich brauche möchte will muss einen eine ein einer der die das
    den dem mein meine meinen meinem in im auf an zu zum zur hinzu ein und stell stelle stellen setz setze setzen mach mache
    machen erstelle erstellen erstell neu neue neuen neuer neues jetzt füge hinzufügen ergänze trage eintragen einstellen
    gib los hey ok olly alexa google siri diese dieses diesen dieser es
    please can could would will you me my a an the i i'd need want like to for set make create add put up on in of new now hey
    okay let let's give this it turn go start get
    """.split())
_ALARM = _PLAIN - {"turn", "go", "start", "get"} | set(
    "wecker weckers alarm alarme weck wecke wecken uhr zeit uhrzeit alarms clock wake time".split())
_ENTRY = set("""termin termine veranstaltung veranstaltungen ereignis ereignisse event events erinnerung erinnerungen
    reminder reminders appointment appointments eintrag eintrage entry notification benachrichtigung wiederkehrende
    wiederkehrendes wiederkehrenden wiederholende wiederholenden rotierende repeating recurring calendar kalender
    die der das den dem eine einen ein the a an my mein meine meinen alle all""".split())
_EVENT = _PLAIN | _ENTRY | set("""kalendereintrag erinnere erinnern remind schedule daran ansetzen reserviere blockiere
    am nächsten nächste nächster next every jeden jede""".split())
_ADD = re.compile(r"\b(hinzu\w*|füge|erstell\w*|eintragen|trage|setz\w*|stell\w*|erinnere?n?|ergänze|mach\w*|ansetzen|reserviere|"
                  r"blockiere|add|create|set|remind|make|put|schedule|give)\b")
_VOLUME = _PLAIN | set("""lautstärke ton sound ändern ändere anpassen passe verändere einstellung einstellungen regler
    volume change adjust settings setting control audio musik music""".split())
_LIGHT_ASK = _PLAIN | set("""licht lichter lichts beleuchtung farbe farben ändern ändere anpassen passe verändere wechsle
    light lights lighting color colors colour change adjust switch of""".split())
_ROUTE_ASK = _PLAIN | set("""route wegbeschreibung richtung richtungen navigation weg ziel navigiere navigate directions
    direction navigation way""".split())

_KIND = {
    "music": r"musik\w*|songs?|lied\w*|music|track|tracks|playlist\w*|wiedergabeliste|album",
    "radio": r"radio\w*|sender|station|stations|f m",
    "podcast": r"podcasts?|episoden?|episodes?|folgen?",
    "audiobook": r"hörbuch\w*|hörbücher|buch|audio ?books?|books?",
}
_COLORS = {"blue": r"bl(au|ue)", "red": r"rot|red", "green": r"grün|green", "yellow": r"gelb|yellow",
           "orange": r"orange", "white": r"weiß|white", "purple": r"lila|violett|lavendel|lavender|purple",
           "pink": r"pink|rosa"}
_ROOMS = re.compile(r"wohn|schlaf|kinder|gäste|küche|bad|haus|flur|büro|garage|garten|balkon|veranda|terrasse|zuhause|daheim|"
                    r"abstell|medien|living|bed ?room|kitchen|bath|house|home|hall|office|porch|garden|balcony|lobby|patio|den$")
_HOME = re.compile(r"\b(house|home|upstairs|downstairs|porch|haus|hauses|zuhause|daheim)\b")
# "Delete my next appointment" must not become "delete all appointments".
_WHICH = re.compile(
    r"\b(next|upcoming|latest|last|past|first|nächste[nrms]?|kommende[nrms]?|letzte[nrms]?|erste[nrms]?)( calendar)? "
    r"(event|appointment|meeting|reminder|entry|task|\w*termin|\w*veranstaltung|ereignis|erinnerung|eintrag|aufgabe)\b"
    r"|\b(appointment|meeting|termin|treffen) (with|mit) \w+( (?!from|von|vom|aus|im|in|on|am|at|um)\w+)?")
_UP = re.compile(r"\b(erhöh\w*|laut|lauter|hoch|höher|heller|aufhellen|erhelle\w*|mehr|"
                 r"raise|rise|increase|louder|brighte\w*|higher|more)\b")
_DOWN = re.compile(r"\b(verringer\w*|reduzier\w*|leiser|runter\w*|herunter\w*|senk\w*|dunkler|dimm\w*|weniger|"
                   r"lower|decrease|reduce|quieter|softer|softly|dim|dimmer|darken|darker|less|down)\b")
_TRAIN = re.compile(r"\b(trains?|bus|buses|tickets?|flights?|subway|metro|railway|departures?|zug\w*|züge\w*|bahn|busse?|"
                    r"fahrkarten?|flug|flüge|ticket\w*|abfahrt\w*|i c e|local|taxi|boat|schiff\w*)\b")
_ROUTE = re.compile(r"\b(directions?|route|way|get me to|take me to|get to|navigate|navigation|wegbeschreibung|weg|"
                    r"richtung|bring mich|komme ich|navigiere|anfahrt|strecke)\b")
_NOT_ROUTE = re.compile(r"\b(how (far|long)|when|wie (lange?|weit)|wann|yesterday|gestern)\b")
# "Stop the music" or "next episode" under a play intent: starting something or controlling the player?
_NOT_PLAY = re.compile(r"\b(stop\w*|pausier\w*|pause|beende|halt|next|nächste\w*|previous|vorherige\w*|skip|jump|"
                       r"überspring\w*|spul\w*|rewind|forward|zurück\w*)\b")
_TODAY = re.compile(r"(das )?(heut\w*|today('?s)?|jetzt|now|aktuell\w*)")


@dataclass(frozen=True)
class Marked:
    """A sentence with the parts that the annotators marked: (slot, first word, end)."""

    words: tuple[str, ...]
    spans: tuple[tuple[str, int, int], ...]

    @classmethod
    def read(cls, annotated: str, lang: str) -> Marked:
        words: list[str] = []
        spans, last = [], 0
        for m in _SLOT.finditer(annotated):
            words += normalise(annotated[last:m.start()], lang).split()
            start = len(words)
            words += normalise(m[2], lang).split()
            spans.append((m[1], start, len(words)))
            last = m.end()
        return cls(tuple(words + normalise(annotated[last:], lang).split()), tuple(spans))

    @property
    def text(self) -> str:
        return " ".join(self.words)

    def has(self, *slots: str) -> bool:
        return any(s in slots for s, _, _ in self.spans)

    def rest(self) -> list[str]:
        """Words outside of the marked parts."""
        inside = {i for _, a, b in self.spans for i in range(a, b)}
        return [w for i, w in enumerate(self.words) if i not in inside]

    def only(self, plain: set[str]) -> bool:
        return all(w in plain for w in self.rest())

    def get(self, *slots: str) -> str | None:
        """The marked words of these slots; neighbours are joined with the words between them."""
        spans = sorted((a, b) for s, a, b in self.spans if s in slots and b > a)
        parts: list[list[int]] = []
        for a, b in spans:
            gap = self.words[parts[-1][1]:a] if parts else ()
            if parts and len(gap) <= 3 and all(w in _CONNECT for w in gap):
                parts[-1][1] = b
            else:
                parts.append([a, b])
        return " ".join(w for a, b in parts for w in self.words[a:b]) or None

    def when(self) -> str | None:
        """Date and time in one text, with "uhr" or "abends" behind it and without "um" before it."""
        grown = Marked(self.words, tuple((s, a, self.clock_end(b)) for s, a, b in self.spans))
        words = (grown.get(*_WHEN) or "").split()
        while len(words) > 1 and words[0] in _LEAD:
            words = words[1:]
        return " ".join(words) or None

    def clock_end(self, end: int) -> int:
        """The end of a time together with "uhr" or "abends" behind it."""
        while end < len(self.words) and self.words[end] in _CLOCK and not any(a == end for _, a, _ in self.spans):
            end += 1
        return end


def _act(function: str, **args: object) -> Decision:
    return Decision(ACT, function, {k: v for k, v in args.items() if v is not None})


def _ask(function: str) -> Decision:
    return Decision(ASK, function)


_NO = Decision(DECLINE)


def _amount(p: Marked) -> tuple[bool, int | None, str | None]:
    """The marked amount as (set to this value?, number, "max"). "By ten" is a difference, "to ten" a value."""
    text = p.get("change_amount") or ""
    found = numbers(text)
    limit = "max" if re.search(r"max|voll|full|höchste", text) else None
    absolute = bool(re.search(r"\b(aufs?|bis|to|at|on)\b", p.text)) and not re.search(r"\b(um|by)\b", p.text)
    return absolute, int(found[0][0]) if found else None, limit


def _level(function: str, p: Marked, change: str) -> Decision | None:
    """Louder, darker ...: a direction, a direction with a difference, or a value to set."""
    absolute, value, limit = _amount(p)
    if limit:
        return _act(function, change=limit)
    if value is not None:
        return _act(function, value=value) if absolute else _act(function, change=change, value=value)
    if (_DOWN if change == "up" else _UP).search(p.text) and not (_UP if change == "up" else _DOWN).search(p.text):
        return None                                                    # label and sentence disagree
    return _act(function, change=change)


def _mute(p: Marked) -> Decision | None:
    if p.get("change_amount") or re.search(r"\brunter|(?<!shut )\bdown\b", p.text):
        return _level("set_volume", p, "down")
    if re.search(r"unmute|entstumm|laut stellen", p.text) or p.has(*_WHEN):
        return None
    if not re.search(r"mute|quiet|silen|sound|volume|speak|still|leise|ruh|stumm|lautlos|\bton\b|lautstärke|schweig", p.text):
        return None
    return _act("set_volume", change="mute")


def _light(change: str) -> Callable[[Marked], Decision | None]:
    def rule(p: Marked) -> Decision | None:
        if not re.search(r"licht|beleucht|lamp|light|hell|bright", p.text):
            return None                                                # "it is dark": not a clear command in a car
        if re.search(r"screen|display|monitor", p.text):
            return None                                                # brightness of a screen, not of a light
        if _HOME.search(p.text):
            return _NO
        if p.has("house_place"):
            return _NO if _ROOMS.search(p.get("house_place") or "") else None
        if p.has("time") or len([1 for s, _, _ in p.spans if s == "color_type"]) > 1:
            return None
        color = next((c for c, words in _COLORS.items() if re.search(words, p.get("color_type") or "")), None)
        if p.has("color_type"):
            return _act("set_cabin_light", color=color) if color else None
        if p.has("change_amount"):
            return _level("set_cabin_light", p, change or "up")
        if not change:
            return _ask("set_cabin_light") if p.only(_LIGHT_ASK) else None
        off, on = (re.search(rf"\b({w})\b", p.text) for w in ("aus|ausschalten|ausmachen|off|out", "an|ein|on"))
        if off if change != "off" else on and not off:
            return None                                                # label and sentence disagree
        return _level("set_cabin_light", p, change) if change in ("up", "down") else _act("set_cabin_light", change=change)
    return rule


def _media(kind: str) -> Callable[[Marked], Decision | None]:
    def rule(p: Marked) -> Decision | None:
        if _NOT_PLAY.search(p.text):
            return None
        what = p.get(*_MEDIA) or p.get("app_name")
        said = kind if re.search(rf"\b({_KIND[kind]})\b", p.text) else None
        return _act("play_media", kind=said, what=what) if what or said else None
    return rule


def _player(p: Marked) -> Decision | None:
    setting = p.get("player_setting") or ""
    action = "shuffle" if re.search(r"shuffle|misch|zufall|zufäll", setting) else "repeat" if re.search(
        r"repeat|wiederhol", setting) else None
    return _act("media_control", action=action) if action else None


def _alarm(p: Marked) -> Decision | None:
    if p.has("time", "timeofday"):
        return _act("set_alarm", when=p.when())
    return _ask("set_alarm") if p.only(_ALARM) and re.search(r"weck|alarm|wake", p.text) else None


def _event(p: Marked) -> Decision | None:
    what = _title(p)
    if what:
        return _act("add_event", what=what, when=p.when())
    empty = p.only(_EVENT) and _ADD.search(p.text) and not p.has("person", "relation", "place_name")
    return _ask("add_event") if empty else None


def _title(p: Marked) -> str | None:
    """Name of the event, but not when it only says "event" or "appointment"."""
    what = p.get("event_name", "meal_type")
    return None if what is None or all(w in _ENTRY for w in what.split()) else what


def _remove(p: Marked) -> Decision:
    which = None if _title(p) or p.when() else _WHICH.search(p.text)
    return _act("cancel_event", what=which[0] if which else _title(p), when=p.when())


def _volume_other(p: Marked) -> Decision | None:
    """"Change the volume": the car has to ask how. "Change the volume to thirty percent" is a complete command."""
    if p.has("change_amount"):
        absolute, value, limit = _amount(p)
        return _act("set_volume", change=limit) if limit else _act("set_volume", value=value) if absolute and value else None
    change = re.search(r"änder|pass|stell|regler|change|adjust|set |control", p.text)
    return _ask("set_volume") if change and p.only(_VOLUME) and re.search(r"laut|volume|sound|audio|ton", p.text) else None


def _way(p: Marked) -> Decision | None:
    outside = " ".join(p.rest())
    if p.has("transport_type", "transport_name") or _TRAIN.search(outside):
        return None if re.search(r"driv|fahrroute|walk|fußweg", p.text) else _NO
    if _NOT_ROUTE.search(outside) or not _ROUTE.search(outside):
        return None
    place = p.get("relation", "person", "business_name", "business_type", "food_type", "place_name", "event_name")
    if place:
        return _act("navigate", destination=place)
    return _ask("navigate") if p.only(_ROUTE_ASK) else None


def _clock(p: Marked) -> Decision | None:
    if re.search(r"differen|unterschied|compar|vergleich|verleich", p.text) or p.has("event_name", "time", "timeofday") or (
            p.has("date") and not _TODAY.fullmatch(p.get("date") or "")):
        return None                                                    # arithmetic with dates, not "what time is it"
    return _act("get_time", place=p.get("place_name", "time_zone"))


def _place(p: Marked) -> Decision | None:
    what = p.get("business_type", "food_type", "business_name", "drink_type", "meal_type")
    return _act("find_place", what=what, place=p.get("place_name")) if what else None


RULES: dict[str, Callable[[Marked], Decision | None]] = {
    "alarm_set": _alarm,
    "alarm_query": lambda p: _act("list_alarms"),
    "alarm_remove": lambda p: _act("cancel_alarm", when=p.when()),
    "calendar_set": _event,
    "calendar_query": lambda p: _act("list_events", when=p.when()),
    "calendar_remove": _remove,
    "audio_volume_up": lambda p: _level("set_volume", p, "up"),
    "audio_volume_down": lambda p: _level("set_volume", p, "down"),
    "audio_volume_mute": _mute,
    "audio_volume_other": _volume_other,
    "iot_hue_lighton": _light("on"),
    "iot_hue_lightoff": _light("off"),
    "iot_hue_lightup": _light("up"),
    "iot_hue_lightdim": _light("down"),
    "iot_hue_lightchange": _light(""),
    "play_music": _media("music"),
    "play_radio": _media("radio"),
    "play_podcasts": _media("podcast"),
    "play_audiobook": _media("audiobook"),
    "music_settings": _player,
    "transport_query": _way,
    "transport_traffic": lambda p: _act("get_traffic", place=p.get("place_name")),
    "recommendation_locations": _place,
    "weather_query": lambda p: _act("get_weather", when=p.when(), place=p.get("place_name")),
    "datetime_query": _clock,
    "datetime_convert": lambda p: None,
}


def read_massive(folder: Path, lang: str, split: str) -> Iterator[tuple[dict, Marked, Decision | None]]:
    """All sentences of one split with their mapped answer (None = left out)."""
    with (folder / f"{LOCALES[lang]}.jsonl").open(encoding="utf-8") as lines:
        for row in map(json.loads, lines):
            if row["partition"] == split:
                marked = Marked.read(row["annot_utt"], lang)
                yield row, marked, RULES.get(row["intent"], lambda p: _NO)(marked)


def load_massive(folder: Path, lang: str, split: str) -> tuple[list[Example], dict[str, int]]:
    """The usable examples of one split and how many sentences were left out per intent."""
    examples, left_out = [], {}
    for row, marked, gold in read_massive(folder, lang, split):
        if gold is None or not marked.words:
            left_out[row["intent"]] = left_out.get(row["intent"], 0) + 1
        else:
            examples.append(Example(f"massive-{lang}-{row['id']}", lang, marked.text, gold, row["intent"],
                                    block=f"massive-{row['id']}"))
    return examples, left_out


# --- T1b: the same command without the argument that the function needs -------------------------------
_NEEDED = {
    "navigate": ("relation", "person", "business_name", "business_type", "food_type", "place_name", "event_name"),
    "set_alarm": _WHEN,
    "add_event": ("event_name", "meal_type"),
    "set_volume": ("change_amount",),
    "set_cabin_light": ("color_type", "change_amount"),
    "find_place": ("business_type", "food_type", "business_name", "drink_type", "meal_type"),
}
_BEFORE = set("""um für auf an am im in den die das der dem des einen eine einem einer ein zu zum zur ans nach meinen meine meinem
    mein bis for at to on in the a an about of my by from""".split())
_POLITE = {"bitte", "please"}


def without_argument(p: Marked, function: str) -> str:
    """The sentence without the marked words that the function needs.

    At the end only these words go, as if the driver had stopped: "take me to". In the middle the small words before them
    go as well: "wake me up at seven please olly" -> "wake me up please olly".
    """
    spans = sorted((a, b) for s, a, b in p.spans if s in _NEEDED[function] and b > a)
    gone: set[int] = set()
    for n, (start, end) in enumerate(spans, 1):
        end = p.clock_end(end) if function == "set_alarm" else end
        gone |= set(range(start, end))
        stopped = n == len(spans) and all(w in _POLITE for w in p.words[end:])
        while not stopped and start and p.words[start - 1] in _BEFORE:
            start -= 1
            gone.add(start)
    return " ".join(w for i, w in enumerate(p.words) if i not in gone)


def load_without_argument(folder: Path, chosen: Path) -> list[Example]:
    """Commands of the test split, each complete (act) and without its needed argument (ask).

    The numbers of the usable commands are in the file `chosen`; how they were selected is written there.
    """
    examples = []
    for line in chosen.read_text(encoding="utf-8").splitlines():
        lang, _, numbers_of = line.partition(":")
        if lang not in LOCALES:
            continue
        wanted = set(numbers_of.split())
        for row, marked, gold in read_massive(folder, lang, "test"):
            if row["id"] in wanted:
                wanted.discard(row["id"])
                name, block = f"massive-{lang}-{row['id']}", f"massive-{row['id']}"
                examples.append(Example(name, lang, marked.text, gold, "complete", block=block))
                examples.append(Example(f"{name}-cut", lang, without_argument(marked, gold.function), _ask(gold.function),
                                        "argument removed", block=block, twin=name))
        assert not wanted, f"not in the test split: {wanted}"
    return examples
