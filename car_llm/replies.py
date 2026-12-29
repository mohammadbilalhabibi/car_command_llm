"""What the car says to the driver: whole sentences in German or English, made by ordinary code."""

from __future__ import annotations

import re
from dataclasses import replace
from datetime import datetime

from car_llm.decision import ASK
from car_llm.entries import each_time
from car_llm.facts import COLORS, WINDOWS, told
from car_llm.functions import BY_NAME, EFFECTS
from car_llm.positions import parts_of
from car_llm.text import FILLER, normalise
from car_llm.validator import RUN, WITHOUT_PLACE, Verdict
from car_llm.words import SORRY

TELLS = EFFECTS["only tells something"]
LOOK_UP = ("get_weather", "get_traffic", "find_place")                      # not possible without the internet
# After these questions the driver says yes or no. "missing" is not here: "Where do you want to go?".
CONFIRM = ("unsure", "rules", "second_try", "disagree", "question", "feeling", "changed", "answered", "left_out", "only_now",
           "several", "not", "no_direction")

# A German phrase ends with its verb, and "-" stands behind the part of the verb that moves: "die Klimaanlage ein-schalten"
# becomes "Soll ich die Klimaanlage einschalten?" and "Okay, ich schalte die Klimaanlage ein."
PHRASES = {
    ("set_climate", "on"): ("die Klimaanlage ein-schalten", "turn on the climate control"),
    ("set_climate", "off"): ("die Klimaanlage aus-schalten", "turn off the climate control"),
    ("defrost", "on"): ("{glass} frei machen", "clear {glass}"),
    ("defrost", "off"): ("die Heizung für {glass} aus-schalten", "turn off the heating for {glass}"),
    ("set_window", "open"): ("{window} öffnen", "open {window}"),
    ("set_window", "close"): ("{window} schließen", "close {window}"),
    ("set_window", "ajar"): ("{window} einen Spalt öffnen", "open {window} a little"),
    ("set_window", "value"): ("{window} auf {value} Prozent öffnen", "open {window} to {value} percent"),
    ("set_trunk", "open"): ("den Kofferraum öffnen", "open the boot"),
    ("set_trunk", "close"): ("den Kofferraum schließen", "close the boot"),
    ("get_vehicle_status", ""): ("dir {item} sagen", "tell you {item}"),
    ("play_media", ""): ("etwas spielen", "play something"),
    ("play_media", "what"): ("{what} spielen", "play {what}"),
    ("play_media", "music"): ("Musik spielen", "play music"),
    ("play_media", "radio"): ("Radio spielen", "play the radio"),
    ("play_media", "podcast"): ("einen Podcast spielen", "play a podcast"),
    ("play_media", "audiobook"): ("ein Hörbuch spielen", "play an audiobook"),
    ("media_control", "pause"): ("die Wiedergabe an-halten", "pause the music"),
    ("media_control", "resume"): ("die Wiedergabe fort-setzen", "continue the music"),
    ("media_control", "stop"): ("die Wiedergabe beenden", "stop the music"),
    ("media_control", "next"): ("den nächsten Titel spielen", "play the next track"),
    ("media_control", "previous"): ("den vorigen Titel spielen", "play the previous track"),
    ("media_control", "repeat"): ("den Titel wiederholen", "repeat the track"),
    ("media_control", "shuffle"): ("die Titel in zufälliger Reihenfolge spielen", "play the tracks in random order"),
    ("navigate", ""): ("die Navigation starten", "start the navigation"),
    ("find_place", ""): ("nach einem Ort suchen", "search for a place"),
    ("get_traffic", ""): ("nach dem Verkehr sehen", "look up the traffic"),
    ("call_contact", ""): ("{name} an-rufen", "call {name}"),
    ("get_weather", ""): ("nach dem Wetter sehen", "look up the weather"),
    ("get_time", ""): ("dir die Uhrzeit sagen", "tell you the time"),
    ("set_alarm", ""): ("einen Wecker stellen", "set an alarm"),
    ("list_alarms", ""): ("die Wecker vor-lesen", "read out the alarms"),
    ("cancel_alarm", ""): ("den Wecker löschen", "delete the alarm"),
    ("cancel_alarm", "all"): ("alle Wecker löschen", "delete all alarms"),
    ("add_event", ""): ("in den Kalender ein-tragen", "add to the calendar"),
    ("list_events", ""): ("die Termine vor-lesen", "read out the calendar"),
    ("cancel_event", ""): ("aus dem Kalender löschen", "delete from the calendar"),
    ("cancel_event", "all"): ("alle Termine löschen", "delete all calendar entries"),
}
SEVERAL = {"set_alarm": ("{} Wecker stellen", "set {} alarms"), "cancel_alarm": ("{} Wecker löschen", "delete {} alarms")}
GLASS = {None: ("die Scheiben", "the windscreen and the rear window"), "front": ("die Frontscheibe", "the windscreen"),
         "rear": ("die Heckscheibe", "the rear window")}
ITEMS = {
    None: ("den Zustand des Autos", "the state of the car"), "fuel": ("den Tankstand", "the fuel level"),
    "battery": ("den Akkustand", "the battery level"), "range": ("die Reichweite", "the range"),
    "tire_pressure": ("den Reifendruck", "the tyre pressure"), "oil": ("den Ölstand", "the oil level"),
    "inside_temperature": ("die Innentemperatur", "the temperature inside"), "speed": ("die Geschwindigkeit", "the speed"),
    "windows": ("den Zustand der Fenster", "the state of the windows"),
    "doors": ("den Zustand der Türen", "the state of the doors"),
    "service": ("den nächsten Wartungstermin", "the date of the next service"),
}
# Things that go up and down: what it is, "higher" and "lower" in German, and what it is in English.
CONTROLS = {
    "set_temperature": ("die Temperatur", "höher", "niedriger", "the temperature"),
    "set_fan": ("die Lüftung", "stärker", "schwächer", "the fan"),
    "set_seat_heating": ("die Sitzheizung", "höher", "niedriger", "the seat heating"),
    "set_cabin_light": ("das Innenlicht", "heller", "dunkler", "the cabin light"),
    "set_volume": ("den Ton", "lauter", "leiser", "the volume"),
}
SEATS = {"driver": (" beim Fahrer", " for the driver"), "passenger": (" beim Beifahrer", " for the passenger"),
         "front": (" vorne", " in the front"), "rear": (" hinten", " in the back"), "all": (" überall", " everywhere"),
         None: ("", "")}
# Other things that the next sentence can call "it".
THINGS = {
    "set_climate": ("die Klimaanlage", "the climate control"), "defrost": ("die Scheibenheizung", "the defroster"),
    "set_trunk": ("den Kofferraum", "the boot"), "set_cabin_light": ("das Licht", "the light"),
    "play_media": ("die Musik", "the music"), "media_control": ("die Musik", "the music"),
    "set_alarm": ("den Wecker", "the alarm"),
}
QUESTIONS = {
    "set_temperature": ("Wie warm soll es sein?", "How warm should it be?"),
    "set_climate": ("Soll die Klimaanlage an oder aus?", "Climate control on or off?"),
    "set_fan": ("Welche Stufe soll die Lüftung haben?", "Which level for the fan?"),
    "set_seat_heating": ("Welche Stufe soll die Sitzheizung haben?", "Which level for the seat heating?"),
    "defrost": ("Soll ich das an- oder ausschalten?", "On or off?"),
    "set_window": ("Soll ich das Fenster öffnen oder schließen?", "Open or close the window?"),
    "set_trunk": ("Soll ich den Kofferraum öffnen oder schließen?", "Open or close the boot?"),
    "set_cabin_light": ("Wie soll das Licht sein?", "How should the light be?"),
    "media_control": ("Was soll ich mit der Wiedergabe machen?", "What should I do with the music?"),
    "set_volume": ("Wie laut soll es sein?", "How loud should it be?"),
    "navigate": ("Wohin soll ich navigieren?", "Where do you want to go?"),
    "call_contact": ("Wen soll ich anrufen?", "Who should I call?"),
    "set_alarm": ("Für wann soll ich den Wecker stellen?", "What time should the alarm be?"),
    "add_event": ("Was soll ich eintragen?", "What should I put into the calendar?"),
}
REASONS = {
    "cannot": ("Ich mache nichts. Das war kein Auftrag, oder ich kann es nicht.",
               "I do nothing. That was not a command, or I cannot do it."),
    "no_answer": ("Das weiß ich nicht. Ich kenne nur dieses Auto und die Uhrzeit.",
                  "I do not know that. I only know this car and the time."),
    "not_understood": ("Das habe ich nicht verstanden.", "I did not understand that."),
    "driving": ("Der Kofferraum geht nur im Stand auf.", "The boot only opens when the car stands still."),
    "child_lock": ("Die Kindersicherung ist an.", "The child lock is on."),
    "not_said": ("Das habe ich nicht sicher verstanden. Sag es bitte anders.",
                 "I am not sure I got that. Please say it in other words."),
    "other_place": ("Für welchen Platz im Auto genau?", "For which place in the car exactly?"),
    "has_not": ("Das hat dieses simulierte Auto nicht.", "This simulated car does not have that."),
    "exception": ("Ausnahmen verstehe ich nicht. Sag mir bitte einzeln, was ich machen soll.",
                  "I do not understand exceptions. Please tell me one by one what I should do."),
    "colors": ("Ich habe nur diese Farben: Rot, Grün, Blau, Gelb, Orange, Lila, Rosa und Weiß.",
               "I only have these colours: red, green, blue, yellow, orange, purple, pink and white."),
    "only_now": ("Ich kann nichts planen, das geht nur sofort.", "I cannot plan anything, I can only do it right now."),
    "said_no": ("Okay, dann mache ich nichts.", "Okay, then I do nothing."),
    "sorry": SORRY,
    "other_part": ("Den anderen Teil kann ich nicht.", "I cannot do the other part."),
    "which": ("Welchen Wecker meinst du? Sag zum Beispiel: „Verschieb den Wecker um 7 auf 9.“",
              "Which alarm do you mean? Say for example: “Move the alarm at 7 to 9.”"),
    "nothing_there": ("Ich habe nichts gefunden, was ich löschen könnte.", "I found nothing to delete."),
    "undone": ("Okay, es ist wieder wie vorher.", "Okay, everything is as it was before."),
    "not_undone": ("Es gibt nichts, was ich zurücknehmen kann.", "There is nothing that I can undo."),
    "call_ended": ("Okay, ich lege auf.", "Okay, I'll hang up."),
    "destination_ended": ("Okay, ich beende die Navigation.", "Okay, I'll stop the navigation."),
}
ALREADY = ("Das ist schon so:", "It is like that already:")                 # with the state of the car behind it
LIMIT = ("Weiter geht es nicht:", "That is the limit:")
ROOF_OPEN = ("Das Schiebedach ist noch offen.", "The sunroof is still open.")
QUESTION_WORDS = re.compile(r"\W*(wer|wen|wem|was|wann|wo|woher|warum|wieso|weshalb|wie|wieviel|welche[mnrs]?|"
                            r"who|whom|whose|what|when|where|why|how|which)\b", re.IGNORECASE)
CAN_DO = ("Ich kann: Klima, Sitze, Fenster, Kofferraum, Licht, Musik, Navigation, Telefon, Wecker und Kalender. "
          "Fragen kannst du mich nach der Uhrzeit und dem Auto.",
          "I can do: climate, seats, windows, boot, light, music, navigation, phone, alarms and calendar. "
          "You can ask me about the time and the car.")
OFFLINE = ("Das geht hier nicht, denn diese Demo arbeitet ohne Internet.",
           "That does not work here, because this demo runs without the internet.")
MEANT = {                                       # "If you mean the weather: ...": the car was not sure, but an answer is harmless
    "get_weather": ("das Wetter meinst", "you mean the weather"), "get_traffic": ("den Verkehr meinst", "you mean the traffic"),
    "find_place": ("einen Ort suchst", "you are looking for a place"), "get_time": ("die Uhrzeit meinst", "you mean the time"),
    "list_alarms": ("die Wecker meinst", "you mean the alarms"), "list_events": ("den Kalender meinst", "you mean the calendar"),
}
# A question about the car is about the same thing as a command: "Is the light on?" - "Turn it off".
ABOUT = {"windows": "set_window", "boot": "set_trunk", "light": "set_cabin_light", "fan": "set_fan",
         "climate": "set_climate", "seat_heating": "set_seat_heating", "inside_temperature": "set_temperature",
         "defrost": "defrost", "media": "play_media", "volume": "set_volume"}
STATE = {function: item for item, function in ABOUT.items() if item != "media"}                             # and the other way
# Where the simulated car keeps the value of a function: one for every area, except for the volume.
HAS_VALUE = {"set_temperature": "temperature", "set_fan": "fan", "set_seat_heating": "seat_heating", "set_cabin_light": "light",
             "set_volume": "volume"}


def thing(function: str, args: dict, zone: str | None, german: bool) -> str | None:
    """What a command was about, if the next sentence can call it "it": "the light in the back"."""
    if args.get("item") == "doors":                                         # the car cannot open them, and it will say so
        return "die Türen" if german else "the doors"
    if function == "get_vehicle_status":
        function, zone = ABOUT.get(args.get("item"), function), (zone or "all") if args.get("item") == "windows" else None
    if function == "set_window":
        return WINDOWS[zone or WITHOUT_PLACE[function]][not german]
    control = CONTROLS.get(function)
    names = THINGS.get(function) or (control and (control[0], control[3]))
    return names[not german] + SEATS.get(zone, ("", ""))[not german] if names else None


def as_written(words: str, said: str) -> str:
    """Words of the driver in the way they were written: "münchen" -> "München", "6 januar" -> "6. Januar"."""
    every = words.split()
    for end in range(len(every), 0, -1):                                    # the words do not have to stand side by side
        if end < len(every) and every[end - 1].isdigit() and re.fullmatch(r"[0-5]\d", every[end]):       # "7 30" stays together
            continue
        letters = r"[\W_]+".join(map(re.escape, every[:end])).replace(r"\.", "[.,]")                    # "7,15" is "7.15" here
        found = re.search(rf"(?<!\w){letters}(?!\w)", said, re.IGNORECASE)
        if found:
            at_start = found.start() == 0 and every[0] in FILLER            # "At 7": only a capital letter because it comes first
            first = found[0][0].lower() + found[0][1:] if at_start else found[0]
            return f"{first} {as_written(' '.join(every[end:]), said)}".strip()
    return f"{every[0]} {as_written(' '.join(every[1:]), said)}".strip() if every else ""


def _number(value: float, german: bool) -> str:
    return f"{value:g}".replace(".", "," if german else ".")


def _amount(function: str, args: dict, german: bool) -> str:
    """The number with its unit: "22 Grad", "Stufe 3", and "2 Stufen" if it is a difference."""
    number, one = _number(args["value"], german), args["value"] == 1
    if function in ("set_fan", "set_seat_heating") and args.get("unit") != "percent":
        if args.get("change") in ("up", "down"):
            return number + ((" Stufe" if one else " Stufen") if german else " level" if one else " levels")
        return ("Stufe " if german else "level ") + number
    if function == "set_temperature":
        return number + (" Grad" if german else " degree" if one else " degrees")
    return number + (" Prozent" if german else " percent")


def _control_german(function: str, args: dict) -> str:
    """The phrase for something that goes up and down: "die Lüftung hinten auf Stufe 3 stellen"."""
    what, higher, lower, _ = CONTROLS[function]
    what += SEATS[args.get("zone", WITHOUT_PLACE.get(function))][0]
    change, amount = args.get("change"), _amount(function, args, True) if "value" in args else ""
    color = f"auf {COLORS[args['color']]}" if "color" in args else ""
    if change in ("off", "mute"):
        return f"{what} aus-schalten"
    if change == "unmute" or (change == "on" and not color and not amount):
        return f"{what} ein-schalten"
    if change in ("up", "down"):
        how = (f"um {amount} " if amount else "") + (higher if change == "up" else lower)
    else:
        how = f"auf {amount}" if amount else {"max": "auf das Maximum", "min": "auf das Minimum"}.get(change, "")
    return f"{what} {' und '.join(filter(None, (color, how)))} stellen"


def _control_english(function: str, args: dict) -> str:
    """The same in English: "set the fan to level 3 in the back"."""
    what, where = CONTROLS[function][3], SEATS[args.get("zone", WITHOUT_PLACE.get(function))][1]
    change, color, amount = args.get("change"), args.get("color"), _amount(function, args, False) if "value" in args else ""
    if change in ("mute", "unmute"):
        return "mute the sound" if change == "mute" else "turn the sound back on"
    if change == "off" or (change == "on" and not color and not amount):
        return f"turn {change} {what}{where}"
    if change in ("up", "down"):
        how = f" by {amount}" if amount else ""
        return (f"set {what} to {color} and turn it {change}" if color else f"turn {change} {what}") + how + where
    end = amount or {"max": "the maximum", "min": "the minimum"}.get(change, "")
    return f"set {what} to {' and '.join(filter(None, (color, end)))}{where}"


def phrase(function: str, args: dict, german: bool) -> tuple[str, str]:
    """A function call in words, and the details behind it: ("die Navigation starten", ": München")."""
    if function in CONTROLS:
        return (_control_german if german else _control_english)(function, args), ""
    texts = {name: value for name, value in args.items() if BY_NAME[function].arg(name).kind == "text"}
    if function == "play_media":
        key = args.get("kind") or ("what" if texts else "")
    elif "value" in args:                                                   # only the windows have one
        key = "value" if args["value"] else "close"
    else:
        key = args.get("change") or args.get("action") or ("all" if function.startswith("cancel") and not texts else "")
    template, zone = PHRASES[function, key][not german], args.get("zone")
    words = template.format(
        glass=GLASS[zone][not german] if function == "defrost" else "",
        window=WINDOWS[zone or WITHOUT_PLACE[function]][not german] if function == "set_window" else "",
        item=ITEMS[args.get("item")][not german], value=_number(args.get("value", 0), german), what=texts.get("what"),
        name=texts.get("name"))
    details = [value for name, value in texts.items() if f"{{{name}}}" not in template]
    when = texts.get("when", "")
    times = each_time(normalise(when, "de" if german else "en"), when) if function in SEVERAL else []
    if len(times) > 1:                                                      # "Wake me up on Monday and Tuesday at 7"
        number = {2: ("zwei", "two"), 3: ("drei", "three")}.get(len(times), (len(times), len(times)))
        words = SEVERAL[function][not german].format(number[not german])
        parts = [re.split(r"(?<=\b(?:at|um))\s", time) for time in times]  # "at 7 and 7:30": here "at 7:30" stands nowhere
        *first, last = [" ".join(as_written(part, when) for part in time) for time in parts]
        details = [f"{', '.join(first)} {'und' if german else 'and'} {last}"]
    return words, ": " + ", ".join(details) if details else ""


def infinitive(words: str) -> str:
    """The German phrase without the mark in its verb; a "-" in the words of the driver stays."""
    rest, verb = words.rsplit(" ", 1)
    return f"{rest} {verb.replace('-', '')}"


def shall_i(function: str, args: dict, german: bool) -> str:
    """The question before an action: "Soll ich das Schiebedach öffnen?"."""
    words, details = phrase(function, args, german)
    return f"Soll ich {infinitive(words)}{details}?" if german else f"Shall I {words}{details}?"


def asked(verdict: Verdict, german: bool) -> str:
    """The question of the car that the driver answers with yes or no."""
    if verdict.reason != "several":
        return shall_i(verdict.function, verdict.args, german)
    which = " ".join(verdict.args.values())
    if german:
        return f"Das sind mehrere Einträge. Soll ich alle{f' mit „{which}“' if which else ''} löschen?"
    return f"That is more than one entry. Shall I delete all of them{f' with “{which}”' if which else ''}?"


def i_do(function: str, args: dict, german: bool) -> str:
    """The sentence for an action: "Okay, ich öffne das Schiebedach."."""
    words, details = phrase(function, args, german)
    if not german:
        return f"Okay, I'll {words}{details}."
    rest, verb = words.rsplit(" ", 1)
    moves, _, verb = verb.rpartition("-")
    return f"Okay, ich {verb[:-1]} {rest} {moves}".rstrip() + f"{details}."


def _at_place(function: str, zone: str, value: float, german: bool) -> str:
    """How it is at one place: "The cabin light in the back is off.", "Beim Fahrer sind es 28 Grad."."""
    amount, where = _amount(function, {"value": round(value, 1)}, german), SEATS[zone][not german]
    if function == "set_temperature":
        return f"{where[1].upper()}{where[2:]} sind es {amount}." if german else f"It is {amount}{where}."
    name = CONTROLS[function][0 if german else 3] + where
    how = f"{'steht auf' if german else 'is at'} {amount}" if value else "ist aus" if german else "is off"
    return f"{name[0].upper()}{name[1:]} {how}."


def state_of(function: str, args: dict, car: dict, german: bool, now: datetime) -> str:
    """How the thing of a command is now: "Das Fahrerfenster ist zu.", "The volume is at 100 percent."."""
    zone = args.get("zone") or WITHOUT_PLACE.get(function, "all")
    values = car["windows"] if function == "set_window" else car.get(HAS_VALUE.get(function))
    here = {values[part] for part in parts_of(function, zone)} if isinstance(values, dict) else set()
    if function != "set_window":
        if len(here) == 1 and zone != "all" and "color" not in args:
            return _at_place(function, zone, here.pop(), german)
        return told("get_vehicle_status", {"item": STATE[function]}, car, german, now)[0]
    if len(here) > 1:
        return told("get_vehicle_status", {"item": "windows"}, car, german, now)[0]
    name, value, many = WINDOWS[zone][not german], here.pop(), zone in ("all", "front", "rear")
    verb = ("sind" if many else "ist") if german else "are" if many else "is"
    how = {0: ("zu", "closed"), 100: ("offen", "open")}.get(value, (f"zu {value:g} Prozent offen", f"{value:g} percent open"))
    return f"{name[0].upper()}{name[1:]} {verb} {how[not german]}."


def your(words: str) -> str:
    """"mein Bruder" is "dein Bruder" when the car says it."""
    return re.sub(r"\b(?:([Mm])ein(e[nmrs]?)?|([Mm])y)\b",
                  lambda m: f"{'D' if m[1] == 'M' else 'd'}ein{m[2] or ''}" if m[1] else "Your" if m[3] == "M" else "your", words)


# For a window that is open further than the driver wants: "Close it a bit" - "Okay, I'll set the driver's window to 30 percent."
_SETS = ((r"öffne (.+) einen Spalt", r"schließe \1 bis auf einen Spalt"), ("einen Spalt öffnen", "bis auf einen Spalt schließen"),
         (r"open (.+) a little", r"close \1 almost completely"), ("ich öffne ", "ich stelle "),
         ("Prozent öffnen", "Prozent stellen"), ("I'll open ", "I'll set "), ("Shall I open ", "Shall I set "))


def reply(verdict: Verdict, said: str, car: dict, german: bool, now: datetime, closes: bool = False) -> tuple[str, str]:
    """The sentence for the driver, and a small note below it."""
    words, note = _words(verdict, said, car, german, now)
    for opens, sets in _SETS if closes else ():
        words = re.sub(opens, sets, words)
    if re.search(r"heizung|heating|heater", said, re.IGNORECASE):           # "Mach die Heizung an": the function is the same
        words = re.sub("Klimaanlage", "Heizung", re.sub("climate control", "heating", words))
    return words, note


def _words(verdict: Verdict, said: str, car: dict, german: bool, now: datetime) -> tuple[str, str]:
    function = verdict.function
    args = {name: your(as_written(value, said)) if BY_NAME[function].arg(name).kind == "text" else value
            for name, value in verdict.args.items()}
    if verdict.action == RUN and function in TELLS:
        words, details = phrase(function, args, german) if function in LOOK_UP else ("", "")
        if verdict.reason == "meant":
            item = ITEMS[args.get("item")]
            what = MEANT.get(function) or (f"{item[0]} meinst", f"you mean {item[1]}")
            start = f"Falls du {what[0]}: " if german else f"If {what[1]}: "
        elif words:
            start = f"Ich soll {infinitive(words)}{details}. " if german else f"You want me to {words}{details}. "
        else:
            start = ""
        answer, note = (OFFLINE[not german], "") if words else told(function, args, car, german, now)
        return start + answer, note
    roof_open = function == "set_window" and args == {"change": "close", "zone": "all"} and car["windows"]["sunroof"]
    note = ROOF_OPEN[not german] if roof_open else ""
    if verdict.reason == "already":
        start = LIMIT if args.get("change") in ("up", "down", "max", "min") else ALREADY
        return f"{start[not german]} {state_of(function, args, car, german, now)}", note
    if verdict.action == RUN and function:
        limit = f" {LIMIT[not german]} {state_of(function, args, car, german, now)}" if verdict.reason == "limit" else ""
        return i_do(function, args, german) + limit, note
    if verdict.reason == "other_part":
        return "", REASONS["other_part"][not german]
    if verdict.action == ASK and verdict.reason in CONFIRM:
        why = REASONS["only_now"][not german] + " " if verdict.reason == "only_now" else ""
        return why + asked(replace(verdict, args=args), german), ""
    if verdict.action == ASK and verdict.reason == "missing":
        return QUESTIONS.get(function, ("Was genau soll ich tun?", "What exactly should I do?"))[not german], ""
    if verdict.reason == "out_of_range":
        arg = BY_NAME[function].arg("value")
        low, high = (0, 100) if args.get("unit") == "percent" else (arg.low, arg.high)
        if args.get("change") in ("up", "down") and args["value"] > 0:      # "20 degrees warmer"
            return (f"Das ist zu viel. Es geht nur von {low:g} bis {high:g}." if german else
                    f"That is too much. It only goes from {low:g} to {high:g}."), ""
        return (f"Das geht nur von {low:g} bis {high:g}." if german else f"That only works from {low:g} to {high:g}."), ""
    reason = "no_answer" if verdict.reason == "cannot" and QUESTION_WORDS.match(said) else verdict.reason
    return REASONS[reason][not german], CAN_DO[not german] if reason in ("cannot", "no_answer", "not_understood") else ""
