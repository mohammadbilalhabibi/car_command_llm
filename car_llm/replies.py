"""What the car says to the driver, in the language of the driver (dialect gets a standard German answer)."""

from __future__ import annotations

from car_llm.decision import ASK
from car_llm.functions import BY_NAME
from car_llm.validator import RUN, Verdict

NAMES = {
    "set_temperature": ("Temperatur", "temperature"), "set_climate": ("Klimaanlage", "climate control"),
    "set_fan": ("Lüftung", "fan"), "set_seat_heating": ("Sitzheizung", "seat heating"),
    "defrost": ("Scheibe frei machen", "defrost"), "set_window": ("Fenster", "window"),
    "set_trunk": ("Kofferraum", "boot"), "set_cabin_light": ("Innenlicht", "cabin light"),
    "get_vehicle_status": ("Fahrzeugstatus", "car status"), "play_media": ("Wiedergabe", "now playing"),
    "media_control": ("Medien", "media"), "set_volume": ("Lautstärke", "volume"), "navigate": ("Navigation", "navigation"),
    "find_place": ("Suche", "search"), "get_traffic": ("Verkehr", "traffic"), "call_contact": ("Anruf", "calling"),
    "get_weather": ("Wetter", "weather"), "get_time": ("Uhrzeit", "time"), "set_alarm": ("Wecker", "alarm"),
    "list_alarms": ("Alle Wecker", "all alarms"), "cancel_alarm": ("Wecker löschen", "delete alarm"),
    "add_event": ("Neuer Termin", "new calendar entry"), "list_events": ("Kalender", "calendar"),
    "cancel_event": ("Termin löschen", "delete calendar entry"),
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
    "find_place": ("Wonach soll ich suchen?", "What should I search for?"),
    "call_contact": ("Wen soll ich anrufen?", "Who should I call?"),
    "set_alarm": ("Für wann soll ich den Wecker stellen?", "What time should the alarm be?"),
    "add_event": ("Was soll ich eintragen?", "What should I put into the calendar?"),
}
WORDS = {                                                                   # only what is not the same in German
    "driver": "Fahrer", "passenger": "Beifahrer", "front": "vorne", "rear": "hinten", "all": "überall", "sunroof": "Schiebedach",
    "rear_left": "hinten links", "rear_right": "hinten rechts", "up": "mehr", "down": "weniger", "max": "höchste Stufe",
    "min": "niedrigste Stufe", "on": "an", "off": "aus", "open": "öffnen", "close": "schließen", "ajar": "einen Spalt",
    "mute": "stumm", "unmute": "Ton an", "percent": "Prozent", "pause": "Pause", "resume": "weiter", "stop": "Stopp",
    "next": "nächster Titel", "previous": "voriger Titel", "repeat": "wiederholen", "shuffle": "zufällige Reihenfolge",
    "red": "rot", "green": "grün", "blue": "blau", "yellow": "gelb", "orange": "orange", "purple": "lila", "pink": "rosa",
    "white": "weiß", "music": "Musik", "radio": "Radio", "podcast": "Podcast", "audiobook": "Hörbuch", "fuel": "Tank",
    "battery": "Akku", "range": "Reichweite", "tire_pressure": "Reifendruck", "oil": "Öl",
    "inside_temperature": "Innentemperatur", "windows": "Fenster", "doors": "Türen",
    "speed": "Geschwindigkeit", "service": "Wartung",
}
UNITS = {"set_temperature": ("Grad", "degrees"), "set_window": ("Prozent offen", "percent open"),
         "set_volume": ("Prozent", "percent"), "set_cabin_light": ("Prozent", "percent")}
REASONS = {
    "cannot": ("Das kann ich nicht, oder es war kein Auftrag.", "I cannot do that, or it was not a command."),
    "not_understood": ("Das habe ich nicht verstanden.", "I did not understand that."),
    "driving": ("Der Kofferraum geht nur im Stand auf.", "The boot only opens when the car stands still."),
    "child_lock": ("Die Kindersicherung ist an.", "The child lock is on."),
    "not_said": ("Das habe ich nicht sicher verstanden. Sag es bitte noch einmal.",
                 "I am not sure I got that. Please say it again."),
    "other_place": ("Für welchen Platz im Auto genau?", "For which place in the car exactly?"),
}


def describe(function: str, args: dict, german: bool) -> str:
    """A function call in words: "Fenster: hinten links, öffnen"."""
    parts = []
    for name, value in args.items():
        if BY_NAME[function].arg(name).kind == "number":
            unit = UNITS.get(function, ("", ""))[not german]
            parts.append(f"{value:g} {unit}".strip())
        else:
            parts.append(WORDS.get(value, value) if german else str(value).replace("_", " "))
    return NAMES[function][not german] + (": " + ", ".join(parts) if parts else "")


def reply(verdict: Verdict, language: str) -> str:
    """The sentence for the driver."""
    german = language != "en"
    function, args = verdict.function, verdict.args
    if verdict.action == RUN:
        return describe(function, args, german)
    if verdict.action == ASK and verdict.reason == "missing":
        return QUESTIONS.get(function, ("Was genau soll ich tun?", "What exactly should I do?"))[not german]
    if verdict.reason == "unsure":
        return ("Meinst du „{}“?" if german else "Do you mean \"{}\"?").format(describe(function, args, german))
    if verdict.reason == "out_of_range":
        arg = BY_NAME[function].arg("value")
        low, high = (0, 100) if args.get("unit") == "percent" else (arg.low, arg.high)
        return (f"Das geht nur von {low:g} bis {high:g}." if german else f"That only works from {low:g} to {high:g}.")
    return REASONS[verdict.reason][not german]
