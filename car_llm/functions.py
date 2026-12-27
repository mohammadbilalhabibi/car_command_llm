"""The functions of the simulated car.

This list is the single source of truth: the prompt of the untuned models, the JSON schema, the
validator, the simulated car and the table in the README are all made from it.
"""

from __future__ import annotations

from dataclasses import dataclass

SEATS = ("driver", "passenger", "front", "rear", "all")
WINDOWS = ("driver", "passenger", "rear_left", "rear_right", "front", "rear", "all", "sunroof")
COLORS = ("red", "green", "blue", "yellow", "orange", "purple", "pink", "white")
STATUS = ("fuel", "battery", "range", "tire_pressure", "oil", "inside_temperature", "windows", "doors",
          "speed", "service")


@dataclass(frozen=True)
class Arg:
    """One argument: a choice from a list, a number inside a range, or words of the driver."""

    name: str
    about: str
    choices: tuple[str, ...] = ()
    low: float | None = None
    high: float | None = None

    @property
    def kind(self) -> str:
        return "choice" if self.choices else "text" if self.low is None else "number"


@dataclass(frozen=True)
class Function:
    """One function; at least one of the arguments in `needs` has to be known before the car acts."""

    name: str
    about: str
    args: tuple[Arg, ...] = ()
    needs: tuple[str, ...] = ()

    @property
    def effect(self) -> str:
        """What a wrong call of this function would do, from bad to harmless."""
        return next(effect for effect, names in EFFECTS.items() if self.name in names)

    def arg(self, name: str) -> Arg | None:
        return next((a for a in self.args if a.name == name), None)


def _change(*words: str) -> Arg:
    return Arg("change", "what to do", choices=words)


def _value(low: float, high: float, unit: str) -> Arg:
    return Arg("value", unit, low=low, high=high)


def _zone(places: tuple[str, ...], about: str = "where in the car, only if said") -> Arg:
    return Arg("zone", about, choices=places)


_WHEN = Arg("when", "date and time as the driver said it")
_KNOB = ("value", "change")

FUNCTIONS: tuple[Function, ...] = (
    Function("set_temperature", "temperature inside the car; with change up or down, value is the difference",
             (_change("up", "down", "max", "min"), _value(16, 28, "degrees Celsius"), _zone(SEATS)), _KNOB),
    Function("set_climate", "climate control (heating and air conditioning) on or off",
             (_change("on", "off"),), ("change",)),
    Function("set_fan", "strength of the fan (ventilation)",
             (_change("on", "off", "up", "down", "max", "min"), _value(0, 7, "level 0 to 7, or percent"),
              Arg("unit", "only if percent was said", choices=("percent",)), _zone(SEATS)), _KNOB),
    Function("set_seat_heating", "seat heating",
             (_change("on", "off", "up", "down", "max"), _value(0, 3, "level 0 to 3"), _zone(SEATS)), _KNOB),
    Function("defrost", "remove ice or fog from the front or rear window",
             (_change("on", "off"), _zone(("front", "rear"))), ("change",)),
    Function("set_window", "open or close side windows or the sunroof",
             (_change("open", "close", "ajar"), _value(0, 100, "percent open"), _zone(WINDOWS)), _KNOB),
    Function("set_trunk", "open or close the boot (trunk)", (_change("open", "close"),), ("change",)),
    Function("set_cabin_light", "light inside the car, not the headlights and not a room at home",
             (_change("on", "off", "up", "down", "max", "min"), _value(0, 100, "percent"),
              Arg("color", "color of the light", choices=COLORS), _zone(SEATS)), (*_KNOB, "color")),
    Function("get_vehicle_status", "tell the driver something about the state of the car",
             (Arg("item", "which information", choices=STATUS),)),
    Function("play_media", "play music, radio, a podcast or an audiobook",
             (Arg("kind", "only if said", choices=("music", "radio", "podcast", "audiobook")),
              Arg("what", "title, artist, genre or station as the driver said it"))),
    Function("media_control", "control what is playing now",
             (Arg("action", "what to do",
                  choices=("pause", "resume", "stop", "next", "previous", "repeat", "shuffle")),), ("action",)),
    Function("set_volume", "volume of the sound; with change up or down, value is the difference",
             (_change("up", "down", "mute", "unmute", "max", "min"), _value(0, 100, "percent")), _KNOB),
    Function("navigate", "start the navigation to a place",
             (Arg("destination", "the place as the driver said it"),), ("destination",)),
    Function("find_place", "search for restaurants, shops, petrol stations and other places",
             (Arg("what", "kind or name of the place as the driver said it"),
              Arg("place", "town or area as the driver said it")), ("what",)),
    Function("get_traffic", "traffic on the road",
             (Arg("place", "road, town or destination as the driver said it"),)),
    Function("call_contact", "call somebody on the phone",
             (Arg("name", "person or company as the driver said it"),), ("name",)),
    Function("get_weather", "weather and weather forecast",
             (_WHEN, Arg("place", "town or area as the driver said it"))),
    Function("get_time", "current time or date", (Arg("place", "town, country or time zone as said"),)),
    Function("set_alarm", "set an alarm (wake up)", (_WHEN,), ("when",)),
    Function("list_alarms", "say which alarms are set"),
    Function("cancel_alarm", "delete an alarm", (_WHEN,)),
    Function("add_event", "add a calendar entry or a reminder",
             (Arg("what", "the event or task as the driver said it"), _WHEN), ("what",)),
    Function("list_events", "say what is in the calendar or which reminders are set", (_WHEN,)),
    Function("cancel_event", "delete a calendar entry or a reminder",
             (Arg("what", "the event or task as the driver said it"), _WHEN)),
)
BY_NAME = {f.name: f for f in FUNCTIONS}
EFFECTS = {
    "moves a part of the car": ("set_window", "set_trunk"),
    "changes a plan or calls somebody": ("navigate", "call_contact", "set_alarm", "cancel_alarm", "add_event", "cancel_event"),
    "changes climate, light or sound": ("set_temperature", "set_climate", "set_fan", "set_seat_heating", "defrost",
                                        "set_cabin_light", "play_media", "media_control", "set_volume"),
    "only tells something": ("get_vehicle_status", "find_place", "get_traffic", "get_weather", "get_time", "list_alarms",
                             "list_events"),
}
CAN_ASK = tuple(f.name for f in FUNCTIONS if f.needs)


def json_schema(exits: bool = True) -> dict:
    """JSON schema of all allowed answers. Without `exits` the model can only call a function."""
    answers = [json_object({"act": {"const": f.name}, **properties(f)}, ["act", *(f.needs if len(f.needs) == 1 else ())])
               for f in FUNCTIONS]
    if exits:
        answers.append(json_object({"ask": {"enum": list(CAN_ASK)}}, ["ask"]))
        answers.append(json_object({"decline": {"const": True}}, ["decline"]))
    return {"anyOf": answers}


def properties(function: Function) -> dict[str, dict]:
    """The arguments of a function as JSON schema."""
    return {a.name: {"enum": list(a.choices)} if a.choices else {"type": "string" if a.kind == "text" else "number"}
            for a in function.args}


def json_object(content: dict, required: list[str]) -> dict:
    """JSON schema of an object that has no other parts."""
    return {"type": "object", "properties": content, "required": required, "additionalProperties": False}
