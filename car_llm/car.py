"""A simulated car: the only thing that is ever controlled in this project."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

SIDE_WINDOWS = ("driver", "passenger", "rear_left", "rear_right")
AREAS = ("driver", "passenger", "rear")
_WINDOWS_OF = {"front": ("driver", "passenger"), "rear": ("rear_left", "rear_right"), "all": SIDE_WINDOWS}
_AREAS_OF = {"front": ("driver", "passenger"), "all": AREAS}
STEP = {"temperature": 1, "fan": 1, "seat_heating": 1, "light": 20, "volume": 10}


@dataclass
class Car:
    """The state of the car. `apply` changes it; it only gets calls that the validator let through."""

    speed: int = 0
    child_lock: bool = False
    temperature: dict = field(default_factory=lambda: {"driver": 21, "passenger": 21, "rear": 21})
    climate: bool = True
    fan: dict = field(default_factory=lambda: {"driver": 2, "passenger": 2, "rear": 2})
    seat_heating: dict = field(default_factory=lambda: {"driver": 0, "passenger": 0, "rear": 0})
    defrost: dict = field(default_factory=lambda: {"front": False, "rear": False})
    windows: dict = field(default_factory=lambda: {**dict.fromkeys(SIDE_WINDOWS, 0), "sunroof": 0})
    trunk: bool = False
    light: dict = field(default_factory=lambda: {"driver": 0, "passenger": 0, "rear": 0})
    light_color: str = "white"
    volume: int = 30
    muted: bool = False
    media: str = "radio"
    playing: bool = True
    destination: str = ""
    call: str = ""
    alarms: list = field(default_factory=list)
    events: list = field(default_factory=list)
    screen: str = ""

    def state(self) -> dict:
        """The state as plain data, for the web page."""
        return asdict(self)

    def apply(self, function: str, args: dict) -> None:
        """Carries out one function call."""
        getattr(self, f"_{function}", self._show)(function=function, **args)

    # --- values that go up and down ----------------------------------------------------------------------

    @staticmethod
    def _next(now: float, change: str | None, value: float | None, low: float, high: float, step: float) -> float:
        """The new value of a control that has a range: absolute, step up or down, or one of the ends."""
        if change in ("up", "down"):
            step = step if value is None else value
            now = now + step if change == "up" else now - step
        elif value is not None:
            now = value
        elif change in ("max", "min", "off"):
            now = high if change == "max" else low
        elif change == "on":
            now = max(now, (low + high) // 2)
        return min(high, max(low, now))

    def _turn(self, areas: dict, zone: str | None, *rest: float | str | None) -> None:
        for area in _AREAS_OF.get(zone or "all", (zone,)):
            areas[area] = self._next(areas[area], *rest)

    def _set_temperature(self, function: str, change: str | None = None, value: float | None = None,
                         zone: str | None = None) -> None:
        self.climate = True
        self._turn(self.temperature, zone, change, value, 16, 28, STEP["temperature"])

    def _set_climate(self, function: str, change: str) -> None:
        self.climate = change == "on"

    def _set_fan(self, function: str, change: str | None = None, value: float | None = None,
                 unit: str | None = None, zone: str | None = None) -> None:
        if unit == "percent" and value is not None:
            value = value * 7 / 100
        self._turn(self.fan, zone, change, value, 0, 7, STEP["fan"])

    def _set_seat_heating(self, function: str, change: str | None = None, value: float | None = None,
                          zone: str | None = None) -> None:
        self._turn(self.seat_heating, zone or "driver", change, value, 0, 3, STEP["seat_heating"])

    def _set_cabin_light(self, function: str, change: str | None = None, value: float | None = None,
                         color: str | None = None, zone: str | None = None) -> None:
        if color:
            self.light_color = color
            change = change or ("on" if value is None else None)
        self._turn(self.light, zone, change, value, 0, 100, STEP["light"])

    def _set_volume(self, function: str, change: str | None = None, value: float | None = None) -> None:
        self.muted = change == "mute"
        if change not in ("mute", "unmute"):
            self.volume = self._next(self.volume, change, value, 0, 100, STEP["volume"])

    # --- things that open and close ---------------------------------------------------------------------

    def _set_window(self, function: str, change: str | None = None, value: float | None = None,
                    zone: str | None = None) -> None:
        opening = value if value is not None else {"open": 100, "close": 0, "ajar": 10}[change]
        for window in _WINDOWS_OF.get(zone or "driver", (zone or "driver",)):
            self.windows[window] = opening

    def _set_trunk(self, function: str, change: str) -> None:
        self.trunk = change == "open"

    def _defrost(self, function: str, change: str, zone: str | None = None) -> None:
        for glass in (zone,) if zone else ("front", "rear"):
            self.defrost[glass] = change == "on"

    # --- media, phone, navigation, calendar -------------------------------------------------------------

    def _play_media(self, function: str, kind: str | None = None, what: str | None = None) -> None:
        self.media, self.playing, self.muted = what or kind or "music", True, False

    def _media_control(self, function: str, action: str) -> None:
        self.playing = action not in ("pause", "stop")
        self.screen = f"media: {action}"

    def _navigate(self, function: str, destination: str) -> None:
        self.destination = destination

    def _call_contact(self, function: str, name: str) -> None:
        self.call = name

    def _set_alarm(self, function: str, when: str) -> None:
        self.alarms.append(when)

    def _cancel_alarm(self, function: str, when: str | None = None) -> None:
        self.alarms = [a for a in self.alarms if when and when not in a]

    def _add_event(self, function: str, what: str, when: str | None = None) -> None:
        self.events.append(f"{what} ({when})" if when else what)

    def _cancel_event(self, function: str, what: str | None = None, when: str | None = None) -> None:
        """Deletes the next or the last entry, the entries with these words, or (without any detail) all of them."""
        if what and re.match(r"next|upcoming|first|nächste|kommende|erste", what):
            del self.events[:1]
        elif what and re.match(r"last|latest|past|letzte", what):
            del self.events[-1:]
        else:
            self.events = [e for e in self.events if any(part and part not in e for part in (what, when))]

    def _show(self, function: str, **args: object) -> None:
        """Questions (weather, traffic, status ...) only change what the screen shows."""
        self.screen = " ".join([function, *(str(v) for v in args.values())])
