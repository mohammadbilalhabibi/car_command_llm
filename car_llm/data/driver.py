"""T4: English driver commands from MultilingualDriverCommands, made by another project's generator (MIT licence).

The data set has 64 intents. Only the function is compared, because its parameters are incomplete.
"""

from __future__ import annotations

import csv
import random
import re
from pathlib import Path

from car_llm.data.example import Example
from car_llm.decision import ACT, DECLINE, Decision
from car_llm.text import normalise

# intent -> the function that is right, then others that are also fine
FUNCTIONS_OF = {
    "ac_control": ("set_climate", "set_temperature", "set_fan"),
    "battery_status_query": ("get_vehicle_status",),
    "cabin_light_control": ("set_cabin_light",),
    "call_control": ("call_contact",),
    "defrost_set": ("defrost",),
    "fuel_range_query": ("get_vehicle_status",),
    "maintenance_status_query": ("get_vehicle_status",),
    "media_repeat_set": ("media_control",),
    "media_shuffle_set": ("media_control",),
    "media_stop": ("media_control", "set_volume"),
    "mute_control": ("set_volume", "media_control"),
    "nav_start": ("navigate", "find_place"),
    "next_track": ("media_control", "play_media"),
    "play_music": ("play_media", "media_control"),
    "previous_track": ("media_control", "play_media"),
    "radio_control": ("play_media", "media_control"),
    "seat_heater_set": ("set_seat_heating",),
    "sunroof_close": ("set_window",),
    "sunroof_open": ("set_window",),
    "temperature_set": ("set_temperature", "set_climate"),
    "tire_pressure_query": ("get_vehicle_status",),
    "trunk_close": ("set_trunk",),
    "trunk_open": ("set_trunk",),
    "volume_set": ("set_volume", "media_control"),
    "window_set": ("set_window",),
}
# This car cannot do these things.
UNSUPPORTED = set("""adaptive_cruise_distance_set auto_hold_set camera_view_set cruise_control door_lock_set
door_unlock_all drive_mode_control fog_lights_set front_lights_control fuel_cap_open glovebox_open hazard_lights_set
hud_set lane_keep_assist_set language_set memory_position_control message_control mirror_fold_set mirror_heat_set nav_cancel
odometer_query park_distance_alert_set phone_connection_control recirculation_set regen_level_set seat_vent_set speed_limiter_set
start_stop_set trip_query trip_reset voice_assistant_set wheel_heater_set window_child_lock_set wipers_set chitchat""".split())
# Left out: dashboard_brightness_set (is it a cabin light?), media_source_set and warning_explain (two answers are
# possible), system_help (its sentences ask for anything, also for functions that this car has).


def corrections() -> dict[str, tuple[Decision, tuple[str, ...]] | None]:
    """The corrections in t4_checked.txt: id -> right answer and other accepted functions, or None (left out)."""
    found: dict[str, tuple[Decision, tuple[str, ...]] | None] = {}
    for line in Path(__file__).with_name("t4_checked.txt").read_text(encoding="utf-8").splitlines():
        kind, _, rest = line.partition("#")[0].strip().partition(" ")
        if not kind:
            continue
        names, colon, ids = rest.partition(":")
        functions = names.split() if colon else []
        answer = None if kind == "drop" else (Decision(kind, *functions[:1]), tuple(functions[1:]))
        found |= {f"t4-{n}": answer for n in (ids if colon else rest).split()}
    return found


def read_driver_commands(path: Path, count: int = 700, seed: int = 0) -> list[Example]:
    """`count` random English sentences with an intent from the lists above, without the ones that were rejected."""
    with path.open(encoding="utf-8", newline="") as file:
        rows = [(f"t4-{n}", row["phrase"], row["intent"]) for n, row in enumerate(csv.DictReader(file))]
    rows = [r for r in rows if not re.search("[а-яё]", r[1].lower()) and (r[2] in FUNCTIONS_OF or r[2] in UNSUPPORTED)]
    checked, examples = corrections(), []
    for name, phrase, intent in random.Random(seed).sample(rows, count):
        first, *others = FUNCTIONS_OF.get(intent, (None,))
        answer = checked.get(name, (Decision(ACT, first) if first else Decision(DECLINE), tuple(others)))
        if answer is not None:
            examples.append(Example(name, "en", normalise(phrase, "en"), answer[0], intent, answer[1]))
    return examples
