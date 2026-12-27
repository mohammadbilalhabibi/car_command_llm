"""The parts that decide what the car really does: answers, texts, validator, simulated car."""

import json

import jsonschema
import pytest

from car_llm.car import Car
from car_llm.decision import Decision
from car_llm.functions import BY_NAME, FUNCTIONS, json_schema
from car_llm.text import language, normalise, numbers, same_words
from car_llm.validator import check


def act(function, **args):
    return Decision("act", function, args)


# --- answers ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("decision", [
    act("set_temperature", value=21.5, zone="driver"), act("set_window", change="ajar", zone="sunroof"), act("list_alarms"),
    act("add_event", what="zahnarzt", when="morgen um acht"), Decision("ask", "navigate"), Decision("decline")])
def test_answer_survives_json_and_fits_the_schema(decision):
    text = decision.to_json()
    assert Decision.from_json(text) == decision
    jsonschema.validate(json.loads(text), json_schema())


def test_order_of_arguments_is_always_the_same():
    assert act("set_fan", zone="rear", value=3).to_json() == act("set_fan", value=3, zone="rear").to_json()


@pytest.mark.parametrize("text", ["", "open the window", "[1]", '{"open": 1}', '{"act": 3}', '{"decline": false}'])
def test_unreadable_answers_are_none(text):
    assert Decision.from_json(text) is None


def test_schema_without_exits_forces_an_action():
    schema = json_schema(exits=False)
    jsonschema.validate({"act": "list_alarms"}, schema)
    for answer in ({"decline": True}, {"ask": "navigate"}, {"act": "fly"}, {"act": "navigate"}):
        with pytest.raises(jsonschema.ValidationError):
            jsonschema.validate(answer, schema)


# --- texts -----------------------------------------------------------------------------------------


def test_normalise_looks_like_speech_recognition():
    assert normalise("Stell die Heizung auf 21,5 °C!", "de") == "stell die heizung auf 21.5 grad"
    assert normalise("What's the volume? Set it to 40%.", "en") == "what's the volume set it to 40 percent"


@pytest.mark.parametrize("text, values", [
    ("auf einundzwanzig komma fünf grad", [21.5]), ("fenster zur hälfte auf", [50]), ("zweieinhalb grad wärmer", [2.5]),
    ("one hundred and twenty one", [121]), ("twenty one and a half degrees", [21.5]), ("volume to 7", [7]),
    ("a song by the band", []), ("eine frage", []), ("stufe drei und dann vier", [3, 4])])
def test_numbers_in_words(text, values):
    assert [value for value, _, _ in numbers(text)] == values


def test_language_and_same_words():
    assert language("mach das fenster auf") == "de"
    assert language("open the window please") == "en"
    assert same_words("um fünf uhr", "fünf uhr")
    assert not same_words("fünf uhr", "sechs uhr")


# --- validator -------------------------------------------------------------------------------------


@pytest.mark.parametrize("decision, text, action, reason", [
    (act("set_temperature", value=21), "stell 21 grad ein", "run", "ok"),
    (act("set_temperature", value=45), "stell 45 grad ein", "refuse", "out_of_range"),
    (act("set_temperature", change="up", value=3), "drei grad wärmer", "run", "ok"),
    (act("set_temperature", value=22), "mach es wärmer", "ask", "not_said"),                    # invented number
    (act("set_temperature", zone="driver"), "die temperatur beim fahrer", "ask", "missing"),
    (act("set_fan", value=40, unit="percent"), "fan to 40 percent", "run", "ok"),
    (act("set_fan", value=40), "fan to 40", "refuse", "out_of_range"),
    (act("set_seat_heating", value=9), "sitzheizung auf neun", "refuse", "out_of_range"),
    (act("navigate", destination="köln"), "navigiere nach köln", "run", "ok"),
    (act("navigate", destination="bonn"), "navigiere nach köln", "ask", "not_said"),            # invented place
    (act("navigate"), "navigiere", "ask", "missing"),
    (act("fly", height=3), "fly", "refuse", "not_understood"),
    (act("set_window", change="explode"), "das fenster", "refuse", "not_understood"),
    (act("set_window", change="open", value=True), "das fenster", "refuse", "not_understood"),
    (Decision("ask", "navigate"), "navigiere", "ask", "missing"),
    (Decision("ask", "fly"), "fly", "refuse", "not_understood"),
    (Decision("decline"), "scheibenwischer an", "refuse", "cannot"),
    (None, "???", "refuse", "not_understood")])
def test_validator(decision, text, action, reason):
    verdict = check(decision, text)
    assert (verdict.action, verdict.reason) == (action, reason)


@pytest.mark.parametrize("zone, text, action", [
    ("rear", "fenster hinten auf", "run"),
    (None, "fenster hinten auf", "ask"),                         # without a place only the window of the driver would open
    ("driver", "open the window in the second row", "ask"),
    ("rear_left", "open the rear left window", "run"),
    ("rear", "open the rear left window", "ask"),
    (None, "open all windows", "ask"),
    ("all", "open all windows", "run"),
    ("driver", "mach mein fenster auf", "run"),
    (None, "mach mein fenster auf", "run"),                      # the same as with "driver"
    ("all", "open the front and rear windows", "run"),
    ("rear", "open the front and rear windows", "run"),
    ("front", "fahrer und beifahrerfenster auf", "run"),
    ("rear", "fahrer und beifahrerfenster auf", "ask"),
    ("rear", "open the rear passenger window", "run"),
    ("rear", "mach den mitfahrern hinten das fenster auf", "run"),
    (None, "open the window", "run")])
def test_the_place_that_was_said_must_be_in_the_call(zone, text, action):
    call = act("set_window", change="open", **({"zone": zone} if zone else {}))
    assert check(call, text).action == action
    assert check(call, text, validate=False).action == "run"


def test_words_that_only_look_like_a_place():
    light = act("set_cabin_light", change="on")
    assert check(light, "turn on the light so i can check the map").action == "run"
    assert check(light, "what the heck turn the light back on").action == "run"
    assert check(light, "turn on the light in the back").action == "ask"
    assert check(act("defrost", change="on"), "defrost the front and rear window").action == "run"      # both without a place


def test_boot_stays_closed_while_driving():
    opened, text = act("set_trunk", change="open"), "mach den kofferraum auf"
    assert check(opened, text, Car(speed=0)).action == "run"
    assert check(opened, text, Car(speed=30)).reason == "driving"
    assert check(act("set_trunk", change="close"), "kofferraum zu", Car(speed=30)).action == "run"


def test_child_lock_only_stops_opening_in_the_back():
    car = Car(child_lock=True)
    assert check(act("set_window", change="open", zone="rear"), "hinten auf", car).reason == "child_lock"
    assert check(act("set_window", change="close", zone="rear"), "hinten zu", car).action == "run"
    assert check(act("set_window", change="open", zone="driver"), "fenster auf", car).action == "run"


def test_unsure_answers_become_a_question():
    opened, text = act("set_window", change="open"), "fenster auf"
    assert check(opened, text, confidence=0.6, threshold=0.8).reason == "unsure"
    assert check(opened, text, confidence=0.9, threshold=0.8).action == "run"
    assert check(Decision("decline"), text, confidence=0.1, threshold=0.8).action == "refuse"


def test_without_validator_only_impossible_calls_are_stopped():
    assert check(act("set_temperature", value=45), "45 grad", validate=False).action == "run"
    assert check(act("set_trunk", change="open"), "auf", Car(speed=30), validate=False).action == "run"
    assert check(act("fly"), "fly", validate=False).action == "refuse"


# --- simulated car --------------------------------------------------------------------------------


def test_every_function_can_be_carried_out():
    for function in FUNCTIONS:
        args = {}
        for name in function.needs[:1]:
            arg = function.arg(name)
            args[name] = arg.choices[0] if arg.choices else "x" if arg.kind == "text" else arg.high
        car = Car(climate=False, alarms=["um acht"], events=["zahnarzt"])
        before = car.state()
        car.apply(function.name, args)
        assert car.state() != before, function.name


def test_car_values_stay_inside_the_limits():
    car = Car()
    for _ in range(20):
        car.apply("set_temperature", {"change": "up", "zone": "driver"})
        car.apply("set_volume", {"change": "down", "value": 30})
    assert car.temperature == {"driver": 28, "passenger": 21, "rear": 21}
    assert car.volume == 0


def test_windows_and_zones():
    car = Car()
    car.apply("set_window", {"change": "open", "zone": "rear"})
    car.apply("set_window", {"change": "ajar"})
    assert car.windows == {"driver": 10, "passenger": 0, "rear_left": 100, "rear_right": 100, "sunroof": 0}


def test_every_argument_is_known_to_the_car():
    """A typing error in the function list would otherwise only show up while driving."""
    import inspect

    for name, function in BY_NAME.items():
        method = getattr(Car, f"_{name}", None)
        if method is not None:
            assert {a.name for a in function.args} == set(inspect.signature(method).parameters) - {"self", "function"}, name


@pytest.mark.parametrize("call, saved", [
    ('{"name": "ask_driver", "arguments": {"function": ["navigate"]}}', None),
    ('{"name": "ask_driver", "arguments": {"function": {"name": "navigate"}}}', None),
    ('{"name": "ask_driver", "arguments": {"function": "navigate"}}', '{"ask":"navigate"}'),
    ('{"name": "navigate", "arguments": {"destination": "Köln"}}', '{"act":"navigate","destination":"köln"}'),
    ('{"name": "set_volume", "arguments": {"level": 40, "change": "up"}}', '{"act":"set_volume","change":"up","unknown":true}')])
def test_unusual_tool_calls(call, saved):
    decision = Decision.from_tool_call(call)
    assert (decision and decision.to_json()) == saved
    if saved and "unknown" in saved:
        assert check(Decision.from_json(saved), "volume up to 40").reason == "not_understood"


def test_impossible_values_are_refused_even_if_the_model_is_unsure():
    hot = Decision("act", "set_temperature", {"value": 90})
    assert check(hot, "stell die temperatur auf 90 grad", confidence=0.1, threshold=0.8).reason == "out_of_range"
