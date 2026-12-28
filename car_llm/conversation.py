"""What a new sentence means after the ones before it: two commands at once, "it", "a bit more", "the window that is open".

The model reads one sentence at a time (reader.py) and does not know what was said before. So this ordinary code makes whole
sentences (commands.py, positions.py), and the model reads them. Answers to a question of the car are in answers.py.
"""

from __future__ import annotations

import json
import re
from dataclasses import replace

from car_llm.car import Car
from car_llm.commands import (
    by_how_much,
    change_of_mind,
    complete,
    exception,
    goes_on,
    how_much,
    names_nothing,
    two_commands,
    wants_more,
    whole_command,
    with_noun,
    with_thing,
)
from car_llm.functions import BY_NAME
from car_llm.llama import LlamaServer
from car_llm.overlooked import later, without
from car_llm.positions import STEP, names_one, only_a_place, open_one, parts_of, places_of, window_step, with_name
from car_llm.questions import feels
from car_llm.reader import Reader, Turn
from car_llm.replies import TELLS, phrase, thing
from car_llm.rules import places
from car_llm.text import normalise
from car_llm.validator import ASK, REFUSE, RUN, WITHOUT_PLACE

NOT_UNDERSTOOD = ("cannot", "not_understood", "not_said", "other_place", "has_not")
_WINDOW = re.compile(r"fenster|window|dach|roof|scheibe")
_HIM = re.compile(r"\b(?:her|him|them|sie|ihn|ihm)\b", re.IGNORECASE)
_CALLS = re.compile(r"\b(?:call|phone|ring|dial|rufe?|anrufen)\b", re.IGNORECASE)
_NOBODY = re.compile(r"(?:call )?(?:her|him|them|it|sie|ihn|ihm|es)(?: back| again)?|people|leute|(?:some|any)(?:one|body)|"
                     r"(?:irgend)?(?:jemand\w*|wen)")
TOO_MUCH = re.compile(r"(?:(?:ok|okay|oh|hm|das|that|that's|jetzt|now|ist|is|war|was|etwas|ein bisschen|a bit|a little|viel|"
                      r"way)\s)*(?:zu viel|too much|zu weit|too far)(?: jetzt| now)?")
NOT_SO_FAR = re.compile(r"(?:(?:aber|but) )?(?:(?:nicht|not) (?:(?:ganz )?(?:so|that) (?:weit|far|wide)|"
                        r"(?:ganz|all the way|completely|fully)(?: auf| open)?)|"
                        r"(?:ein bisschen |etwas |a bit |a little )?(?:weniger|less))(?: bitte| please)?|" + TOO_MUCH.pattern)
_TOO_HOT = re.compile(r"\b(?:zu|too) (?:heiß|warm|kalt|hot|cold)$")
_ONLY = re.compile(r"(?:only|just|nur|bloß)\b")
_BOTH = re.compile(r"\b(?:both|(beide))\b", re.IGNORECASE)
_ON_OFF = re.compile(r"\b(?:on|off|an|aus|ein)(?:machen|schalten)?$|\b(?:turn|switch) (?:it )?(?:on|off)\b")


def understood(turn: Turn) -> bool:
    """Is it a command or a question for the car? "If you mean the weather" is only a guess, except for a whole sentence."""
    reason = turn.verdict.reason
    return reason not in NOT_UNDERSTOOD and (reason != "meant" or complete(turn.said))


def place(function: str, text: str) -> str | None:
    """The place in the car that the sentence names, if it is only one."""
    named = places(function, text)
    return named.pop() if len(named) == 1 else None


class Conversation:
    """Finds the meaning of a new sentence. What the car does with it is in dialog.py."""

    def __init__(self, model: LlamaServer | None) -> None:
        self.reader, self.car = Reader(model), Car()
        self.language = "en"                    # of the last sentence
        self.last: Turn | None = None           # the last thing that the driver talked about: "it"
        self.entry: Turn | None = None          # the last new alarm or calendar entry: "Move it to 8"
        self.person = ""                        # who was called: "Call her again"

    def read(self, said: str) -> Turn | None:
        """One whole sentence; None if there is no model to ask."""
        return self.reader.read(said, self.language, self.car)

    def commands(self, said: str, before: Turn | None) -> list[Turn]:
        """A new sentence with one command or with more. An empty list: there is no model to ask."""
        if turns := self.all_but(said, before) or self.only_there(said, before):
            return turns
        parts, turns = two_commands(said) if self.reader.model else [said], []
        if feels(normalise(said, self.language)):                           # "Jetzt ist es zu laut": here "jetzt" belongs to it
            parts = [said]
        for part in parts:
            if (turn := self.read_after(part, turns[-1] if turns else before)) is None:
                return []
            turns.append(turn)
        turns = self.at_one_time(said, before, turns)
        if len(turns) == 1:
            return turns
        exact = all(part in said for part in parts)                         # the driver said all the words of every part
        good = [turn for turn in turns if understood(turn) and (exact or turn.verdict.reason != "missing")]
        if not good:
            return [self.read(said)]
        others = [turn.but(REFUSE, "other_part") for turn in turns if turn not in good][:1]
        calls = {json.dumps(turn.call if turn.verdict.function else turn.end): turn for turn in good}
        return [*calls.values(), *others]                                   # the same call only once

    def at_one_time(self, said: str, before: Turn | None, turns: list[Turn]) -> list[Turn]:
        """"At 8 turn on the light and play music": the time belongs to both, so the car asks for both of them."""
        functions = [turn.verdict.function for turn in turns]
        if "only_now" not in [turn.verdict.reason for turn in turns] or any(f and BY_NAME[f].arg("when") for f in functions):
            return turns
        rest = without(said, later(normalise(said, self.language), None, {}))
        again = self.commands(rest, before) if rest != said and len(two_commands(rest)) > 1 else turns
        return [turn.but(ASK, "only_now") if turn.verdict.action == RUN and turn.verdict.function not in (None, *TELLS) else turn
                for turn in again]

    def all_but(self, said: str, before: Turn | None) -> list[Turn]:
        """"Open all windows except the driver's": the same command for all other places. An empty list: no exception."""
        command, but = exception(said)
        only = change_of_mind(but)[1]                                       # "... except the rear ones, no, only the rear ones"
        turn = self.read_after(command, before) if but and not only else None
        if not turn or not understood(turn):
            return []
        function, args = turn.call
        left_out = {part for zone in places(function, normalise(but, self.language)) for part in parts_of(function, zone)}
        rest = [part for part in parts_of(function, args.get("zone") or "all") if part not in left_out]
        if not left_out:
            return []
        return [replace(turn, verdict=replace(turn.verdict, args={**args, "zone": zone})) for zone in places_of(function, rest)]

    def only_there(self, said: str, before: Turn | None) -> list[Turn]:
        """"Turn on the light" - "Only in the back": off in the front. An empty list: the sentence is something else."""
        (function, args), text = before.call if before else (None, {}), normalise(said, self.language)
        change = args.get("change")
        ends = {"on": "off", "open": "close"}.get(change) if before and before.verdict.action == RUN else None
        zone = place(function, text) if ends and _ONLY.match(text) and only_a_place(text) else None
        if not zone:
            return []
        now, wanted = (parts_of(function, area) for area in (args.get("zone") or WITHOUT_PLACE.get(function, "all"), zone))
        off = places_of(function, [part for part in now if part not in wanted])
        on = [zone] if set(wanted) - set(now) else []
        calls = [(ends, area) for area in off] + [(change, area) for area in on]
        turns = [self.read(self.as_command(function, {"change": change, "zone": area})) for change, area in calls]
        return turns if all(turns) else []

    # --- what a sentence leaves out -----------------------------------------------------------------------

    def read_after(self, said: str, before: Turn | None) -> Turn | None:
        """The sentence with everything that it leaves out because the driver has said it before, or because it can be seen."""
        said = whole_command(said, music=bool(before) and before.verdict.function in ("play_media", "media_control"))
        if self.person and _CALLS.search(said):                             # "Call her again"
            said = _HIM.sub(lambda _: self.person, said)
        whole = self.with_position(said, before) or (self.with_command_before(said, before) if before else said)
        turn = self.read(whole) if whole != said else None
        turn = turn if turn and understood(turn) else self.read(said)
        too_hot = turn and turn.verdict.reason == "feeling" and _TOO_HOT.search(turn.text)
        if too_hot and before and before.verdict.function == "set_seat_heating":                        # not "Too hot in here"
            zone = {"zone": before.verdict.args["zone"]} if "zone" in before.verdict.args else {}
            turn = turn.but(ASK, "feeling", function="set_seat_heating", args={**turn.verdict.args, **zone})
        if turn and turn.verdict.function == "call_contact" and _NOBODY.fullmatch(turn.verdict.args.get("name", "")):
            return turn.but(ASK, "missing", args={})                        # "Call her", but nobody was called before
        return turn

    def with_position(self, said: str, before: Turn | None) -> str | None:
        """"Open the window a bit more" with the new position, and "Close the window" with the name of the open one."""
        function, args = before.call if before else (None, {})
        text, more, less = normalise(said, self.language), wants_more(said), False
        less = bool(NOT_SO_FAR.fullmatch(text))
        if _WINDOW.search(text) or (function == "set_window" and (more or less or names_nothing(said))):
            zone = place("set_window", text) or (args.get("zone") if function == "set_window" else None) or "driver"
            if less and before and before.verdict.action == ASK and args.get("change") == "open":           # "Not all the way"
                return self.as_command("set_window", {"value": 100 - STEP, "zone": zone})
            if call := window_step("a bit more" if more else "a bit less" if less else text, zone, self.car):
                return self.as_command("set_window", call)
        for one in ("set_window", "set_seat_heating"):
            if function == one and before.verdict.action == RUN and names_one(one, before.said) and only_a_place(text):
                zone = "all" if text.startswith("all") else place(one, text)        # "Open the window" - "The rear left one"
                return with_name(one, before.said, thing(one, {}, zone, self.language == "de")) if zone else None
            last = args.get("zone") if function == one else None
            if names_one(one, said) and (area := open_one(one, text, last, self.car)):
                return with_name(one, said, thing(one, {}, area, self.language == "de"))
        return None

    def with_command_before(self, said: str, before: Turn) -> str:
        """"Turn it off" - "Turn the light off", "And in the back" - "Turn on the light in the back", "A bit more"."""
        function = before.verdict.function
        if before.verdict.action == RUN and ((more := self.once_more(before, said)) or wants_more(said)):
            return more or said
        name = self.thing_of(before)
        if (both := _BOTH.search(said)) and name:                           # "Turn both off"
            zone, german = before.verdict.args.get("zone"), self.language == "de"
            name = thing(function, before.verdict.args, zone if zone in ("rear", "all") else "front", german)
            said = said.replace(both[0], "sie" if both[1] else "them")
        if function == "set_temperature" and _ON_OFF.search(said):          # "Warmer" - "Off"
            name = thing("set_climate", {}, None, self.language == "de")
        if name and (
                whole := with_thing(said, name, takes_number=bool(BY_NAME[function].arg("value")))) != said:
            return whole
        return goes_on(said, before.said) if before.verdict.action == RUN else with_noun(said, before.said)

    def once_more(self, before: Turn, said: str) -> str | None:
        """The command for "A bit more", "Again" or "By 2 degrees": the same again, or more of it. None: it is something else."""
        (function, args), much = before.call, how_much(said)
        change, zone = args.get("change"), {"zone": args["zone"]} if "zone" in args else {}
        moves, starts = change in ("up", "down"), change == "on" and bool(BY_NAME[function].arg("value"))
        if (moves or starts or change == "max") and TOO_MUCH.fullmatch(normalise(said, self.language)):              # "Louder"
            return self.as_command(function, {**zone, "change": "up" if change == "down" else "down"})
        if moves and (value := by_how_much(normalise(said, self.language))):                             # "Colder" - "By 2"
            args = {**zone, "change": change, "value": value}
        elif not (wants_more(said) or (much and moves) or (much == "only" and starts)):
            return None
        elif starts or ("value" in args and not change):                    # "Set the temperature to 22 degrees" - "A bit more"
            args = {**zone, "change": "down" if much == "only" else "up"}
        elif not moves and args.get("action") not in ("next", "previous"):
            return None
        return self.as_command(function, args)

    def as_command(self, function: str, args: dict) -> str:
        """A call as a sentence that the model can read: "das Fahrerfenster auf 30 Prozent öffnen"."""
        return phrase(function, args, self.language == "de")[0]

    def thing_of(self, turn: Turn) -> str | None:
        """What the turn was about: "das Licht hinten"."""
        function, args = turn.call
        if not function:
            return None
        zone = place("set_window" if args.get("item") == "windows" else function, turn.text)
        return thing(function, args, zone or args.get("zone"), self.language == "de")                    # "Mach das rechte auf"
