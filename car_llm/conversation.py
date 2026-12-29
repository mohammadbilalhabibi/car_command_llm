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
from car_llm.entries import each_time, is_time, last_time, only_alarms
from car_llm.functions import BY_NAME
from car_llm.llama import LlamaServer
from car_llm.overlooked import at_clock, later, overlooked, turned, without
from car_llm.positions import (
    ASKS_FOR,
    HALF_OF,
    OTHER,
    STEP,
    against,
    half_of,
    names_one,
    only_a_place,
    open_one,
    parts_of,
    places_of,
    plain,
    window_step,
    with_name,
)
from car_llm.questions import feels
from car_llm.reader import Reader, Turn, is_question
from car_llm.replies import TELLS, phrase, thing
from car_llm.rules import places
from car_llm.text import normalise, numbers
from car_llm.validator import ASK, REFUSE, RUN, WITHOUT_PLACE

NOT_UNDERSTOOD = ("cannot", "not_understood", "not_said", "other_place", "has_not")
_WINDOW = re.compile(r"\b(?:\w*fenster|windows?|(?:\w+)?dach|\w*roof|(?:seiten|(?:bei)?fahrer)?scheiben?)\b")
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

_ALARM = re.compile(r"\b(?:weck\w*|wake|alarms?)\b", re.IGNORECASE)
_AND_AT = re.compile(r"(?:\s*,?\s+(?:und|and|&)\s+|\s*,\s+|\s*,(?=(?:um|at|auf|for)\b))"
                     r"(?:(?:dann|then|noch ?mal|noch einmal|again|auch|also|noch|einen|another|one(?= (?:at|for)\b))\s+)*",
                     re.IGNORECASE)
_AND = {"de": " und ", "en": " and "}
# "Kannst du mich um 7 und um 8 wecken?" and "Die Wecker um 7 und um 8 löschen" with the verb in front.
_VERB_LAST = re.compile(r"(?:(?:(?:kannst|könntest|würdest) du|ich (?:möchte|will)|bitte)\s)*(?:mich\s)?(.+)\s"
                        r"(?:(?:auf)?(wecken|geweckt werden)|(löschen)|(stellen))", re.IGNORECASE)
_VERBS = {2: "weck mich", 3: "lösch", 4: "stell"}
_AT_THE_END = re.compile(r"(?:[\s,]+(?:bitte|please|danke|thanks|thank you))*[\s.!?]*$", re.IGNORECASE)
AM_PM = re.compile(r"(?<=\d)(?=[ap]\.?m\b)", re.IGNORECASE)              # "7am"
_POLITE = re.compile(r"\b(?:can|could|would|will) you\b|\b(?:kannst|könntest|würdest) du\b", re.IGNORECASE)
_OFF_LAST = re.compile(r"(?:(?:bitte|please|(?:kannst|könntest) du|(?:can|could) you)\s)*"
                       r"(?:(?:mache?|schalte?|turn|switch)\s)?(?:(?:bitte|doch|mal|please)\s)*"
                       r"((?:(?:die|the|meine|my)\s)?(?:wecker|alarms)\s.+?)\s(?:(?:bitte|doch|mal|wieder|jetzt|please)\s)*"
                       r"(?:aus(?:machen|schalten)?|off)", re.IGNORECASE)
_MAY_I = re.compile(r"(?:can|could|may|kann|darf|könnte) (?:i|ich)\s", re.IGNORECASE)
_WAY = re.compile(r"\b(?:auf|zu|open|closed?|up|down)\b", re.IGNORECASE)
_HOW_MANY = re.compile(r"\b(?:one|two|three|four|a few|some|several|zwei|drei|vier|einige|mehrere|[2-9]) "
                       r"(?:(?:more|new|other|neue|weitere) )*(?=wecker|alarms?\b)|"
                       r"\b(?:(?:two|three|[23]) times|twice|(?:zwei|drei)mal)\b[\s,]*", re.IGNORECASE)
# "The other window", "das andere auch", but not "the other song" and not "on the other hand".
OTHER_ONE = re.compile(
    r"\b(?:(?:the|das|de[mnr]) (?:other|andere[nmrs]?)|die andere(?= sitzh))(?: (?:(window|fenster)|"
    r"((?:seat|sitz)(?: ?heat(?:ing|er)|heizung)?)|one)\b|(?=[\s.!?,]*$|[.!?,]|"
    r"\s(?:too|also|as well|please|now|again|to|by|a|halfway|halb\w*|"
    r"open|closed?|shut|up|down|on|off|auch|bitte|jetzt|noch|mal|wieder|"
    r"nur|nicht|ein\w*|etwas|ganz|halb|zu\w*|öffnen|schließen|(?:auf|runter|hoch|an|aus)(?:machen|schalten|lassen)?)\b))",
    re.IGNORECASE)
_LEVEL = re.compile(r"\b(?:on|off|level|an|aus|ein|stufe|(?:an|aus|ein)(?:machen|schalten))\b")
_OTHERS = re.compile(r"\b(?:(?:all|alle)(?: of)?(?: (?:the|die))?|the|die) (?:other|anderen) (?:windows|fenster|(ones))\b",
                     re.IGNORECASE)
# Around "the other one" these words say nothing new. "The other one on" is something else.
_NOTHING_BEFORE = re.compile(r"(?:(?:and|und|now|jetzt|then|dann|auch|also|noch|bitte|please|on|for|auf|beim|für)\s?)*")
_NOTHING_BEHIND = re.compile(r"(?:(?:too|also|as well|auch|noch|bitte|please|now|jetzt)\s?)*")
_NOT_TOO_FAR = re.compile(r"\b(?:(?:but|aber) |(?<=more )|(?<=further )|(?<=auf )|(?<=weiter ))(?:not|nicht) "
                          r"(?:too|all|completely|fully|quite|zu|ganz|so)\b"
                          r"(?: (?:the way|much|far|wide|open|viel|sehr|weit|auf))*")


def understood(turn: Turn) -> bool:
    """Is it a command or a question for the car? "If you mean the weather" is only a guess, except for a whole sentence."""
    reason = turn.verdict.reason
    return reason not in NOT_UNDERSTOOD and (reason != "meant" or complete(turn.said))


def asks(said: str) -> bool:
    """"The other one too?" But "Can you open the other one?" is a polite command."""
    return said.rstrip().endswith("?") and not _POLITE.search(said)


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
        self.other = ""                         # the last sentence about "the other one"
        self.moving = ""                        # the new time, while the car asks which alarm the driver means
        self.written: dict[str, str] = {}       # words of the driver as they were written: "münchen" -> "München"
        self.made = ("", "")                    # the last sentence of this code instead of the driver's words, and these words

    def read(self, said: str) -> Turn | None:
        """One whole sentence; None if there is no model to ask."""
        return self.reader.read(said, self.language, self.car)

    def commands(self, said: str, before: Turn | None) -> list[Turn]:
        """A new sentence with one command or with more. An empty list: there is no model to ask."""
        if turns := self.several_alarms(said) or self.all_but(said, before) or self.only_there(said, before):
            return turns
        (together, signs), turns = self.times_together(said), []
        parts = two_commands(together) if self.reader.model else [together]
        parts = ["".join(signs.get(letter, letter) for letter in part) for part in parts]
        if len(parts) == 1 and asks(said) and "?" not in parts[0]:          # "Halve the volume?"
            parts = [f"{parts[0]}?"]
        if feels(normalise(said, self.language)):                           # "Jetzt ist es zu laut": here "jetzt" belongs to it
            parts = [said]
        for part in parts:
            last = turns[-1] if turns else before
            if more := (self.several_alarms(part) if part != said else []) or self.all_the_others(part, last):
                turns.extend(more)
                continue
            if (turn := self.read_after(part, last)) is None:
                return []
            asks_both = len(parts) > 1 and asks(said) and turn.verdict.action == RUN and turn.said == self.made[0]
            turns.append(turn.but(ASK, "question") if asks_both else turn)  # "Halve the volume and the light?"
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

    def times_together(self, said: str) -> tuple[str, dict[str, str]]:
        """"Turn on the light and wake me up at 7 and at 8": the last "and" stands between two times and not between two commands.
        So one letter that nobody uses takes its place, and the dictionary says what stood there."""
        signs: dict[str, str] = {}
        if not (alarm := _ALARM.search(said)):
            return said, signs
        cuts, whole, end = list(_AND_AT.finditer(said, alarm.start())), "", 0
        for cut, behind in zip(cuts, [*cuts[1:], None]):
            time = normalise(_AT_THE_END.sub("", said[cut.end():behind.start() if behind else None]), self.language)
            if not is_time(time):
                break
            sign = chr(0xE000 + len(signs))
            signs[sign] = cut[0]
            whole, end = f"{whole}{said[end:cut.start()]}{sign}", cut.end()
        return whole + said[end:], signs

    def several_alarms(self, said: str) -> list[Turn]:
        """"Wake me up at 7, at 8 and at 9" is one command for three alarms (actions.py). The model is often not sure what that
        is, so it only reads "Wake me up at 7". An empty list: it is something else, or this code cannot say for certain."""
        short = _AT_THE_END.sub("", said)
        may = _MAY_I.match(short)                                           # "Can I delete the alarms at 7 and at 8?"
        short = short[may.end():] if may else short
        if off := _OFF_LAST.fullmatch(short):                               # "Mach die Wecker um 7 und um 8 aus"
            short = f"{'lösch' if self.language == 'de' else 'delete'} {off[1]}"
        elif last := _VERB_LAST.fullmatch(short):
            short = f"{_VERBS[last.lastindex]} {last[1]}"
        parts = _AND_AT.split(AM_PM.sub(" ", _HOW_MANY.sub("", short)))
        texts = [normalise(part, self.language) for part in parts]
        if not _ALARM.search(parts[0]) or not only_alarms(ASKS_FOR.sub("", " ".join(texts))):
            return []
        hours = [numbers(text)[0][0] for text in texts if numbers(text)]
        if "," in short and any(numbers(text) and numbers(text)[0][1] == 0 for text in texts[1:]) and (
                hours != sorted(hours) or not re.search(r"\b(?:und|and)\b[^,]*$|&[^,]*$", said, re.IGNORECASE)):
            return []                                                       # "At 7, 15" can be a quarter past seven
        first = last_time(texts[0])
        when = _AND[self.language].join([first, *texts[1:]])
        turn = self.read(parts[0]) if each_time(when, only_days=True) else None
        times = each_time(when, only_days=turn.verdict.function == "cancel_alarm") if turn else []
        if not times or turn.verdict.function not in ("set_alarm", "cancel_alarm"):
            return []
        # "Wake me up on Monday" alone has no clock time, but "Wake me up on Monday and Tuesday at 7" has one.
        end = (ASK, "question") if asks(said) or may else (RUN, "ok") if turn.verdict.reason == "missing" else turn.end
        if turn.verdict.function == "set_alarm":
            return [replace(turn.but(*end, args={"when": when}), said=said, text=normalise(said, self.language))]
        command = texts[0].removesuffix(first).strip()                      # every alarm is looked for by itself
        return [replace(turn.but(*end, args={"when": time}), said=said, text=f"{command} {time}") for time in times]

    def all_the_others(self, said: str, before: Turn | None) -> list[Turn]:
        """"Open the other windows": all except the one from before. If nobody knows which one that is, the car asks. An empty
        list: the sentence is something else."""
        found, (function, args) = _OTHERS.search(said), before.call if before else (None, {})
        if not found or (found[1] and function != "set_window"):            # "The other ones" can be anything
            return []
        german, zone = self.language == "de", args.get("zone") or (place(function, before.text) if function else None)
        every = said.replace(found[0], "alle Fenster" if german else "all windows").rstrip(" .!?")
        if function == "set_window" and zone != "all":
            if turns := self.the_same(said, found, before, places_of(function, [
                    part for part in parts_of(function, "all") if part not in parts_of(function, zone or "driver")])):
                return turns
            this = thing(function, {}, zone, german)
            turns = self.all_but(f"{every} {'außer' if german else 'except'} {this}", before)
        elif (turn := self.read_after(every, before)) and turn.verdict.function == "set_window":
            turns = [turn.but(ASK, "left_out") if turn.verdict.action == RUN else turn]
        else:                                                               # "Are the other windows open?"
            return []
        turns = [self.if_plain(said, turn) for turn in turns]
        return list(map(self.with_place, turns)) if all(turns) else []

    def the_same(self, said: str, found: re.Match, before: Turn, zones: list[str]) -> list[Turn]:
        """"Open the window halfway" - "And the other one too": the command from before for another place. If that was only a
        question of the car, it asks again. An empty list: the driver says more than that."""
        function, args = before.call
        first, last = (normalise(part, self.language) for part in (said[:found.start()], said[found.end():]))
        if not {"value", "change"} & set(args) or not (_NOTHING_BEFORE.fullmatch(first) and _NOTHING_BEHIND.fullmatch(last)):
            return []
        words = normalise(self.made[1], self.language) if before.said == self.made[0] and function == "set_window" else ""
        ajar = {"change": "ajar"} if words and not NOT_SO_FAR.fullmatch(words) else args     # "a bit more" for a closed window
        calls = [words and window_step(words, zone, self.car) or {**ajar, "zone": zone} for zone in zones]
        turns = [self.read(self.as_command(function, call)) for call in calls]
        if not all(turn and turn.verdict.function == function for turn in turns):
            return []
        if function == "set_window" and not words:                          # "Close the window halfway"
            wrong = [against(before.text, zone, args, self.car) for zone in zones]
            turns = [turn.but(ASK, "disagree") if bad and turn.verdict.action == RUN else turn for turn, bad in zip(turns, wrong)]
        self.made = (turns[-1].said, self.made[1]) if words else self.made
        why = "changed" if before.verdict.action == ASK else "question" if asks(said) else ""
        return [turn.but(ASK, why) if why and turn.verdict.action == RUN else turn for turn in turns]

    def at_one_time(self, said: str, before: Turn | None, turns: list[Turn]) -> list[Turn]:
        """"At 8 turn on the light and play music": the time belongs to both, so the car asks for both of them."""
        functions = [turn.verdict.function for turn in turns]
        if "only_now" not in [turn.verdict.reason for turn in turns] or any(f and BY_NAME[f].arg("when") for f in functions):
            return turns
        rest = without(said, later(normalise(said, self.language), None, {}))
        again = self.commands(rest, before) if rest != said and len(two_commands(rest)) > 1 else turns
        return [self.with_place(turn.but(ASK, "only_now")) if turn.verdict.action == RUN and turn.verdict.function not in (
            None, *TELLS) else turn for turn in again]

    def all_but(self, said: str, before: Turn | None) -> list[Turn]:
        """"Open all windows except the driver's": the same command for all other places. An empty list: no exception."""
        command, but = exception(said)
        only = change_of_mind(but)[1]                                       # "... except the rear ones, no, only the rear ones"
        turn = self.read_after(command, before) if but and not only else None
        if not turn or not understood(turn) or not turn.call[0]:            # "Hang up except the window"
            return []
        function, args = turn.call
        left_out = {part for zone in places(function, normalise(but, self.language)) for part in parts_of(function, zone)}
        zones = places_of(function, [part for part in parts_of(function, args.get("zone") or "all") if part not in left_out])
        if not left_out:
            return []
        if turn.verdict.action == RUN and later(normalise(but, self.language), function, args):         # "... in ten minutes"
            turn = turn.but(ASK, "only_now")
        text = normalise(command, self.language)                            # "a bit more" is something else for every window
        steps = [window_step(text, zone, self.car) if function == "set_window" else None for zone in zones]
        made = turn.said == self.made[0] and function == "set_window"
        closed = {"change": "ajar"} if made else args                       # "a bit more" for a window that is closed
        calls = [{**(step or closed), "zone": zone} for step, zone in zip(steps, zones)]
        return [self.with_place(replace(turn, verdict=replace(turn.verdict, args=call))) for call in calls]

    def with_place(self, turn: Turn) -> Turn:
        """A question about "the rear windows" after "all windows except ...": a "yes" is about these and not about all."""
        args, named = turn.verdict.args, places(turn.verdict.function, turn.text) if turn.verdict.function else set()
        if turn.verdict.action != ASK or not named or args.get("zone") in {None, *named} or not {"value", "change"} & set(args):
            return turn
        return replace(turn, text=normalise(self.as_command(*turn.call), self.language))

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
        if turn := self.other_one(said, before):
            return turn
        if before and before.said == self.made[0] and said != self.made[0]:
            made, asked = self.made[1].rstrip(" ?"), "?" if asks(said) else ""
            words = normalise(made, self.language)
            if wants_more(said) and not _WAY.search(said) and not NOT_SO_FAR.fullmatch(words):           # "Halve it" - "Again"
                said = f"{made}{asked}"
            elif HALF_OF.search(words):                                     # "Halve the volume" - "And the light"
                said, before = goes_on(said.rstrip(" ?"), made) + asked, replace(before, said=made)
        elif before:
            self.made = ("", "")
        said = whole_command(said, music=bool(before) and before.verdict.function in ("play_media", "media_control"))
        if self.person and _CALLS.search(said):                             # "Call her again"
            said = _HIM.sub(lambda _: self.person, said)
        if turn := self.from_here(said, before):
            return turn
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

    def other_one(self, said: str, before: Turn | None) -> Turn | None:
        """"Open the window" - "Now the other one". If that is not clear, the car asks. None: it is not that."""
        found, (function, args) = OTHER_ONE.search(said), before.call if before else (None, {})
        about = found and ("set_window" if found[1] else "set_seat_heating" if found[2] else function)
        if about not in ("set_window", "set_seat_heating") or re.search(r"\b(?:and|und)\b", said[found.end():]):
            return None
        if about == "set_seat_heating" and found[0].lower() == "das andere":                             # only "das Fenster"
            return None
        known = OTHER.get(args.get("zone") or place(about, before.text) or "driver") if about == function else None
        if not (known or found[1] or found[2]):                             # "Open the sunroof" - "The other one"
            return None
        twice = bool(before) and before.said == self.other                  # which one is it now?
        if known and (turns := self.the_same(said, found, before, [known])):                            # "And the other one too"
            self.other, turn = turns[0].said, turns[0]
            again = twice and (turn.said == self.made[0] or args.get("change") in ("up", "down"))
            return turn.but(ASK, "left_out") if again and turn.verdict.action == RUN else turn
        zone, german = known or "passenger", self.language == "de"
        rest = normalise(f"{said[:found.start()]} {said[found.end():]}", self.language)
        if about == "set_window" or "h" in (found[2] or "").lower() or (known and _LEVEL.search(rest)):
            name = thing(about, {}, zone, german)                           # "Turn on the other seat" is about its heating
        elif zone in ("driver", "passenger"):
            name = {"driver": "dem Fahrersitz", "passenger": "dem Beifahrersitz"}[zone] if german else f"the {zone}'s seat"
        else:
            return None
        whole = f"{said[:found.start()]}{name}{said[found.end():]}"
        turn = self.from_here(whole, before) or self.read(whole)
        if not turn or not understood(turn) or turn.verdict.function != about:
            return None
        self.other = turn.said
        return self.if_plain(said, turn if (known and not twice) or turn.verdict.action != RUN else turn.but(ASK, "left_out"))

    def if_plain(self, said: str, turn: Turn, text: str | None = None) -> Turn | None:
        """The model has read a sentence of this code. If the words of the driver can mean something else ("Tell Anna to open the
        other one"), the car asks. None: they are about something else ("Remind me to open the window a bit more")."""
        if not plain(normalise(said, self.language) if text is None else text):
            own = self.read(said)                                           # "Is the window still open?" wants an answer
            if not own or own.verdict.function in TELLS or not asks(said) and own.verdict.function != turn.verdict.function:
                return None
        elif not asks(said):
            return turn
        return turn.but(ASK, "question") if turn.verdict.action == RUN else turn

    def from_here(self, said: str, before: Turn | None) -> Turn | None:
        """"Open the window a bit more" and "Half the volume" with the new value. None: the sentence is something else.

        Here the model reads a sentence of this code. So this code has to look for the "don't", the question and the "at 8" of the
        driver.
        """
        text = normalise(said, self.language)
        words = text if NOT_SO_FAR.fullmatch(text) else ASKS_FOR.sub("", _NOT_TOO_FAR.sub("", text)).strip()
        time, about = later(words, None, {}) or at_clock(words), before.verdict.function if before else None
        rest = without(words, time) if time else words
        if not (call := self.next_position(said, words, before) or half_of(rest, self.car, about)):
            return None
        turn, (function, args) = self.read(self.as_command(*call)), call
        if not turn or not understood(turn):
            return None
        why = "" if NOT_SO_FAR.fullmatch(text) else turned(words, function, args)
        if why == "not" or overlooked(words, function, args):               # then the model reads the words of the driver
            return None
        why = "only_now" if later(words, function, args) or time else "question" if is_question(words) else why
        if why in ("only_now", "question") and turn.verdict.action == RUN:
            turn = turn.but(ASK, why)
        else:
            turn = self.if_plain(said, turn, "" if NOT_SO_FAR.fullmatch(text) else words)
        self.made = (turn.said, said) if turn else self.made
        return turn

    def next_position(self, said: str, text: str, before: Turn | None) -> tuple[str, dict] | None:
        """The new position for "Open the window a bit more" and "Not so far"."""
        function, args = before.call if before else (None, {})
        more, less = wants_more(said), bool(NOT_SO_FAR.fullmatch(text))
        if not _WINDOW.search(text) and not (function == "set_window" and (more or less or names_nothing(said))):
            return None
        zone = place("set_window", text) or (args.get("zone") if function == "set_window" else None) or "driver"
        if less and before and before.verdict.action == ASK and args.get("change") == "open":               # "Not all the way"
            return "set_window", {"value": 100 - STEP, "zone": zone}
        call = window_step("a bit more" if more else "a bit less" if less else text, zone, self.car)
        return ("set_window", call) if call else None

    def with_position(self, said: str, before: Turn | None) -> str | None:
        """"Close the window" with the name of the open one, and "The rear left one" after "Open the window"."""
        (function, args), text = before.call if before else (None, {}), normalise(said, self.language)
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
        if (both := _BOTH.search(said)) and name and BY_NAME[function].arg("zone"):                    # "Turn both off"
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
        elif function == "set_window":                                      # it is closed again after "Undo"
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
