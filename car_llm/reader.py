"""One sentence of the driver: what the model makes of it, and what the demo does if that is not certain.

The tests measure one way: the model decides, the validator checks. The demo adds ordinary code around it. If this code finds
another function than the model, the car never simply acts, it asks first. Only a question is answered at once.

- Questions about things that the page shows, and sentences like "I am cold" (questions.py), do not go to the model.
- A second reader, the keyword rules of baseline 1. If the model is not sure enough but the rules read exactly the same command,
  the car does it. If they read another one, the car asks about theirs. second_reader.py counts both on the development sentences.
- If the model is sure but the words name another direction ("on" where the model has understood "off"), or none at all, the
  car asks as well (directions.py). Only where it has understood "brighter" and the driver said "on", or "open" and the driver
  said "a bit", the car simply does what the driver said.
- If a word is left over that can turn the command around, like "not" or "always", the car asks too (overlooked.py).
- A second try for the words: if the answer of the model contains words that nobody said, it can only use words of the sentence.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, replace
from pathlib import Path

from car_llm.car import Car
from car_llm.collect import SETTINGS, confidences
from car_llm.decision import ACT, ASK, DECLINE, Decision
from car_llm.directions import directions
from car_llm.entries import impossible, other_words, whole_entry
from car_llm.functions import BY_NAME, json_schema
from car_llm.llama import LlamaServer
from car_llm.overlooked import COLORS, has_not, later, overlooked, sentence, turned, without
from car_llm.prompts import short_prompt
from car_llm.questions import asked_about, feels
from car_llm.replies import LOOK_UP, TELLS
from car_llm.report import OURS
from car_llm.rules import arguments, decide, fill, when
from car_llm.text import normalise
from car_llm.validator import REFUSE, RUN, WITHOUT_PLACE, Verdict, check

PAGE = Path(__file__).parent / "page"
SAVED = PAGE / "answers.json"
STOP = {"action": "stop"}
# What the model says and what the driver has said: "Mach das Licht an" is more than "brighter", "etwas auf" is less than "open".
CLEAR = (("up", "on"), ("open", "ajar"), ("close", "ajar"), ("ajar", "open"))
GUESS = 0.5                                     # below this the model only guesses, and a question about it does not help
SURE = ("ok", "said_on", "looked", "both")      # reasons to act or to answer without a question
WITH_WORDS = {name for name, function in BY_NAME.items() if any(arg.kind == "text" for arg in function.args)}
IN_THE_CAR = {"set_temperature", "set_climate", "set_fan", "set_seat_heating", "defrost", "set_window", "set_trunk",
              "set_cabin_light", "set_volume"}
CALENDAR = ("add_event", "list_events", "cancel_event", "set_alarm", "list_alarms", "cancel_alarm")

_QUESTION = re.compile(r"(?:is|are|ist|sind|was|wer|wie|what|what's|who|how|welche\w*|which|where|when|why|wo|wann|warum|wieso|"
                       r"does|did|do (?:i|you|we|they|the|my)|(?:should|may|shall) (?:i|we|the)|can (?:the|my) .*\bbe|"
                       r"(?:darf|dürfte|soll|sollte|muss) (?:ich|man)|(?:dürfen|sollen|sollten|müssen) wir)\b")
# "Can I open the window?" is a question as well. But "Can we turn on the light?" and "Can I hear some jazz?" are polite commands.
_CAN_I = re.compile(r"(?:(?:can|could) i|(?:kann|könnte) ich|kann man)\b(?!.*\b(?:please|bitte)\b)")
OR = re.compile(r"\w (?:or|oder) \w")
_STARTS_MUSIC = re.compile(r"\b(?:an|on|ein|start\w*|an\w+en|einschalten)\b")
_REMINDER = re.compile(r"\b(?:remind|reminder|make a note|erinner\w*)\b")
# Sentences that the rules do not know: "Nach Hause", "To the airport" and "Trag morgen Friseur ein".
DIRECTION = re.compile(r"(?:nach|to|zum|zur)\s")
_NOTE = re.compile(r"(?:bitte )?(?:trage?|schreibe?|notiere?|merke?|füge?)(?: mir| dir)?(?: bitte| mal)? "
                   r"(?!(?:et)?was |es |das )(.+?) (?:ein|auf|vor|hinzu)")
_TIMER = re.compile(r"\b(?:timer|countdown)\b")
_LAST_SONG = re.compile(r"(?:.*\s)?last (?:song|track|title|one)(?: again| please)*")
_NO_MUSIC = re.compile(r"(?:(?:(?:(?:ich|i) (?:will|möchte|want|would like)|(?:please )?play|(?:bitte )?spiele?(?: bitte)?) )?"
                       r"(?:no|keine?|without|ohne) (?:more |mehr )?|(?:please )?kill (?:the )?|"
                       r"(?:genug|enough|zu viel|too much) )(?:music|musik|radio|songs?|lieder)\b.*|"
                       r"(?!.*\b(?:nicht|not|don't)\b).*\b(?:music|musik|radio)\b.*\b(?:reicht|weg|aus(?:machen|schalten|stellen)|"
                       r"ab(?:schalten|stellen))\b.*")
_LOUDNESS = re.compile(r"(?:.*\b(?:(?P<up>increase|raise|erhöhe?)|reduce|lower|decrease|less|reduziere?|senke?|weniger)\s"
                       r"(?:(?:the|die|das)\s)?(?:music|musik|radio)|.*\b(?:music|musik|radio) (?:weniger|less))\b.*")
_PLAY = re.compile(r"(?:play|spiele?)\b")
_COLOR = re.compile(rf"\b{COLORS}\b")
_BRIGHTNESS = re.compile(r"\b(?:heller|dunkler|brighter|darker)\b")
# The training data has no "Trag morgen Friseur ein", and by chance "Fahr nicht nach Hause" but not "Fahr nach Hause". So the
# model is sure that these are no commands.
_NOT_LEARNED = re.compile(r"(?:bitte )?(?:fahre?(?: (?:mich|uns|bitte|jetzt|mal|wieder|direkt))* (?:nach|zu|zum|zur|in|ins)\s"
                          r"(?!.*\b(?:vorne?|hinten|links|rechts|oben|unten)\b)|(?:trage?|schreibe?|notiere?) .* (?:ein|auf)$)")
# The car cannot open or lock its doors, it only knows if they are open.
_OPENS_DOOR = re.compile(r"(?:(?:(?:can|could|would|will) you|(?:kannst|könntest) du|please|bitte) )*"
                         r"(?:(?:un)?lock|open|close|shut|mach\w*|öffne\w*|schließ\w*|(?:ver|ent)riegel\w*|sperr\w*)\b.*"
                         r"\b(?:doors?|türe?n?|car|auto)\b")


@dataclass(frozen=True)
class Turn:
    """One sentence of the driver, and what the car makes of it."""

    said: str                                   # as the driver wrote it
    text: str                                   # as the model read it
    verdict: Verdict
    answer: str = ""                            # the answer of the model, and the one of the second try
    second: str = ""
    sure: float = 1.0
    instead: Turn | None = None                 # what the car has to delete before, if this turn corrects something
    car: Car | None = None                      # the car right after this turn, if the reply describes it
    closes: bool = False                        # a window that is open further than the call says: "Close it a bit"

    @property
    def call(self) -> tuple[str | None, dict]:
        return self.verdict.function, self.verdict.args

    @property
    def end(self) -> tuple[str, str]:
        return self.verdict.action, self.verdict.reason

    @property
    def about(self) -> tuple[str | None, str | None]:
        """The thing and its place. "The window" is the one of the driver."""
        function, args = self.call
        return function, args.get("zone", WITHOUT_PLACE.get(function))

    def but(self, action: str, reason: str, **call: object) -> Turn:
        """The same turn with another end."""
        return replace(self, verdict=replace(self.verdict, action=action, reason=reason, **call))


def is_question(text: str) -> bool:
    """"How do I open it?" and "Hey, can I open it?". But "Can I please open it?" is a polite command."""
    return bool(_QUESTION.match(sentence(text)) or _CAN_I.match(sentence(text)))


def only_words_of(text: str, longest: int = 8) -> dict:
    """The JSON schema of the second try: one function, and every text is a part of the sentence."""
    words = text.split()
    parts = [" ".join(words[i:j]) for i in range(len(words)) for j in range(i + 1, min(len(words), i + longest) + 1)]
    schema = json_schema(exits=False)
    for call in schema["anyOf"]:
        call["properties"] = {name: {"enum": list(dict.fromkeys(parts))} if kind == {"type": "string"} else kind
                              for name, kind in call["properties"].items()}
    return schema


def read_by_rules(text: str) -> Decision:
    """What the keyword rules find in the sentence. "Remind me to close the windows" is about the calendar, not the windows."""
    if DIRECTION.match(text):
        return fill("navigate", f"navigiere {text}")
    rules = decide(text)
    if rules.kind == DECLINE and (note := _NOTE.fullmatch(text)):
        return fill("add_event", f"erinnere mich an {note[1]}")
    if rules.kind == DECLINE and _BRIGHTNESS.search(text):
        return fill("set_cabin_light", text)
    if rules.kind == DECLINE and _TIMER.search(text):
        return fill("set_alarm", text)
    if _NO_MUSIC.fullmatch(text):
        return Decision(ACT, "media_control", dict(STOP))
    if rules.function == "play_media" and _LAST_SONG.fullmatch(text) and not _QUESTION.match(text):
        return Decision(ACT, "media_control", {"action": "previous"})
    if rules.function == "play_media" and (loud := _LOUDNESS.fullmatch(text)):
        return Decision(ACT, "set_volume", {"change": "up" if loud["up"] else "down"})
    return fill("add_event", text) if _REMINDER.search(text) and rules.function not in CALENDAR else rules


def doubts(turn: Turn) -> Turn:
    """The car would act now. But the model sometimes mixes up "on" and "off", and a question should not change anything."""
    function, args = turn.call
    rules = read_by_rules(turn.text)
    other_reminder = _REMINDER.search(turn.text) and function not in CALENDAR
    no_station = DIRECTION.match(turn.text) and function == "play_media"    # "To the station" is not about the radio
    other_thing = function != rules.function != "set_volume" and {function, rules.function} <= IN_THE_CAR  # "Etwas dunkler"
    sets_alarm = (function, rules.function) == ("cancel_alarm", "set_alarm")
    no_weather = function == "get_weather" and rules.function in (*IN_THE_CAR, "get_vehicle_status")   # "Is it cold in here?"
    if (other_reminder or no_station or other_thing or sets_alarm or no_weather) and rules.kind == ACT:
        return turn.but(ASK, "disagree", function=rules.function, args=rules.args)
    change = args.get("change")
    says_not = turned(turn.text, function, args) == "not"                   # "Nicht lauter": the car will ask anyway
    ways = directions(function, turn.text) if change and function in IN_THE_CAR and not says_not else (change,)
    if not ways and not {"value", "color"} & args.keys():                   # "Just a crack" is not "louder"
        return turn.but(ASK, "question" if is_question(turn.text) else "no_direction")
    if ways and change != ways[0] and (change not in ways or ways[0] == "ajar"):                            # not "a bit up"
        end = (RUN, "said_on") if (change, ways[0]) in CLEAR else (ASK, "disagree")
        turn = turn.but(*end, args={**args, "change": ways[0]})
        if turn.verdict.action == ASK:
            return turn
    last_song = _LAST_SONG.fullmatch(turn.text)                             # not only "music"
    stops = (function, rules.function) == ("play_media", "media_control") and (rules.args == STOP or last_song)
    plays = (function, rules.function) == ("media_control", "play_media") and args == STOP and _STARTS_MUSIC.search(turn.text)
    if stops or plays:
        return turn.but(ASK, "disagree", function=rules.function, args=rules.args)
    music = function == "play_media" and _CAN_I.match(sentence(turn.text))  # "Can I hear some jazz?"
    if is_question(turn.text) and not music and function not in (*TELLS, "navigate"):
        about = {"function": rules.function, "args": rules.args} if rules.function in TELLS else {}
        return turn.but(ASK, "question", **about)
    return turn


class Reader:
    """Asks the running model, or knows its saved answers to the examples of the page."""

    def __init__(self, model: LlamaServer | None) -> None:
        self.model = model
        self.saved = json.loads(SAVED.read_text(encoding="utf-8")) if SAVED.exists() else {}
        chosen = json.loads(SETTINGS.read_text(encoding="utf-8"))["systems"][OURS]
        self.kind, self.threshold = chosen["confidence"], chosen["threshold"]
        self.ms = 0                             # how long the model has worked since somebody set this to 0

    def ask_model(self, text: str, again: bool = False) -> dict | None:
        """The answer of the model, or the saved one; None if there is neither. There are no saved second tries.

        The model reads every sentence from the beginning (stored=False), so the same sentence always gets the same answer.
        """
        if self.model is None:
            found = None if again else self.saved.get(text)
        else:
            schema = only_words_of(text) if again else json_schema()
            answer, tokens, probabilities, milliseconds = self.model.answer(short_prompt(text), schema, stored=False)
            found = {"answer": answer, "sure": confidences(tokens, probabilities)[self.kind], "ms": round(milliseconds)}
        self.ms += found["ms"] if found else 0
        return found

    def read(self, said: str, language: str, car: Car) -> Turn | None:
        """What one whole sentence means. None: the model is not running, and there is no saved answer."""
        if (turn := self.first_reading(said, language, car)) is None:
            return None
        (function, args), (action, reason) = turn.call, turn.end
        if reason == "cannot" and has_not(turn.text):
            return turn.but(REFUSE, "has_not")
        if time := later(turn.text, None if reason in ("cannot", "meant") else function, args):
            return self.without_time(turn, time, language, car)
        if action == REFUSE:
            return turn
        if found := overlooked(turn.text, function, args):
            return turn.but(found[0], found[1], args=found[2])
        if action != RUN or function in TELLS:
            return turn
        why = turned(turn.text, function, args) or (OR.search(turn.text) and "question")                # "To 21 or 22 degrees"
        return turn.but(ASK, why) if why else turn

    def without_time(self, turn: Turn, time: str, language: str, car: Car) -> Turn:
        """The car cannot plan anything. So the model reads the sentence without the time, and the car asks if it should do it."""
        said, now = turn.said, None
        while time and (shorter := without(said, time)) != said:
            said, now = shorter, self.first_reading(shorter, language, car)
            if now is None:
                break
            time = later(now.text, now.verdict.function, now.verdict.args)
        if now and now.verdict.function not in (None, *TELLS) and now.verdict.action != REFUSE and now.verdict.args:
            return now.but(ASK, "only_now")
        return turn if turn.verdict.function in (None, *TELLS) else turn.but(REFUSE, "only_now")

    def first_reading(self, said: str, language: str, car: Car) -> Turn | None:
        """What the model and the keyword rules find in the sentence."""
        text = normalise(said, language)
        if item := asked_about(text):
            return Turn(said, text, Verdict(RUN, "looked", "get_vehicle_status", {"item": item}))
        if wish := feels(text):
            brighter = wish == ("set_cabin_light", {"change": "on"}) and any(car.light.values())                # it is on already
            return Turn(said, text, Verdict(ASK, "feeling", wish[0], {"change": "up"} if brighter else wish[1]))
        if (answer := self.ask_model(text)) is None:
            return None
        verdict = check(Decision.from_json(answer["answer"]), text, car, answer["sure"], self.threshold)
        turn = Turn(said, text, verdict, answer["answer"], "", answer["sure"])
        if verdict.reason in ("unsure", "not_said", "other_place", "cannot", "missing"):
            turn = self.second_reader(turn, car)
        if turn.verdict.reason in ("ok", "both"):
            turn = doubts(turn)
        function, args = turn.call
        if function == "set_cabin_light" and re.search("prozent|percent", text) and _COLOR.search(text):    # "Red and 80 percent"
            both = {name: value for name, value in arguments(function, text).items() if name in ("color", "value")}
            turn = turn.but(*turn.end, args={name: value for name, value in {**args, **both}.items() if name != "change"})
        if function in ("add_event", "set_alarm") and impossible(args.get("when", "")):
            return turn.but(ASK, "left_out") if function == "add_event" else turn.but(ASK, "missing", args={})
        if function in ("add_event", "set_alarm") and (whole := whole_entry(args, text)) != args:
            if not all(whole.get(name) for name in BY_NAME[function].needs):                                # only "um"
                return turn.but(ASK, "missing", args={})
            more = other_words(" ".join(whole.values()), " ".join(args.values()))                           # not only "at"
            return turn.but(ASK, "left_out", args=whole) if more else turn.but(*turn.end, args=whole)
        guesses = turn.sure < GUESS and turn.verdict.reason in ("unsure", "missing")
        if guesses and read_by_rules(text).function != function:            # but "Navigate home" is clear to the rules as well
            return turn.but(REFUSE, "not_understood", function=None, args={})
        if turn.verdict.action != ASK or function not in TELLS:
            return turn
        if function in LOOK_UP and verdict.function != function:            # only the rules have found it, and the answer is a no
            return turn.but(REFUSE, "cannot", function=None, args={})
        return turn.but(RUN, "meant")                                       # an answer is quicker than a question

    def second_reader(self, turn: Turn, car: Car) -> Turn:
        """The model is not sure, so the car will ask. The rules find the better command, the model finds the better words."""
        model, unsure = turn.verdict, turn.sure < self.threshold
        rules = check(read_by_rules(turn.text), turn.text, car)
        reason = "rules" if unsure else "disagree"
        theirs = turn.but(ASK, reason, function=rules.function, args=rules.args) if rules.action == RUN else None
        words, only_tells = rules.function in WITH_WORDS, rules.function in TELLS
        if model.reason == "other_place":                                   # "Seat heating on the back seat"
            return theirs or turn
        same = model.reason == "unsure" and not only_tells and theirs and theirs.call == turn.call
        if same and not _TIMER.search(turn.text):                           # an alarm is not quite a timer, so there it asks
            return turn.but(RUN, "both")
        if model.reason == "unsure":                                        # "Update my calendar with the meeting" is no question
            keep = (words and rules.function == model.function) or (only_tells and model.function not in TELLS)
            return theirs if theirs and not keep else turn
        if model.reason == "cannot":
            trusted = unsure or rules.function == "get_vehicle_status" or _NOT_LEARNED.match(turn.text)
            if not (theirs and trusted) or _OPENS_DOOR.match(turn.text):
                return turn
        if model.reason == "missing" and not (theirs and unsure and model.function == rules.function == "navigate"):
            return turn
        again = self.ask_model(turn.text, again=True) if words or model.reason == "not_said" else None
        second = check(Decision.from_json(again["answer"]), turn.text, car) if again else None
        if second and _PLAY.match(second.args.get("what", "")):             # "Shall I play play something?"
            second = None
        if second and second.action == RUN and (model.reason == "not_said" or second.function == rules.function):
            args = {name: value for name, value in second.args.items() if name != "when" or when(value, clock=True)}
            return replace(turn, second=again["answer"]).but(ASK, "second_try", function=second.function, args=args)
        return theirs or turn
