"""The demo behind the page: a sentence goes in, the simulated car acts, asks or answers.

What the sentence means is found in reader.py, conversation.py and answers.py, and what the car does is in actions.py. None of
this is part of the test results in the README.
"""

from __future__ import annotations

import json
import re
from contextlib import suppress
from copy import deepcopy
from dataclasses import replace
from datetime import datetime
from threading import Lock

from car_llm.actions import Actions
from car_llm.car import Car
from car_llm.commands import how_much
from car_llm.decision import ASK
from car_llm.facts import FUEL, RANGE
from car_llm.llama import LlamaServer
from car_llm.questions import fine
from car_llm.reader import PAGE, SAVED, Turn, is_question
from car_llm.replies import CAN_DO, CONFIRM, TELLS, reply
from car_llm.settings import write_json
from car_llm.text import normalise
from car_llm.validator import REFUSE, RUN, Verdict
from car_llm.words import (
    ENOUGH,
    GLAD,
    GOODBYE,
    NO_WORDS,
    NOT_ASKED,
    SAY_AGAIN,
    SORRY,
    STOP,
    UNDO,
    WELCOME,
    answer_first,
    small_talk,
    spelled,
    spoken,
)

EXAMPLES = PAGE / "examples.json"
# "No, not the light", "Oh, never mind".
_NOT_THIS = re.compile(r"\W*(?:(?:ach|oh|ok|okay|hm+|aber|but)\b\W*)*"
                       r"(?:nein|nee|nö|nicht|no|nope|not|never ?mind|vergiss|falsch|wrong)\b", re.IGNORECASE)
# All of these are just "stop". What it is about depends on what the car has just done.
_STOPS = re.compile(r"(?:(?:oh|ach|no|nein|nee|nö|ok|okay|hey|bitte|please|jetzt|now)\s)*(?:stopp?(?: (?:it|that|das|es|mal))?|"
                    r"halt|höre? (?:(?:bitte|jetzt|sofort|mal|damit) )*auf|aufhören)(?: (?:bitte|please|now|jetzt|sofort))*")
_MINUS = re.compile(r"(?<![\w.,])[-−](?=\d)")                              # "-20" is not 20
MUSIC = ("play_media", "media_control", "set_volume")                        # here "stop" is about the music
LONGEST = 200                                   # letters in one sentence
WAITS = ("Danach geht es mit dem Rest weiter.", "After that I will go on with the rest.")
NO_MODEL = "The model is not running, so only the examples work here. The README says how to start it."
Reply = tuple[str, str]                         # what the car says, and a small note below it


class Dialog(Actions):
    """The conversation with one simulated car."""

    def __init__(self, model: LlamaServer | None) -> None:
        super().__init__(model)
        self.lock = Lock()
        self.instead: Turn | None = None        # the question "What should I do instead?"
        self.replies: list[Reply] = []          # what the car has just said

    def say(self, sentence: str) -> dict:
        """The reply to one sentence, with everything that the page shows."""
        said = spelled(" ".join(_MINUS.sub("minus ", sentence[:LONGEST]).split()))
        with self.lock:
            self.reader.ms, before, steps = 0, deepcopy(self.car), len(self.steps)
            if not normalise(said, self.language):                          # "?" or an emoji: the question of the car stays
                return {"error": NO_WORDS[self.language != "de"], "car": self.state()}
            self.language = spoken(said, self.language, answer=bool(self.questions))
            if self.language == "de":                                       # "Mach net lauter"
                said = re.sub(r"\b[Nn](?:et|it|ed)\b", "nicht", said)
            shown = self.once_more_please(said) or self.meaning(said, normalise(said, self.language))
            self.replies = shown[1] if shown else []
            # "Play the radio" is a step even if it is on already. Otherwise "Undo that" would take back something older.
            acted = any(turn.verdict.action not in (ASK, REFUSE) and turn.verdict.function not in (None, *TELLS)
                        and not is_question(turn.text) for turn in (shown[0] if shown else ()))
            if (acted or replace(before, screen="") != replace(self.car, screen="")) and len(self.steps) == steps:
                self.steps.append(before)
            return self.page(*shown) if shown else {"error": NO_MODEL, "car": self.state()}

    def once_more_please(self, said: str) -> tuple[list[Turn], list[Reply]] | None:
        """"Say that again", "Wie bitte?": the last reply and the open question once more. None: it is something else."""
        found = SAY_AGAIN.fullmatch(text := normalise(said, self.language))
        if not (found and self.replies) or (found[1] and self.last and self.last.verdict.function in MUSIC):
            return None
        asks = [turn for turn in self.questions[:1] if turn.verdict.action == ASK]
        return [Turn(said, text, Verdict("tell", "small_talk")), *asks], self.replies

    def meaning(self, said: str, text: str) -> tuple[list[Turn], list[Reply]] | None:
        """What the sentence means, after the car has done it, and the replies. None: there is no model to ask."""
        done, self.done = self.done, None
        said = self.which_alarm(said)
        text = normalise(said, self.language)
        if _STOPS.fullmatch(text):
            said = text = "stop"
        refused = [turn for turn in self.questions if turn.verdict.reason == "out_of_range"]
        if refused and self.only_a_number(said, text, refused[0], agrees=True):                      # "To 30 degrees" - "25"
            self.questions.sort(key=lambda turn: turn is not refused[0])
        (question, *later), self.questions = self.questions or [None], []
        later = [turn for turn in later if turn.verdict.action != REFUSE]
        yes, talk, belongs = self.yes_or_no(said, question) if question else None, small_talk(text), False
        talk = ENOUGH if fine(text) else talk                               # "That's loud enough"
        asks = question and not done and question.verdict.reason in CONFIRM and question is not self.instead
        if asks and UNDO.fullmatch(text):                                   # there is nothing to undo, it was only a question
            yes = False
        small = done and (done.verdict.args.get("change") in ("up", "down") or done.call[:1] == ("set_seat_heating",))
        if small and how_much(said) == "only":                              # "Leiser" - "Nur etwas"
            talk = ENOUGH
        if done and (talk == NOT_ASKED or (not talk and self.about_it(said, text, done))):
            done = (self.not_this_one(said, done) or [done])[0]             # "Wake me up at 7 and at 8" - "Not at 7"
            likes = self.yes_or_no(said, self.to_change(done))              # "Turn on the light" - "Good", or "No, not the light"
            talk = SORRY if likes is False else GLAD if likes else talk
        if yes is not None:
            turns, belongs = [self.confirmed(question) if yes else question.but(REFUSE, "said_no"), *later], True
        elif special := self.without_model(said, text, done):
            return [special], [self.words(special)]
        elif talk:
            turn, questions = Turn(said, text, Verdict("tell", "small_talk")), [question, *later] if question else []
            return self.chat(turn, talk, done, questions)
        elif question:
            turns, belongs = self.answers(said, question)
            only_told = all(turn.verdict.function in TELLS for turn in turns)
            if only_told and turns and not belongs and question.verdict.action == ASK:               # then the car asks again
                turns, belongs = [*turns, question], True
            turns = self.in_its_place(turns, question, said) + later * belongs
        else:
            turns = self.correction(said, done) or self.other_mind(said) or self.commands(said, self.last)
        if not turns:
            return None
        turns = self.carried_out(turns)
        self.questions += [turn for turn in refused if belongs and turn is not question]             # "Yes" - "And 22 degrees"
        waiting = sum(turn.verdict.action != REFUSE for turn in self.questions) > 1
        return turns, [*dict.fromkeys(map(self.words, turns)), *[("", WAITS[self.language != "de"])] * waiting]

    @staticmethod
    def about_it(said: str, text: str, done: Turn) -> bool:
        """Can the sentence be only a yes or a no to what the car has just done? "Open the boot" - "Yes, the boot"."""
        text = re.sub(r"^(?:aber|but|oh|ach|na) ", "", text)                # "Aber ja"
        (function, args), (agrees, words) = done.call, answer_first(text)
        if how_much(text[len(words):]) == "more":                           # "Louder" - "No, a bit more"
            return False
        again = args.get("change") in ("up", "down") or args.get("action") in ("next", "previous")   # "Louder" - "Yes, louder"
        if agrees and not again:
            return True
        return (text in STOP and function not in MUSIC) or bool(_NOT_THIS.match(said))

    def chat(self, turn: Turn, talk: Reply, done: Turn | None, questions: list[Turn]) -> tuple[list[Turn], list[Reply]]:
        """A greeting, thanks and so on. The car asks its open question again."""
        german = self.language == "de"
        self.questions = questions if talk not in (GOODBYE, ENOUGH) else []
        note = "" if talk in (WELCOME, GOODBYE, ENOUGH, GLAD) or self.questions else CAN_DO[not german]
        again = [question for question in self.questions[:1] if question.verdict.action == ASK]
        self.done = done if talk != SORRY else None                         # "Turn on the light" - "Thanks" - "Oh, no"
        if talk == SORRY:
            self.questions = [self.to_change(done)]                         # "What should I do instead?" - "At 8"
            self.instead = self.questions[0]
        return [turn, *again], [(talk[not german], note), *map(self.words, again)]

    def words(self, turn: Turn) -> Reply:
        """What the car says about a turn, and the note below it."""
        return reply(turn.verdict, turn.said, self.state(turn.car), self.language == "de", datetime.now(), turn.closes)

    # --- the web page -----------------------------------------------------------------------------------

    def page(self, turns: list[Turn], replies: list[Reply]) -> dict:
        """The reply as plain data for the web page."""
        last = turns[-1]
        told = [turn.verdict.action == RUN and turn.verdict.function in TELLS for turn in turns]
        actions = ["tell" if answers else turn.verdict.action for turn, answers in zip(turns, told)]
        buttons = ("Ja", "Nein") if self.language == "de" else ("Yes", "No")
        asks = last.verdict.action == ASK and last.verdict.reason in CONFIRM
        return {"action": next(action for action in (ASK, RUN, "tell", REFUSE) if action in actions),
                "reason": last.verdict.reason if len(turns) == 1 else "two_commands",
                "reply": "\n".join(words for words, _ in replies if words),
                "note": " ".join(dict.fromkeys(note for _, note in replies if note)),
                "buttons": buttons if asks else (), "heard": "\n".join(turn.text for turn in turns),
                "answer": "\n".join(turn.answer for turn in turns if turn.answer), "second": last.second,
                "sure": min(turn.sure for turn in turns), "threshold": self.reader.threshold, "ms": self.reader.ms,
                "car": self.state()}

    def state(self, at_that_time: Car | None = None) -> dict:
        """The car for the page: with the words as the driver wrote them, and with the values that never change."""
        car = (at_that_time or self.car).state()
        for name in ("media", "destination", "call"):
            car[name] = self.written.get(car[name], car[name])
        for name in ("alarms", "events"):
            car[name] = [self.written.get(entry, entry) for entry in car[name]]
        return {**car, "fuel": f"{FUEL} % ({RANGE} km)"}

    def start(self) -> dict:
        """A new or reloaded page does not show the last question any more, so the car forgets it."""
        with self.lock:
            self.questions, self.replies, self.moving = [], [], ""
            return self.state()

    def set_car(self, reset: bool = False, speed: object = None, child_lock: object = None) -> dict:
        """The controls of the page, for the rules of the validator. What is no number is no speed."""
        with self.lock:
            if reset:
                self.car, self.questions, self.last, self.done, self.entry, self.person = Car(), [], None, None, None, ""
                self.written, self.steps, self.replies, self.other, self.made = {}, [], [], "", ("", "")
                self.moving = ""
            with suppress(TypeError, ValueError, OverflowError):
                self.car.speed = max(0, min(200, int(speed)))
            if child_lock is not None:
                self.car.child_lock = bool(child_lock)
            return self.state()

    def record(self) -> None:
        """Saves the answers of the running model to all examples of the page."""
        examples = [e for group in json.loads(EXAMPLES.read_text(encoding="utf-8")).values() for e in group]
        texts = [normalise(e, spoken(e, "en")) for e in examples]
        self.reader.ask_model(texts[0])                                     # the first answer is slower (loading)
        write_json(SAVED, {text: self.reader.ask_model(text) for text in texts})
