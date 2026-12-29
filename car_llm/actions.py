"""What the simulated car does with a call: it acts and tells the truth about it, and it is careful before it deletes something.

The model finds the command, the validator allows it. This ordinary code

- does one thing after the other, and keeps the questions of the car until the driver has answered them;
- says so if nothing changes, because the window is closed already or because there is no more than 100 percent;
- finds the one alarm or calendar entry that the driver means, and asks before it deletes something else;
- goes one step back ("Undo that"), and ends a call or the navigation. The model has no function for this.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace

from car_llm.answers import DELETES, WITH_TIME, Answers
from car_llm.car import Car
from car_llm.decision import ASK
from car_llm.entries import ALL, BOTH, first_or_last, meant, names_kind, other_words, singular
from car_llm.functions import BY_NAME
from car_llm.llama import LlamaServer
from car_llm.questions import ends
from car_llm.reader import OR, Turn
from car_llm.replies import CONFIRM, HAS_VALUE, STATE, TELLS, as_written
from car_llm.text import normalise
from car_llm.validator import REFUSE, RUN, Verdict, complete
from car_llm.words import CANCEL, EVERYTHING, UNDO

ENDED = {"call_ended": ("call", "phone"), "destination_ended": ("destination", "navigation")}


class Actions(Answers):
    """The simulated car, with its open questions and with the way back."""

    def __init__(self, model: LlamaServer | None) -> None:
        super().__init__(model)
        self.questions: list[Turn] = []         # what the car wants to know, one after the other
        self.done: Turn | None = None           # what the car has done after the last sentence
        self.steps: list[Car] = []              # the car before every change: "Undo that"

    def carried_out(self, turns: list[Turn]) -> list[Turn]:
        """Does everything, one after the other. The car asks one question at a time, and the others wait."""
        shown = []
        for turn in turns:
            if turn.verdict.action == RUN and any(turn.about == question.about for question in self.questions):
                self.questions.append(turn)                                 # "Open the window and close it again"
            else:
                shown.append(self.act(turn))
        self.questions.sort(key=lambda turn: turn.verdict.action != ASK)
        asks = [turn for turn in self.questions[:1] if turn.verdict.action == ASK]
        return [turn for turn in shown if turn.verdict.action != ASK] + asks

    def act(self, turn: Turn) -> Turn:
        """The car does it, or it remembers its question."""
        if turn.verdict.reason in ENDED:
            return self.ended(turn)
        confirms = turn.verdict.action == ASK and turn.verdict.reason in CONFIRM
        if confirms and not complete(BY_NAME[turn.verdict.function], turn.verdict.args):            # nothing to say yes to
            turn = turn.but(ASK, "missing")
        if turn.verdict.action in (RUN, ASK) and turn.verdict.function in DELETES:
            turn = self.careful(turn)
        if turn.verdict.function == "set_window" and ("value" in turn.verdict.args or turn.verdict.args.get("change") == "ajar"):
            after = self.after(turn).windows                                # "I'll open it to 30 percent" would sound wrong
            turn = replace(turn, closes=any(after[place] < now for place, now in self.car.windows.items()))
        asks = turn.end == (ASK, "question") and turn.verdict.function in STATE and not OR.search(turn.text)
        if asks and self.after(turn).state() == self.car.state():           # "Did you close the window?"
            return self.seen(turn).but("tell", "already")
        if turn.verdict.action == ASK or turn.verdict.reason == "out_of_range":
            self.questions.append(turn)
        if turn.verdict.action != RUN:
            return turn
        (function, args), before = turn.call, self.car.state()
        if turn.instead:                                                    # "No, at 8": the alarm for 7 is gone
            self.act(turn.instead)
        if function in DELETES:
            name, hit = DELETES[function][0], self.deletes(turn)
            setattr(self.car, name, [entry for entry in getattr(self.car, name) if entry not in hit])
        for one in self.each(turn) if function not in DELETES else ():
            self.car.apply(function, one.verdict.args)
            if function == "set_alarm":
                self.written[one.verdict.args["when"]] = as_written(one.verdict.args["when"], turn.said)
        texts = [name for name in args if BY_NAME[function].arg(name).kind == "text"]
        written = {name: as_written(args[name], turn.said) for name in texts}
        self.written.update({args[name]: value for name, value in written.items()})
        if function == "add_event":
            self.written[self.car.events[-1]] = written["what"] + (f" ({written['when']})" if "when" in written else "")
        self.last = turn if self.thing_of(turn) else self.last
        self.done = turn if function not in TELLS else self.done
        self.entry = turn if function in WITH_TIME else self.entry
        self.person = written["name"] if function == "call_contact" else self.person
        return self.with_effect(turn, before)

    def after(self, turn: Turn) -> Car:
        """The car as it would be after this call."""
        car = deepcopy(self.car)
        car.apply(*turn.call)
        return car

    def seen(self, turn: Turn) -> Turn:
        """The turn with the car as it is now, because the reply describes it."""
        return replace(turn, car=deepcopy(self.car))

    def with_effect(self, turn: Turn, before: dict) -> Turn:
        """If the window is closed already, nothing changes. And "10 degrees warmer" can be too much. Then the car says so."""
        (function, args), now = turn.call, self.car.state()
        if function in STATE and now == before:
            return self.seen(turn).but("tell", "already")
        name, wanted = HAS_VALUE.get(function), args.get("value")
        if wanted and args.get("change") in ("up", "down") and "unit" not in args:
            old, new = ([state[name]] if name == "volume" else state[name].values() for state in (before, now))
            if max(abs(a - b) for a, b in zip(old, new)) < wanted:
                return self.seen(turn).but(RUN, "limit")
        return turn

    # --- without the model ------------------------------------------------------------------------------

    def without_model(self, said: str, text: str, done: Turn | None) -> Turn | None:
        """The last step back, and the end of a call or of the navigation. None: the sentence is something else."""
        if what := ends(text, done.verdict.function if done else None):
            return self.ended(Turn(said, text, Verdict(RUN, f"{what}_ended")))
        cancels = bool(done and CANCEL.fullmatch(text))
        if cancels and (entry := self.to_change(done).instead):             # "Okay, I'll delete the alarm: at 7."
            return self.act(replace(entry, text=text))
        if not (cancels or UNDO.fullmatch(text)):
            return None
        if not self.steps:
            return Turn(said, text, Verdict("tell", "not_undone"))
        if EVERYTHING.search(text):
            del self.steps[1:]
        self.car = replace(self.steps.pop(), speed=self.car.speed, child_lock=self.car.child_lock)
        return Turn(said, text, Verdict(RUN, "undone"))

    def read_after(self, said: str, before: Turn | None) -> Turn | None:
        """One of two commands can also be such an end: "Stop the music and the navigation"."""
        what = ends(text := normalise(said, self.language), None)
        return Turn(said, text, Verdict(RUN, f"{what}_ended")) if what else super().read_after(said, before)

    def ended(self, turn: Turn) -> Turn:
        """The call or the navigation is over. Or "There is no call right now."."""
        what, item = ENDED[turn.verdict.reason]
        if not getattr(self.car, what):
            return turn.but(RUN, "looked", function="get_vehicle_status", args={"item": item})
        setattr(self.car, what, "")
        return turn

    # --- before something is deleted ----------------------------------------------------------------------

    def deletes(self, turn: Turn) -> list[str]:
        """The entries that a call deletes: the one with exactly these words, or all that contain them."""
        function, args = turn.call
        name, word = DELETES[function]
        exact = f"{args['what']} ({args['when']})" if {"what", "when"} <= args.keys() else args.get(word)
        exact = [exact] if exact in getattr(self.car, name) else [one.verdict.args.get("when") for one in self.each(turn)]
        if hit := [entry for entry in getattr(self.car, name) if entry in exact]:
            return hit
        left = getattr(self.after(turn), name)
        return [entry for entry in getattr(self.car, name) if entry not in left]

    def careful(self, turn: Turn) -> Turn:
        """Finds the entry that the driver means, and asks first if that is not certain."""
        turn = self.in_the_other_list(turn)
        (function, args), (action, reason), hit = turn.call, turn.end, self.deletes(turn)
        name, word = DELETES[function]
        entries = getattr(self.car, name)
        if (what := args.get("what", "")) != singular(what):                # "Delete all meetings"
            hit = self.deletes(turn.but(action, reason, args={**args, "what": singular(what)}))
        if len(hit) > 2 and BOTH.search(turn.text) and reason != "said_yes":
            return turn.but(ASK, "several")
        found = hit if len(hit) == 1 else first_or_last(hit or entries, turn.text)
        found = found or meant(entries, hit, " ".join(args.values()), turn.text)
        if len(hit) > 1 and (reason == "said_yes" or (not found and ALL.search(turn.text))):
            return turn
        if len(found) == 1:                                                 # now the car can say which one
            if reason != "said_yes" and other_words(turn.text, found[0]):
                action, reason = ASK, "left_out"
            return replace(turn, said=self.written.get(found[0], found[0])).but(action, reason, args={word: found[0]})
        return turn.but(ASK, "several") if hit else turn.but(REFUSE, "nothing_there")

    def in_the_other_list(self, turn: Turn) -> Turn:
        """"Delete the first one" can be about the alarms, if the calendar is empty."""
        other = next(function for function in DELETES if function != turn.verdict.function)
        if getattr(self.car, DELETES[turn.verdict.function][0]) or names_kind(turn.text):
            return turn
        return turn.but(ASK, "left_out", function=other, args={})
