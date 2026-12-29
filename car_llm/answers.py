"""What an answer means: yes and no, a missing part, and a change of what the car asks or has just done.

This ordinary code

- knows a yes and a no after "Shall I open the sunroof?" (words.py);
- puts an answer to the sentence that it belongs to: "Navigiere mich" - "Wohin soll ich navigieren?" - "Nach München";
- understands a change: "Shall I call Anna?" - "No, Peter", "Wake me up at 7" - "No, at 8" and "Set it to 22, no, 23".
"""

from __future__ import annotations

import re
from dataclasses import replace

from car_llm.commands import (
    answer_and_command,
    by_how_much,
    change_of_mind,
    complete,
    find_command,
    goes_on,
    how_much,
    two_commands,
)
from car_llm.conversation import AM_PM, NOT_SO_FAR, OTHER_ONE, Conversation, place, understood
from car_llm.decision import ACT, ASK, Decision
from car_llm.entries import (
    ALL,
    FIRST_LAST,
    changed_time,
    day_and_clock,
    each_time,
    first_or_last,
    impossible,
    is_time,
    is_times,
    meant,
    named_alarm,
    other_words,
    time_in,
    with_date,
)
from car_llm.functions import BY_NAME
from car_llm.overlooked import later, turned
from car_llm.positions import HALF_OF
from car_llm.questions import feels
from car_llm.reader import DIRECTION, SURE, Turn, is_question
from car_llm.replies import CONFIRM, LOOK_UP, TELLS, as_written, asked
from car_llm.rules import decide, when
from car_llm.text import FILLER, normalise, numbers
from car_llm.validator import REFUSE, RUN, Verdict, check
from car_llm.words import ALL_THE_WAY, HOW_MUCH, STOP, answer_first, short_answer

_ONLY = re.compile(r"^(?:only|just|erst|nur) ")
_CHOICE = re.compile(r"\b(?:or|oder|and|und|instead|statt|not|nicht|sondern|but|aber|rather|lieber|from|von)\b")
_ALSO = re.compile(r"\b(?:also|too|another|second|auch|noch eine?n?|zusätzlich|weitere[nrs]?|zweiten?)\b", re.IGNORECASE)
_AND, _AT = {"de": "und", "en": "and"}, {"de": "um", "en": "at"}
WITH_TIME = ("set_alarm", "add_event")
DELETES = {"cancel_alarm": ("alarms", "when"), "cancel_event": ("events", "what")}     # from which list, and which argument
CHANGED, ANSWERED = (ASK, "changed"), (RUN, "answered")
COLDEST = BY_NAME["set_temperature"].arg("value").low
# Words that can stand around a number that is the whole answer: "Okay, dann 22 Grad", "Only half".
_POLITE = set("okay ok dann then lieber doch eher eben halt actually rather nur only just vielleicht maybe bitte please aber but "
              "well".split())
_AROUND_NUMBER = _POLITE | set("auf to at by um stufe stufen level levels grad degrees prozent percent offen open "
                               "geöffnet".split())
# After "Shall I delete all of them?": "Yes, but keep the one at 8".
_KEEPS = re.compile(r"\b(?:keep|leave|stays?|lass\w*|behalt\w*|bleib\w*|not|don't|nicht|except|außer|but the)\b")
_ALL_BUT = re.compile(r"\b(?:all(?:e[ns]?)?|both|beide|every\w*)(?: of them)?,? "
                      r"(?:but|except|besides|außer|ausser|bis auf)\b", re.IGNORECASE)
_WHICH = re.compile(r"(?:which|what|welche\w*|was)\b")
# "Can you not open the sunroof?" is a polite command, but "I said don't open it" is a no.
_WOULD_YOU = re.compile(r"(?:(?:can|could|would|will|don't) you|(?:kannst|könntest|willst|würdest) du)\b")
# "To the airport, please": the answer is "airport".
_AROUND_WORDS = re.compile(r"^(?:(?:nach|to|zu|zum|zur|in|im|an|for|für|the|der|die|das|den|dem|bitte|please|einfach|just)\s+)+|"
                           r"(?:\s+(?:bitte|please|danke|thanks))+$")
# "Nein, Papa", "No, to Bonn", "Not Anna, Peter".
_NO_FIRST = re.compile(r"\W*(?:(?:nein|nee|nö)\b|(?:no|nope)(?:\s*[,.!]|\s+(?=(?:at|on|in|to|the|for|with)\b|\d))|"
                       r"(?:nicht|not)\b[^,.]+[,.])\W*\w", re.IGNORECASE)
_NO_ALARM = re.compile(r"\W*no (?:alarms?|appointments?|reminders?|entry)\b", re.IGNORECASE)
# "Or rather to Bonn", "Ich meinte Papa"; and for a time also "Make it 8", "Verschieb ihn auf 8 Uhr".
_RATHER = re.compile(r"^\W*(?:(?:oder|or|sondern|aber|but|doch|lieber|besser|eher|actually|rather|better|ich meint?e|"
                     r"i meant?)\b\W*)+(?=\w)", re.IGNORECASE)
_MOVES = r"(?:change|move|shift|postpone|push|ändere?|verschiebe?|verlege?)"
_MAKE_IT = re.compile(
    rf"^(?:(?:(?:can|could) you|(?:kannst|könntest) du|bitte|please) )*"
    rf"(?:{_MOVES}\s(?:(?:the|my|den|meinen|das|mein|die|meine)\s)?"
    r"(?:(?P<alarm>alarm|wecker)|(?P<event>termin|appointment|meeting|reminder|erinnerung))|"
    rf"(?:make|set|mache?|stelle?|lege?|{_MOVES})\s(?:it|that|this|es|das|ihn|den))\s"
    r"(?:(?:lieber|doch|schon|bitte|to|auf|zu)\s)*", re.IGNORECASE)
# "Move the alarm at 7 to 9", "Kannst du den Wecker um 7 auf 9 verschieben?", and "Not at 7, at 9".
_FROM_TO = re.compile(
    rf"^(?:(?:(?:can|could|would|will) you|(?:can|could|may) i|i want to|i'd like to|(?:kannst|könntest|würdest) du|kann ich|"
    r"ich (?:möchte|will)|bitte|please|okay|ok|now|jetzt)[\s,]+)*"
    rf"(?:(?P<verb>{_MOVES}|set|make|stelle?|setze?|lege?|mache?)\s)?(?:(?:bitte|please|doch|mal|mir)\s)*"
    r"(?:(?:(?:den|the|my|meinen)\s)?(?:wecker|alarm)|(?P<it>it|ihn|den))\s(?:(?:bitte|please|doch|mal|lieber)\s)*(?P<times>.+?)"
    r"(?:\s(?:verschieben|verlegen|ändern|(?:um)?stellen|legen|setzen))?"
    r"(?:[\s,]+(?:bitte|please|danke|thanks|thank you|instead|stattdessen))*[\s.!?]*$", re.IGNORECASE)
# The dot in "7.30" and in "7 a.m." is not the end.
_NOT_THIS_TIME = re.compile(r"\W*(?:(?:no|nein)\W+)?(?:not|nicht)\s(.+?)"
                            r"(?:,(?!\d)|\.(?=\s)|\s(?=(?:but|sondern)\b)|\W*$)", re.IGNORECASE)
_SMALL_WORD = re.compile(r"(?:\s(?:bitte|please|doch|mal|lieber))+$")
_I_MEAN = re.compile(r"^(?:(?:no|nein|i meant?|ich meine?) )+")
_SECOND = re.compile(r"(?:(?:the|den|der|das) )?(?:second|zweiten?)")
_MOVE = {"de": "Verschieb den Wecker", "en": "Move the alarm"}
_TO = {"de": "auf", "en": "to"}
_MINUTES = (5, 10, 20, 25)
_THE_ALARM = re.compile(r"\b(?:den|the) (?:wecker|alarm)\b", re.IGNORECASE)
_OTHER_TIME = re.compile(r"\b(?:wecker|alarm|weck\w*|wake me)\b.*\b(?:lieber|doch|stattdessen|instead|um)$|"
                         r"\bwecker (?:lieber|doch)\b", re.IGNORECASE)
_OUT_OF_IT = re.compile(r"^mache?\s(.+)\sdraus$", re.IGNORECASE)         # "Mach 8 draus"
_AND_THANKS = re.compile(r"\s(?:und|and)\s(?=(?:danke|vielen dank|thanks|thank you)\b)")
_AND_FIRST = re.compile(r"^\W*(?:und|and)\s+", re.IGNORECASE)
_NOW_FIRST = re.compile(r"^\W*(?:now|jetzt|then|dann)\s+", re.IGNORECASE)
# Words that only have a capital letter because the answer begins with them. "Montag" and "München" keep theirs.
_SMALL = re.compile(r"(?:um|am|an|im|in|ins|auf|nach|zu|zum|zur|für|ab|bis|morgen|übermorgen|heute|mein(?:e[nmrs]?)?|"
                    r"at|on|to|for|from|the|my|tomorrow|today|tonight|next|every|half)\b", re.IGNORECASE)
_PREPOSITION = re.compile(r"(?:nach|zum|zur|zu|ins|in|to|at|on|for|für|um|am|an|bei|beim|with|mit)\s", re.IGNORECASE)
_ARTICLE = r"(?:(?:the|an?|my|der|die|das|den|dem|eine?n?|meine?n?)\s)?"
# No name and no place has such a word: "I do not know", "Somewhere nice".
_NO_NAME = set("ich mir mich du dir es wir i me you it we not nicht kein keine no was wer wen wem wo wohin wann warum wieso "
               "what who where when why is are ist sind andere anderen anders other else one later später something somewhere "
               "somebody someone irgendwo irgendwas irgendwen jemand jemanden avoid vermeide ohne without rather lieber "
               "eher".split())
# And these are no name alone: "But fast", "Besser so".
_NO_NAME_ALONE = _NO_NAME | set("so this that way good gut fine fast faster quickly schnell schneller slow slowly "
                                "langsam".split())
# "How warm should it be?" - "Nice and warm"
_ADJECTIVE = re.compile(r"(?:(?:very|really|quite|a bit|nice and|sehr|richtig|schön|ziemlich|bitte)\s)*"
                        r"(?:(warm|heiß|hot|laut|loud|hell|bright|strong|stark)|"
                        r"kalt|kühl|cold|cool|leise|quiet|dunkel|dark|weak|schwach)(?:\s(?:bitte|please))*")
_NAME = re.compile(r"(?:will|park) (?!(?:the|my|this|it|here|there|you|i|we|in|on|at)\b)\w")          # "Will Smith", "Park Hotel"
_CALL = re.compile(r"\b(?:call|phone|ring|anrufen|anzurufen)\b")


def joined(sentence: str, answer: str) -> str:
    """The first sentence with the answer behind it: "Weck mich" and "Um 7" are "Weck mich um 7"."""
    small = _SMALL.match(answer) or any(first == 0 for _, first, _ in numbers(answer.lower()))
    return f"{sentence} {answer[0].lower() if small else answer[0]}{answer[1:]}"


def put_in(sentence: str, old: str, new: str) -> str:
    """The new words in the place of the old ones: "Navigate to Ulm" and "to Bonn" are "Navigate to Bonn", with one "to"."""
    before, found, after = sentence.partition(as_written(old, sentence))
    if _PREPOSITION.match(new):
        before = re.sub(rf"\b{_PREPOSITION.pattern}{_ARTICLE}$", "", before, flags=re.IGNORECASE)
    return f"{before}{new}{after}" if found else sentence


def uses(turn: Turn, answer: str) -> bool:
    """Does the call contain the answer of the driver? "Add an appointment" + "Dentist" must not become "appointment"."""
    function, args = BY_NAME[turn.verdict.function], turn.verdict.args
    texts = [value for name, value in args.items() if function.arg(name).kind == "text"]
    return not texts or any(set(value.split()) & set(answer.split()) for value in texts)


class Answers(Conversation):
    """Finds the meaning of a sentence that answers a question of the car, or that corrects what it has just done."""

    # --- yes and no -------------------------------------------------------------------------------------

    def yes_or_no(self, said: str, question: Turn) -> bool | None:
        """Is the sentence a yes or a no, and nothing else? The words of the question and of the driver before it are known."""
        (function, args), (action, reason), own = question.call, question.end, question.text
        text = _AND_THANKS.sub(" ", normalise(said, self.language))
        if action != ASK or feels(text) or (reason == "changed" and function == "play_media" and text in STOP):
            return None                                                     # "Not warm enough", and "stop" is about the music
        if function == "set_window" and re.search(rf"\b{NOT_SO_FAR.pattern}$", text):                   # "Yes, but not so far"
            return None
        words = asked(question.verdict, self.language == "de") if reason in CONFIRM else ""
        if is_question(text):                                               # "How do I open the sunroof?" is no yes
            words = own = ""
        elif reason == "several":                                           # only "all" is a yes, and not "one of them"
            words, own = asked(replace(question.verdict, args={}), self.language == "de").split(". ")[1], ""
        elif _CHOICE.search(own):                                           # "Call Anna or Peter": "Peter" is no yes to "Anna?"
            own = ""
        elif function in DELETES:                                           # "The meeting with Anna", but there is only Tom
            own = " ".join(set(own.split()) - other_words(own, " ".join(args.values())))
        both, change = "both beide beiden" if reason == "several" else "", args.get("change")
        much = HOW_MUCH if change in ("up", "down") else ALL_THE_WAY if change in ("open", "close") else ""
        found = short_answer(text, normalise(f"{words} {own} {both} {much}", self.language), function)
        return None if found and turned(text, function, args) else found    # "Stop making it louder", said twice, is no yes

    def yes_or_no_first(self, said: str, question: Turn) -> tuple[bool | None, str]:
        """A yes or a no at the beginning of the sentence, and the rest of it: "Nicht Mama, Papa" is a no and "Papa"."""
        for cut in reversed(list(re.finditer(r"[,.;!?]\s*|\s+(?=(?:und|and|aber|but|sondern)\s)", said))):
            before, behind = said[:cut.start()], normalise(said[cut.end():], self.language)
            digits = cut[0] == "," and (before[-1:] + behind[:1]).isdigit() and question.verdict.function in WITH_TIME
            if is_times(behind) and (not cut[0].strip() or digits):         # "No, at 8 and at 9", "No, 7,15"
                continue
            if (yes := self.yes_or_no(said[:cut.start()], question)) is not None:
                return yes, said[cut.end():]
        if _NO_ALARM.match(said):                                           # "No alarm at 7" is not "No, an alarm at 7"
            return False, ""
        yes, words = answer_first(normalise(said, self.language))
        for word in words.split():
            said = re.sub(rf"^\W*{re.escape(word)}\W*", "", said, flags=re.IGNORECASE)
        return yes, said

    def confirmed(self, question: Turn) -> Turn:
        """The driver said yes. Now the car does it, if it is allowed; a question for something missing is asked again."""
        if question.verdict.reason not in CONFIRM:
            return question
        function, args = question.call
        named = [value for name, value in args.items() if BY_NAME[function].arg(name).kind == "text"]       # the car said this
        verdict = check(Decision(ACT, function, args), " ".join([question.text, *named]), self.car)
        return replace(question, verdict=replace(verdict, reason="said_yes") if verdict.action == RUN else verdict)

    def to_change(self, done: Turn) -> Turn:
        """What the car has done, as a question for something else. A new alarm or entry takes the place of the old one."""
        old = {"set_alarm": "cancel_alarm", "add_event": "cancel_event"}.get(done.verdict.function)
        return replace(done.but(ASK, "changed"), instead=done.but(RUN, "said_yes", function=old) if old else None)

    def correction(self, said: str, done: Turn | None) -> list[Turn]:
        """A change of something that the car has just done: "Navigate to Ulm" - "No, to Bonn". An empty list: it is none.

        Also "Lieber um 8", only a time ("Remind me to buy milk" - "Tomorrow"), and one more: "Wake me up at 7" - "And at 8".
        """
        entry, about, said = self.entry, done or self.entry or self.last, AM_PM.sub(" ", said)
        found, not_this = self.moved(said, done or entry), self.not_this_one(said, done)
        if about and found:                                                 # "Move the alarm at 7 to 9"
            done = entry = self.as_alarm(about, found[0])
            said = f"{_MOVE[self.language]} {_TO[self.language]} {found[1]}"
        elif not_this:                                                      # "Not at 7, at 9"
            done, said = not_this
            entry = done
        if entry and entry.verdict.function == "set_alarm" and _OTHER_TIME.search(said.rstrip(" .!")):
            other = [turn for turn in self.commands(said, done) if turn.verdict.function == "set_alarm"]
            one = len(other) == 1 and len(self.each(other[0])) == 1
            if one and len(self.each(entry)) > 1 and _THE_ALARM.search(said):                            # "Den Wecker auf 9"
                return self.which(entry, other[0].verdict.args.get("when", ""))
            return self.in_its_place(other, self.to_change(entry), said)
        moves = _MAKE_IT.match(said)
        if moves and entry and (moves["alarm"] if entry.verdict.function == "set_alarm" else moves["event"]):
            done = entry                                                    # "Move the alarm to 8"
        an_alarm = bool(done) and done.verdict.function == "set_alarm"
        time = _MAKE_IT.sub("", said) if moves and (an_alarm or moves["alarm"]) else ""
        no_match = _NOT_THIS_TIME.match(said) if an_alarm and not not_this and len(self.each(done)) > 1 else None
        if no_match and is_time(normalise(no_match[1], self.language)):     # "Not at 6, at 9"
            time = self.new_time(_RATHER.sub("", said[no_match.end():].strip()))
        if about and self.car.alarms and not (found or not_this) and is_time(normalise(time, self.language)):
            own = [one.verdict.args["when"] for one in self.each(done)] if an_alarm else []
            left = list(dict.fromkeys(alarm for alarm in self.car.alarms if alarm in own)) or self.car.alarms
            if len(left) > 1:
                return self.which(done or about, self.from_to(said)[-1][1] if self.from_to(said) else time)
            done = done if own == left else self.as_alarm(about, left[0])
        if not done:
            return []
        question, function = self.to_change(done), done.verdict.function
        more = _AND_FIRST.match(said) if function in ("set_alarm", "call_contact") else None
        only_time = function in WITH_TIME and is_time(normalise(self.new_time(said), self.language))
        if no := bool(not_this):
            pass
        elif no := bool(_NO_FIRST.match(said)):
            _, said = self.yes_or_no_first(said, question)
            if how_much(said) == "more":                                    # "Make it warmer" - "No, a lot more"
                return self.commands(said, done)
        elif more:
            said = said[more.end():]
        elif not (_RATHER.match(said) or only_time):
            return []
        turns, _ = self.new_or_answer(_RATHER.sub("", said, count=1), question, agrees=False)
        turns = [turn for turn in turns if understood(turn) and turn.call != done.call and not self.only_a_reason(turn)]
        if (no or found) and not turns:
            return [done.but(REFUSE, "sorry")]
        return turns if more else self.in_its_place(turns, question, said)

    @staticmethod
    def each(turn: Turn) -> list[Turn]:
        """"Wake me up at 7 and at 8" is one command, but the car has two alarms then."""
        alarms = turn.verdict.function in ("set_alarm", "cancel_alarm") and "when" in turn.verdict.args
        times = each_time(turn.verdict.args["when"], turn.said) if alarms else []
        return [turn.but(*turn.end, args={"when": time}) for time in times] or [turn]

    def from_to(self, said: str) -> list[tuple[str, str]]:
        """The old and the new time in "Move the alarm at 7 to quarter to 9", for every "to" that can stand between them."""
        if not (found := _FROM_TO.match(said)):
            return []
        verb, times, cuts = (found["verb"] or "").lower(), found["times"], []
        for cut in re.finditer(r"\s(to|auf)\s", times, re.IGNORECASE):
            old, new = normalise(_SMALL_WORD.sub("", times[:cut.start()]), self.language), times[cut.end():]
            value, first, _ = (numbers(old) or [(0, -1, 0)])[-1]
            minutes = cut[1].lower() == "to" and (first == 0 or (value in _MINUTES and verb in ("", "set", "make")))
            if not (minutes or re.match(r"(?:to|auf)\b", old)) and is_time(normalise(new, self.language)):
                cuts.append((old, new))                                     # but "Make it 10 to 9" is only one time
        return cuts

    def moved(self, said: str, last: Turn | None) -> tuple[str, str] | None:
        """The alarm that the driver names, and its new time: "Move the alarm at 7 to 9". "It" can also be the last meeting."""
        said, sentence = AM_PM.sub(" ", said), _FROM_TO.match(said)
        if sentence and sentence["it"] and not (last and last.verdict.function == "set_alarm"):
            return None
        named = [(named_alarm(old, self.car.alarms), new) for old, new in self.from_to(said)]
        return next((pair for pair in named if pair[0]), None)

    def as_alarm(self, about: Turn, alarm: str) -> Turn:
        """An alarm of the car as if the driver had just said it."""
        said = f"{'Weck mich' if self.language == 'de' else 'Wake me up'} {self.written.get(alarm, alarm)}"
        turn = about.but(RUN, "ok", function="set_alarm", args={"when": " ".join(alarm.split())})
        return replace(turn, said=said, text=normalise(said, self.language), instead=None)

    def not_this_one(self, said: str, done: Turn | None) -> tuple[Turn, str] | None:
        """The alarm in "Not at 7, at 9", and the rest of the sentence. None: the driver names none, or has not just set one."""
        found = _NOT_THIS_TIME.match(said) if done and done.verdict.function == "set_alarm" else None
        alarm = named_alarm(normalise(found[1], self.language), self.car.alarms) if found else None
        return (self.as_alarm(done, alarm), said[found.end():].strip()) if alarm else None

    def which(self, about: Turn, time: str) -> list[Turn]:
        """The question which alarm the driver means. The car remembers the new time."""
        self.moving = time
        return [about.but(REFUSE, "which")]

    def which_alarm(self, said: str) -> str:
        """"Move the alarm to 9" - "Which alarm do you mean?" - "The one at 7": the whole sentence."""
        moving, self.moving, text = self.moving, "", _I_MEAN.sub("", normalise(said, self.language))
        words, rest = (re.sub(r"\b(?:alarm|wecker|ones?|please|bitte)\b", "", part) for part in (text, FIRST_LAST.sub("", text)))
        listed = first_or_last(self.car.alarms, text) if set(rest.split()) <= FILLER else []
        listed = self.car.alarms[1:2] if _SECOND.fullmatch(words.strip()) else listed
        alarm = listed[0] if listed else named_alarm(words, self.car.alarms)
        return f"{_MOVE[self.language]} {alarm} {_TO[self.language]} {moving}" if moving and alarm else said

    @staticmethod
    def in_its_place(turns: list[Turn], question: Turn, said: str) -> list[Turn]:
        """"Wake me up at 7" - "No, at 8": before the car sets the new alarm it deletes the wrong one."""
        same = turns and turns[0].verdict.function == question.verdict.function
        if same and not _ALSO.search(said):
            return [replace(turns[0], instead=turns[0].instead or question.instead), *turns[1:]]
        return turns

    @staticmethod
    def only_a_reason(turn: Turn) -> bool:
        """"No, it's raining" does not ask for the weather."""
        return turn.verdict.function in LOOK_UP and not complete(turn.said)

    def other_mind(self, said: str) -> list[Turn]:
        """A change in the same sentence: "Set it to 22, no, 23". The first part is only read. An empty list: it is none."""
        first, rest = change_of_mind(said)
        turns = self.commands(first, self.last) if rest else []
        if not turns or not turns[-1].verdict.function:
            return []
        (function, args), (action, reason) = turns[-1].call, turns[-1].end
        nothing = action == REFUSE and not args                             # "All windows but the broken one, no, the sunroof"
        if nothing or reason == "looked" or (function in TELLS and complete(rest)):                 # "Is it on? No, turn it on"
            return self.commands(rest, turns[-1])
        question = turns[-1] if reason == "missing" else turns[-1].but(ASK, "changed")
        if self.yes_or_no(rest, question) is False:                         # "Open the window, no, leave it"
            return [question.but(REFUSE, "said_no")]
        new, _ = self.new_or_answer(rest, question, agrees=False)
        new = [turn.but(RUN, "ok") if turn.end == CHANGED and turn.verdict.function in TELLS else turn for turn in new]
        if _ONLY.match(normalise(rest, self.language)) and not how_much(rest):                      # "No, only the light"
            return new
        functions = {turn.verdict.function for turn in new}                 # "Turn on the light and play music, no, the radio"
        others = [turn for turn in turns if turn.verdict.function not in functions]
        return (others if len(others) < len(turns) else turns[:-1]) + new

    # --- the answer to a question -----------------------------------------------------------------------

    def answers(self, said: str, question: Turn) -> tuple[list[Turn], bool]:
        """What a sentence after a question means; and whether it belongs to the question, or is something new."""
        if self.moved(said, None) and (turns := self.correction(said, None)):                            # not an answer
            return turns, False
        first, better = change_of_mind(said)
        if better and self.yes_or_no(first, question) is None:
            if not complete(first):                                         # "Anna, no, Peter"
                said = better
            elif turns := self.other_mind(said):                            # "Turn on the light, no, the radio"
                return turns, False
        if question.verdict.reason == "several" and _ALL_BUT.search(said):  # here "all" is no yes
            return [question.but(REFUSE, "exception", args={})], True
        yes, rest = self.yes_or_no_first(said, question)
        words = _NOW_FIRST.sub("", _AND_FIRST.sub("", _RATHER.sub("", rest, count=1), count=1), count=1)
        if question.verdict.reason == "several":
            return self.which_of_them(words, question, yes)
        answer, command = answer_and_command(words)
        if command and yes is None and question.verdict.function != "add_event":
            turns, belongs = self.new_or_answer(answer, question, agrees=False)
            if belongs and turns != [question]:                             # "22 degrees, and turn on the light"
                return turns + self.commands(command, question), True
        turns, belongs = self.new_or_answer(words, question, bool(yes))
        good = [turn for turn in turns if understood(turn)]
        if yes is None:
            return turns, belongs
        if not yes:                                                         # "No, Peter", "No, thanks a lot"
            others = [turn for turn in good if turn.call != question.call and not self.only_a_reason(turn)]
            return others or [question.but(REFUSE, "said_no")], True
        if question.verdict.reason not in CONFIRM:                          # "Where do you want to go?" - "Okay, to Berlin"
            return turns, belongs
        if not good:                                                        # "Yes, and make me a coffee"
            return [self.confirmed(question), turns[0].but(REFUSE, "other_part")] if turns else [question], True
        both = re.match(r"(?:und|and)\b", rest, re.IGNORECASE) or _ALSO.search(rest)
        if OTHER_ONE.search(rest):                                          # "Shall I open it?" - "Yes, (and) the other one"
            end = (RUN, "ok") if both else CHANGED
            turns = [turn.but(*end) if turn.end in ((RUN, "ok"), CHANGED) else turn for turn in turns]
            if not both:
                return turns, True
        more = bool(both) or not (belongs or re.match(r"\W*ok", said, re.IGNORECASE))
        added = more and all(turn.about != question.about for turn in turns)                        # but not "Yes, only a bit"
        return ([self.confirmed(question)] if added else []) + turns, True                          # "Yes, and turn on the radio"

    def which_of_them(self, said: str, question: Turn, yes: bool | None) -> tuple[list[Turn], bool]:
        """The answer to "Shall I delete all of them?": "Only the one at 7", "The first one". The car finds the entry by itself.

        It never deletes all of them if there is a word that it does not understand.
        """
        text, (name, word) = normalise(said, self.language), DELETES[question.verdict.function]
        if _KEEPS.search(text):
            return [question.but(REFUSE, "said_no" if yes is False else "exception", args={})], True
        entries = [entry for entry in getattr(self.car, name) if all(part in entry for part in question.verdict.args.values())]
        found = first_or_last(entries, text) or meant(entries, entries, "", text)
        if len(found) == 1:
            end = (ASK, "left_out") if other_words(FIRST_LAST.sub("", text), found[0]) else (RUN, "said_yes")
            return [replace(question.but(*end, args={word: found[0]}), text=text)], True
        if (yes or ALL.search(text)) and not other_words(ALL.sub("", text), ""):                    # "Yes, delete my alarms"
            return [self.confirmed(question)], True
        new = [turn for turn in self.commands(said, question) if understood(turn)] if complete(said) else []
        if yes and any(turn.verdict.function in DELETES for turn in new):   # "Yes, delete the second one"
            new = []
        if not new and _WHICH.match(text):                                  # "Which ones?"
            return [replace(question, text=text).but(RUN, "ok", function=f"list_{name}", args={})], False
        if yes and new:                                                     # "Yes, and turn on the light"
            return [self.confirmed(question), *new], True
        return new or [question.but(REFUSE, "said_no") if yes is False else question], not new

    def new_or_answer(self, said: str, question: Turn, agrees: bool) -> tuple[list[Turn], bool]:
        """The meaning of a sentence after a question, without the yes or no in front of it."""
        asked, confirm = question.verdict, question.verdict.reason in CONFIRM
        said = self.new_time(said) if asked.function in WITH_TIME else said
        if not (text := normalise(said, self.language)):                    # "No, rather ..."
            return [question], True
        first = question.said if asked.reason == "missing" else "Weck mich" if self.language == "de" else "Wake me up"
        alarms = self.several_alarms(joined(first, said)) if asked.function == "set_alarm" and is_times(text) else []
        for turn in alarms:                                                 # "Wake me up tomorrow at 7" - "No, at 8 and at 9"
            times = turn.verdict.args["when"]
            whole = with_date(asked.args.get("when", ""), times)
            date = as_written(whole.removesuffix(times).strip(), question.said)
            turn = replace(turn, said=joined(first, f"{date} {said}".strip()))
            return [turn.but(*(CHANGED if confirm and not agrees else turn.end), args={"when": whole})], True
        filled = self.only_a_number(said, text, question, agrees) or self.only_a_time(said, text, question, agrees)
        if filled := filled or self.one_word(text, question):
            return [self.confirmed(question) if filled.call == question.call else filled], True
        time = _ONLY.sub("", text)
        if later(time, asked.function, asked.args) == time and find_command(said) == said:              # "Yes, but only later"
            return [question.but(ASK, "only_now") if confirm else question], True
        alone = self.commands(said, question)
        if asked.reason == "out_of_range" or not alone:
            return alone, False
        if confirm and OTHER_ONE.search(said) and alone[0].end == CHANGED:  # "Shall I open it?" - "The other one"
            return alone, True
        if asked.reason == "missing" and alone[0].verdict.reason == "missing" and place(asked.function, alone[0].text):
            return alone, True                                              # "The window" - "The passenger's window" - "Open"
        same = [turn.call == question.call and turn.verdict.reason != "only_now" for turn in alone]
        if any(same):
            return [self.said_again(turn, question) if again else turn for turn, again in zip(alone, same)], True
        if self.is_new(said, text, alone, question):
            return alone, False
        if when(text) and not BY_NAME[asked.function].arg("when"):          # "Yes, tomorrow with the others"
            return [question.but(ASK, "only_now") if confirm else question], True
        if not set(text.split()) <= _NO_NAME_ALONE:
            answer = self.together(said, text, question, agrees) or (None if agrees else self.only_words(said, text, question))
            if answer:
                return [answer], True
        return (alone, False) if understood(alone[0]) else ([question], True)

    def said_again(self, turn: Turn, question: Turn) -> Turn:
        """The same command after a question of the car: "Open the sunroof" is a yes, "I said don't wake me up" is a no, and
        "How do I open the sunroof?" is still a question."""
        if turn.verdict.reason == "feeling":                                # "I'm cold" - "Shall I ...?" - "It's not warm enough"
            return self.confirmed(question)
        asks, why = is_question(turn.text) and turn.verdict.function not in TELLS, turned(turn.text, *question.call)
        if why == "not" and not (asks or _WOULD_YOU.match(turn.text)):
            return question.but(REFUSE, "said_no")
        return question if asks or why else self.confirmed(question)

    @staticmethod
    def is_new(said: str, text: str, alone: list[Turn], question: Turn) -> bool:
        """Is it a sentence of its own? After "What should I put into the calendar?" also "Call Anna" is an answer."""
        first, asked, about = alone[0].verdict, question.verdict, decide(text).function
        if first.reason == "feeling" and first.function != asked.function:  # "Mir ist zu kalt": this "zu" does not mean "close"
            return True
        if asked.function in ("navigate", "add_event") and DIRECTION.match(text):                        # "No, to the station"
            return False
        if asked.function == "add_event" and first.function == "call_contact":                          # "What?" - "Call Anna"
            return asked.reason != "missing" and not _CALL.search(asked.args.get("what", ""))
        sure = first.reason in SURE and (asked.reason in CONFIRM or about not in (None, asked.function))
        name = _NAME.match(text)
        entry = asked.function == "add_event" and first.action != RUN and first.function != "add_event"
        return sure or (complete(said) and not (entry or name))

    def together(self, said: str, text: str, question: Turn, agrees: bool) -> Turn | None:
        """The model reads the first sentence with the answer in it: "Navigiere mich nach München". But "Call Anna" and "Peter"
        are "Call Peter"."""
        (function, args), confirm = question.call, question.verdict.reason in CONFIRM
        if question.said == self.made[0] and HALF_OF.search(normalise(self.made[1], self.language)):    # "Halve the light?"
            part = f"{_AND[self.language]} {_AND_FIRST.sub('', said)}"      # "No, the volume"
            half = self.from_here(goes_on(part, self.made[1].rstrip(" ?")), question)
            if not half or half.verdict.function != function:
                return half.but(ASK, "changed") if half and half.verdict.action == RUN else half
        old = next((value for name, value in args.items() if BY_NAME[function].arg(name).kind == "text"), None)
        whole, other = joined(question.said, said), two_commands(f"{question.said} {_AND[self.language]} {said}")[1:]
        agrees = agrees and not _CHOICE.search(question.text)               # "Call Anna or Peter" - "Yes, Peter"
        if function == "add_event" and (both := self.time_and_words(said, text, question)):
            return both
        if old and not agrees and not (function == "add_event" and when(text, clock=True)):
            if _NO_NAME & set(text.split()):                                # "But avoid the motorway"
                return None
            part = old[old.find(f" {text.split()[0]} ") + 1:]               # "meeting with Tom" - "with Anna": only this part
            whole = put_in(question.said, part, said)
        elif other and other != [said]:                                     # "No, the sunroof"
            whole = other[-1]
        if (turn := self.read(whole)) is None or not turn.verdict.function:
            return None
        missing = turn.verdict.reason == "missing"
        if turn.verdict.reason == "looked" or (turn.verdict.function != function and whole not in other):   # "Is the light on?"
            return None
        if confirm:                                                         # a change, so the car asks again
            changed = turn if turn.verdict.action == REFUSE else turn.but(ASK, "changed")
            return None if missing else changed
        if missing:                                                         # "Weck mich" - "Morgen": the time is still missing
            return turn if when(text, clock=True) or place(function, text) else None
        if function == "set_alarm" and not when(text, clock=True):          # "What time?" - "Rammstein"
            return turn.but(ASK, "answered")
        return turn if uses(turn, text) else None

    def time_and_words(self, said: str, text: str, question: Turn) -> Turn | None:
        """"No, on Friday with Anna": first the new time, then the other words. None: the answer does not have both."""
        time = time_in(text, clock=True)
        written = as_written(time, said)
        rest = re.sub(rf"(?:\b{_PREPOSITION.pattern})?{re.escape(written)}", "", said, flags=re.IGNORECASE).strip()
        changed = self.only_a_time(written, time, question, agrees=False) if rest != said else None      # or it would never end
        return self.together(rest, normalise(rest, self.language), changed, agrees=False) if changed else None

    def only_a_number(self, said: str, text: str, question: Turn, agrees: bool) -> Turn | None:
        """The answer is just a number, so ordinary code can fill it in: "In the back, please" - "How warm?" - "22"."""
        function, args = question.call
        if question.said == self.made[0] and by_how_much(text) is not None and function in ("set_volume", "set_cabin_light"):
            args = {**args, "change": "down"}                               # "Turn it down by half" - "No, by 10"
        found, words = numbers(text), text.split()
        if not BY_NAME[function].arg("value") or len(found) != 1:
            return None
        value, first, after = found[0]
        if not set(words[:first] + words[after:]) <= _AROUND_NUMBER:
            return None
        zone, moves = place(function, question.text), args.get("change") in ("up", "down")
        small = function == "set_temperature" and value < COLDEST           # "Shall I turn it up?" - "2 degrees", but not "22"
        more = moves and (small or by_how_much(text) is not None)
        filled = {**args, "value": value} if more or "value" in args else {"value": value, **({"zone": zone} if zone else {})}
        if function == "set_temperature" and not small:
            filled.pop("change", None)                                      # "Make it 20 degrees warmer" - "25"
        if BY_NAME[function].arg("unit") and re.search("prozent|percent", text):
            filled["unit"] = "percent"
        asks = question.verdict.reason in CONFIRM and not agrees
        return self.filled(joined(question.said, said), function, filled, *(CHANGED if asks else ANSWERED))

    @staticmethod
    def one_word(text: str, question: Turn) -> Turn | None:
        """"How warm should it be?" - "Warm": this is no complaint but the answer."""
        function, word = question.verdict.function, _ADJECTIVE.fullmatch(text)
        way, known = word and ("up" if word[1] else "down"), BY_NAME[function].arg("change")
        fits = question.verdict.reason == "missing" and known and way in known.choices
        return question.but(RUN, "answered", args={"change": way}) if fits else None

    def new_time(self, said: str) -> str:
        """The time in "Make it 8" and "Verschieb ihn auf Freitag": "at 8", "Freitag". Other sentences stay as they are."""
        time = _OUT_OF_IT.sub(r"\1", _MAKE_IT.sub("", said))
        text = normalise(time, self.language)
        if time == said or not is_time(text):
            return said
        return time if day_and_clock(text)[0] or re.match("at|um|in|gegen", text) else f"{_AT[self.language]} {time}"

    def only_a_time(self, said: str, text: str, question: Turn, agrees: bool) -> Turn | None:
        """The answer is just a day or a time: "Wake me up" - "Tomorrow" - "At 7", or "Shall I set an alarm: 7?" - "No, at 8"."""
        (function, args), answer = question.call, " ".join(word for word in text.split() if word not in _POLITE)
        if not (function == "set_alarm" or (function == "add_event" and "what" in args)) or not is_time(answer):
            return None
        old = args.get("when") or time_in(question.text)
        time, whole = changed_time(old, answer), joined(question.said, said)
        if old and (written := as_written(old, question.said)) in question.said:
            whole = question.said.replace(written, as_written(time, whole))
        asks = question.verdict.reason in CONFIRM and not agrees
        turn = self.filled(whole, function, {**args, "when": time}, *(CHANGED if asks else ANSWERED))
        day, clock = day_and_clock(time)
        if function == "add_event" or (clock and not impossible(time)):
            return turn
        return turn.but(ASK, "missing", args={"when": day} if day else {})  # "What time?" - "Tomorrow", or "At 25 o'clock"

    def only_words(self, said: str, text: str, question: Turn) -> Turn | None:
        """The answer is a name or a place that the model did not recognise: "Where do you want to go?" - "The beach"."""
        (function, args), words = question.call, _AROUND_WORDS.sub("", text)
        name = next((n for n in BY_NAME[function].needs if BY_NAME[function].arg(n).kind == "text" and n != "when"), None)
        if not name or _NO_NAME & set(text.split()) or len(words.split()) > 8:
            return None
        if name in args:                                                    # "Shall I call Anna?" - "Peter"
            whole = put_in(question.said, args[name], said)
            return self.filled(whole, function, {**args, name: words}, *CHANGED)
        time = time_in(question.text, clock=True) if function == "add_event" else ""
        found = {name: words, **({"when": time} if time else {})}
        return self.filled(joined(question.said, said), function, found, ASK, "answered")

    def filled(self, whole: str, function: str, args: dict, action: str, reason: str) -> Turn:
        """The call of the question with the answer of the driver in it, after the validator has checked it."""
        turn = Turn(whole, normalise(whole, self.language), Verdict(ASK, "answered"))
        verdict = check(Decision(ACT, function, args), turn.text, self.car)
        if verdict.action != RUN:
            return replace(turn, verdict=verdict)
        return turn.but(action, reason, function=verdict.function, args=verdict.args)
