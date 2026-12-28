"""Calendar entries and alarms: which words belong to a new one, and which one the driver wants to delete.

In the training data an entry is only its most important word: "meeting" for "a meeting with Tom", and sometimes "monday" for
"next monday at nine". That is enough for the tests, but not for a calendar that somebody reads. So ordinary code adds the words
that belong to it, and the car asks before it writes them down.
"""

from __future__ import annotations

import re

from car_llm.rules import when
from car_llm.text import FILLER, numbers

_VERBS = re.compile(r"call|text|email|meet|visit|ask|tell|pay|buy|get|take|make|send|feed|wash|clean|check|pick up")
_BELONGS = re.compile(r"\s(?:with|mit)\s|\szu \w+en$|"                    # "meeting with Tom", "Fenster zu schließen"
                      r"\s\w*(?:rufen|kaufen|holen|bringen|waschen|putzen|schreiben|zahlen|tanken|treffen|besuchen|abgeben|"
                      r"füttern|gießen|buchen|bestellen|packen|machen)$")   # "Anna anrufen", "Milch kaufen"
_HEAD = re.compile(r"^(?:appointment|termin|reminder|erinnerung)\s(?!(?:with|mit|at|bei|beim|for|für|in|im|about|zu|zum|zur)\b)")
_BEFORE_TIME = r"(?:(?:on|at|in|for|from|by|am|um|für|im|ab|zu|the|den|dem)\s)*"
_BEHIND = re.compile(r"\s(?:(?:to|in|into|on|auf|zu)\s(?:my|the|meine[mn]|den)\s(?:calendar|kalender)|"
                     r"hinzu(?:fügen)?|ein(?:tragen)?)\b.*|\s(?:um|at)\s\d.*")
_DAY = (r"heute|today|tonight|(?:über)?morgen|tomorrow|früh|morgens|morning|vormittags?|nachmittags?|afternoon|abends?|evening|"
        r"nachts?|night|this|next|every|diese[nmrs]?|nächste[nmrs]?|jede[nmrs]?|(?:mon|diens|donners|frei|sams|sonn)tags?|"
        r"mittwochs?|(?:mon|tues|wednes|thurs|fri|satur|sun)days?|week(?:end)?|woche(?:nende)?")
_UNITS = r"minuten?|minutes?|stunden?|hours?|tagen?|days?|wochen?|weeks?|monate?n?|months?"
# "5 Januar", "the 24th of December", "May 3rd", "im Mai", "am 24.12". Without a number, "April" can be a name.
_MONTH = (r"(?:januar|january|feb(?:ruar|ruary)?|märz|march|apr(?:il)?|mai|may|jun[ei]|jul[iy]|aug(?:ust)?|sept?(?:ember)?|"
          r"o[ck]t(?:ober)?|nov(?:ember)?|de[cz](?:ember)?)")
_NTH = r"(?:\d{1,2}(?:st|nd|rd|th)?|first|second|third|(?!with\b)\w+(?:th|ten))"
_DATE = re.compile(rf"\b(?:{_NTH} (?:of )?{_MONTH}(?: \d{{4}})?|{_MONTH} (?:the )?{_NTH}|(?:in|im|next|nächsten|diesen) {_MONTH}|"
                   r"(?:am|on) \d{1,2}\.\d{1,2}(?:\.\d{2,4})?|\d{1,2}\.\d{1,2}(?= (?:um|at)\b))(?!\S)")
_TIME = re.compile(rf"{_DAY}|{_UNITS}|um|at|uhr|o'clock|[apm]|[ap]m|half|halb|past|quarter|viertel|nach|vor|to|noon|midnight|"
                   r"mittags?|mitternacht")
_IN = re.compile(rf"\bin(?: (?!in\b)\w+){{1,3}} (?:{_UNITS})$")              # "in half an hour" is more than "hour"
# "7:30" is "7 30" in the form of the speech recognition
_CLOCK = re.compile(r"\b(\d+)(?:(?: uhr)? (\d\d))?(?: (?:o'clock|uhr))?( [ap] ?m)?\b")
# "Trag einen Termin ein": here "einen" and "ein" are no numbers.
_NO_ONE = re.compile(r"\b(?:an?|eine?n?) (?=(?:termin|appointment|meeting|reminder|erinnerung|event|entry|eintrag|note|call)\b)|"
                     r" ein$")
# Words that do not say which entry it is, and words that mean all of them.
_KINDS = set("termin termine erinnerung erinnerungen eintrag einträge wecker alarm alarme alarms uhr o'clock appointment event "
             "appointments events reminder reminders meeting meetings entry entries".split())
FIRST_LAST = re.compile(r"\b(?:(next|first|upcoming|nächste\w*|erste\w*|kommende\w*)|last|latest|newest|letzte\w*|neueste\w*)\s"
                        rf"(?:one|{'|'.join(_KINDS)})\b|\b(?:de[nr]|das|the) (?:(ersten?|first)|letzten?|last)$")
_THIS_ONE = re.compile(r"\b(the|this|that|other|o'clock) ones?\b")           # here "one" is no number
# Words around the entry: "Can you please delete the reminder that I ...".
_AROUND = re.compile(r"cancel|delete|remove|drop|clear|erase|scrap|lösche?n?|streiche?n?|entferne?n?|storniere?n?|sage?|ab|raus|"
                     r"aus|with|mit|about|please|bitte|can|could|you|kannst|könntest|du|i|do|not|don't|ich|nicht|mehr|need|"
                     r"brauche|that|this|dass|wieder|again|now|jetzt|mal|also|too|auch|calendar|kalender|it|es|and|und|one|only|nur|"
                     r"them|those|these|sie|ihn|diese")
ALL = re.compile(r"\b(?:alle[ns]?|all|every\w*|beide[ns]?|both|sämtliche\w*|(?:ganzen?|whole|entire|leere?n?|clear|empty)\b.*"
                 r"\b(?:calendar|\w*kalender|schedule|alarms|day|tag|week|woche))\b")


def _dates(text: str) -> set[int]:
    """Which words of the text belong to a date with a month?"""
    ends = [(text.count(" ", 0, found.start()), text.count(" ", 0, found.end())) for found in _DATE.finditer(text)]
    return {n for first, last in ends for n in range(first, last + 1)}


def _fits(text: str) -> list[bool]:
    """Which words of the text can belong to a time?"""
    number, date = {n for _, i, j in numbers(text) for n in range(i, j)}, _dates(text)
    return [n in date or bool(_TIME.fullmatch(word)) or (n in number and not re.fullmatch("eine?[nmr]?", word))
            for n, word in enumerate(text.split())]


def is_time(text: str) -> bool:
    """Is it a day or a time and nothing else? "At 8", "tomorrow morning"."""
    fits, words = _fits(text), text.split()
    return all(fit or word in FILLER for fit, word in zip(fits, words)) and not set(words) <= FILLER


def day_and_clock(time: str) -> tuple[str, str]:
    """"tomorrow at 10" is the day "tomorrow" and the clock time "at 10". Small words belong to the word behind them."""
    parts, small, words, date = ([], []), [], time.split(), _dates(time)
    for n, (word, behind) in enumerate(zip(words, [*words[1:], ""])):
        small.append(word)
        morning = word == "am" and parts[1] and not re.search("tag|woch|abend|morgen|nächst", behind)       # "8 am tomorrow"
        if word not in FILLER or morning:
            parts[not (n in date or re.fullmatch(_DAY, word))].extend(small)
            small = []
    return " ".join(parts[0]), " ".join(parts[1])


def impossible(time: str) -> bool:
    """"25:00", "7:75", "13 pm" and "yesterday": nobody can set an alarm for that."""
    lasts = re.search(rf"\b(?:{_UNITS}|mins?|std|h)\b", time)              # "in 90 minutes"
    found = None if lasts else _CLOCK.search(day_and_clock(time)[1])
    hour, minute = (float(found[1]), int(found[2] or 0)) if found else (0, 0)
    return hour >= 25 or minute >= 60 or (hour > 12 and bool(found[3])) or bool(re.search(r"\b(?:gestern|yesterday)\b", time))


def changed_time(old: str, answer: str) -> str:
    """The time after an answer that can be only a part of it: "tomorrow at 10" and "at 11" are "tomorrow at 11"."""
    (old_day, old_clock), (day, clock) = day_and_clock(old), day_and_clock(answer)
    return re.sub(r"^(?:for|für|auf|am|on|by|ab)\s", "", f"{day or old_day} {clock or old_clock}".strip())


def whole_time(time: str, text: str) -> str:
    """The time with all words around it that belong to it: "tomorrow" is "tomorrow at 10"."""
    words, known = text.split(), time.split()
    start = next((n for n in range(len(words)) if words[n:n + len(known)] == known), None)
    if start is None:
        return time
    fits, end = [*_fits(text), False], start + len(known)
    while fits[start - 1]:                                                  # [-1] is the False at the end
        start -= 1
    while fits[end]:
        end += 1
    from_now = _IN.search(" ".join(words[:end]))
    whole = max(" ".join(words[start:end]), from_now[0] if from_now else "", key=len)
    return re.sub(r"^(?:am|to|nach|vor|past)\s|(?:\s(?:um|at|to|nach|vor|past|this|next|every))+$", "", whole)


def time_in(text: str, clock: bool = False) -> str:
    """All the words that say when: "january 5th at 10". The rules only find "january" or "10", and "ein" is a number for them."""
    text = _NO_ONE.sub("", text)
    return whole_time(when(text, clock) or "", text)


def clock_time(text: str) -> str | None:
    """The time behind "at" or "um", if the model has left it out: "Add dentist at 10"."""
    words, fits = text.split(), [*_fits(text), False]
    start = next((n for n, word in enumerate(words) if word in ("at", "um") and fits[n + 1]), None)
    return whole_time(" ".join(words[start:start + 2]), text) if start is not None else None


def whole_entry(args: dict, text: str) -> dict:
    """A new entry or alarm with the words that the model leaves out: "call" is "call Anna", "meeting" is "meeting with Tom"."""
    what, whole = _HEAD.sub("", args.get("what", "")), dict(args)
    when = whole.pop("when", "")                                            # it can be "to call", "anna" or "friday dentist"
    words = [(word, fits) for word, fits in zip(when.split(), _fits(when)) if fits or word not in what.split()]
    if any(word not in FILLER and (fits or not _VERBS.fullmatch(what)) for word, fits in words):
        whole["when"] = whole_time(" ".join(word for word, _ in words), text)
    if not what:
        return whole
    if "when" not in whole and (time := clock_time(text)):
        whole["when"] = time
    if "when" in whole:                                                     # "dentist tomorrow", "tomorrow at 10"
        words = rf"(?:on|at|um|am|{'|'.join(map(re.escape, whole['when'].split()))})"
        what = re.sub(rf"^(?:{words}\s)+|(?:\s{words})+$", "", what)
    whole["what"] = what
    end = rf"\s{_BEFORE_TIME}{re.escape(whole['when'])}\b" if "when" in whole else "$"
    after = _BEHIND.sub("", re.split(end, text.partition(what)[2])[0])
    if _VERBS.fullmatch(what) or _BELONGS.match(after):
        whole["what"] += after
    return whole


def _core(entry: str) -> set[str]:
    """The words that say which entry it is. Numbers are equal in digits and in words, and "Zahnarzttermin" is "Zahnarzt"."""
    words = [re.sub(r"(?<=\w\w)s?termin$", "", word) for word in re.findall(r"[\w'.]+", _THIS_ONE.sub(r"\1", entry))]
    return {str(found[0][0]) if (found := numbers(word)) else word for word in words if word not in FILLER | _KINDS}


def other_words(text: str, entry: str) -> set[str]:
    """What the driver said and the entry does not have: "Cancel the meeting with Anna" is not about "meeting with tom"."""
    return {word for word in _core(text) - _core(entry) if not _AROUND.fullmatch(word)}


def names_kind(text: str) -> bool:
    """Does the driver say if it is an alarm or an appointment?"""
    return any(word in _KINDS or re.search("kalender|calendar|termin", word) for word in text.split())


def singular(what: str) -> str:
    """"meetings" is "meeting", because the entries only have that word."""
    return re.sub(r"\b(meeting|appointment|event|reminder|call)s\b", r"\1", what)


def first_or_last(entries: list[str], text: str) -> list[str]:
    """"Cancel my next appointment", "Delete the last one": the first or the last entry of the list."""
    found = FIRST_LAST.search(text)
    return (entries[:1] if found[1] or found[2] else entries[-1:]) if found else []


def meant(entries: list[str], hit: list[str], wanted: str, text: str) -> list[str]:
    """The entries that the driver probably means, if the words of the call hit more than one of them, or none.

    More than one: the ones with the most words of the sentence ("the meeting with Anna", not the one with Tom). None: the ones
    with all the words of the call ("appointment at the dentist" is the entry "dentist (at 10)").
    """
    wanted = re.sub(r"^ones?\s", "", wanted)                                # "Cancel the one tomorrow"
    if hit:
        common = [len(_core(entry) & _core(text)) for entry in hit]
        return [entry for entry, words in zip(hit, common) if words and words == max(common)]
    return [entry for entry in entries if _core(wanted) and _core(wanted) <= _core(entry)]
