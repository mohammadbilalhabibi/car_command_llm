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
_ALARM_WORDS = set("""wake me up set put make create add delete cancel remove clear turn off alarm alarms new please and also too
                   then now ok okay hey thanks weck wecke wecken mich stell stelle stellen setz setze mach mache wecker lösch
                   lösche löschen entfern entferne aus neue neuen auch bitte und dann jetzt noch danke""".split())
FIRST_LAST = re.compile(r"\b(?:(next|first|upcoming|nächste\w*|erste\w*|kommende\w*)|last|latest|newest|letzte\w*|neueste\w*)\s"
                        rf"(?:one|{'|'.join(_KINDS)})\b|\b(?:de[nr]|das|the) (?:(ersten?|first)|letzten?|last)$")
# "At half past 7", "at 7 30", "10 vor 8 uhr", "8 p m": one clock time, with its numbers in digits.
_TO_CLOCK = ("at", "um", "by", "ab", "gegen", "around", "for", "für", "auf")
_BEFORE_CLOCK = re.compile(r"(?:at|um|by|ab|gegen|around)\s")
_ONE_CLOCK = re.compile(
    rf"(?:(?:{'|'.join(_TO_CLOCK)}) )*(?:\d\d? (?:minuten |minutes )?(?:past|to|vor|nach) )?"
    r"(?:(?:half past|halb|(?:a )?quarter (?:past|to)|viertel(?: vor| nach)?) )?"
    r"(?:\d\d?(?:(?: uhr| o'clock)? [0-5]\d|\.[0-5]\d)?(?: (?:uhr|o'clock))?(?: [ap] ?m)?|noon|midnight|mittags?|mitternacht)")
_SURE_CLOCK = re.compile(rf"^{_BEFORE_CLOCK.pattern}|"
                         r"\b(?:uhr|o'clock|[ap] ?m|past|to|vor|nach|halb|noon|midnight|mitternacht)\b")
_DAILY = re.compile(r"\b(?:(?:every|each|jeden) (?:day|tag)|daily|täglich|werktags|wochentags|weekdays)\b")
_PART_OF_DAY = re.compile(r"\b(?:(?:in|at|am|the|der) )*(?:früh|morgens|morning|(?:vor|nach)mittags?|afternoon|abends?|evening|"
                          r"nachts?|night|tonight)\b|\bam morgen\b")
_EVERY = re.compile(r"\b(?:every|each|next|this|jede\w*|nächste\w*|diese\w*|kommende\w*)\b"
                    r"(?! (?:evening|(?:after)?noon|morning|night|abend|morgen|(?:vor|nach)mittag|nacht)\b)")
_WEEKDAY = re.compile(r"\b(?:mon|tues|wednes|thurs|fri|satur|sun)days?\b|\b(?:\w+s|mon|frei|sonn)tags?\b|\bmittwochs?\b")
_MINUTES_TO = re.compile(r"\d\d? (?:minuten |minutes )?(?:past|to|vor|nach) ")
_ON = re.compile(r"\s(?:an|on)$")                                          # "Wecker um 7 und 8 an"
_AM_DAY = re.compile(r"am (?:\w*tag|\w*woch|\w*abend|morgen|nächste|kommende|\w+ten |\d)")               # "um 8 am Montag"
_HALF_DAY = re.compile(rf"(?<=\d) (?!{_AM_DAY.pattern})([ap]) ?m\b")         # "7 am", but not "um 7 am Montag"
_THIS_ONE = re.compile(r"\b(the|this|that|other|o'clock) ones?\b")           # here "one" is no number
# Words around the entry: "Can you please delete the reminder that I ...".
_AROUND = re.compile(r"cancel|delete|remove|drop|clear|erase|scrap|lösche?n?|streiche?n?|entferne?n?|storniere?n?|sage?|ab|raus|"
                     r"aus|with|mit|about|please|bitte|can|could|you|kannst|könntest|du|i|do|not|don't|ich|nicht|mehr|need|"
                     r"brauche|that|this|dass|wieder|again|now|jetzt|mal|also|too|auch|calendar|kalender|it|es|and|und|one|only|nur|"
                     r"them|those|these|sie|ihn|diese")
ALL = re.compile(r"\b(?:alle[ns]?|all|every\w*|beide[ns]?|both|sämtliche\w*|(?:ganzen?|whole|entire|leere?n?|clear|empty)\b.*"
                 r"\b(?:calendar|\w*kalender|schedule|alarms|day|tag|week|woche))\b")

BOTH = re.compile(r"\b(?:both|beide[nmrs]?)\b")

Time = tuple[str, str, str]                                                 # "tomorrow", "at 7", "in the morning"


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


def only_alarms(text: str) -> bool:
    """Only the words of alarms and times, so not "I have meetings at 7 and at 8" and not "No alarm at 7 and at 8"?"""
    return all(fit or word in _ALARM_WORDS or word in FILLER for fit, word in zip(_fits(text), text.split()))


def is_times(text: str) -> bool:
    """Is it one time or more of them, and nothing else? "At 7, at 8 and at 9"."""
    return is_time(re.sub(r"\b(?:and|und|also|auch|then|dann|please|bitte)\b", "", text))


def day_and_clock(time: str) -> tuple[str, str]:
    """"tomorrow at 10" is the day "tomorrow" and the clock time "at 10". Small words belong to the word behind them."""
    parts, small, words, date = ([], []), [], time.split(), _dates(time)
    for found in _DAILY.finditer(time):                                     # "every day", but "two days" is no day
        date |= set(range(time.count(" ", 0, found.start()), time.count(" ", 0, found.end()) + 1))
    for n, (word, behind) in enumerate(zip(words, [*words[1:], ""])):
        small.append(word)
        morning = word == "am" and parts[1] and not re.search("tag|woch|abend|morgen|nächst", behind)       # "8 am tomorrow"
        if word not in (*FILLER, "and", "und") or morning:
            parts[not (n in date or re.fullmatch(_DAY, word))].extend(small)
            small = []
    return " ".join(parts[0]), " ".join(parts[1])


def impossible(time: str) -> bool:
    """"25:00", "7:75", "13 pm" and "yesterday": nobody can set an alarm for that."""
    lasts = re.search(rf"\b(?:{_UNITS}|mins?|std|h)\b", time)              # "in 90 minutes"
    found = None if lasts else _CLOCK.search(day_and_clock(time)[1])
    hour, minute = (float(found[1]), int(found[2] or 0)) if found else (0, 0)
    return hour >= 25 or minute >= 60 or (hour > 12 and bool(found[3])) or bool(re.search(r"\b(?:gestern|yesterday)\b", time))


def _hour(clock: str) -> float:
    """The hour of "at half past 7" and "10 to 7"; 12 is 0. A time that cannot have an "am" or a "pm" is 99."""
    hour = next((value for value, _, _ in numbers(re.sub(r".*\b(?:past|to|vor|nach|halb|viertel)\s", "", clock))), 99)
    return hour % 12 if hour <= 12 else 99


def _part_of_day(day: str) -> str:
    """"tomorrow morning" has the part "morning", and "on Monday" has none."""
    return " ".join(found[0] for found in _PART_OF_DAY.finditer(day))


def _has_part(before: str, clock: str, after: str) -> bool:
    """"at 7 pm" and "at 7 in the evening" say which half of the day it is, "at 7" does not."""
    return bool(_part_of_day(f"{before} {after}") or re.search(r" [ap] ?m$", clock))


def _sure_hour(before: str, clock: str, after: str) -> tuple[int, bool] | None:
    """The hour of the day, and if it is certain: 23 for "at 11 pm" and "23 uhr". "At 7" can also be 19. None: no digits."""
    hour, part = _hour(clock), _part_of_day(f"{before} {after}")
    half = re.search(r" ([ap]) ?m$", clock)
    if hour == 99:
        if re.search("midnight|mitternacht", clock):
            return 24, True
        found = _CLOCK.search(clock)
        return (int(found[1]), True) if found and int(found[1]) > 12 else None
    late = half[1] == "p" if half else bool(re.search("nachmittag|afternoon|abend|evening|tonight", part))
    return int(hour) + 12 * late, bool(half or part)


def _earlier(day: str, first: Time, second: Time) -> bool:
    """"Today at 11 pm and at 6 am": the second time cannot be on the same day. For "every day" there is no such order."""
    one, two = _sure_hour(*first), _sure_hour(*second)
    return bool(one and two and (one[1] or two[1]) and two[0] < one[0] and not _DAILY.search(day)
                and (two[1] or one[0] - two[0] >= 12 or first[1].endswith("uhr")))


def _date(day: str) -> str:
    """"tomorrow morning" without the part of the day: "tomorrow"."""
    return " ".join(_PART_OF_DAY.sub(" ", day).split())


def _around_clock(time: str) -> Time | None:
    """"tomorrow at 7 in the morning" is "tomorrow", "at 7" and "in the morning". None: it is not exactly one time."""
    words = _DAILY.sub(lambda found: found[0].replace(" ", "_") + "_", time).split()                    # "every_day_" is one word
    text = " ".join("tomorrow" if word[-1] == "_" else word for word in words)
    if not is_time(text):
        return None
    days = _dates(text) | {n for n, word in enumerate(text.split()) if re.fullmatch(_DAY, word)}
    clock = [n for n, word in enumerate(words) if n not in days and word not in FILLER]
    if not clock:
        return time, "", ""
    first, last = clock[0], clock[-1] + 1
    if words[last:last + 1] == ["am"] and not _AM_DAY.match(" ".join(words[last:])):                    # "8 am tomorrow"
        last += 1
    while first and words[first - 1] in _TO_CLOCK:
        first -= 1
    if not _ONE_CLOCK.fullmatch(in_digits(" ".join(words[first:last]))):
        return None
    before, at, after = (" ".join(part).replace("_ ", " ").replace("_", " ").strip()
                         for part in (words[:first], words[first:last], words[last:]))
    return before, re.sub(r"^(?:(?:for|für|auf)\s)+", "", at), after


def in_digits(clock: str) -> str:
    """"at seven thirty" is "at 7 30"."""
    words = clock.split()
    for value, first, after in reversed(numbers(clock)):
        if words[first] not in ("half", "halb", "quarter", "viertel") and not words[first][0].isdigit():
            words[first:after] = [f"{value:g}"]
    return " ".join(words)


def each_time(when: str, written: str = "", only_days: bool = False) -> list[str]:
    """The single times of "tomorrow at 7 and at 8": "tomorrow at 7" and "tomorrow at 8".

    An empty list: it is one time, or this code cannot say for certain what belongs together. Then it stays one alarm with all
    the words of the driver, for example "january 3 and 4 at 7". In the words as they were written, "at 11, 12 and 1" is not
    "11:12 and 1".
    """
    times = [_around_clock(time) for time in re.split(r"\s(?:and|und)\s", _ON.sub("", when))]
    if len(times) < 2 or None in times or _which_days([f"{before} {after}" for before, _, after in times]):
        return []
    if not times[0][1] and all(clock and not before + after for before, clock, after in times[1:]):
        times = [(times[0][0], times[1][1], ""), *times[2:]]                # "tomorrow and 7 and 8"
    clocks = [clock for _, clock, _ in times if clock]
    if not clocks:
        return [_without_on(day) for day, _, _ in times] if only_days else []
    pairs = [pair for clock in clocks for pair in zip(clock.split(), clock.split()[1:])]
    if any(re.search(r"\b{}\s*,\s*{}\b".format(*map(re.escape, pair)), written, re.IGNORECASE) for pair in pairs):
        return []
    if len(clocks) < len(times) and len(set(clocks)) > 1:                   # "Monday and Tuesday at 7 and at 8"
        return []
    if any(re.search(r"\d$", one) and _MINUTES_TO.match(two) for one, two in zip(clocks, clocks[1:])):   # "5 and 10 past 7"
        return []
    if _dates(when) and not all(map(_SURE_CLOCK.search, clocks)):           # "24 and 25 December at 8"
        return []
    found = [_without_on(" ".join(" ".join(time).split())) for time in _with_at(_with_day(_with_end(times)))]
    return list(dict.fromkeys(found)) if not any(map(impossible, found)) else []


def _which_days(days: list[str]) -> bool:
    """"Every Monday and Tuesday": is it every Tuesday or only the next one?"""
    days = [_DAILY.sub("", day) for day in days]
    first = next((n for n, day in enumerate(days) if _EVERY.search(day)), len(days))
    return any(bool(_EVERY.search(day)) != bool(_WEEKDAY.search(day)) for day in days[first:] if _date(day))


def _with_end(times: list[Time]) -> list[Time]:
    """"7 and 8 pm" is "7 pm and 8 pm". But "at 11 and 1 pm" and "at 7 and at 8 pm" stay."""
    whole = times[-1:]
    for before, clock, after in reversed(times[:-1]):
        next_before, next_clock, next_after = whole[0]
        half, part = re.search(r" [ap] ?m$", next_clock), "" if _date(next_after) else next_after
        same_day = not _date(next_before) and not (_date(before + after) and _date(next_after))
        in_order = not _BEFORE_CLOCK.match(next_clock) and _hour(clock) <= _hour(next_clock)
        if (half or part) and same_day and in_order and clock and not _has_part(before, clock, after):
            clock, after = clock + (half[0] if half else ""), f"{after} {part}".strip()
        whole.insert(0, (before, clock, after))
    return whole


def _with_day(times: list[Time]) -> list[Time]:
    """"Tomorrow at 7 and at 8" has the same day for both, and "Monday and Tuesday at 7" the same clock time. Not clear: []."""
    whole: list[Time] = []
    for n, (before, clock, after) in enumerate(times):
        if not clock:
            if not _date(before):
                return []
            day, clock, end = next(time for time in [*times[n:], *whole[::-1]] if time[1])
            if not _part_of_day(before):                                    # "Monday and Tuesday evening at 7"
                before, after = f"{before} {_part_of_day(day)}", _part_of_day(end)
        elif not _date(f"{before} {after}"):
            own, behind = _has_part(before, clock, after) or _hour(clock) == 99, False
            other = next((time for time in reversed(whole) if _date(f"{time[0]} {time[2]}")), None)
            if not other:                                                   # "at 7 and at 8 tomorrow"
                other = next((time for time in times[n + 1:] if _date(f"{time[0]} {time[2]}")), None)
                other, behind = (other, True) if other and _date(other[2]) else (None, False)
            if not other and not own:                                       # "in the evening at 7 and at 8"
                other = next((time for time in reversed(whole) if _part_of_day(time[0])), None)
            if other:
                day, end = other[0], other[2] if _date(other[2]) else ""
                in_order = _hour(clock) <= _hour(other[1]) if behind else _hour(other[1]) <= _hour(clock)
                order = ((before, clock, after), other) if behind else (other, (before, clock, after))
                sure = not behind or (_sure_hour(before, clock, after) or (0, False))[1]                 # "at 8 and 7 tomorrow"
                if sure and _date(f"{day} {end}") and _earlier(day, *order):
                    return []
                if not own and _hour(clock) > 6 and re.search("nachmittag|afternoon", day):              # there is no 11 then
                    return []
                if _part_of_day(f"{day} {end}") and not (own or in_order or behind):                    # "tonight at 11 and at 6"
                    return []
                if own or not in_order:                                     # "tomorrow morning at 7 and at 9 pm"
                    day, end = _date(day), _date(end)
                before, after = f"{day} {before}", f"{after} {end}"
        whole.append((before, clock, after))
    return whole


def _with_at(times: list[Time]) -> list[Time]:
    """"at 7 and 8" is "at 7 and at 8"."""
    whole = times[:1]
    for before, clock, after in times[1:]:
        at = None if _BEFORE_CLOCK.match(clock) else _BEFORE_CLOCK.match(whole[-1][1])
        whole.append((before, f"{at[0]}{clock}" if at else clock, after))
    return whole


def _without_on(time: str) -> str:
    """"on Monday at 7" is "Monday at 7", but "am Abend" stays."""
    return re.sub(r"^(?:(?:for|für|auf|on|the|den|einen|am(?! (?:abend|morgen\b|\w*mittag)))\s)+", "", time)


def last_time(text: str) -> str:
    """The time at the end of a command: "tomorrow at 7" in "wake me up tomorrow at 7". Empty: a part of it is not at the end."""
    words, fits = text.split(), _fits(text)
    start = len(words)
    while start and (fits[start - 1] or words[start - 1] in FILLER):
        start -= 1
    return "" if any(fits[:start]) else _without_on(" ".join(words[start:]))


def changed_time(old: str, answer: str) -> str:
    """The time after an answer that can be only a part of it: "tomorrow at 10" and "at 11" are "tomorrow at 11"."""
    (old_day, old_clock), (day, clock) = day_and_clock(old), day_and_clock(answer)
    return re.sub(r"^(?:for|für|auf|am|on|by|ab)\s", "", f"{day or old_day} {clock or old_clock}".strip())


def with_date(old: str, times: str) -> str:
    """"at 7 and at 8" after "tomorrow morning at 6" is "tomorrow morning at 7 and at 8", but "at 8 pm" is only "tomorrow"."""
    day, first = day_and_clock(old)[0], re.split(r"\s(?:and|und)\s", times)[0]
    first = next(iter(each_time(times)), first)                             # "at 7 and 8 pm" is 7 pm
    own_part = _part_of_day(first) or re.search(r"\d [ap] ?m\b", first) or _hour(first) == 99
    date = "" if _date(day_and_clock(times)[0]) else _date(day) if own_part else day
    return f"{date} {times}".strip()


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


def named_alarm(words: str, alarms: list[str]) -> str | None:
    """The alarm that these words name, if it is only one: "7 uhr" is "um 7", but "7 am" is not "at 7 pm"."""
    def core(text: str) -> set[str]:
        return set(_HALF_DAY.sub(r" \1m_", in_digits(clear(text))).split()) - FILLER - {"uhr", "o'clock"}

    def clear(text: str) -> str:                                            # "7.30" and "7am" are "7 30" and "7 am"
        return re.sub(r"(?<=\d)\.(?=\d\d\b)|(?<=\d)(?=[ap]m\b)|\bone (?=at\b)", " ", text)             # "the one at 7"
    said, count = core(words), len(numbers(clear(words)))                   # also "half" is a number
    fits = [alarm for alarm in dict.fromkeys(alarms) if said <= core(alarm) and count in (0, len(numbers(clear(alarm))))]
    exact = [alarm for alarm in fits if core(alarm) == said]
    found = exact or fits
    return found[0] if said and len(found) == 1 else None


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
