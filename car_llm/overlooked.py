"""What the model overlooks: a side, a color that the car does not have, a time, an exception, a "not".

A function call has no place for these words, so the model leaves them out, and it is sure all the same. This ordinary code
compares the sentence with the call. It never finds a command by itself: "Okay, I'll do it" becomes a question or a no.
"""

from __future__ import annotations

import re

from car_llm.commands import find_command
from car_llm.decision import ASK
from car_llm.entries import day_and_clock, is_time
from car_llm.functions import BY_NAME, EFFECTS
from car_llm.rules import places
from car_llm.text import numbers
from car_llm.validator import REFUSE, complete

TELLS = EFFECTS["only tells something"]
_LIGHT = r"(?:licht\w*|lampen?|\w*beleuchtung|lights?|lamps?|lighting)"
# The simulated car has none of these. The model takes "Turn on the headlights" for the cabin light.
_HAS_NOT = re.compile(
    r"\b(?:\w*scheinwerfer|fernlicht|abblendlicht|standlicht|nebel\w*|warnblink\w*|blinke[rn]|\w*wischer|\w*spiegel\w*|lenkrad\w*|"
    r"motorhaube|handschuhfach|tankdeckel|hupen?|tempomat|handbremse|motor|massage\w*|headlights?|headlamps?|"
    r"(?:high|low|full) beams?|fog (?:lights?|lamps?)|hazards?|hazard lights?|(?:windscreen )?wipers?|"
    r"(?:rear view |wing |side )?mirrors?|steering wheel|cruise control|hood|bonnet|glove ?(?:box|compartment)|horn|"
    r"indicators?|turn signals?|blinkers?|hand ?brake|parking brake|engine(?! oil)|außen\w+|(?:rück|brems|tagfahr)licht\w*|"
    rf"(?:outside|outdoor|exterior|external|tail|brake) {_LIGHT}|{_LIGHT} (?:draußen|außen|outside|on the outside|im kofferraum|"
    r"in the (?:boot|trunk))|(?<!wind )(?<!rear )screen|bildschirm\w*|"
    # but not "Display the oil level"
    r"(?:the|my|your|das|dein|am|im) display|"
    r"display (?:brightness|helligkeit|heller|dunkler|brighter|darker|dimmer|an|aus|on|off))\b")
_EXCEPT = re.compile(r"\b(?:except|apart from|other than|but not (?:the|my|in)|außer|ausser|bis auf(?! (?:ein|\d))|"
                     r"aber nicht (?:das|die|den|mein\w*|hinten|vorne?)|(?:all|both|every\w*)(?: \w+){0,3}? but (?:the|my|mine)|"
                     r"without the (?:rear|front|back|left|right|ones?)|"
                     r"ohne (?:(?:das|die|den) )?(?:hint|vorn|vorder|link|recht)\w*)\b")
# "Play music but no rap", "anything except jazz": the model takes the word behind it for the wish. But "Play Without You" is one.
_BUT_NO = (r"(?<!play )(?<!spiel )(?<!spiele )(?<!song )(?<!lied )"
           r"\b(?:no|not|isn't|without|but|kein\w*|nicht|ohne|außer) (?:(?!play|spiel)\w+ )?")
_NOT_BUT = re.compile(r"\b(?:not|nicht|kein\w*)\b.*?\b(?:but|sondern)\b")                        # "Not to Ulm but to Bonn"

# Small words that can turn a command into something else: the reason to ask, and the words. The first ones do not count if the
# call ends something: "No music, please", "Stop the fan".
_ENDS = {"off", "mute", "stop", "pause"}        # the values of such a call
_NONE = re.compile(r"\b(?:no|none|nothing|without|stop|quit|kein\w*|nichts|niemand\w*|ohne|auf(?:zu)?hören|höre?\b.*\bauf)\b")
_SMALL = {reason: re.compile(rf"\b(?:{words})\b") for reason, words in {
    "not": r"not|never|neither|nor|cannot|\w+n't|dont|nicht|nie|niemals|weder",
    "question": r"how|why|whether|warum|wieso|wie|ob|(?:lässt|lassen) sich|(?:i|we) (?:should|could|might)|"
                r"(?:ich|wir) (?:sollten?|könnten?)|"                       # and what the driver has done already
                r"(?:i|we)(?:'ve| have)?(?: just| already)? "
                r"(?:turned|switched|opened|closed|set|put|called|started|stopped|muted)",
    "only_now": r"always|often|sometimes|usually|automatically|soon|whenever|the moment|"
                r"every(?:day| ?time| \w*day| morning| evening| night)|"
                r"immer|jede[mnrs]?(?: ?mal| \w*tag| morgen| abend)|manchmal|oft|automatisch|bald|es sei denn",
    "left_out": r"between|but|except|besides|instead of|rather than|zwischen|aber|sondern|außer|statt|"
                r"(?:fast|beinahe) alle\w*|(?:almost|nearly) (?:the )?windows"}.items()}
_HARMLESS = re.compile(r"\b(?:(?:ca|could|wo|would)n't you|(?:why|warum) (?:not|nicht)|never ?mind|no problem|kein problem|"
                       r"immer noch|wie (?:möglich|immer|vorher|gestern|eben))\b")
_NO_NEED = re.compile(r"\bdon'?t need\b(?! to\b)|\bbrauche\w*\b.*?\bnicht\b")          # "We don't need the AC, switch it off"
# Before the sentence itself: "But how do I open it?", "Hey, can I open it?".
_FIRST = re.compile(r"^(?:(?:so|but|and|well|hey|hi|hello|sorry|excuse me|uh?m|yes|yeah|no|ok|okay|(?:quick )?question|car|"
                    r"aber|und|also|ja|nein|na|ach|oh|äh+m?|hm+|hallo|du|sag mal|entschuldigung|(?:kurze )?frage|auto)\s)+")

# "in 5 min", but not "the fan in the back to min"
_SHORT = r"(?:\d+|few|paar|two|five|ten|zwei|fünf|zehn)\s?(?:mins?|sek|secs?|std|h)"
_UNITS = r"(?:sekunden?|minuten?|\w*stunden?|seconds|minutes?|hours?)"
_WEEKDAY = (r"(?:(?:mon|diens|donners|frei|sams|sonn)tag|mittwoch|wochenende|woche|"
            r"(?:mon|tues|wednes|thurs|fri|satur|sun)day|weekend|week|month)s?")
_LATER = re.compile(
    # "in 5 minutes", "in einer halben Stunde", "for ten minutes", "zehn Minuten lang", "in 5min"
    rf"\b(?:in|nach|after|for|für)\s(?:(?:\w+\s){{1,4}}?{_UNITS}|(?:\w+\s)?{_SHORT})\b|\b\w+\s{_UNITS}\slang\b|"
    r"\bin\s(?:\d+|five|ten|zehn|fünf)(?=$|\s(?:an|aus|auf|zu|ein)$)|"
    r"\b(?:in|for) a (?:second|moment|while|bit)\b(?! row| seat)|"
    # "um 8 Uhr", "at half past seven o'clock", "at 7 pm"
    r"\b(?:um|gegen|ab|bis|at|by|from|until|till)\s(?:\w+\s){1,4}?(?:uhr|o'clock|[ap]m|[ap]\sm)\b|"
    r"\b(?:um|gegen|bis|at|by|until|till)\s(?:noon|midnight|mitternacht)\b|\bum\s(?:halb\s)?\w+(?:\s[0-5]\d)?(?=\s(?:an|aus|auf|zu|ein)$)|"
    r"\b(?:jeden )?(?:über)?morgen\b(?: früh| abend)?|\b(?:später|nachher|tomorrow|tonight|later|(?<!the )daily|täglich)\b|"
    r"\b(?:heute|am|jeden|this|every|in the|at)\s"
    r"(?:(?:nach|vor)?mittag|abend|nacht|tag|(?:morning|afternoon|evening|night|day)s?)\b|"
    r"\b(?:abends|morgens|nachts|(?:nach|vor)?mittags|(?:mon|diens|donners|frei|sams|sonn)tags|mittwochs)\b|"
    rf"\b(?:am|an|jeden|nächste[ns]?|kommende[ns]?|on|next|(?<!of )this|every|(?:at|on|over) the)\s(?:{_WEEKDAY})\b|"
    # "wenn wir da sind", "when we arrive"; but "if you can" is only polite
    r"\b(?:erst )?(?:wenn'?s?|es sei denn|sobald|sofern|falls|bevor|nachdem|solange?|während|bis (?:wir|ich|es|du))(?![\w'])"
    r"(?! (?:möglich|(?:es )?geht|(?:es )?dir (?:nichts|recht)|du (?:kannst|magst|willst))).*|"
    r"\b(?:when|if|every time|the moment|(?<!just )in case|as long as|once|as soon as|before|after|while|unless|until|till)\b"
    r"(?! (?:more|possible|this|that|is|are|do|does|will|you (?:can|could|would|like|want|please|don't mind))).*")
_HALF = r"(?:(?:halb|half past|(?:a )?quarter (?:past|to)|viertel (?:vor|nach))\s)"
_CLOCK = rf"\b(?:at|around|um|gegen)\s{_HALF}?[\w.]+(?:\s[0-5]\d)?\b"          # "at 8", "at 8:30"
# "At 8 turn on the light", but not "At 8 percent ...". And "Turn on the heating at 8", "Mach um 8 das Licht an".
_AT = re.compile(rf"^{_CLOCK}(?!\s(?:percent|prozent|grad|degrees?|levels?|stufen?)\b)|"
                 rf"{_CLOCK}(?=$|\s(?:the|my|all|das|die|den|der|mein\w*|alle)\b)")
_OFF = re.compile(r"\b(?:off|aus|mute|close|shut|zu$)\b")
_ON = re.compile(r"\b(?:on|open|(?:an|auf|ein)$)")

COLORS = r"(?:rot|grün|blau|gelb|orange|lila|violett|pink|rosa|weiß|red|green|blue|yellow|purple|violet|white)"
_OTHER_SIDE = re.compile(r"\b(?:the other|der anderen) (?:side|seite)\b")
_TWO_TIMES = re.compile(r"\b(?:at|um) \d.* (?:and|und) .*\b(?:at|um) \d")    # "Put dentist at 10 and lunch at 12 in the calendar"
_COLOR = re.compile(rf"{COLORS}(?:e[nmrs]?|lich\w*|ish)?\b")
_SIDES = {side: re.compile(rf"\b(?:{de}(?:s|e[nmrs]?)|{en} (?:hand )?(?:side|window|seat|one)|(?:on|to|at) the {en})\b")
          for side, de, en in (("driver", "link", "left"), ("passenger", "recht", "right"))}


def side_of(text: str) -> str | None:
    """"The right window" is the one of the passenger. Not "right now", and nothing if both sides are named."""
    found = [side for side, pattern in _SIDES.items() if pattern.search(text)]
    return found[0] if len(found) == 1 else None


def sentence(text: str) -> str:
    """The text without a "But" or a "Hey" in front of it."""
    return _FIRST.sub("", text)


def turned(text: str, function: str, args: dict) -> str:
    """The reason to ask first, if a small word turns the command into something else: "Don't wake me up at 7". Or nothing.

    A title or an entry can have such words: "Play Don't Stop Me Now" is a normal command.
    """
    left = f" {sentence(_HARMLESS.sub('', text))} "
    for word in reversed(" ".join(map(str, args.values())).split()):
        before, found, after = left.rpartition(f" {word} ")
        left = f"{before} {after}" if found else left
    if function in ("cancel_alarm", "cancel_event") or _ENDS & {args.get("change"), args.get("action")}:
        left = _NO_NEED.sub("", left)
    elif _NONE.search(left):
        return "not"
    fits = {"only_now": BY_NAME[function].arg("when"), "question": function == "navigate"}               # "How do I get to Ulm?"
    return next((reason for reason, words in _SMALL.items() if not fits.get(reason) and words.search(left)), "")


def later(text: str, function: str | None, args: dict) -> str:
    """The words of a time or a condition for which the function has no place: "in 5 minutes", "when we arrive"."""
    if function and (function in TELLS or BY_NAME[function].arg("when")):
        return ""
    if function == "play_media":
        what = args.get("what", "")
        if "kind" in args and what and is_time(what):                       # "Turn on the radio at 8", but not "Play Radio 8"
            found = re.search(rf"\b(?:at|on|in|around|by|um|am|gegen|ab) {re.escape(what)}\b", text)
            return found[0] if found else what if day_and_clock(what)[0] else ""
        text = " ".join(word for word in text.split() if word not in what.split())                      # "Play Before I go"
    if found := _LATER.search(text):
        return found[0]
    found = _AT.search(text)                                                # "at 8" is a time, but "the volume at 8" is not
    if not found or not (number := numbers(found[0])):
        return ""
    value, percent = number[0][0], function in ("set_window", "set_cabin_light")
    clock = (re.search(rf"{_HALF}|\d \d", found[0]) or _OFF.search(text)
             or (percent and _ON.search(text) and value <= 24))              # "Open it at 9" as well
    return found[0] if clock or args.get("value") != value else ""


def at_clock(text: str) -> str:
    """The words of a clock time anywhere in the sentence: "Kannst du das Fenster um acht weiter öffnen?". Not "um 20 Prozent"."""
    for found in re.finditer(_CLOCK, text):
        if numbers(found[0]) and not re.match(r" (?:percent|prozent|grad|degrees?|levels?|stufen?|"
                                              r"(?:klein\w* )?(?:bisschen|wenig|stück\w*))\b", text[found.end():]):
            if not re.search(r" (?:half|halb)$", found[0]):                 # "Set the volume at half"
                return found[0]
    return ""


def without(said: str, words: str) -> str:
    """The sentence without the words of a time. A condition at the beginning ends where the command starts."""
    pattern = r"[\W_]+".join(map(re.escape, words.split()))
    if not (found := re.search(rf"\W*\b{pattern}\b", said, re.IGNORECASE)):
        return said
    if found.start() == 0 and not said[found.end():].strip(" .,!?"):        # "When we arrive, turn on the light"
        return find_command(said)
    return f"{said[:found.start()]}{said[found.end():]}".strip(" ,")


def overlooked(text: str, function: str, args: dict) -> tuple[str, str, dict] | None:
    """The action, the reason and the arguments that fit better to the sentence than this call; None if nothing is missing."""
    known = BY_NAME[function]
    if not any(arg.kind == "text" for arg in known.args) and _HAS_NOT.search(text):
        return REFUSE, "has_not", {}
    if function in TELLS:
        return None
    wishes = [value for name, value in args.items() if known.arg(name).kind == "text" and name != "when"]
    title = re.compile("|".join(map(re.escape, wishes)) or "(?!)")         # "Play Everything But the Girl"
    wanted = _NOT_BUT.sub("", text)
    if _EXCEPT.search(title.sub("", text)) or (wishes and re.search(rf"{_BUT_NO}(?:{title.pattern})\b", wanted)):
        return REFUSE, "exception", {}
    if function == "call_contact" and re.search(rf"\b{re.escape(args.get('name', '?'))} (?:and|und) \w", text):  # "... and Peter"
        return ASK, "left_out", args
    no_zone = function in ("set_climate", "set_volume") and places("set_cabin_light", text) - {"all"}   # "Heizung nur hinten aus"
    other = known.arg("zone") and _OTHER_SIDE.search(text) and not places(function, text)               # "On the other side"
    if no_zone or other or (function == "add_event" and _TWO_TIMES.search(text)):
        return ASK, "left_out", args
    if "color" in args and not _COLOR.search(text):
        return ASK, "colors", {}
    side, zone = side_of(text), known.arg("zone")
    other_side = zone and side in zone.choices and args.get("zone") != side and not places(function, text)
    return (ASK, "disagree", {**args, "zone": side}) if other_side and complete(known, args) else None


def has_not(text: str) -> bool:
    """Is it about something that the simulated car does not have?"""
    return bool(_HAS_NOT.search(text))
