"""Sentences that are not one whole command: two at once, "it" for the thing from before, "a bit more", "and in the back too".

The model was trained with one whole command at a time. So ordinary code makes whole sentences, and the model reads them.
"""

from __future__ import annotations

import re

from car_llm.text import numbers


def _any(words: str) -> str:
    """A pattern for one of these words; "_" is a space. The words themselves can be small patterns."""
    return "(?:" + "|".join(words.split()).replace("_", r"\s") + ")"


def _find(pattern: str) -> re.Pattern:
    return re.compile(pattern, re.IGNORECASE)


_POLITE = r"(?:" + _any("""hey hallo hello hi ok okay also bitte please und and jetzt now dann then auch noch mal
                           (?:kannst|könntest|würdest)_du (?:can|could|would|will)_you""") + r"\s+)*"
# Beginnings that fit to many things, so they can be meant twice: "Schalte das Licht und die Musik aus".
_SHARED = _any("""(?:mach|schalt|stell|dreh|schließ|lösch|pausier|beend|stopp|(?:de)?aktivier)(?:e|en|t)? öffnen?
                  turn switch set put make open close shut delete cancel pause stop activate deactivate
                  is are ist sind (?:tell|show)_me (?:sag|zeig)e?_mir
                  (?:what|how|was|wie)(?:'s|_(?:is|are|ist|sind|hoch_ist|wird))""")
_OTHER = _any("""(?:setz|spiel|ruf|navigier|fahr|bring|führ|trag|füg|weck|erinner|such|find|sag|zeig|erzähl)(?:e|en|t)?
                 (?:erklär|start|leg|lass|erhöh|senk|reduzier|halbier|änder|wiederhol|überspring|wähl|notier|plan)(?:e|en|t)?
                 (?:entfern|heiz|schreib|schick|send|bestell|kauf|hol|koch|park|sing|lach)(?:e|en|t)? lies gib
                 order buy cook play call navigate drive take bring go get give add remind wake mute unmute lock start skip
                 resume continue raise lower increase decrease reduce halve warm heat cool show tell read find search look dim
                 change ring phone dial hang let keep leave clear schedule create book repeat shuffle adjust remove send write
                 check don't do_not""")
_ASKING = _any("""wie was wann welche[mnrs]? wo wohin wer wen warum gibt hab(?:e|en)? ich wir läuft
                  what what's how when which where who why do does did will have i i'd i'm we let's""")
_STARTS = _find(rf"{_POLITE}(?:{_SHARED}|{_OTHER}|{_ASKING})\s+\S")
_COMMANDS = _find(rf"(?:{_SHARED}|{_OTHER})\s+\S")

# The things of the car, and the places in it.
_THING = _any(r"""\w*(?:licht|beleuchtung|lampe|fenster|scheibe|heizung|klima|anlage|lüftung|musik|temperatur)\w*
                  \w*(?:lautstärke|wecker|termin)\w* \w*dach gebläse kofferraum heckklappe türe?n? radio podcast hörbuch
                  ton navi\w* kalender
                  lights? lamps? lighting windows? windscreen windshield sunroof roof boot trunk tailgate doors? music sound
                  volume (?:seat_)?heating heater a/?c air_con\w* climate_control fan ventilation blower temperature alarms?
                  appointments? reminders? audiobook""")
_HAS_THING = _find(rf"\b{_THING}\b")
_PLACE = r"\b(?:" + _any("""vorne? vordere[nmrs]? hinten hintere[nmrs]? links rechts linke[nmrs]? rechte[nmrs]? (?:bei)?fahrer
                           front rear back left right (?:driver|passenger)(?:'s)?""") + r"\b\s*)+"
_IS_PLACE = _find(_PLACE)
# "beim Fahrer", "for the driver"; but in "heating on for the driver" the "on" does not belong to it
_PLACE_WORDS = _find(rf"((?:(?:in|on(?!\s+(?:for|in|at)\b)|for|at|the|beim?|für|den|dem|der|im)\s+)*)({_PLACE})")

_TWO_PLACES = _find(rf"{_PLACE_WORDS.pattern}\s*(?:or|oder)\s+(?={_PLACE_WORDS.pattern})")

_COLOR = r"\b" + _any("rot grün blau gelb orange lila violett pink rosa weiß red green blue yellow purple violet white") + r"\b"
# What each of two places can have for itself: "Set the temperature to 22 in the front and 20 in the back".
_AMOUNT = _find(r"\b(\d+(?:[.,]\d+)?)(\s(?:grad|degrees?|prozent|percent))?\b")
_FAR = _find(r"\b(?:(?:nur|only|just)\s)?(?:halb|half(?:way)?|ganz|completely|fully|einen spalt|a (?:bit|little)|"
             r"ein (?:bisschen|wenig))\b")
_VALUES = (_AMOUNT, _find(_COLOR), _FAR)
_HOW_FIRST = _find(r"(on|off|open|closed|an|aus|auf|zu)\s(?=(?:in|on|for|at|beim?|vorne?|hinten)\b)")   # "Off in the back"
_IS_OFF = _find(r"\b(?:off|aus|zu|closed?|shut|schließ\w*)\b")
# "In the back turn off the light", "Vorne Fenster auf"; but "the rear windows" is one thing.
_PLACE_FIRST = _find(rf"((?:in|on|for|at|beim?|für|im|auf)\s+(?:(?:the|den|dem|der)\s+)?{_PLACE}|"
                     r"(?:(?:vorne?|hinten|links|rechts)\b\s*)+)(\S.*)")
_AROUND_PLACE = _find(r"\b(?:in|on|at|for|the|and|to|beim?|auf|für|der|die|das|den|dem|im|am|und|side|seat|seite|sitz|ones?)\b")
_OTHER_SIDE = {"left": "right", "right": "left", "links": "rechts", "rechts": "links"}
_OTHER_SIDE |= {a + end: b + end for a, b in (("linke", "rechte"), ("rechte", "linke")) for end in ("", "n", "r", "s", "m")}
_ONES = _find(rf"({_PLACE})ones?\b|\b((?:vorder|hinter|link|recht)e[nmrs]?)\b(?!\s(?:\w*seite|\w*sitz|\w*reihe))|"
              r"\b(the)\sones?(?=\s(?:in|on|at|for)\b)")

# What to do with a thing. The first words fit to every thing, the others name their thing: "Make it warmer and brighter".
_ANY_HOW = _any("""an aus ab ein auf zu runter hoch höher niedriger stärker schwächer weniger
                   on off up down higher lower less offen open closed""")
_ITS_HOW = _any("lauter leiser wärmer kälter kühler heller dunkler louder quieter softer warmer cooler colder brighter darker")
_HOW = (rf"(?:(?:{_ANY_HOW}|{_ITS_HOW})\s?(?:machen|schalten|drehen|stellen|haben)|öffnen|schließen|löschen|"
        rf"(?:auf|to)\s(?:(?:stufe|level)\s)?\S+(?:\s(?:grad|prozent|degrees|percent))?|{_ANY_HOW}|{_ITS_HOW})")
_END = _find(rf"\s({_HOW})$")
_SAYS_HOW = _find(rf"{_COLOR}|\b(?:{_HOW}|öffne|schließe?|open|close|shut|lösche?|delete|cancel|pause|pausiere?|stopp?|beende)\b|"
                  rf"(?<!\bum )\b\d|^{_POLITE}(?:tell|show|sag|zeig|was|wie|what|how)\b")                # not "um 8"
_SHORT = _find(rf"{_POLITE}(?:[\w']+\s){{0,2}}{_THING}(?:\s\w+){{0,3}}?\s"                              # "Licht aus"
               rf"(?:{_HOW}|{_COLOR}|{_FAR.pattern}|(?:(?:on|at)\s)?(?:(?:stufe|level)\s)?\d+(?:\s\w+)?)"
               rf"(?:\s{_PLACE_WORDS.pattern})?$")
_VERB = _find(rf"{_POLITE}(?:{_SHARED}\s+)?(?:(?:bitte|mal|please|off|on|up|down)\s+)*")
# All other words in front of things count for both as well: "Increase the volume and the temperature", "I want light and music".
_ARTICLE = r"(?:the|my|all|der|die|das|den|dem|alle|mein\w*)\s+"
_ONLY_THING = rf"(?:{_ARTICLE})?{_THING}(?:\s{_PLACE_WORDS.pattern})?(?:\s{_HOW})?"
_THING_ALONE = _find(_ONLY_THING)
_STATE, _GET = _find(rf"\s{_ANY_HOW}$"), _find(rf"{_POLITE}get\s+")      # the model does not know "Get it open"
_ANY_VERB = _find(rf"((?:(?!{_ARTICLE}|{_PLACE}|{_THING}\b)[^\W\d]+(?:'\w+)?\s+){{1,4}}){_ONLY_THING}")

# Where the sentence can be cut, and words that belong to no part.
_AND = _find(r",?\s+(?:und|and)\s+|[,.!?;]\s+|"
             rf"\s+(?:then|dann|danach|after that|anschließend)\s+(?={_SHARED}\s|{_OTHER}\s)")
_FIRST = _find(r"(?:(?:und|and|dann|then|jetzt|now|auch|also|danach|noch|bitte|please|first|erst(?:mal)?|zuerst)\s+)*")
# "Anna anrufen", "nach Berlin navigieren"
_VERB_LAST = _find(r"(?:[\w'-]+\s+){1,6}(?:anrufen|navigieren|fahren|(?:ab)?spielen|hören|öffnen|schließen|löschen|eintragen|"
                   r"(?:an|aus|auf|zu|ein)(?:machen|schalten|drehen))\W*")
_NO_COMMAND = _find(r"(?:hallo|hello|hi|hey|guten (?:morgen|tag|abend)|good (?:morning|afternoon|evening)|danke|thanks|"
                    r"thank you|bitte|please|ok|okay|also|so|"              # "It's cold this morning, turn on the heating"
                    r"(?:it'?s|it is|(?:es|mir|hier) (?:ist|wird)|i'?m|i am|ich bin|we're|wir sind)\s[^?]+)?\W*")
# "Great, and the music", "Yes, next": the first word belongs to what the car has done before.
_PRAISE = _find(r"\W*(?:(?:danke|thanks|thank you|(?:sehr |very )?(?:gut|good)|super|great|perfe[ck]t|toll|prima|klasse|nice|"
                r"cool|fine|schön|ja|yes|yeah|yep|genau|klar|sure)\b\s*(?:[,.!]+\s*|(?=(?:und|and|jetzt|now)\b)))+(?=\w)")
# The model does not know "everything".
_EVERYTHING = _find(rf"{_POLITE}(?:(?:mache?|schließe?|öffne|close|shut|open)\s)?(?:alles|everything)"
                    r"(?:\s(?:auf|zu|aufmachen|zumachen|öffnen|schließen))?")
_ALL_OFF = _find(rf"{_POLITE}(?:(?:turn|switch|shut)\soff\severything|(?:(?:turn|switch|shut)\s)?everything\soff|"
                 r"(?:(?:mache?|schalte?|stelle?)\s)?alles\saus(?:machen|schalten)?)")
_TURN_OFF_ALL = ["turn off the light", "turn off the music", "turn off the seat heating on all seats",
                 "turn off the climate control"]
_CLOSE_ALL = ["close all windows", "close the sunroof", "close the boot"]
_OPEN_ALL = ["open all windows", "open the sunroof", "open the boot"]
_TOO = _find(r"\s(?:auch|too|as well|also)$")
# "For me and the passenger" and "for the passenger and me"
_ME_AND = _find(r"\bfor (?:me and (?:for )?(?:the |my )?passenger|(?:the |my )?passenger and (?:for )?me)\b|"
                r"\b((?:für mich|bei mir) und (?:für |bei |beim )?(?:den |dem )?beifahrer|"
                r"(?:für den|beim) beifahrer und (?:für |bei )?(?:mich|mir))\b")
_LAST = _find(r"[\s,]*(?:\b(?:bitte|please|danke|thanks))?\W*$")
# Here "und" does not stand between two commands: "Lass das Licht und die Musik an", "between the dollar and the euro".
_NOT = _find(r"\b(?:nicht|not|don't|kein\w*|no|(?:lass\w*|let|fahr(?:e|en)?)\b(?!.*\b(?:hoch|runter|down)\b)|keep|leave|"
             r"between|zwischen)\b")
_CONDITION = _find(r"\W*(?:when|if|once|as soon as|before|after|while|until|wenn|sobald|falls|bevor|nachdem|solange)\s(?!that\b)")
_REMINDER = _find(r"\b(?:remind|reminder|note|let me forget|(erinner\w*))\b")
_TELLS = _find(rf"{_POLITE}(?:tell|show|sag|zeig|was|wie|what|how)")
_INFO = _find(r"(?:the|my|der|die|das|den|mein\w*)\s|"
              r"(?:range|time|date|weather|traffic|uhrzeit|datum|wetter|verkehr|reichweite)\b")


def complete(sentence: str) -> bool:
    """A sentence that needs no other one: it starts like a command or a question, or it is short like "Licht aus"."""
    return bool(_STARTS.match(sentence) or _SHORT.match(sentence))


def find_command(sentence: str) -> str:
    """The command behind something else: "When we arrive, turn on the light" -> "turn on the light"."""
    starts = [found.start() for found in re.finditer(r"\b\w", sentence)]
    return next((sentence[start:] for start in starts if _COMMANDS.match(sentence[start:])), sentence)


def place_last(sentence: str) -> str:
    """The place behind the thing, where the model expects it: "In the back turn it off" -> "turn it off in the back"."""
    cut = _PLACE_FIRST.fullmatch(sentence)
    if not cut or not complete(cut[2]):
        return sentence
    place, rest = cut[1].strip(), cut[2]
    thing = _HAS_THING.search(rest) or re.search(r"\b(?:it|es|ihn|sie)\b", rest)
    end = thing.end() if thing and place.split()[0].lower() not in ("in", "on", "at", "for") else len(rest)
    return f"{rest[:end]} {place.lower() if ' ' not in place else place[0].lower() + place[1:]}{rest[end:]}"


def _taken(pattern: re.Pattern, sentence: str) -> tuple[re.Match | None, str]:
    """The first place that fits to the pattern, and the sentence without it."""
    found = pattern.search(sentence)
    return found, f"{sentence[:found.start()]} {sentence[found.end():]}" if found else sentence


def with_noun(part: str, before: str) -> str:
    """"Close the rear ones" after "Open the front windows" is "Close the rear windows", and "das rechte" "das rechte Fenster"."""
    noun = None if _HAS_THING.search(part) else _HAS_THING.search(before)
    return _ONES.sub(lambda one: f"{(one[1] or one[2] or one[3]).strip()} {noun[0]}", part, count=1) if noun else part


def _short(before: str, where: str, how: str) -> str:
    """Only the thing, the other place and what to do there: "Mach das Licht vorne rot" - "hinten aus" -> "Licht hinten aus"."""
    for pattern in _VALUES:
        before = _taken(pattern, before)[1]
    noun, old = _HAS_THING.search(before), _PLACE_WORDS.search(before)
    if not noun:                                                            # "Make it warmer for the driver"
        return ""
    first = old and old.start() < noun.start()                              # "the front windows"
    return f"{where} {noun[0]} {how}" if first else f"{noun[0]} {where} {how}"


def _with_place(part: str, before: str) -> str:
    """A part that only names another place gets the rest from the part before: "Mach die Fenster vorne auf" - "hinten".

    The part can also say what to do there: "hinten zu", "off in the back", "beim Beifahrer 24", "the rear ones halfway". Then
    nothing of the old value may stay. An empty string: the part is something else, or a word of it would be lost.
    """
    before = _TWO_PLACES.sub("", before)                                    # "on the left or on the right" - "on the right"
    first, end = _HOW_FIRST.match(part), _END.search(f" {part}")
    head = part[first.end():] if first else part[:len(part) - len(end[0])] if end else part
    how = first[1] if first else end[1] if end else ""
    values = []
    for pattern in _VALUES:                                                 # "24 Grad", "blue", "nur halb"
        found, head = _taken(pattern, head)
        values.append(found[0].strip() if found else "")
    place = _PLACE_WORDS.search(head)
    if not place or _AROUND_PLACE.sub(" ", _IS_PLACE.sub(" ", head)).strip():
        return ""
    old, ending, was = list(_PLACE_WORDS.finditer(before)), _END.search(before), [pattern.search(before) for pattern in _VALUES]
    stays = any(pattern.search(before[:ending.start()] if ending else before) for pattern in _VALUES)   # not at the end
    name = place[2].strip() if "ahrer" in place[2] else place[2].strip().lower()                        # a noun keeps its capital
    where, value = f"{place[1].lower()}{name}", " ".join(filter(None, values))
    side = _OTHER_SIDE.get(name.lower())
    if old and side and re.search(rf"\b{side}\b", old[-1][0], re.IGNORECASE):     # "the rear left window" - "the right one"
        where = re.sub(rf"\b{side}\b", name, old[-1][0], flags=re.IGNORECASE).strip()
    kept = ending[1] if ending and not how else how                         # "auf", "off" or "to 22", at the end of the sentence
    same = [(new, theirs, pattern) for new, theirs, pattern in zip(values, was, _VALUES) if new and theirs]
    if same and not how:                                                    # "Set it to 22 in the front" - "20 in the back"
        for new, theirs, pattern in same:
            unit = theirs[2] if pattern is _AMOUNT and not _AMOUNT.search(new)[2] else ""
            before = before.replace(theirs[0].strip(), new + (unit or ""), 1)
        old, ending, value = list(_PLACE_WORDS.finditer(before)), _END.search(before), ""
        kept = ending[1] if ending else ""
    elif (value and (not values[2] or _IS_OFF.search(before))) or (how and (stays or not ending)):
        return _short(before, where, " ".join(filter(None, (value, how))))
    before = before[:ending.start()] if ending and (how or not old) else before
    last = f" {kept}" if how or (ending and not old) else ""
    if old and (noun := _HAS_THING.search(before)) and old[-1].start() < noun.start():
        last = f" {value}{last}" if value else last                         # "the rear right window halfway"
    else:
        where = f"{where} {value}".strip()                                  # "hinten rechts nur halb"
    if not old:                                                             # "Turn on the light" - "In the back too"
        return f"{before} {where}{last}"
    return " ".join(f"{before[:old[-1].start()]}{where} {before[old[-1].end():]}".split()) + last


_BUTTONS = {"play": "Play music", "spiel": "Spiel Musik", "spiele": "Spiele Musik", "next": "Next song", "skip": "Next song",
            "previous": "Previous song", "nächstes": "Nächstes Lied", "nächster": "Nächster Song", "home": "Navigate home",
            "heim": "Nach Hause"}
_AFTER_MUSIC = {"back": "Previous song", "go back": "Previous song", "zurück": "Vorheriges Lied", "next one": "Next song",
                "the next one": "Next song", "skip it": "Next song", "skip this": "Next song", "nächste": "Nächster Song"}
_OTHER_SONG = _find(r"(?:not|nicht) (?:this|that|das|dieses|diesen)(?: (?:song|one|lied))?|"
                    r"(?:(?:an|some)?other|(?:a )?different|something|(?:ein(?:en?)? )?andere[nrs]?|(?:et)?was)"
                    r"(?: (?:song|one|music|lied|musik|titel|else|anderes))?")
# "Open the window two thirds": the model only knows numbers. But "a quarter past eight" and "a third alarm" are something else.
_PARTS = {"two thirds": "66 percent", "a third": "33 percent", "one third": "33 percent", "three quarters": "75 percent",
          "a quarter": "25 percent", "zwei drittel": "66 Prozent", "zwei dritteln": "66 Prozent", "ein drittel": "33 Prozent",
          "einem drittel": "33 Prozent", "drei viertel": "75 Prozent", "drei vierteln": "75 Prozent", "dreiviertel": "75 Prozent",
          "ein viertel": "25 Prozent", "einem viertel": "25 Prozent"}
_PART = _find(rf"\b(?:{'|'.join(_PARTS)})(?=\W*$|\s(?:open|closed|please|auf|zu|offen|geschlossen|öffnen|bitte|of the way|in the|"
              r"hinten|vorne|beim|for the)\b)")
# "Fahr mich heim": the training data only has "nach Hause".
_HOME = _find(r"((?:(?:fahr|bring)e?|(?:ich|wir) (?:will|wollen|möchten?|muss|müssen))"
              r"(?: (?:mich|uns|jetzt|bitte|wieder))*) heim\b")
_IS_ENOUGH = _find(r"\s(?:reicht|genügt|is enough|is fine|would do|will do)(?:\s(?:schon|mir|auch|völlig))*\W*$")
_ONLY_THE = _find(r"^\W*(?:only|just|nur)\s+(?=(?:the|das|die|den|der)\s+\w+\W*$)")


def whole_command(said: str, music: bool) -> str:
    """The buttons of a music player as words. The model takes "Play" for the title of a song, and "Back" for a place.

    And "the light" for "only the light": the model takes this "only" for "off".
    """
    word = said.lower().strip(" .!")
    if music and _OTHER_SONG.fullmatch(word):
        return "Next song"
    said = _HOME.sub(r"\1 nach Hause", _PART.sub(lambda part: _PARTS[part[0].lower()], said))
    if names_nothing(rest := _IS_ENOUGH.sub("", said)):                     # "Halfway is enough"
        said = rest
    return _BUTTONS.get(word) or (_AFTER_MUSIC.get(word) if music else None) or _ONLY_THE.sub("", said)


def _side_by_side(said: str) -> list[str]:
    """Two short commands without "und": "Licht aus Musik an". An empty list: it is only one, or only one of them is wanted."""
    words = [] if re.search(r"\b(?:or|oder)\b", said, re.IGNORECASE) else said.split()
    halves = ((" ".join(words[:n]), " ".join(words[n:])) for n in range(len(words) - 2, 1, -1))
    return next((list(both) for both in halves if all(_SHORT.match(half) for half in both)), [])


def two_commands(said: str) -> list[str]:
    """The commands of a sentence with "und" or "and" as whole sentences. Words that are there only once count for both:

    "Mach das Licht und die Musik aus" -> "Mach das Licht aus", "Mach die Musik aus". If a part is no command, the sentence stays
    whole: "Play rock and roll", "Remind me to call Anna and close the window".
    """
    said = _PRAISE.sub("", said, count=1) if _PRAISE.match(said) else said
    said = _ME_AND.sub(lambda two: "beim Fahrer und beim Beifahrer" if two[1] else "for the driver and for the passenger", said)
    if _ALL_OFF.fullmatch(_LAST.sub("", said)):
        return _TURN_OFF_ALL
    if everything := _EVERYTHING.fullmatch(_LAST.sub("", said)):
        return _OPEN_ALL if re.search(r"\b(?:auf|öffne)|open", everything[0], re.IGNORECASE) else _CLOSE_ALL
    parts = [_FIRST.sub("", part, count=1) for part in _AND.split(_LAST.sub("", said))]
    parts = [part for part in parts if not _NO_COMMAND.fullmatch(part)]
    if len(parts) == 1 and (cut := _side_by_side(parts[0])):
        return cut
    if len(parts) < 2:
        return parts if parts and complete(parts[0]) else [said]            # "Hallo, mach das Licht an"
    if _CONDITION.match(said) or any(re.match("(?:or|oder) ", part, re.IGNORECASE) for part in parts):  # "When we arrive, ..."
        return [said]
    parts = [place_last(re.sub(r"\b(?:both|beide)\s", "", part)) for part in parts]                    # "both the light and ..."
    own, verb = [bool(_STARTS.match(part)) for part in parts], _VERB.match(parts[0])[0]
    only_things = None if verb or not all(map(_THING_ALONE.fullmatch, parts[1:])) else _ANY_VERB.fullmatch(parts[0])
    if only_things and _GET.fullmatch(only_things[1]) and any(_STATE.search(part) for part in (parts[0], parts[-1])):
        parts[0], own[0] = parts[0][len(only_things[1]):], False            # "Get the light and the radio off": "the light off"
    elif only_things:
        verb = only_things[1]
    parts = [with_noun(part, parts[0]) if starts else part for part, starts in zip(parts, own)]
    reminder = _REMINDER.search(parts[0])
    if reminder and not (all(own) and reminder[1]):
        return [said]
    if not all(own) and (_NOT.search(said) or (not verb and _find(rf"{_ASKING}\b").match(parts[0]))):
        return [said]
    if any(map(_VERB_LAST.fullmatch, parts)) and all(complete(part) or _VERB_LAST.fullmatch(part) for part in parts):
        return parts
    first, last = _END.search(parts[0]), None if own[-1] else _END.search(_TOO.sub("", parts[-1]))
    whole = []
    for number, part in enumerate(parts):
        part, new = part if own[number] else _TOO.sub("", part), part
        it = re.search(r"\b(?:it|es|ihn|sie)\b", parts[0]) if _find(_ITS_HOW).fullmatch(part) else None
        if number and not own[number]:
            new = f"{verb}{it[0]} {part}" if it else _with_place(part, whole[-1]) or verb + part
        elif number == 0 and not _HAS_THING.search(part) and _IS_PLACE.search(part) and (noun := _HAS_THING.search(parts[1])):
            new = f"{part} {noun[0]}"                                       # "Open the front and the rear windows"
        needs_end = not own[number] or (number == 0 and bool(verb))
        if needs_end and not _SAYS_HOW.search(new) and (end := last or (first if number else None)):
            new = f"{new} {end[1]}"                                         # the word that stands only once, "aus" or "off"
        asks = _TELLS.match(verb) and _INFO.match(part[len(verb):] if part.startswith(verb) else part)
        says_how = (number == 0 or _IS_PLACE.search(new)) and _find(_ITS_HOW).search(new)                   # "hinten kälter"
        names_it = it or asks or _HAS_THING.search(new) or says_how
        if not (complete(new) or only_things) or not (names_it or (new == part and all(own))):
            return [said]
        whole.append(new)
    return whole


_EXCEPT = _find(r"[\s,]+(?:except(?: for)?|apart from|other than|but not|außer|ausser|bis auf(?!\s(?:ein|\d))|aber nicht|"
                r"but(?=\s(?:the|my|mine)\b))\s+")
_NOT_THERE = _find(rf"[\s,]+(?:aber|but)\s+(?:bitte\s+)?({_PLACE_WORDS.pattern})(?:nicht|not)\W*$")
# But not "Call Dr. No" and "Spiel Nein Mann".
_MIND = _find(r"\s*(?:(?<!\bdr)[,.;–-]\s*(?:no(?:\W+wait)?|wait|sorry|actually|warte|entschuldigung|lieber|doch lieber)\b|"
              r"(?<!spiel )\b(?:nein|nee|quatsch|no wait|ähm?|uhm?|i meant?|ich meint?e|"
              r"oder (?:doch )?lieber|or rather|doch lieber)\b)"
              r"[\s,.!]*(?:doch\s|lieber\s)*")
_NO = _find(r"\b(?:no|nein|nee|wait|warte)\b")


def exception(said: str) -> tuple[str, str]:
    """"Open all windows except the driver's", "Fenster auf, aber hinten nicht": the command, and what it is not about."""
    if cut := _NOT_THERE.search(said):
        return said[:cut.start()], cut[1]
    cut = _EXCEPT.search(said)
    return (said[:cut.start()], re.sub(r"\bmine|\bmein\w*$", "my window", said[cut.end():])) if cut else (said, "")


def answer_and_command(said: str) -> tuple[str, str]:
    """An answer with a new command behind it: "22 degrees, and turn on the light". The second one is empty if there is none."""
    cut = _AND.search(said)
    alone = not cut or complete(said[:cut.start()]) or not complete(said[cut.end():])
    return (said, "") if alone else (said[:cut.start()], said[cut.end():])


def change_of_mind(said: str) -> tuple[str, str]:
    """"Set it to 22, no, 23": the command, and how the driver changes it."""
    cut = _MIND.search(said)
    first, rest = (said[:cut.start()].rstrip(" ,"), said[cut.end():]) if cut else (said, "")
    if not rest and cut and _NO.search(cut[0]):                             # "Open the window. No, wait"
        rest = cut[0].strip(" ,.;–-!")
    return (first, rest) if first and rest else (said, "")


# --- what a sentence leaves out because the driver said it before ----------------------------------------

# "Weiter" alone is about the music.
_MORE = _find(r"(?:(?:und|and|bitte|please|jetzt|now)\s)*(?!weiter$)(?:"
              r"(?:(?:noch|even|still)\s)?(?:(?:(?:a|ein)\s)?(?:bit|little|lot|bisschen|wenig)\s|etwas\s|much\s|viel\s)?"
              r"(?:more|further|mehr|weiter)(?:\s(?:auf|open))?|noch\s(?:(?:ein\s)?(?:bisschen|wenig)|etwas|(?:ein)?mal)|"
              r"nochmals?|again|once\smore|do\s(?:it|that)\sagain)(?:\s(?:bitte|please))*")
_ALSO = _find(r"(?:und|and)\s|.*\s(?:auch|too|as well|also)$")


# Only how much, without a direction. For the model "a bit" always means "a bit more", also after "Leiser".
_HOW_MUCH = _find(r"(?:(?:und|and|aber|but|bitte|please|noch|even|so|by)\s)*((?:nur|only|just)\s(?:noch\s)?)?"
                  r"(?:(?:a|ein|the)\s)?(?:(?:tiny|kleines?|klein|little|whole|ganz)\s)?"
                  r"(?:bit|little|bisschen|wenig|etwas|slightly|tick|touch|much|lots?|viel|deutlich|ordentlich|more|mehr)"
                  r"(?:\s(?:more|mehr))?(?:\s(?:bitte|please))*")
_BY = _find(r"(?:(?:und|and|bitte|please|nur|only|just)\s)*(?:by|um)\s(.+?)"
            r"(?:\s(?:grad|degrees?|prozent|percent|stufen?|levels?))?(?:\s(?:bitte|please))*")


def wants_more(said: str) -> bool:
    """Only "a bit more" or "again": the last command counts once more."""
    return bool(_MORE.fullmatch(" ".join(re.findall(r"\w+", said))))


def how_much(said: str) -> str:
    """"more" for "A bit" and "Much more", "only" for "Only a bit", and nothing for all other sentences."""
    found = _HOW_MUCH.fullmatch(" ".join(re.findall(r"\w+", said)))
    return ("only" if found[1] else "more") if found else ""


def by_how_much(text: str) -> float | None:
    """The number in "by two degrees" and "um 10 prozent"."""
    found = _BY.fullmatch(text)
    values = numbers(found[1]) if found else []
    return values[0][0] if values and values[0][1:] == (0, len(found[1].split())) else None


def _neutral(words: str) -> re.Match | None:
    """Only words that fit to every thing. For a long sentence this search would take very long, and it is never one of these."""
    return _NEUTRAL.fullmatch(words) if words.count(" ") < 12 else None


def names_nothing(said: str) -> bool:
    """Does it only have words that fit to every thing: "Close it a bit", "20 percent further"?"""
    return bool(_neutral(" ".join(re.sub(r"[^\w\s'/]", " ", said).split())))


def goes_on(said: str, before: str) -> str:
    """A part that goes on with the command before: "Turn on the light" - "And the radio" or "In the back too"."""
    whole, before = _LAST.sub("", said), _LAST.sub("", before)
    part = re.sub(r"\s(?:bitte|please)\b", "", _TOO.sub("", _FIRST.sub("", whole, count=1)))
    if complete(part) or not (_ALSO.match(whole) or _IS_PLACE.search(part)):
        return with_noun(said, before)
    parts = two_commands(f"{before} and {part}")
    return parts[1] if len(parts) == 2 else said


# Words that fit to every thing. If a sentence has only such words, it needs the thing from the command before.
_HOW_WORD = rf"(?:{_ANY_HOW}(?:\s?(?:machen|schalten|drehen|stellen))?|öffnen|schließen)"
_NEUTRAL = _find(rf"(?:(?:{_SHARED}|{_HOW_WORD}|{_COLOR}|(it|them|that|this|es|ihn|sie|das)|" + _any(
    r"""bitte please und and jetzt now dann then wieder again auch also doch mal nur only noch still even halb half halfway
        ganz weiter further back alle all beide both etwas a bit little ein einen bisschen wenig spalt crack just bloß
        in to for für um at \d+ prozent percent grad degrees stufe level max maximal maximum full fully power voll
        volle_(?:pulle|kraft) minimal minimum min already schon yet immer""") + r")(?:\s+|$))+")
_VERB_ALONE = _find(rf"((?:(?:und|and|jetzt|now|dann|then|bitte|please)\s+)*(?:(?:mach|schalt|stell|dreh)e?|turn|switch|"
                    rf"(?:open|close|shut|öffne|schließe?)$))(?=\s.*\b{_ANY_HOW}\b|$)")
_NUMBER = r"(?:(?:auf|to|at)\s+)?(?:(?:stufe|level)\s+)?\d+(?:\s+(?:prozent|percent|grad|degrees))?"
_HOW_ALONE = _find(r"(?:(?:und|and|jetzt|now|dann|then|wieder|again|doch|bitte|etwas|ganz|noch|even|mal|weiter|nur|only|just|"
                   rf"bloß|(?:(?:a|ein) )?(?:bit|little|bisschen|wenig))\s+)*(?:{_HOW_WORD}|half(?:way)?|halb|(?:einen )?spalt|"
                   r"a crack|max(?:imal|imum)?|full(?: power)?|voll(?:e (?:pulle|kraft))?|min(?:imal|imum)?|"
                   rf"(?:a|ein) (?:bit|little|bisschen|wenig)|(?:in )?{_COLOR}|({_NUMBER}))"
                   r"(?:\s+(?:again|wieder|bitte|please))*")
_YES_NO = _find(r"^(?:(?:yes|yeah|no|nope|ja|nein|ok|okay)\s)+")
_IS_SO = _find(r"\b(?:it|they|that|this|es|er|sie|das)\s(?:is|are|ist|sind)\b")        # "It is open" wants nothing
_CAN_OPEN, _HAS_LIGHT = _find(r"fenster|window|dach|roof|kofferraum|boot"), _find(r"licht|light")
_OPENS = _find(r"\b(?:(?:auf|zu)(?:machen)?|offen|open|closed?|shut|öffne\w*|schließ\w*|half\w*|halb|spalt|crack|bit|little|"
               r"bisschen|wenig|\d+)\b")
_ONLY_OPENS = _find(r"\b(?:auf$|auf wieder$|zu|(?:auf|zu)machen|offen|open|closed?|shut|öffne\w*|schließ\w*)\b")


def with_thing(said: str, thing: str, takes_number: bool = False) -> str:
    """Puts the thing from the command before into a sentence without one: "Turn it off again" -> "Turn the light off again".

    Only if all other words fit to every thing: "Make it warmer" is about the temperature, whatever the driver said before. Only
    a thing that opens can be open: after "Open the window", "Turn it up" is about the music. Only the light has a color, and
    "50" alone does not fit to the boot (takes_number).
    """
    words = " ".join(re.sub(r"[^\w\s'/]", " ", said).split())
    if thing.startswith("all"):                                             # "all windows": "Close them all"
        words = re.sub(r"\s?\b(?:alle|all)\b\s?", " ", words, flags=re.IGNORECASE).strip()
    words = _YES_NO.sub("", words)                                          # "Is the light on?" - "No, turn it on"
    found = _neutral(words)
    fits = _OPENS.search(words) if _CAN_OPEN.search(thing) else not _ONLY_OPENS.search(words)
    if not found or not fits or _IS_SO.match(words) or (re.search(_COLOR, words, re.IGNORECASE) and not _HAS_LIGHT.search(thing)):
        return said
    if found[1]:
        return re.sub(rf"\b{found[1]}\b", lambda _: thing, words, count=1)
    if (how := _HOW_ALONE.fullmatch(words)) and (takes_number or not how[1]):
        return f"{thing} {words}"
    return _VERB_ALONE.sub(lambda verb: f"{verb[1]} {thing}", words, count=1) if _VERB_ALONE.match(words) else said
