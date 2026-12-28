"""Sentences that ordinary code understands without the model: what the driver sees, and how the driver feels.

The functions of the model cover the windows, the fuel or the time, but not everything that the page shows. "Is the light on?"
fits to none of them, so the model would guess. And "It is too dark" is not a command, so the car only asks what it should do.
"""

from __future__ import annotations

import re

from car_llm.functions import BY_NAME

# Things that are on or off, or open or closed: "Is the light still on?", "Can you tell me how high the fan is?".
_THINGS = {
    "child_lock": r"kindersicherung|child (?:safety )?lock",
    "seat_heating": r"\w*sitzheizung\w*|(?:my |heated )?seats?(?: heating| heater| warmer)?s?|sitze?",
    "defrost": r"\w*scheibenheizung|defrost\w*|(?:window|windscreen|windshield) heat(?:ing|er)",
    "fan": r"lüftung|lüfter|gebläse|fans?|blower|ventilation",
    "climate": r"klima\w*|heizung|a ?c|air con\w*|climate control|heating|heater",
    "light": r"(?:innen)?licht(?:er)?|\w*beleuchtung|\w*lampen?|(?:reading )?(?:lights?|lamps?)",
    "boot": r"kofferraum|heckklappe|boot|trunk|tailgate",
}
_SMALL = (r"(?:(?:the|my|your|our|any|all|there|a|das|die|der|den|dein\w*|mein\w*|unser\w*|noch|immer|gerade|jetzt|irgendein\w*|"
          r"rear|front|passenger's|driver's|passenger|driver|cabin|inside|interior)\s)*")
_ON = (r"\b(?:an|aus|ein|auf|zu|offen|geöffnet|geschlossen|aktiv\w*|\w+schaltet|be?heizt|geheizt|läuft|brennt|"
       r"on|off|open|closed|shut|active|activated|running|heated|working)\b")
_ASKS_STATE = (r"(?:(?:is|are|ist|sind|steht|ob|if|whether)\s{small}(?:{thing})\b.*{on}|"
               r"(?:läuft|laufen|brennt|brennen|leuchte[tn])\s{small}(?:{thing})\b|"
               r"(?:hab(?:e|en)?|did|have)\s(?:ich|wir|i|we)\s(?:\w+\s)?{small}(?:{thing})\b|"
               r"(?:how|wie)\s(?:high|strong|fast|bright|hoch|stark|schnell|hell)\s"
               r"(?:(?:is|are|ist|sind|läuft|steht)\s{small}(?:{thing})|{small}(?:{thing})\s(?:is|are|ist|sind|läuft|steht))\b|"
               r"(?:(?:on|at|auf)\s)?(?:what|what's|what is|which|welche[mnrs]?|wie viel)\s{small}"
               r"(?:(?:level|speed|stufe|prozent|percent)\b.*\b(?:{thing})|(?:{thing})\s(?:level|speed))\b|"
               r"(?:what|what's|wie|worauf|auf was)(?:\s(?:is|are|ist|sind))?\s{small}(?:{thing})\s"
               r"(?:set|eingestellt|gestellt)\b|"
               r"(?:worauf|auf was)\s(?:steht|stehen)\s{small}(?:{thing})$)")
_LEFT_OPEN = (r"(?:(?:hab(?:e|en)?|did|have)\s(?:ich|wir|i|we)|wie weit|how (?:far|wide))\b.*\b(?:{thing})\b.*"
              r"\b(?:auf|offen|zu|open|closed?|shut)\b")
_CLOSED = (r"(?:is|ist|are|sind|ob|if|whether|habe? ich|did i)\s(?:\w+\s)?"
           r"(?:alles|everything|(?:the|my|das|mein) (?:car|auto|wagen))\s(?:\w+\s)?"
           r"(?:zu|geschlossen|closed|shut)$")
_WINDOWS, _DOORS, _OR = r"(?:\w*fenster|windows?)", r"(?:türe?n?|doors?)", r"\s(?:und|and|oder|or)\s(?:\w+\s)?"
_BOTH = (rf"(?:is|are|ist|sind|ob|if|whether|welche|which|hab(?:e|en)?|did)\s.*\b(?:{_WINDOWS}{_OR}{_DOORS}|"
         rf"{_DOORS}{_OR}{_WINDOWS})\b.*\b(?:auf|offen|zu|geschlossen|open|closed?|shut)\b.*")
_LOCKED = (r"(?:is|ist|are|sind|ob|if|whether|habe? ich|did i)\s.*"
           r"\b(?:abgeschlossen|verschlossen|verriegelt|zugesperrt|locked?)\b.*")
_ALARMS = (r"(?:wann|um wie ?viel uhr|when|(?:at )?what time)\s.*\b(?:weckst|wecken|wecker|wake|alarm)\b.*")

_MUSIC = r"(?:musik|radio|music|podcast|lied|song|hörbuch|audiobook)"
_NOW = r"(?:\s(?:da|das|this|it|gerade|jetzt|denn|noch|still|right|now|currently|im radio|on the radio))*$"
_MEDIA = "|".join((
    # "Is the music still playing?"
    rf"(?:is|are|ist|sind|läuft|spielt|ob|if|whether)\s{_SMALL}{_MUSIC}(?:\s(?:still|noch|gerade))*"
    rf"(?:\s(?:playing|läuft|an|aus|on|off))?{_NOW}",
    # "What am I listening to?", "Wer singt gerade?"
    rf"(?:is there |is )?(?:was|what|what's|anything|wer|who|who's)(?:\sis|\sare|\sam|\swird|\sgerade|\syou|\swe|\si)*\s"
    rf"(?:läuft|spielt|spielst du|höre ich|hören wir|playing|listening to|gespielt|singing|singt)(?:\s{_MUSIC})?{_NOW}",
    rf"läuft (?:gerade )?(?:etwas|was){_NOW}",
    # "What is the name of this song?", "Welcher Sender ist das?"
    rf"(?:what|what's|which|wie|welche[rs]?)\s"
    rf"(?:(?:is|are|we|heißt|the|name|of|this|current|das|dieses|der|artist|sings|singt|künstler)\s)*"
    rf"(?:{_MUSIC}|sender|station)(?:\s(?:is|ist|läuft|playing|called))*{_NOW}"))
_VOLUME = (r"(?:how loud|wie laut)\b|(?:what|what's|at what|which|wie hoch|auf\b.*)\b.*\b(?:volume|lautstärke)\b|"
           r"(?:is|ist|ob|if|whether)\b.*\b(?:muted|stumm|maximum)$|(?:is the sound|ist der ton) (?:on|off|an|aus)$")
_NAVIGATION = (r"(?:wohin|wo)\b.*\b(?:fahren wir|fahre ich|geht es|geht's|navigi\w*|bringst|führt)\b|"
               r"where (?:are|am) (?:we|i|you) (?:going|driving|headed|heading|taking)\b|where is the navigation\b|"
               r"(?:was|what|what's|welches|which|is|ist|läuft)\s(?:(?:is|ist)\s)?"
               r"(?:a |the |our |my |das |ein |die |unser |mein |there a )?(?:ziel|destination|navi\w*|route)"
               r"(?:\s(?:ist|is|an|aus|on|off|set|active|aktiv|eingestellt|running))*$")
_PHONE = (r"wen (?:rufst du|rufe ich) (?:gerade )?an$|we[nr] (?:hast du|habe ich|wird) (?:gerade |zuletzt )?angerufen$|"
          r"mit wem telefonier\w*|who (?:are you|am i|did you|is being) (?:call|calling|called)$|"
          r"(?:is|ist|läuft)\b.*\b(?:call|anruf|telefonat)(?:\s(?:aktiv|active|running))?$")
# The navigation only knows the destination: there is no map in this demo.
_ARRIVAL = re.compile(
    r"wann (?:(?:sind|kommen|erreichen) wir|(?:bin|komme|erreiche) ich)\b.*|sind wir (?:(?:bald|schon|gleich|endlich)\s)*da|"
    r"wie lange (?:(?:brauchen|fahren) wir|(?:brauche|fahre) ich|dauert (?:es|das|die (?:fahrt|reise)))\b.*|"
    r"wie weit (?:ist es\b.*|ist .+ (?:weg|entfernt))|wann ist (?:die|unsere) ankunft|"
    r"(?:when|what time) (?:do|will|are|am) (?:we|i) (?:be there|there|be (?:in|at) .+|arrive|get (?:there|to)|reach)\b.*|"
    r"are we (?:(?:almost|nearly|already)\s)?there(?: yet)?|"
    r"how long (?:(?:does|will) it (?:still )?take|(?:until|till) we|is (?:the|our) (?:drive|trip|ride|journey))\b.*|"
    r"how far (?:is it\b.*|is .+ (?:away|from here)|away is .+|are we from .+)|"
    r"(?:what's|what is) (?:the|our|my) (?:eta|arrival time)")
_INSIDE = (r"(?:what|what's|wie|how|welche)\s(?:(?:is|ist|hoch|high|the|die|current|aktuelle)\s)*temperature?"
           r"(?:\s(?:is it|ist es|haben wir|do we have|set to|eingestellt|now|right now|jetzt|gerade))*$|"
           r"(?:what|what's|wie|how|welche|was|ist|is|auf wie viel|which)\b.*"
           r"(?:innentemperatur|(?:inside|interior|cabin) temperature|"
           r"\b(?:temperature?|grad|degrees|heizung)\b.*\b(?:eingestellt|set)\b|\bgrad steht die temperatur|"
           r"\b(?:warm|kalt|kühl|heiß|hot|cold|cool|temperature?|grad|degrees)\b.*"
           r"\b(?:hier|innen|drin\w*|hinten|beim (?:bei)?fahrer|im (?:auto|wagen)|"
           r"in here|inside|in the (?:car|back|front)|passenger|driver)\b)")

_QUESTIONS = tuple((topic, re.compile(pattern)) for topic, pattern in (
    *((topic, _ASKS_STATE.format(small=_SMALL, thing=thing, on=_ON)) for topic, thing in _THINGS.items()),
    ("locked", _LOCKED), ("closed", _CLOSED), ("closed", _BOTH),
    ("windows", _LEFT_OPEN.format(thing=r"fenster|schiebedach|windows?|sunroof")),
    ("doors", _LEFT_OPEN.format(thing=r"türe?n?|doors?")),
    ("light", r"(?:in\s)?(?:what|which|welche[rs]?)\s(?:colou?r|farbe)\b.*(?:licht|lights?|beleuchtung)\b"),
    ("volume", _VOLUME), ("media", _MEDIA), ("navigation", _NAVIGATION), ("phone", _PHONE), ("inside_temperature", _INSIDE),
))
_BEFORE = re.compile(
    r"^(?:(?:und|and|hey|hallo|hello|car|auto|du|also|so|well|now|ok|okay|bitte|please|mal|weißt du|do you know|check|tell me|"
    r"(?:can|could) you (?:please )?(?:tell me|check)|(?:kannst|könntest) du (?:mir )?(?:bitte )?(?:sagen|nachsehen|schauen)|"
    r"sag(?: mir)?|schau(?: nach)?)\s+)*")
# The car knows only itself and only the present: not the light at home, and not how to do something.
_OTHER = re.compile(
    r"\b(?:kann\w*|soll\w*|can|could|should|would|will|wird(?! angerufen| gerade| gespielt)|about|do i|draußen|outside|wetter|"
    r"weather|morgen|tomorrow|gestern|yesterday|verkehr|traffic|wohnzimmer|küche|haus|zu ?hause|daheim|house|room|kitchen|home|"
    r"kino|cinema|tv|fernsehen)\b")


def asked_about(text: str) -> str | None:
    """What a question wants to know if it is about something on the page.

    The model has no function for most of it. For the temperature inside it has one, but it often takes it for the weather.
    """
    question = _BEFORE.sub("", text)
    if _ARRIVAL.fullmatch(question):
        return "arrival"
    if re.fullmatch(_ALARMS, question):
        return "alarms"
    if _OTHER.search(question):
        return None
    return next((topic for topic, pattern in _QUESTIONS if pattern.match(question)), None)


# --- what the car should end ----------------------------------------------------------------------------

_POLITELY = r"(?:(?:bitte|please|(?:can|could) you|(?:kannst|könntest) du|ok|okay|jetzt|now|und|and)\s)*"
_CALL = r"(?:(?:den|das|the|this|that|my|mein\w*)\s)?(?:phone call|call|anruf|telefonat|gespräch)"
_ROUTE = (r"(?:(?:die|das|den|the|this|my|our|mein\w*|unser\w*)\s)?"
          r"(?:navigation|navi|gps|route(?: guidance)?|routenführung|zielführung|ziel|destination|directions)")
_ENDS = {what: re.compile(rf"{_POLITELY}(?:{pattern})(?:\s(?:bitte|please|now|jetzt|again|wieder))*") for what, pattern in {
    "call": rf"hang up(?: (?:the phone|on \w+))?|(?:end|stop|cancel|finish|drop) {_CALL}|stop calling(?: \w+)*|"
            rf"leg\w* (?:(?!nicht\b)\w+ )?auf|auflegen|(?:beende?|stopp?e?) {_CALL}|brich {_CALL} ab|"
            rf"{_CALL} (?:beenden|abbrechen|stoppen)",
    "destination": rf"(?:stop|end|cancel|quit|finish|abort|clear|delete|(?:turn|switch) off) {_ROUTE}|stop navigating|"
                   rf"(?:turn|switch) {_ROUTE} off|(?:beende?|stopp?e?|lösche?) {_ROUTE}|"
                   rf"(?:brich|schalte?|mache?) {_ROUTE} (?:ab|aus)|"
                   rf"{_ROUTE} (?:off|stop|aus|stopp|beenden|stoppen|abbrechen|löschen|ausschalten|ausmachen)"}.items()}
JUST_STARTED = {"call_contact": "call", "navigate": "destination"}


def ends(text: str, done: str | None) -> str | None:
    """"Hang up" is about the call and "Navigation aus" about the destination. "Stop" is about what has just been started."""
    if text in ("stop", "stopp", "halt", "cancel", "cancel that", "abbrechen", "abbruch"):
        return JUST_STARTED.get(done)
    return next((what for what, pattern in _ENDS.items() if pattern.fullmatch(text)), None)


# --- how the driver feels -------------------------------------------------------------------------------

_MUCH = (r"(?:(?:es|mir|hier|hier drin|im auto|so|sehr|viel|echt|ganz|richtig|langsam|etwas|ein bisschen|ein wenig|zu|auch|schon|"
         r"immer noch|noch|jetzt|very|really|way|much|a bit|a little|getting|too|also|still|now)\s)*")
# "Mir ist", "It is" and so on. Without such a beginning it needs a "too": "Zu laut", but "Laut" means "louder".
_PERSON = (r"(?:(?:meine[rmn]|unsere[rmn]|de[rmn]) (?!auto|wagen)\w+|hinten|(?:da|hier) hinten|"
           r"(?:my|our|the) (?:wife|husband|girlfriend|boyfriend|friend|partner|mother|father|mum|mom|dad|grandma|grandpa|"
           r"son|daughter|kids?|child|children|baby|dog|passengers?|driver)|(?:he|she)(?:'s)?|they(?:'re)?)")
_IS = (r"(?:(?:oh|puh|brr|sorry|aber|but)\s)?(?:(?:(?:mir|hier|jetzt|langsam) (?:ist|wird)(?: es)?|(?:das )?ist mir|"
       r"(?:is|ist) (?:it|es|das|that)(?=(?:\shier|\sin here)?\s(?:zu|too)\b)|"
       rf"{_PERSON} (?:ist|sind|wird|is|are|feels?)(?: es| ihm| ihr)?|(?:he's|she's|they're)|"
       r"(?:es|das|die musik|das radio|das licht|mein (?:sitz|rücken|hintern)|meine (?:füße|hände|beine)) (?:ist|sind|wird)|"
       r"du bist|you're|i'm|i am|it's|it is|its|that's|that is|"
       rf"(?:the music|the radio|the light|my (?:seat|back|feet|hands|legs)) (?:is|are))\s{_MUCH}|{_MUCH}(?:zu|too)\s|"
       # "Nicht so laut", "Make it not so bright", "halb so laut": it is too loud
       r"(?:(?:bitte|please|aber|but|jetzt|now|mach\w*|make|es|it|das|die|the|musik|music|radio|licht|light|muss|doch|i|do|does|"
       r"ich (?:brauche|will))\s)*(?:(?:nicht|not|don't|doesn't)\s(?:(?:ganz|mehr|quite|have|need|want|to|be|it|the \w+)\s)*"
       r"(?:so|zu|that|as|too)|(?:nur\s)?(?:halb|half)\s(?:so|as))\s)")
# "Weniger kalt" is "zu kalt". The model takes it for "colder".
_LESS = (r"(?:(?:bitte|please|mach\w*|make|es|it|etwas|ein bisschen|a bit|a little)\s)*(?:weniger|less)\s"
         r"(?=(?:kalt|kühl|warm|heiß|cold|chilly|hot|leise|quiet|dunkel|dark)\b)")
# "Ganz schön warm hier", "A bit loud", "Boah ist das heiß": a complaint as well. But "Leise" and "Quiet" alone are wishes.
_OH = (r"(?:(?:oh|ach|wow|whoa|puh|uff|brr+|boah|hm+|uh|äh|mann?|okay|ok|also|aber|but|and|und|jetzt|now|noch|still|immer noch|"
       r"schon wieder|das|es|it's|that's)\s)*")
_QUITE = (r"(?:ganz schön|ziemlich|recht|(?:ein )?bisschen|ein wenig|etwas|(?:a )?bit|a little|pretty|quite|kinda|kind of|"
          r"rather)")
_VERY = r"(?:so|sehr|echt|richtig|mega|super|voll|total|viel|really|very|hier|hier drin|es ist|it is)"
_SHORT = (rf"{_OH}(?!(?:{_VERY}\s)*(?:leise|quiet)$)(?:(?:{_QUITE}|{_VERY})\s)*(?!.*\s(?:bitte|please)\b)|"
          rf"(?:boah|puh|uff|wow|mann?|gott|oh)\s(?:ist|is)\s(?:(?:das|es|mir|it|that|hier|aber)\s)*{_MUCH}")
_HERE = (r"(?:\s(?:hier|hier drin\w*|im auto|mir|geworden|jetzt|gerade|hinten|in here|in the car|for me|now|here|right now|too|"
         r"(?:ist|is) (?:es|it|das|that)|sein|"
         r"as well|bitte|please|(?:in|on) the back(?: seats?)?|beim (?:bei)?fahrer|for (?:the|my) \w+))*")
_FOGGY = (r"(?:(?:die|meine|the|my)\s)?(?:\w*scheiben?|fenster|windscreen|windshield|rear window|windows?) (?:ist|sind|is|are)"
          r"(?:\s(?:ganz|total|wieder|all|completely|again))*\s"
          r"(?:beschlagen|vereist|zugefroren|foggy|fogged up|misty|icy|frozen|steamed up)")
_SONG = r"(?:(?:das|dieses?|die|der|dieser|this|the|that)\s)?(?:lied|song|musik|music|track|titel|radio)"
_NOT_NICE = (rf"(?:ich hasse|i hate|i (?:don't|do not|can't|cannot) (?:really )?(?:like|stand)) {_SONG}|"
             rf"ich mag {_SONG} (?:\w+ )?nicht(?: mehr)?|{_SONG} (?:mag ich|gefällt mir) (?:\w+ )?nicht(?: mehr)?|"
             rf"{_SONG} (?:nervt|sucks|annoys me|(?:is|ist) (?:so |really |echt |total )?"
             r"(?:blöd|doof|schlecht|schlimm|nervig|schrecklich|furchtbar|langweilig|bad|awful|terrible|horrible|annoying|boring))")
# "Frische Luft bitte": the model takes it for less air.
_AIR = (r"(?:(?:ich|i|bitte|please|can i|could i|kann ich|gib mir|give me|let in|lass|brauche|will|möchte|hätte|gerne?|need|want|"
        r"i'd like|would like|have|get|mal|etwas|ein bisschen|some|a bit of|a little)\s)*(?:{})\s(?:luft|air)"
        r"(?:\s(?:rein|in|haben|bitte|please))*")
_FAN = (r"(?:die |the |das |der )?(?:lüftung|gebläse|lüfter|klimaanlage|fan|blower|ventilation|ac|a c|air conditioning) "
        r"(?:ist|is)(?: (?:mir|viel|etwas|ein bisschen|much|way|a bit|a little))*")
_FEELINGS = (                                   # words with "It is ..." in front, words without, and what could help
    (r"(?!)", _NOT_NICE, "media_control", {"action": "next"}),
    (r"(?!)", rf"{_FAN} (?:zu|too) (?:stark|hoch|laut|kalt|schnell|strong|high|loud|cold|fast|much)", "set_fan",
     {"change": "down"}),
    (r"(?!)", rf"{_FAN} (?:zu|too) (?:schwach|niedrig|weak|low|slow)", "set_fan", {"change": "up"}),
    (r"kalt|kühl|eiskalt|cold|chilly|freezing", rf"ich friere|i freeze|{_AIR.format('warme?|warm|hot')}", "set_temperature",
     {"change": "up"}),
    (r"warm|heiß|hot|boiling|sweating", rf"ich schwitze|{_AIR.format('kühle?|kalte?|cool|cold')}", "set_temperature",
     {"change": "down"}),
    (r"dunkel|dark", r"ich sehe nichts|i can't see (?:anything|a thing)", "set_cabin_light", {"change": "on"}),
    (r"hell|bright", r"das licht blendet(?: mich)?", "set_cabin_light", {"change": "down"}),
    (r"laut|loud|noisy", r"ruhe", "set_volume", {"change": "down"}),
    (r"leise|quiet", r"ich höre (?:nichts|die musik nicht)|i can't hear (?:anything|the music|it)", "set_volume",
     {"change": "up"}),
    (r"langweilig|boring|bored", r"ich langweile mich|ich habe langeweile", "play_media", {"kind": "music"}),
    (r"beschlagen|vereist|icy|foggy", _FOGGY, "defrost", {"change": "on"}),
    (r"stickig|stuffy|smelly",
     r"hier (?:stinkt|riecht) es(?: \w+)?|hier ist (?:so )?schlechte luft|ich brauche luft|"
     rf"it (?:smells|stinks)(?: bad)?|i need (?:some )?air|{_AIR.format('frische?|fresh')}", "set_window", {"change": "open"}),
)
_FEELS = tuple((re.compile(f"(?:(?:{_IS}|{_LESS}|{_SHORT})(?:{words})|{alone}){_HERE}"), function, args)
               for words, alone, function, args in _FEELINGS)
# "Not warm enough" is too cold, but "Warm enough" and "Nice and warm" are no complaints.
_OPPOSITE = {"warm": "kalt", "hot": "cold", "kühl": "warm", "kalt": "warm", "cool": "hot", "cold": "hot", "laut": "leise",
             "loud": "quiet", "leise": "laut", "quiet": "loud", "hell": "dunkel", "bright": "dark", "dunkel": "hell",
             "dark": "bright"}
_ENOUGH = rf"(?P<word>{'|'.join(_OPPOSITE)}) (?:genug|enough)"
_NOT_ENOUGH = re.compile(rf"(?:[\w']+ )*?(?:nicht|not|isn't)(?: \w+)?? {_ENOUGH}{_HERE}")
_NICE = re.compile(rf"(?!(?:is|ist)\s){_OH}(?:(?:is|ist|it|es|das|that|this|hier|so|already|schon|really|sehr|perfectly)\s)*"
                   rf"(?:(?:schön|angenehm|nice(?: and)?) (?:{'|'.join(_OPPOSITE)})|{_ENOUGH}){_HERE}")
_WHERE = (("rear", re.compile(r"\b(?:hinten|(?<!my )back|kind\w*|sohn|tochter|baby|hund|kids?|child\w*|son|daughter|dog)\b")),
          ("driver", re.compile(r"\b(?:driver|fahrer)\b")), ("passenger", re.compile(rf"\b{_PERSON}\b|beifahrer")))


def feels(text: str) -> tuple[str, dict] | None:
    """What could help a driver who says "I am cold" or "Zu laut": a function call, for a question of the car.

    "My wife is cold" is probably about the passenger, and the children sit in the back. The car asks, so it can be wrong.
    """
    if found := _NOT_ENOUGH.fullmatch(text):
        text = f"zu {_OPPOSITE[found['word']]}"
    function, args = next(((function, args) for pattern, function, args in _FEELS if pattern.fullmatch(text)), (None, {}))
    if not function:
        return None
    zone = next((zone for zone, pattern in _WHERE if pattern.search(text)), None) if BY_NAME[function].arg("zone") else None
    return function, {**args, **({"zone": zone} if zone and zone in BY_NAME[function].arg("zone").choices else {})}


def fine(text: str) -> bool:
    """"That's loud enough", "Nice and warm in here": the driver likes it as it is."""
    return bool(_NICE.fullmatch(text))
