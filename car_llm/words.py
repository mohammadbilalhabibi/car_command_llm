"""What people say around a command: yes and no, greetings, German or English. Only word lists, the model is not asked."""

from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path
from typing import TypeVar

T = TypeVar("T")
DATA = Path(__file__).parent / "data"


def _forms(text: str) -> tuple[str, ...]:
    """The forms of a list like "ja, na klar, auf jeden fall"."""
    return tuple(form.strip() for form in text.split(","))


# A short answer is a chain of these forms: "Ja, bitte" - "No, thank you" - "Okay, never mind".
YES = {
    "de": _forms("""ja, jo, jap, jupp, jawohl, jawoll, doch, klar, na klar, klar doch, natürlich, selbstverständlich, logo,
                    sicher, genau, richtig, geht klar, stimmt, gern, gerne, bitte, unbedingt, auf jeden fall, einverstanden,
                    in ordnung,
                    alles klar, passt, gut, na gut, super, perfekt, das wäre nett, das wäre gut, das wäre super, von mir aus,
                    warum nicht, los, leg los, mach das, mach es, mach's, mach mal, mach ruhig, mach, tu das, joa, jep, jaa,
                    j, okidoki, cool, darfst du"""),
    "en": _forms("""yes, yeah, yep, yup, sure, sure thing, of course, certainly, absolutely, definitely, right, that's right,
                    that's correct, correct, affirmative, exactly, please, please do, do it, do that, i do, fine, alright, great,
                    perfect, sounds good, that would be nice, that would be great, why not, go on, go ahead, go for it,
                    you got it, that's fine, that's okay, that's good, y, ye, yea, yess, k, okey, good, cool, you may, you can,
                    yes you may, yes you can"""),
    "both": ("ok", "okay")}
NO = {
    "de": _forms("""nein, nee, nö, ne, nicht, doch nicht, lieber doch nicht, lieber nicht, bloß nicht, besser nicht,
                    eigentlich nicht, oder nicht, oder doch nicht, oder lieber nicht,
                    auf keinen fall, niemals, noch nicht, jetzt nicht, nicht jetzt, später, falsch, das war falsch,
                    das ist falsch, das stimmt nicht, das meinte ich nicht, das habe ich nicht gesagt, abbrechen,
                    abbruch, vergiss es, egal, lass es, lass das, lass mal, schon gut, alles gut, nicht nötig, nichts, niemand,
                    niemanden, warte, warte kurz, warte mal kurz, moment, moment mal, einen moment, keine ahnung,
                    weiß ich nicht, weiß ich noch nicht, ich weiß nicht, ich weiß es nicht, ich weiß es noch nicht,
                    genug, das reicht, reicht, neee, nej, n, passt schon, passt so, ist gut so, ist schon gut"""),
    "en": _forms("""no, nope, nah, not, no way, not really, not now, not yet, later, maybe later, don't, do not, don't do that,
                    actually no, actually not, better not, rather not, i'd rather not, or not, or rather not,
                    wrong, that's wrong, that was wrong, that's not what i said, that's not what i meant, cancel, never,
                    never mind, nevermind, forget it, leave it, no need, nothing, nobody, wait, hold on, hang on,
                    wait a second, just a second, one second, a moment, one moment, negative, no idea, i don't know,
                    i don't know yet, i don't want that, i changed my mind, enough, that's enough, n, noo, i'm good, all good,
                    it's fine, it's okay""")}
STOP = ("stop", "stopp", "halt")                # a no as well, but not if the car has asked about the music
# A yes if the car asks what to delete, and a yes if it asks what to write down.
DELETE_IT = ("yes cancel", "yeah cancel", "ok cancel", "okay cancel", "cancel it", "cancel that", "cancel them", "cancel the")
WRITE_IT = _forms("""put it in, put that in, put it down, put it there, write it down, enter it, save it, note it,
                     trag es ein, trag das ein, trag ihn ein, schreib es auf, schreib das auf, schreib es rein, notier es,
                     notier das, notiere es, speicher es, speicher das""")
AROUND = _forms("""the, die, der, den, danke, danke schön, danke dir, vielen dank, thanks, thank you, thank you very much,
                   thanks a lot, es, ihn, sie, das, dann, aber, mal, jetzt, gleich, sofort, sehr, oh, ach, na, so, sorry, it, him,
                   her, them, that, there, dahin, dorthin, now, then, right now, but, well, very, i want, i want that""")
# The last step back. The car remembers how it was before.
UNDO = re.compile(r"(?:(?:bitte|please|can you|could you|kannst du|ok|okay|oh|ach|no|nein)\s)*(?:"
                  r"undo(?: (?:it|that|this|everything|all(?: of it)?|the last (?:one|step|command|change)))?|"
                  r"(?:change|put|set|take) (?:it|that) back|"
                  r"(?:mache? )?(?:(?:das|es|alles) )?(?:bitte |wieder )*rückgängig(?: machen)?|(?:wieder )?wie (?:es )?vorher|"
                  r"(?:das|es) (?:wieder )?zurücksetzen|like before|as (?:it was )?before)(?: (?:bitte|please|again|wieder))*")
EVERYTHING = re.compile(r"\b(?:alles|everything|all)\b")                    # back to the first step
# "Say that again", "Wie bitte?": the last reply once more. "Repeat that" can also be about the music.
SAY_AGAIN = re.compile(r"(?:(?:sorry|entschuldigung|bitte|please|(?:can|could) you|kannst du)\s)*(?:"
                       r"say (?:that|it) again|what did you (?:just )?say|sag (?:das|es) (?:bitte )?noch ?(?:ein)?mal|"
                       r"was hast du (?:gerade )?gesagt|(?:wie|was) bitte|pardon|excuse me|what|was|hä|huh|"
                       r"(repeat (?:that|it)|wiederhole? (?:das|es)))(?: (?:bitte|please))*")
# The same for what the car has just done. Otherwise "Cancel that" is about the calendar.
CANCEL = re.compile(r"(?:(?:bitte|please|can you|could you|kannst du|ok|okay|oh|ach)\s)*(?:"
                    r"(?:cancel|scrap|delete|remove) (?:it|that|this)|(?:lösche?|storniere?|streiche?) (?:das|es|ihn))"
                    r"(?: (?:bitte|please|again|wieder))*")
# Words of a question that say nothing about what the car should do.
NO_CONTENT = set("""soll ich shall i the das die den der dem ein eine einen a an in im on am at um zu to for für beim bei du mir
                    dir you""".split())
AGREES = _forms("ja, jo, jap, joa, jep, klar, na klar, natürlich, genau, yes, yeah, yea, yep, yup, sure, of course, absolutely, "
                "ok, okay")
REFUSES = _forms("nein, nee, nö, ne, no, nope, nah")
POLITE = _forms("bitte, gern, gerne, danke, sorry, please, thanks, thank you")

# "Shall I turn it down?" - "Yes, a bit", and "Shall I open it?" - "Yes, all the way".
HOW_MUCH = ("a ein bit little tiny bisschen wenig etwas slightly much lot lots viel deutlich ordentlich more mehr noch even "
            "only just nur by")
ALL_THE_WAY = "all the way completely fully entirely ganz komplett vollständig"

HELLO = ("Hallo! Was soll ich machen?", "Hello! What can I do for you?")
FINE = ("Gut, danke! Was soll ich machen?", "I am fine, thanks! What can I do for you?")
WELCOME = ("Gern geschehen.", "You are welcome.")
LANGUAGES = ("Ich verstehe Deutsch und Englisch.", "I understand German and English.")
GOODBYE = ("Bis bald!", "See you soon!")
ENOUGH = ("Okay, dann lasse ich es so.", "Okay, I'll leave it like that.")
WHO = ("Ich bin ein kleines Sprachmodell für Befehle im Auto und laufe nur auf diesem Computer.",
       "I am a small language model for commands in a car, and I only run on this computer.")
SORRY = ("Entschuldigung. Was soll ich stattdessen machen?", "Sorry. What should I do instead?")
GLAD = ("Schön. Was noch?", "Good. Anything else?")                         # "Gut" after the car has done something
REAL = ("Nein, das Auto ist nur simuliert. Es gibt nur dieses Bild davon.",
        "No, the car is only simulated. This picture is all there is.")
NO_WORDS = ("Ich sehe hier keine Wörter.", "I cannot read any words in this.")
NOT_ASKED = ("Ich habe gerade nichts gefragt. Was soll ich machen?", "I did not ask anything. What can I do for you?")
SMALL_TALK = (                                  # German and English sentences, and what the car says
    (_forms("""hallo, hallo auto, guten tag, guten morgen, guten abend, moin, servus, hi, hey, bist du da, hörst du mich,
               kannst du mich hören, ist da jemand, test"""),
     _forms("""hello, hello there, hi there, good morning, good evening, hi, hey, are you there, can you hear me,
               is anyone there, is anybody there, test"""), HELLO),
    (_forms("wie geht es dir, wie geht es dir heute, wie geht es ihnen, wie geht's, wie geht's dir, was geht"),
     _forms("how are you, how are you today, how are you doing, what's up"), FINE),
    (_forms("""danke, danke schön, dankeschön, danke dir, vielen dank, super, perfekt, sehr gut, das war's, gut gemacht,
               toll, klasse, prima, nett, sehr nett, das ist nett"""),
     _forms("""thanks, thank you, thank you very much, thank you so much, thanks a lot, thx, great, perfect, very good,
               that's all, well done, good job, awesome, nice, very nice"""), WELCOME),
    (_forms("ist das ein echtes auto, bist du ein echtes auto, ist das auto echt, ist das echt, ist das real"),
     _forms("is this a real car, are you a real car, is the car real, is this real, is it a real car, is it real"), REAL),
    (_forms("""genug, das reicht, reicht, reicht schon, das reicht schon, es reicht, das genügt, so ist es gut, so ist gut,
               ist gut so, das ist gut so, passt schon, das passt schon, passt so, das passt so, so passt es, alles gut,
               schon gut, besser, viel besser, schon besser, so ist es besser"""),
     _forms("""enough, that's enough, that's fine, it's fine, that's good, it's good, that's okay, it's okay, i'm good, all good,
               it's all good, that will do, better, much better, that's better"""), ENOUGH),
    (_forms("tschüss, auf wiedersehen, bis bald, bis später, gute nacht"),
     _forms("bye, goodbye, see you, see you later, good night"), GOODBYE),
    (_forms("""hilfe, ich brauche hilfe, kannst du mir helfen, wer bist du, was bist du, wie heißt du, was kannst du,
               was kannst du alles, was kannst du denn, was kannst du denn alles, was kannst du machen,
               was kannst du für mich tun, was kann ich sagen, was kann ich fragen, was kann ich dich fragen,
               was kann ich machen, wie funktioniert das, welche befehle gibt es, welche befehle kennst du,
               welche funktionen hast du, erzähl mir was über dich, erzähl mir etwas über dich, wie alt bist du,
               bist du ein roboter, bist du eine ki, bist du ein mensch, bist du echt, lebst du,
               welches modell bist du, was für ein modell bist du, was du kannst, zeig mir was du kannst, sag mir was du kannst,
               wer hat dich gemacht, wer hat dich gebaut, wer hat dich programmiert"""),
     _forms("""help, i need help, can you help me, who are you, what are you, what's your name, what is your name,
               what can you do, what can you do for me, what else can you do, what can i say, what can i ask,
               what can i ask you, what can i do, what can i do here, how does this work, what commands are there,
               what commands do you know, what functions do you have, tell me about yourself,
               tell me something about yourself, how old are you, are you a robot, are you an ai,
               are you human, are you a human, are you real, are you alive, who made you, who built you,
               who programmed you, what model are you, which model are you, what kind of model are you, what are your features,
               what features do you have, what are your functions, show me what you can do, tell me what you can do"""), WHO),
    (_forms("""welche sprachen sprichst du, welche sprachen kannst du, welche sprachen verstehst du, sprichst du deutsch,
               sprichst du englisch, sprichst du auch englisch, verstehst du deutsch, verstehst du englisch, kannst du deutsch,
               kannst du englisch"""),
     _forms("""which languages do you speak, what languages do you speak, which languages do you understand,
               what languages do you understand, do you speak german, do you speak english, can you speak german,
               can you speak english, do you understand german, do you understand english"""), LANGUAGES),
    ((*YES["de"], *YES["both"], *NO["de"]), (*YES["en"], *YES["both"], *NO["en"]), NOT_ASKED),    # the car had no question
    (("auto", "liebes auto"), ("car", "dear car"), None),                                         # "Hello car, how are you?"
)
TALK = {form: replies for german, english, replies in reversed(SMALL_TALK) for form in (*german, *english)}

# Values in the training patterns that are names: they say nothing about the language of the sentence.
_NAMES = ("city", "street", "goal", "who", "person", "poi", "road")
# Words of the functions that have no patterns, because their training sentences come from MASSIVE.
_MORE = ("wetter verkehr stau kalender termin termine wecker uhrzeit datum musik lied stopp sei leise laut dunkel kalt heiß "
         "ziemlich",
         "weather traffic calendar appointment appointments time date music quiet loud bright dark cold hot pretty quite")
# Words that both languages have, even if the training patterns have them only in one of them.
_BOTH = set("oh stop also alarm still pop cool fast massage hat war man hell her not".split())


def _vocabulary() -> tuple[set[str], set[str]]:
    """The words of the German and of the English training patterns that the other language does not have."""
    words = []
    for number, language in enumerate(("de", "en")):
        lines, group = [_MORE[number], *(form for talk in SMALL_TALK for form in talk[number])], ""
        for line in (DATA / f"grammar_{language}.txt").read_text(encoding="utf-8").lower().splitlines():
            if line[:1] in (":", "="):
                group = line.split()[-1]
            elif line[:1] != "#" and group not in _NAMES:
                lines.append(re.sub(r"\{.*?\}", " ", line.split(">")[0]))
        words.append(set(re.findall(r"[^\W\d_]+", " ".join(lines))) - _BOTH)
    return words[0] - words[1], words[1] - words[0]


GERMAN, ENGLISH = _vocabulary()
_UMLAUTS = {"ae": "ä", "oe": "ö", "ue": "ü", "Ae": "Ä", "Oe": "Ö", "Ue": "Ü"}
_WITH_UMLAUTS = set("heiß führe führ für über müde grün weiß schließ schließen größer stärker schwächer".split())


def spoken(sentence: str, before: str, answer: bool = False) -> str:
    """The language of a sentence, "de" or "en": the first word decides, then all words, then an umlaut.

    "Anna" fits to both, then it stays what it was before. The answer to a question can be a name like "Müller".
    """
    words = re.findall(r"[^\W\d_]+", sentence.lower())
    known = [(word in GERMAN) - (word in ENGLISH) for word in words]
    looks_german = bool(re.search("[äöüß]", sentence.lower())) or words[-1:] == ["an"]
    score = sum(known[:1]) or sum(known) or (looks_german and not answer)
    return "de" if score > 0 else "en" if score < 0 else before


# "Turn on the light, if you don't mind": this "if" is no condition.
_IF_YOU_LIKE = re.compile(
    r"[\s,]*\b(?:(?:wenn|falls)(?:'?s| es| das)?(?: für dich| für sie| dir| euch| ihnen)?(?: das| es)? "
    r"(?:geht|möglich(?: ist)?|nichts ausmacht|(?:recht|ok|okay|in ordnung) ist)|"
    r"(?:wenn|falls) (?:du|sie|ihr) (?:kannst|können|magst|möchtest|willst|wollen|"
    r"so (?:nett|lieb|gut) (?:bist|wärst|sind|wären))|"
    r"if (?:possible|(?:it|that)(?:'s| is) (?:ok|okay|alright|all right|fine|possible)(?: with you)?|"
    r"you (?:can|could|would|like|want|please|(?:don'?t|do not|wouldn'?t) mind)))(?=\s*(?:[,.!?]|$|(?:bitte|please)\b))[,\s]*",
    re.IGNORECASE)

# "Thats loud", "im cold": many people leave the apostrophe out. But "im Auto" is German.
_SHORT_FORMS = {form.replace("'", ""): form for form in (
    "that's it's what's how's where's who's let's there's don't doesn't didn't isn't aren't wasn't haven't hasn't can't won't "
    "shouldn't couldn't wouldn't you're they're i've i'm").split()}
_NO_APOSTROPHE = re.compile(rf"\b(?:{'|'.join(set(_SHORT_FORMS) - {'im'})}|im(?=\s(?:so|very|really|too|still|getting|not|a|"
                            r"cold|hot|warm|freezing|bored|boiling|sweating|chilly|tired|done|fine|good)\b))\b", re.IGNORECASE)
_DRIVERS = re.compile(r"\b(driver|passenger)s(?=\s(?:and the passenger|(?:rear |front )?(?:window|seat|side|door)))")
# "Put the fan on min", but not "in 5 min".
_MIN = re.compile(r"\b(?!(?:\d+|an?|one|two|few|five|ten|eine?r?|paar|zwei|fünf|zehn)\b)(\w+) min(?=[\s.!?]*$)", re.IGNORECASE)


def spelled(sentence: str) -> str:
    """The sentence as the model knows it from the training: "Fahrertuer" is "Fahrertür", and "nich" is "nicht"."""
    sentence = re.sub(r"\b([Nn])ich\b", r"\1icht", with_umlauts(sentence))
    sentence = _NO_APOSTROPHE.sub(lambda word: word[0][0] + _SHORT_FORMS[word[0].lower()][1:], _MIN.sub(r"\1 minimum", sentence))
    return _IF_YOU_LIKE.sub(" ", _DRIVERS.sub(r"\1's", sentence)).strip() or sentence


def with_umlauts(sentence: str) -> str:
    """"Oeffne", "waermer" and "heiss" as "Öffne", "wärmer" and "heiß", if the changed word is a known German one."""
    def changed(found: re.Match) -> str:
        word, known = found[0], GERMAN | ENGLISH | _WITH_UMLAUTS
        new = re.sub("[AOUaou]e", lambda two: _UMLAUTS[two[0]], word)
        forms = (word, new, new.replace("ss", "ß"))
        return next((form for form in forms if form.lower() in known), word)
    return re.sub(r"[^\W\d_]*(?:[aou]e|ss)[^\W\d_]*", changed, sentence, flags=re.IGNORECASE)


def begins_with(text: str, forms: tuple[str, ...]) -> str:
    """The longest of these forms at the beginning of the text, or nothing."""
    return max((form for form in forms if text == form or text.startswith(form + " ")), key=len, default="")


_LONG_FORM = re.compile(r"\b(?:(?:that|it|what|who) is|i am)\b")            # the lists only have "that's", "it's" and "i'm"
_FILLERS = set("denn eigentlich mal so du's genau exactly actually really now just here hier bitte please then ach oh na".split())


def chain(text: str, known: Mapping[str, T]) -> list[T] | None:
    """The meaning of every part if the whole text is made of known forms: "hi how are you" has two. None: something else."""
    text, found = _LONG_FORM.sub(lambda two: f"{two[0].split()[0]}'{two[0][-1]}", text), []
    while text:
        if not (form := begins_with(text, tuple(known))):
            return None
        found.append(known[form])
        text = text[len(form):].lstrip()
    return found


def small_talk(text: str) -> tuple[str, str] | None:
    """What the car says to greetings, thanks and "What can you do?". The last part counts: "Hallo, wie geht's?"."""
    short = " ".join(word for word in text.split() if word not in _FILLERS)
    return next((replies for replies in reversed(chain(text, TALK) or chain(short, TALK) or []) if replies), None)


def short_answer(text: str, asked: str = "", function: str | None = None) -> bool | None:
    """Yes, no, or None if it is something else. Every word has to be known: "Yes, in five minutes" is not a yes.

    The words of the question (`asked`) are known as well: "Not the sunroof" is a no, "Open it" and "The sunroof" are a yes.
    "Stop" is a no, but not if the car asks about the music. "Yes, cancel it" is a yes if it asks what to delete.
    """
    does_it = {"cancel_alarm": DELETE_IT, "cancel_event": DELETE_IT, "set_alarm": WRITE_IT, "add_event": WRITE_IT}
    known: dict[str, bool | None] = dict.fromkeys(asked.split())
    known |= dict.fromkeys(set(known) - NO_CONTENT, True) | dict.fromkeys(AROUND)
    known |= dict.fromkeys((form for forms in YES.values() for form in forms), True)
    known |= dict.fromkeys((form for forms in NO.values() for form in forms), False)
    known |= dict.fromkeys(() if function == "media_control" else STOP, False)
    known |= dict.fromkeys(does_it.get(function, ()), True)
    found = chain(re.sub(r"(\w)\1{2,}", r"\1", text), known) or []         # "Jaaa", "Nooo"
    return False if False in found else True if True in found else None


def answer_first(text: str) -> tuple[bool | None, str]:
    """A yes or no at the beginning of a longer sentence, and its words: "Yes please, turn on the light"."""
    first = begins_with(text, AGREES + REFUSES)
    words, rest = first, text[len(first):].lstrip()
    while first and (more := begins_with(rest, AGREES + REFUSES + POLITE)):
        words, rest = f"{words} {more}", rest[len(more):].lstrip()
    return (first in AGREES if first else None), words
