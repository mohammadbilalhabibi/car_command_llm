"""Small text helpers: the form of speech recognition, numbers in words, comparing two texts."""

from __future__ import annotations

import re

_DE_WORDS = set("der die das den dem ein eine einen einem und ist mir mich mein meine meinen bitte auf für nicht "
                "kannst du ich wie was wo im am zum zur mach stell schalte wird uhr es auch noch heute morgen".split())
_EN_WORDS = set("the a an and is me my please on for not can you i how what where in at to of make set turn will "
                "it this that today tomorrow up down off are do".split())


def language(text: str) -> str:
    """"de" or "en", by counting frequent words (German wins a tie because of its umlauts)."""
    words = text.lower().split()
    german = sum(w in _DE_WORDS for w in words) + 2 * bool(re.search("[äöüß]", text.lower()))
    return "de" if german >= sum(w in _EN_WORDS for w in words) else "en"


def normalise(text: str, lang: str | None = None) -> str:
    """Lower case without punctuation, like the output of a speech recognition: "21,5 °C!" -> "21.5 grad"."""
    lang = lang or language(text)
    text = text.lower().replace("’", "'").replace("`", "'").replace("´", "'")
    text = re.sub(r"\s*°\s*c?\b|\s*°", " grad " if lang == "de" else " degrees ", text)
    text = re.sub(r"\s*%", " prozent " if lang == "de" else " percent ", text)
    text = re.sub(r"(?<=\d)[.,](?=\d)", "\u0001", text)            # keep decimal points
    text = re.sub(r"[^\w\s'\u0001]|_", " ", text)
    text = re.sub(r"(?<!\w)'|'(?!\w)", " ", text)                  # quotation marks, but not "what's"
    return " ".join(text.replace("\u0001", ".").split())


# --- numbers in words -------------------------------------------------------------------------------

_DE_ONES = {w: n for n, w in enumerate(
    "null ein zwei drei vier fünf sechs sieben acht neun zehn elf zwölf dreizehn vierzehn fünfzehn sechzehn "
    "siebzehn achtzehn neunzehn".split())}
_DE_TENS = {w: 10 * n for n, w in enumerate("zwanzig dreißig vierzig fünfzig sechzig siebzig achtzig neunzig".split(), 2)}
_EN_ONES = {w: n for n, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
    "seventeen eighteen nineteen".split())}
_EN_TENS = {w: 10 * n for n, w in enumerate("twenty thirty forty fifty sixty seventy eighty ninety".split(), 2)}
_HALF = {"halb": 50, "halbe": 50, "halben": 50, "hälfte": 50, "half": 50, "halfway": 50, "viertel": 25, "quarter": 25}


def german_number(word: str) -> int | None:
    """Value of one German number word from 0 to 999: "einundzwanzig" -> 21."""
    word = word.replace("dreissig", "dreißig")
    if word == "eins":
        return 1
    if word in _DE_ONES or word in _DE_TENS:
        return _DE_ONES.get(word, _DE_TENS.get(word))
    head, hundred, tail = word.partition("hundert")
    if hundred:
        front, back = german_number(head) if head else 1, german_number(tail.removeprefix("und")) if tail else 0
        return None if front is None or back is None or front > 9 or back > 99 else 100 * front + back
    ones, _, tens = word.partition("und")
    return _DE_TENS[tens] + _DE_ONES[ones] if tens in _DE_TENS and 0 < _DE_ONES.get(ones, 0) < 10 else None


def numbers(text: str) -> list[tuple[float, int, int]]:
    """All numbers in a normalised sentence as (value, first word, word after the last one).

    Understands digits, German and English number words and "half": "auf einundzwanzig komma fünf grad"
    -> [(21.5, 1, 4)].
    """
    words, found, i = text.split(), [], 0
    while i < len(words):
        value, end = _number_at(words, i)
        if value is None:
            i += 1
            continue
        if end + 1 < len(words) and words[end] in ("komma", "punkt", "point"):
            digit, after = _number_at(words, end + 1)
            if digit is not None and digit < 10:
                value, end = value + digit / 10, after
        elif words[end:end + 3] == ["and", "a", "half"]:
            value, end = value + 0.5, end + 3
        found.append((float(value), i, end))
        i = end
    return found


def _number_at(words: list[str], i: int) -> tuple[float | None, int]:
    word = words[i]
    if re.fullmatch(r"\d+(\.\d+)?", word):
        return float(word), i + 1
    if word in _HALF:
        return _HALF[word], i + 1
    if german_number(word) is not None:
        return german_number(word), i + 1
    if word.endswith("einhalb") and german_number(word[:-7]) is not None:         # zweieinhalb
        return german_number(word[:-7]) + 0.5, i + 1
    return _english_number(words, i)


def _english_number(words: list[str], i: int) -> tuple[float | None, int]:
    """"one hundred and twenty one" -> 121; a single "a" only counts before "hundred"."""
    def below_100(k: int) -> tuple[int | None, int]:
        if k < len(words) and words[k] in _EN_TENS:
            ones = _EN_ONES.get(words[k + 1], 0) if k + 1 < len(words) else 0
            return (_EN_TENS[words[k]] + ones, k + 2) if 0 < ones < 10 else (_EN_TENS[words[k]], k + 1)
        return (_EN_ONES[words[k]], k + 1) if k < len(words) and words[k] in _EN_ONES else (None, k)

    value, end = (1, i + 1) if words[i] == "a" else below_100(i)
    if value is not None and end < len(words) and words[end] == "hundred":
        rest, after = below_100(end + 1 + (words[end + 1:end + 2] == ["and"]))
        return (100 * value + rest, after) if rest is not None else (100 * value, end + 1)
    return (None, i) if words[i] == "a" else (value, end)


# --- comparing texts --------------------------------------------------------------------------------

FILLER = set("der die das den dem des ein eine einen einem einer am an im in um auf für zu zum zur vom von bei nach "
             "the a an at on in to for of from my mein meine meinen meinem meiner by".split())


def same_words(a: str, b: str) -> bool:
    """Equal except for articles, prepositions and "my": "um fünf uhr" = "fünf uhr"."""
    def core(text: str) -> list[str]:
        words = text.split()
        return [w for w in words if w not in FILLER] or words
    return core(a) == core(b)


def grams(text: str, n: int = 5) -> set[str]:
    """Character n-grams of a sentence, for finding near-duplicates."""
    padded = f" {text} "
    return {padded[i:i + n] for i in range(max(1, len(padded) - n + 1))}
