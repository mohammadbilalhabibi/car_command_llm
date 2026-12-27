"""Finds training sentences that are (almost) the same as a test sentence."""

from __future__ import annotations

from collections import Counter, defaultdict

from car_llm.data.example import Example
from car_llm.text import grams

FILLERS = set("""
    bitte mal danke jetzt doch einfach gerade sofort gern gerne hey hallo hi ok okay los auto olly alexa siri google kannst
    könntest kann könnte würdest du sie mir mich ich möchte will der die das den dem des ein eine einen einem einer mein meine
    meinen meinem meiner dein deine deinen
    please now just thanks thank hello car can could would will you me i want need like to the a an my your some
    """.split())


def core(text: str) -> str:
    """The sentence without politeness, articles and other words that do not change the wish."""
    return " ".join(w for w in text.split() if w not in FILLERS)


def near_duplicates(train: list[Example], test: list[Example], limit: float = 0.8) -> dict[str, tuple[str, float]]:
    """Train id -> (test id, similarity) for every training sentence that is too close to a test sentence.

    The similarity is the share of common character 5-grams (Jaccard index); 1.0 means the same text. In a short sentence one
    "please" changes many of them, so two sentences with the same `core` are also too close.
    """
    where, size, cores = defaultdict(list), {}, defaultdict(list)
    for n, example in enumerate(train):
        parts = grams(example.text)
        size[n] = len(parts)
        for part in parts:
            where[part].append(n)
        cores[core(example.text)].append(n)
    found: dict[str, tuple[str, float]] = {}
    for text, example in {e.text: e for e in test}.items():
        parts = grams(text)
        common, same = Counter(n for part in parts for n in where.get(part, ())), set(cores.get(core(text) or None, ()))
        for n, count in common.items():
            similarity = count / (len(parts) + size[n] - count)
            if (similarity > limit or n in same) and similarity > found.get(train[n].id, ("", 0.0))[1]:
                found[train[n].id] = (example.id, round(similarity, 3))
    return found
