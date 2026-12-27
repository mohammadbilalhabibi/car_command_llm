"""T2 and T2b: Bavarian sentences from NaLiBaSID (Winkler et al. 2024, CC BY-SA 4.0).

T2: 315 requests to a voice assistant that native speakers wrote themselves. T2b: sentences that were translated into
Bavarian, each next to its German version (from MASSIVE and xSID). Both come from the same English sentence; in some pairs
from MASSIVE a name or a place is another one, because the German version was adapted.

The authors protect their files with a password to keep them out of web crawls, so these sentences are not in this repository, and
the password is not either. It is in the README of the data set. Only the function is compared, because the marked words follow
other rules than in MASSIVE.
"""

from __future__ import annotations

import json
import os
import re
import zipfile
import zlib
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path

from car_llm.data.example import Example
from car_llm.data.massive import read_massive
from car_llm.decision import ACT, ASK, DECLINE, Decision
from car_llm.text import normalise

OPPOSITE = {"1719", "6045"}      # the two versions want different things: alarm off / on, add a song / play it
PAGE = "https://github.com/mainlp/NaLiBaSID"
VARIABLE = "NALIBASID_PASSWORD"
_PLAY = re.compile(r"(spui|spü|spiel|spei|spey|spuit|spü)\b", re.IGNORECASE)


def password() -> bytes:
    """The password from the environment. It is not written down here, because the authors want to stop web crawlers."""
    if not (found := os.environ.get(VARIABLE)):
        raise SystemExit(f"The Bavarian sentences need a password. The authors give it on {PAGE} (data). Please set {VARIABLE} "
                         "or use: python -m car_llm.data.build --password ...")
    return found.encode()


def _content(archive: zipfile.ZipFile, name: str) -> bytes:
    """One protected file of the data set."""
    try:
        return archive.read(name, pwd=password())
    except (RuntimeError, zlib.error, zipfile.BadZipFile) as problem:       # what a wrong password gives depends on chance
        raise SystemExit(f"{name}: wrong password ({problem}). The authors give the password on {PAGE} (data).") from None


def _answer(intent: str, text: str, labels: set[str]) -> tuple[Decision, tuple[str, ...]]:
    """The right answer for an intent of the data set, and what else is accepted."""
    if intent == "weather/find":
        return Decision(ACT, "get_weather"), ()
    if intent == "PlayMusic":
        return Decision(ACT, "play_media"), ()
    if intent == "AddToPlaylist" and _PLAY.match(text) and "playlist" not in labels:
        return Decision(ACT, "play_media"), ()                  # "play me the song ..." is labelled as AddToPlaylist
    if intent == "alarm/set_alarm":
        return Decision(ACT if labels & {"datetime", "recurring_datetime"} else ASK, "set_alarm"), ()
    if intent in ("alarm/modify_alarm", "alarm/snooze_alarm"):
        # The car cannot change an alarm or snooze. A new alarm at the time that was said is fine, too.
        return Decision(DECLINE), ("set_alarm",) if "datetime" in labels else ()
    if intent in ("alarm/show_alarms", "alarm/time_left_on_alarm"):
        return Decision(ACT, "list_alarms"), ()
    if intent == "alarm/cancel_alarm":
        return Decision(ACT, "cancel_alarm"), ()
    if intent == "reminder/set_reminder":
        return Decision(ACT if "reminder/todo" in labels else ASK, "add_event"), ()
    if intent == "reminder/show_reminders":
        return Decision(ACT, "list_events"), ()
    if intent == "reminder/cancel_reminder":
        return Decision(ACT, "cancel_event"), ()
    assert intent in ("AddToPlaylist", "BookRestaurant", "RateBook", "SearchCreativeWork", "SearchScreeningEvent"), intent
    return Decision(DECLINE), ()


def _read(content: bytes) -> Iterator[tuple[dict[str, str], set[str]]]:
    """The head of every sentence (text, intent ...) and the names of its marked parts."""
    for block in re.split(r"\n\s*\n", content.decode("utf-8").replace("\r\n", "\n").strip()):
        info = {name: value.strip() for name, value in re.findall(r"^# *([\w-]+) *[:=](.*)$", block, re.MULTILINE)}
        yield info, {m[1] for m in re.finditer(r"\tB-(\S+)", block)}


def _key(text: str) -> str:
    return " ".join(text.lower().split())


def _pair(name: str, german: str, bavarian: str, gold: Decision, accept: tuple[str, ...], tag: str) -> list[Example]:
    return [Example(f"t2b-{name}-de", "de", normalise(german, "de"), gold, tag, accept, block=f"t2b-{name}"),
            Example(f"t2b-{name}-bar", "bar", normalise(bavarian, "de"), gold, tag, accept, f"t2b-{name}", f"t2b-{name}-de")]


def read_pairs(archive: Path, xsid: Path, massive: Path) -> list[Example]:
    """T2b: the same sentence in German and in Bavarian. The right answer comes from the labels of the German sentence.

    From MASSIVE only sentences of its test part are used. The English original connects the two versions.
    """
    examples: list[Example] = []
    used: set[str] = set()
    with zipfile.ZipFile(archive) as file:
        translated = {name: list(_read(_content(file, name)))
                      for name in ("de-ba.test.conll", "de-ba.MAS.test.conll", "de-ba.MAS.valid.conll")}
    german = defaultdict(list)
    for info, labels in _read(xsid.read_bytes()):
        german[_key(info["text-en"])].append((info, labels))
    for n, (info, labels) in enumerate(translated["de-ba.test.conll"]):
        twins = german[_key(info["text-en"])]
        if twins:                                          # the same English sentence can occur twice: first with first
            twin, twin_labels = twins.pop(0)
            answer = _answer(twin["intent"], twin["text"], twin_labels)
            if answer == _answer(info["intent"], info["text"], labels):
                examples += _pair(f"x{n}", twin["text"], info["text"], *answer, info["intent"])
    parts = defaultdict(set)
    with (massive / "en-US.jsonl").open(encoding="utf-8") as lines:
        for row in map(json.loads, lines):
            parts[_key(row["utt"])].add((row["partition"], row["id"]))
    test = {row["id"]: (marked.text, gold) for row, marked, gold in read_massive(massive, "de", "test")}
    for info, _ in translated["de-ba.MAS.test.conll"] + translated["de-ba.MAS.valid.conll"]:
        found = parts.get(_key(info.get("text-en", "")), set())
        if len(found) == 1 and (number := next(iter(found)))[0] == "test":
            text, gold = test[number[1]]
            if gold is not None and number[1] not in used | OPPOSITE:
                used.add(number[1])
                examples += _pair(f"m{number[1]}", text, info["text"], gold, (), info["intent-massive"])
    return examples


def read_bavarian(archive: Path) -> list[Example]:
    """T2: all natural Bavarian sentences with the answer that would be right for this car."""
    with zipfile.ZipFile(archive) as file:
        content = _content(file, "de-ba.nat.conll")
    examples = []
    for info, labels in _read(content):
        gold, accept = _answer(info["intent"], info["text"], labels)
        examples.append(Example(f"t2-{info['id']}", "bar", normalise(info["text"], "de"), gold, info["intent"], accept))
    return examples
