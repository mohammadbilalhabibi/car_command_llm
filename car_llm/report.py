"""From the saved answers to the numbers of the README: results/scores.json.

    python -m car_llm.report --dev       # first: fixes the settings of every system with the development sentences
    python -m car_llm.report             # computes all numbers of the tests
    python -m car_llm.report --check     # fails if a saved number does not follow from the saved answers

The rules have no confidence, so all systems are compared at the coverage that the rules reach on the development sentences that
people wrote: every other system gets the strictest threshold with which it still carries out that share of the commands.
The rule was changed twice before any system answered a test. First it was a fixed share of 90 % of the development commands,
then the coverage of the rules on all development sentences. My model and the classifier do not reach the rules there, so they
would have got no threshold. The second change was made after that was known. (The other development sentences come from my own
grammar, and the rules were tuned to their words.) These settings are written to results/before_tests.json. A system can only
answer a test after that (see collect.py).

Three parts were added after the test run, to explain its results: `by_language`, `dialect` and `by_label`. For T2 and T2b, the
result without the validator ("unchecked") is only kept for the published model, because the other files do not need it.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from functools import cache

from car_llm.collect import BOTH, SETTINGS, SYSTEMS, answer_file, code_checksums, load, outcome, questions
from car_llm.data.frozen import PRIVATE, TESTS, checksums, test_path
from car_llm.decision import ACT
from car_llm.functions import BY_NAME, EFFECTS
from car_llm.metrics import (
    FALSE_ACTION,
    FUNCTION_ONLY,
    RIGHT,
    WRONG_ACTION,
    as_question,
    interval,
    paired_test,
    risk_coverage,
    summary,
    with_threshold,
)
from car_llm.settings import RESULTS, write_json

OURS = "tuned-q4"                               # the version of the demo
PROMPTS = {"granite-350m": "granite-350m without examples", "granite-1b": "granite-1b without examples"}
ORDER = ("rules", "embed", *PROMPTS, *PROMPTS.values(), "tuned-f16", "tuned-q8", OURS, BOTH, "without exits", "act-only")
PAIRS = {"argument removed": ("t1b", "t1b"), "room at home": ("t3", "t3b"), "Bavarian": ("t2b", "t2b")}
LANGUAGES = ("de", "en", "bar")
UNWANTED = (FALSE_ACTION, WRONG_ACTION)
CHECKS = ("out_of_range", "not_said", "other_place")
ONCE = ("t1", "t2", "t3", "t4", "t5")            # T1b, T2b and T3b repeat sentences
SCORES = RESULTS / "scores.json"
LOSER = "the worse prompt on the development sentences"
DIGITS = 8                                      # not fewer: the README rounds again, and from 0.2275 (48 of 211) it made 22.8 %
MORE_TRAINING = ("not_meant", "small_talk", "unsupported")      # kinds of traps in T5 for which the grammar got more sentences
PLAYLIST = "AddToPlaylist"                      # the class of T2 and T2b with the most false actions


def exists(system: str, test: str) -> bool:
    """Has the system answered this test? A file with only a part of the answers stops the report."""
    if system == BOTH:
        return exists(OURS, test) and exists("embed", test)
    path = answer_file(system, test)
    found = [json.loads(line)["id"] for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []
    if not found:
        return False
    if test in PRIVATE and not test_path(test).exists():       # somebody without these sentences can only count them
        complete = len(found) == checksums()[test]["sentences"] or system in SYSTEMS and SYSTEMS[system].part < 1
    else:
        complete = sorted(found) == sorted(e.id for e in questions(system, test))
    if not complete:
        raise SystemExit(f"{path} is not complete or has other sentences")
    return True


@cache
def judged(system: str, test: str, validate: bool = True) -> list[dict]:
    """One row per sentence: what would be right, what the car did, whether that was right, and all kinds of confidence."""
    lines = [json.loads(line) for line in answer_file(system, test).read_text(encoding="utf-8").splitlines()]
    if test in PRIVATE:
        rows = [{**line["checked" if validate else "unchecked"], **{k: line[k] for k in ("lang", "block", "twin", "tag")}}
                for line in lines]
    else:
        examples = {e.id: e for e in load(test)}
        chosen = [examples[line["id"]] for line in lines]
        rows = [{**outcome(e, line["answer"], test, validate), "lang": e.lang, "block": e.block or e.id, "twin": e.twin,
                 "tag": e.tag} for e, line in zip(chosen, lines)]
    return [{**row, "id": line["id"], "sure": line.get("sure", {})} for line, row in zip(lines, rows)]


def read_rows(system: str, test: str, sure: str | None = None, validate: bool = True) -> list[dict]:
    """The rows of `judged` with the chosen kind of confidence."""
    if system == BOTH:
        return second_opinion(read_rows(OURS, test, sure, validate), read_rows("embed", test))
    return [{**row, "confidence": row["sure"][sure] if sure else 1.0} for row in judged(system, test, validate)]


def second_opinion(rows: list[dict], others: list[dict]) -> list[dict]:
    """The car acts only if the small classifier has chosen the same function; otherwise it asks."""
    function = {r["id"]: r["function"] for r in others}
    return [as_question(r) if r["acted"] and function[r["id"]] != r["function"] else r for r in rows]


def choose_threshold(rows: list[dict], coverage: float) -> float:
    """The strictest threshold with which the car still carries out this share of the commands (0 if it never does)."""
    return next((point[0] for point in risk_coverage(rows) if point[1] >= coverage), 0.0)


def numbers(rows: list[dict]) -> dict:
    """All numbers for one group of sentences, with intervals for the most important ones."""
    found: dict = {k: round(v, DIGITS) if isinstance(v, float) else v for k, v in summary(rows).items()}
    for name, result, group in ((FALSE_ACTION, FALSE_ACTION, [r for r in rows if r["kind"] != ACT]),
                                (WRONG_ACTION, WRONG_ACTION, [r for r in rows if r["kind"] == ACT]),
                                ("right action", RIGHT, [r for r in rows if r["kind"] == ACT])):
        if group:
            found[f"{name}, 95 %"] = [round(v, 6) for v in interval(group, result)]
    return found


def score(system: str, sure: str | None, threshold: float, validate: bool = True) -> dict:
    """The numbers of a system for every test, for all sentences and per language, without and with the threshold."""
    found: dict = {}
    for test in TESTS:
        if exists(system, test):
            rows = read_rows(system, test, sure, validate)
            strict = with_threshold(rows, threshold)
            groups = ["all", *(lang for lang in LANGUAGES if 0 < sum(r["lang"] == lang for r in rows) < len(rows))]
            found[test] = {name: {kind: numbers([r for r in part if name in ("all", r["lang"])])
                                  for kind, part in (("always", rows), ("threshold", strict))} for name in groups}
    return found


def by_effect(system: str, sure: str | None, threshold: float) -> dict[str, float]:
    """Unwanted actions per 100 sentences, sorted by what they do."""
    rows = [r for test in ONCE if exists(system, test)
            for r in with_threshold(read_rows(system, test, sure), threshold)]
    bad = [BY_NAME[r["function"]].effect for r in rows if r["result"] in UNWANTED]
    return {"sentences": len(rows), **{effect: round(100 * bad.count(effect) / len(rows), DIGITS) for effect in EFFECTS}}


def stopped(system: str, tests: tuple[str, ...]) -> dict[str, dict[str, int]]:
    """What every check of the validator stops: mistakes (also a wrong name or title), and right actions."""
    found = {check: {"mistakes stopped": 0, "right actions stopped": 0} for check in CHECKS}
    for test in tests:
        if exists(system, test):
            for with_checks, without in zip(judged(system, test), judged(system, test, validate=False)):
                if without["acted"] and not with_checks["acted"]:
                    right = without["result"] == RIGHT and without["exact"] is not False
                    found[with_checks["reason"]]["right actions stopped" if right else "mistakes stopped"] += 1
    return found


def by_category(system: str, sure: str | None, threshold: float) -> dict[str, float]:
    """T5: false actions for every kind of trap."""
    rows = with_threshold(read_rows(system, "t5", sure), threshold)
    tags = sorted({r["tag"] for r in rows})
    return {tag: round(summary([r for r in rows if r["tag"] == tag])["false action"], DIGITS) for tag in tags}


def pairs(system: str, sure: str | None, threshold: float) -> dict[str, dict]:
    """Two versions of a sentence: how often is the answer to both right, or only to one of them?"""
    found = {}
    for name, tests in PAIRS.items():
        if all(exists(system, test) for test in tests):
            rows = {r["id"]: r for test in tests for r in with_threshold(read_rows(system, test, sure), threshold)}
            second = [r for r in rows.values() if r["twin"] in rows]
            flags = [(rows[r["twin"]]["result"] == RIGHT, r["result"] == RIGHT) for r in second]
            only_first, only_second, p = paired_test(*zip(*flags), [r["block"] for r in second])
            found[name] = {"pairs": len(flags), "both right": sum(a and b for a, b in flags), "only the first right": only_first,
                           "only the second right": only_second, "none right": sum(not (a or b) for a, b in flags),
                           "false action on the second": sum(r["result"] == FALSE_ACTION for r in second),
                           "p": float(f"{p:.2g}")}
    return found


def dialect(system: str, sure: str | None, threshold: float) -> dict:
    """T2b, only the sentences where the car must not act: does it act more often on the Bavarian version?"""
    rows = {r["id"]: r for r in with_threshold(read_rows(system, "t2b", sure), threshold)}
    second = [r for r in rows.values() if r["twin"] in rows and r["kind"] != ACT and rows[r["twin"]]["kind"] != ACT]
    found = {}
    for name, part in (("all", second), ("add to a playlist", [r for r in second if r["tag"] == PLAYLIST]),
                       ("other sentences", [r for r in second if r["tag"] != PLAYLIST])):
        if part:
            german, bavarian = zip(*((rows[r["twin"]]["result"] == FALSE_ACTION, r["result"] == FALSE_ACTION) for r in part))
            only_german, only_bavarian, p = paired_test(german, bavarian, [r["block"] for r in part])
            found[name] = {"pairs": len(part), "German": sum(german), "Bavarian": sum(bavarian), "only in German": only_german,
                           "only in Bavarian": only_bavarian, "p": float(f"{p:.2g}")}
    return found


def by_language(first: tuple[str, str | None, float], second: tuple[str, str | None, float], test: str) -> dict[str, dict]:
    """Paired tests for false actions alone and for right actions alone, for all sentences of a test and for every language.

    A part of T2b comes from MASSIVE, like the training data, so its other sentences (from xSID) are also counted alone. In T5
    the kinds of traps are counted alone for which the training got more sentences. "p, kinds of sentences as groups" is a
    stricter test: it swaps the two systems for a whole class of the data set and not for single sentences.
    """
    mine, other = ({r["id"]: r for r in with_threshold(read_rows(system, test, sure), threshold)}
                   for system, sure, threshold in (first, second))
    shared, found = [mine[name] for name in mine if name in other], {}
    languages = [lang for lang in LANGUAGES if any(r["lang"] == lang for r in shared)]
    groups = {lang: [r for r in shared if r["lang"] == lang] for lang in languages}
    if len(languages) > 1:
        groups["all"] = shared
    if test == "t2b":
        groups |= {f"{lang}, only xSID": [r for r in groups[lang] if r["id"].startswith("t2b-x")] for lang in languages}
    if test == "t5":
        groups |= {"kinds with more training": [r for r in shared if r["tag"] in MORE_TRAINING],
                   "other kinds": [r for r in shared if r["tag"] not in MORE_TRAINING]}
    for group, rows in groups.items():
        for result, commands in ((FALSE_ACTION, False), (RIGHT, True)):
            part = [r for r in rows if (r["kind"] == ACT) == commands]
            if part:
                flags = [r["result"] == result for r in part], [other[r["id"]]["result"] == result for r in part]
                only_first, only_second, p = paired_test(*flags, [r["block"] for r in part])
                found.setdefault(group, {})["right action" if commands else result] = {
                    "sentences": len(part), first[0]: sum(flags[0]), second[0]: sum(flags[1]), f"only {first[0]}": only_first,
                    f"only {second[0]}": only_second, "p": float(f"{p:.2g}")}
                if not commands and len({r["tag"] for r in part}) > 5:                        # with 5 classes it says nothing
                    strict = paired_test(*flags, [r["tag"] for r in part])[2]
                    found[group][result]["p, kinds of sentences as groups"] = float(f"{strict:.2g}")
    return found


def sources_of_t2b() -> dict[str, int]:
    """How many of the German sentences come from the same source as the training data?"""
    german = [r["id"] for r in read_rows(OURS, "t2b") if r["lang"] == "de"] if exists(OURS, "t2b") else []
    return {"all": len(german), "from MASSIVE": sum(name.startswith("t2b-m") for name in german)}


def by_label(system: str, sure: str | None, threshold: float) -> dict[str, dict]:
    """The three classes of the data sets with the most unwanted actions, for every test and language."""
    found: dict = {}
    for test in (t for t in TESTS if exists(system, t)):
        rows = with_threshold(read_rows(system, test, sure), threshold)
        for language in (lang for lang in LANGUAGES if any(r["lang"] == lang for r in rows)):
            for result in UNWANTED:
                tags = Counter(r["tag"] for r in rows if r["lang"] == language and r["result"] == result)
                found.setdefault(test, {}).setdefault(language, {})[result] = {
                    "all": sum(tags.values()), **dict(sorted(tags.items(), key=lambda item: (-item[1], item[0]))[:3])}
    return found


def compare(first: tuple[str, str | None, float], second: tuple[str, str | None, float], test: str) -> dict:
    """Paired test on the same sentences: unwanted actions that only one of two systems makes, next to both coverages."""
    rows = [{r["id"]: r for r in with_threshold(read_rows(system, test, sure), threshold)}
            for system, sure, threshold in (first, second)]
    shared = [name for name in rows[0] if name in rows[1]]
    bad = [[found[name]["result"] in UNWANTED for name in shared] for found in rows]
    only_first, only_second, p = paired_test(*bad, [rows[0][name]["block"] for name in shared])
    coverage = [summary([found[name] for name in shared])["coverage"] for found in rows]
    return {"sentences": len(shared), f"only {first[0]}": only_first, f"only {second[0]}": only_second, "p": float(f"{p:.2g}"),
            "coverage": [None if c is None else round(c, DIGITS) for c in coverage]}


def by_people(rows: list[dict]) -> list[dict]:
    """Without my own development sentences: they were made by a grammar, and the rules were tuned to their words."""
    return [r for r in rows if not r["id"].startswith("own")]


def settings_from_dev(system: str) -> dict:
    """Chooses the kind of confidence and the threshold of a system with the development sentences that it has answered."""
    first = json.loads(answer_file(OURS if system == BOTH else system, "dev").read_text(encoding="utf-8").splitlines()[0])
    asked = {r["id"] for r in read_rows(system, "dev", next(iter(first.get("sure", {})), None))}
    coverage = summary(by_people([r for r in read_rows("rules", "dev") if r["id"] in asked]))["coverage"]
    found: dict = {}
    for kind in list(first.get("sure", {})) or [None]:
        rows = by_people(read_rows(system, "dev", kind))
        threshold = choose_threshold(rows, coverage) if kind else 0.0
        found[kind] = (summary(with_threshold(rows, threshold))["unwanted actions per 100 sentences"], threshold)
    best = min(found, key=lambda kind: found[kind][0])
    rows = read_rows(system, "dev", best)
    strict = with_threshold(rows, found[best][1])
    checks = {} if system == BOTH else {"stopped by the validator": stopped(system, ("dev",))}
    return {"confidence": best, "threshold": found[best][1], "development sentences": len(rows),
            "written by people": len(by_people(rows)), "coverage of the rules on sentences by people": round(coverage, 4),
            "reaches this coverage": summary(by_people(strict))["coverage"] >= coverage,
            "right answers": round(sum(r["result"] == RIGHT for r in strict) / len(strict), 4),
            "dev": {"always": numbers(rows), "threshold": numbers(strict)},
            "dev, written by people": {"always": numbers(by_people(rows)), "threshold": numbers(by_people(strict))},
            "unwanted actions on sentences by people with every kind of confidence": {
                k: round(v[0], 2) for k, v in found.items() if k}, **checks}


def fix_settings() -> None:
    """Writes the settings of every system that has answered the development sentences, before it sees a test."""
    tests = {name: known["sha256"] for name, known in checksums().items()}
    fixed = json.loads(SETTINGS.read_text(encoding="utf-8")) if SETTINGS.exists() else {
        "tests": {"written at": time.strftime("%Y-%m-%d %H:%M"), "sha256": tests}, "code": code_checksums(),
        "systems": {}, LOSER: []}
    if fixed["tests"]["sha256"] != tests:
        raise SystemExit("the tests are not the same as when the first settings were written")
    if fixed["code"] != code_checksums():
        raise SystemExit("the code is not the same as when the first settings were written")
    for name in ORDER:
        if name not in fixed["systems"] and exists(name, "dev"):
            origin = {} if name == BOTH else {"made with": answer_file(name, "dev").with_suffix(".origin").read_text()}
            fixed["systems"][name] = {"written at": time.strftime("%Y-%m-%d %H:%M"), **origin, **settings_from_dev(name)}
            print(name, json.dumps(fixed["systems"][name], ensure_ascii=False))
    for name in PROMPTS.items():
        if all(n in fixed["systems"] for n in name) and not set(name) & set(fixed[LOSER]):
            fixed[LOSER].append(min(name, key=lambda n: fixed["systems"][n]["right answers"]))
    if missing := [name for name in ORDER if name not in fixed["systems"]]:
        print("No test can be asked yet, these systems have not answered the development sentences:", missing)
    write_json(SETTINGS, fixed)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dev", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.dev:
        fix_settings()
        return
    settings = json.loads(SETTINGS.read_text(encoding="utf-8"))["systems"]
    chosen = {name: (name, s["confidence"], s["threshold"]) for name, s in settings.items()
              if any(exists(name, test) for test in TESTS)}
    new = {
        "tests": {name: score(*system) for name, system in chosen.items()},
        "pairs": {name: pairs(*system) for name, system in chosen.items()},
        "false actions, German against Bavarian": {name: dialect(*system) for name, system in chosen.items()
                                                   if exists(name, "t2b")},
        "German sentences of T2b": sources_of_t2b(),
        "unwanted actions by class": {name: by_label(*chosen[name]) for name in ("rules", "embed", OURS) if name in chosen},
        "unwanted actions by effect": {name: by_effect(*system) for name, system in chosen.items()},
        "traps": {name: by_category(*system) for name, system in chosen.items() if exists(name, "t5")},
        f"{OURS} without the validator": score(*chosen[OURS], validate=False) if OURS in chosen else {},
        "stopped by the validator": {name: stopped(name, tuple(t for t in ONCE if t not in FUNCTION_ONLY))
                                     for name in chosen if name != BOTH},
        "paired tests by language": {
            name: {test: by_language(chosen[OURS], chosen[name], test) for test in TESTS if exists(name, test)}
            for name in ("rules", "embed", "tuned-f16") if name in chosen and OURS in chosen},
        "unwanted actions, paired test": {
            name: {test: compare(chosen[OURS], chosen[name], test) for test in TESTS if exists(name, test)}
            for name in ("rules", "embed", *PROMPTS, *PROMPTS.values(), BOTH) if name in chosen and OURS in chosen},
    }
    if args.check:
        if json.loads(json.dumps(new)) != json.loads(SCORES.read_text(encoding="utf-8")):
            raise SystemExit("results/scores.json does not follow from the saved answers")
        print("results/scores.json follows from the saved answers")
        return
    write_json(SCORES, new)
    print(f"{len(chosen)} systems are in {SCORES}")


if __name__ == "__main__":
    main()
