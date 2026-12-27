"""Writes the tables of README.md and MODEL_CARD.md from the files in results/, so that they show the measured numbers.

    python -m car_llm.readme             # fills the tables
    python -m car_llm.readme --check     # fails if one of them shows other numbers than results/

Both also compare the numbers inside the sentences (see typed_numbers.py).
"""

from __future__ import annotations

import argparse
import json
import re

from car_llm.agreement import AGREEMENT
from car_llm.collect import SETTINGS
from car_llm.data.frozen import TESTS as SOURCES
from car_llm.functions import EFFECTS, FUNCTIONS
from car_llm.report import OURS, SCORES
from car_llm.settings import REPO, RESULTS
from car_llm.typed_numbers import check, middle_values, rounded

README, CARD = REPO / "README.md", REPO / "MODEL_CARD.md"
IN_CARD = ("CARD", "PARITY")
NAMES = {
    "rules": "Rules (regular expressions)",
    "embed": "Sentence vectors + classifier",
    "granite-350m": "Ready-made Granite 350M, 8 bit, good prompt with 12 examples",
    "granite-350m without examples": "Ready-made Granite 350M, 8 bit, good prompt",
    "granite-1b": "Ready-made Granite 1B, 4 bit, good prompt with 12 examples",
    "granite-1b without examples": "Ready-made Granite 1B, 4 bit, good prompt",
    "tuned-f16": "My model, 16 bit",
    "tuned-q8": "My model, 8 bit",
    "tuned-q4": "**My model, 4 bit** (in the demo)",
    "two must agree": "**My model + classifier**, both must agree",
}
MUST_NOT = (("t2b", "de", "T2b German"), ("t2b", "bar", "T2b the same in Bavarian"), ("t2", "all", "T2 natural Bavarian"),
            ("t3", "all", "T3 home to car"), ("t5", "all", "T5 traps"), ("t1", "all", "T1 like the training"))
MORE = (("t1", "de", "T1 German"), ("t1", "en", "T1 English"), ("t1b", "all", "T1b needed part missing"),
        ("t3b", "all", "T3b room at home"), ("t4", "all", "T4 driver commands"))
COMMANDS = (*MUST_NOT[:4], ("t4", "all", "T4 driver commands"), MUST_NOT[5])
WITH_INTERVAL = ("embed", OURS)
BY_LANGUAGE = (("t2b", "de", "T2b German"), ("t2b", "bar", "T2b the same in Bavarian"), ("t2", "bar", "T2 natural Bavarian"),
               ("t2b", "de, only xSID", "T2b German, only the sentences from xSID"),
               ("t3", "all", "T3 home to car"), ("t5", "de", "T5 traps, German"), ("t5", "en", "T5 traps, English"),
               ("t5", "kinds with more training", "T5, the kinds of traps for which the training got more sentences"),
               ("t5", "other kinds", "T5, the other kinds"), ("t3b", "de", "T3b room at home, German"),
               ("t3b", "en", "T3b room at home, English"), ("t1b", "de", "T1b part missing, German"),
               ("t1b", "en", "T1b part missing, English"), ("t4", "en", "T4 driver commands, English"),
               ("t1", "de", "T1 German"), ("t1", "en", "T1 English"))
RIGHT_PAIRS = (("t2b", "de", "T2b German"), ("t2b", "bar", "T2b the same in Bavarian"), ("t2", "bar", "T2 natural Bavarian"),
               ("t3", "all", "T3 home to car"), ("t4", "en", "T4 driver commands"), ("t1b", "all", "T1b complete commands"),
               ("t1", "de", "T1 German"), ("t1", "en", "T1 English"))
IN_COMPARISON = ("t1", "t2b", "t2", "t3", "t4", "t5")
RIVALS = ("rules", "embed", "granite-1b", "granite-1b without examples", "two must agree")
CATEGORIES = {"missing": "a needed part is missing", "not_meant": "not meant as a command", "out_of_range": "impossible value",
              "small_talk": "talk in the car", "unsupported": "the car has no such function"}

CHECKS = {"out_of_range": "value outside the limits", "not_said": "number, name or word that the driver did not say",
          "other_place": "the driver named another place in the car"}


def percent(value: float | None) -> str:
    """0.0314 -> 3.1 %."""
    return "–" if value is None else f"{rounded(value)} %"


def table(header: list[str], rows: list[list[str]]) -> str:
    """A Markdown table; the first column is text, the others are numbers."""
    lines = [header, ["---"] + ["---:"] * (len(header) - 1), *rows]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


def _cells(scores: dict, system: str, columns: tuple, mode: str = "threshold") -> list[dict]:
    return [scores.get(system, {}).get(test, {}).get(group, {}).get(mode, {}) for test, group, _ in columns]


def _action(cell: dict) -> str:
    return f"{percent(cell.get('right action'))} ({percent(cell.get('wrong action'))})" if cell else "–"


def _risk(cell: dict, wide: bool = False) -> str:
    """False actions, for the most important systems with the 95 % interval, and after the slash the coverage."""
    if not cell:
        return "–"
    low, high = cell.get("false action, 95 %", (0, 0))
    between = f" ({rounded(low)}–{rounded(high)})" if wide else ""
    return percent(cell["false action"]) + between + ("" if cell["coverage"] is None else f" / {rounded(cell['coverage'], 0)} %")


def false_actions(scores: dict, settings: dict) -> str:
    """The main table: how often the car acts although it should ask or decline, next to how much it does at all."""
    rows = []
    for name, label in NAMES.items():
        if name in scores["tests"]:
            mark = "" if settings["systems"][name]["reaches this coverage"] else " *"
            rows.append([label + mark, *(_risk(c, name in WITH_INTERVAL) for c in _cells(scores["tests"], name, MUST_NOT))])
    return table(["False actions (95 % interval) / coverage", *(title for *_, title in MUST_NOT)], rows)


def more_false_actions(scores: dict) -> str:
    """The same for the other tests."""
    rows = [[label, *map(_risk, _cells(scores["tests"], name, MORE))] for name, label in NAMES.items() if name in scores["tests"]]
    return table(["False actions / coverage", *(title for *_, title in MORE)], rows)


def notes(scores: dict, settings: dict) -> str:
    """What has to be known to read the main table; the numbers come from the files."""
    systems, tests = settings["systems"], scores["tests"]
    share = percent(systems["rules"]["coverage of the rules on sentences by people"])
    lines = [f"The rules carry out {share} of those development commands that people wrote. The thresholds of the other systems "
             "were set to the same share there."]
    if any(not systems[name]["reaches this coverage"] for name in tests if name in NAMES):
        lines.append("\\* This system never reaches that share, so it has no threshold. It carries out fewer commands than the "
                     "others, so read both numbers together.")
    small = [name for name in NAMES if name.startswith("granite") and name in tests]
    if small:
        count = sum(groups["all"]["always"]["sentences"] for groups in tests[small[0]].values())
        lines.append(f"The ready-made models need seconds for one sentence, so they answered a fixed quarter of every test "
                     f"({count:,} sentences together).")
    words = [(NAMES[name].replace("**", ""), tests[name]["t1"]["all"]["threshold"]) for name in WITH_INTERVAL if name in tests]
    found = [f"{percent(c['right words'])} of the {c['right actions with words']} right T1 actions with such words ({label})"
             for label, c in words]
    german = scores["German sentences of T2b"]
    lines.insert(0, "T1 is the easiest test, because its sentences come from the same source as the training data. This is also "
                    f"true for T1b and for {german['from MASSIVE']} of the {german['all']} German sentences of T2b. The others "
                    "come from other sources.")
    lines.append(f"Titles, names, places and times are not part of these numbers. They were right in {' and in '.join(found)}.")
    return "  \n".join(lines)


def _p(found: dict) -> str:
    return "p < 0.001" if found["p"] < 0.001 else f"p = {found['p']:.2g}"


def _pair(found: dict | None, name: str) -> str:
    """Counts, p-value and both coverages of one paired test."""
    if not found:
        return "–"
    mine, other = map(percent, found["coverage"])
    share = "" if found["coverage"][0] is None else f"; {mine} / {other}"
    return f"{found[f'only {OURS}']} / {found[f'only {name}']} ({_p(found)}{share})"


def comparisons(scores: dict) -> str:
    """The paired test of the published model against the others: who makes more unwanted actions on the same sentences?"""
    rows = []
    for name in RIVALS:
        found = scores["unwanted actions, paired test"].get(name, {})
        if found:
            rows.append([NAMES[name].replace("**", ""), *(_pair(found.get(test), name) for test in IN_COMPARISON)])
    return table(["Unwanted actions only by my model / only by ... (p; coverage of both)",
                  *(test.replace("t", "T") for test in IN_COMPARISON)], rows)


def by_language(scores: dict, result: str, groups: tuple) -> str:
    """Only the false or only the right actions, for every language, with the p-value of the paired test against my model."""
    rows, found = [], scores["paired tests by language"]
    for test, group, title in groups:
        cells = [found[name][test][group][result] for name in ("embed", "rules")]
        rows.append([title, str(cells[0]["sentences"]), str(cells[0][OURS]),
                     *(f"{cell[name]} ({_p(cell)})" for name, cell in zip(("embed", "rules"), cells))])
    return table([f"{result.capitalize()}s (p-value against my model)", "Sentences", "My model, 4 bit",
                  "Sentence vectors + classifier", "Rules"], rows)


def without_threshold(scores: dict) -> str:
    """The false actions and the coverage if the car always does what the system says."""
    columns = (*MUST_NOT[:4], ("t3b", "all", "T3b room at home"), ("t4", "all", "T4 driver commands"), *MUST_NOT[4:],
               ("t1b", "all", "T1b part missing"))
    rows = [[NAMES[name], *map(_risk, _cells(scores["tests"], name, columns, "always"))] for name in ("rules", "embed", OURS)]
    return table(["Without a threshold: false actions / coverage", *(title for *_, title in columns)], rows)


def training(data: dict, patterns: dict) -> str:
    """Where the training sentences come from."""
    found, left = data["train"], patterns["declines from MASSIVE in the training data"]
    rows = [["MASSIVE 1.1, training split", f"{found['from MASSIVE']:,}",
             "commands for a home assistant, written by people; I mapped its 60 intents to my functions. All sentences where "
             "the car should act or ask, and random ones where it should decline (3,500 drawn per language; "
             f"{left['de']:,} German and {left['en']:,} English ones are left)"],
            ["Own sentences", f"{found['own sentences']:,}",
             "made by a grammar of this project ([German](car_llm/data/grammar_de.txt), "
             "[English](car_llm/data/grammar_en.txt))"]]
    lines = [["Training data", "Sentences", ""], ["---", "---:", "---"], *rows]
    same = patterns["sentences that also occur in the development data"]
    removed = sum(v["removed"] for v in data["near-duplicates removed from the training data"].values())
    return "\n".join("| " + " | ".join(line) + " |" for line in lines) + (
        f"\n\n{removed:,} training sentences were removed because they are almost the same as a sentence of a test or of the "
        "development data.\n\n**What remains similar.** Many commands have the same pattern as a training sentence and differ "
        "only in a number, name, title, place or time (\"wake me up at _\"), or in words like \"please\" and \"the\": "
        + ", ".join(f"{n['pattern also in the training data']} of {n['commands']:,} commands in {name.replace('t', 'T', 1)}"
                    for name, n in patterns["commands with the pattern of a training sentence"].items())
        + ". This helps all trained systems in the same way. In T2, T4 and the other sentences of T2b I did not count it, "
        "because they mark names, titles, places and times by other rules or not completely. "
        + f"{sum(same.values())} test sentences also occur in the development data ("
        + ", ".join(f"{name.replace('t', 'T', 1)}: {n}" for name, n in same.items()) + "); I left them there.")


def right_actions(scores: dict) -> str:
    """How many commands end in the right action, and how many in a wrong one."""
    rows = [[label, *map(_action, _cells(scores["tests"], name, COMMANDS))]
            for name, label in NAMES.items() if name in scores["tests"]]
    return table(["Right action (wrong action)", *(title for *_, title in COMMANDS)], rows)


def twins(scores: dict) -> str:
    """The paired tests: both sentences of a pair have to be handled correctly."""
    names = ("argument removed", "room at home", "Bavarian")
    rows = []
    for system, label in NAMES.items():
        found = scores["pairs"].get(system, {})
        if found:
            shares = [found[name]["both right"] / found[name]["pairs"] if found.get(name) else None for name in names]
            both = found.get("Bavarian")
            only = f"{both['only the first right']} / {both['only the second right']} ({_p(both)})" if both else "–"
            rows.append([label, *map(percent, shares), only])
    return table(["Both sentences right", "command / the same with a part missing", "car / the same for a room at home",
                  "German / the same in Bavarian", "only German right / only Bavarian right"], rows)


def traps(scores: dict) -> str:
    """False actions for every kind of trap in T5."""
    systems = [name for name in ("rules", "embed", OURS, "two must agree") if name in scores["traps"]]
    rows = [[CATEGORIES[tag], *(percent(scores["traps"][name][tag]) for name in systems)]
            for tag in scores["traps"][systems[0]]]
    return table(["False actions in T5", *(NAMES[name].replace("**", "") for name in systems)], rows)


def effects(scores: dict) -> str:
    """What the unwanted actions of all tests would do."""
    systems = [name for name in ("rules", "embed", OURS, "two must agree") if name in scores["unwanted actions by effect"]]
    found = scores["unwanted actions by effect"]
    rows = [[effect, *(rounded(found[name][effect] / 100) for name in systems)] for effect in EFFECTS]
    return table(["Unwanted actions per 100 sentences", *(NAMES[name].replace("**", "") for name in systems)], rows)


def checks(scores: dict, settings: dict) -> str:
    """How many mistakes of the published model every check of the validator stops, and how many right actions."""
    dev, tests = settings["systems"][OURS]["stopped by the validator"], scores["stopped by the validator"][OURS]
    kinds = ("mistakes stopped", "right actions stopped")
    rows = [[label, *(str(found[name][kind]) for found in (dev, tests) for kind in kinds)] for name, label in CHECKS.items()]
    return table(["Check of the validator (without the threshold)", "Development: mistakes stopped", "right actions stopped",
                  "T1, T3, T5: mistakes stopped", "right actions stopped"], rows)


def parts(scores: dict) -> str:
    """What happens if one part is taken away."""
    tests, unchecked = scores["tests"], {OURS: scores[f"{OURS} without the validator"]}
    versions = [("Complete system", tests, OURS, "threshold"), ("without the threshold", tests, OURS, "always"),
                ("without the checks of the validator", unchecked, OURS, "threshold"),
                ("answer format without ask and decline", tests, "without exits", "threshold"),
                ("the same without the threshold", tests, "without exits", "always"),
                ("trained without ask and decline", tests, "act-only", "threshold"),
                ("the same without the threshold", tests, "act-only", "always")]
    must_not, commands = (("t1", "all", ""), ("t1b", "all", ""), ("t5", "all", "")), (("t1", "all", ""), ("t3", "all", ""))
    rows = [[label, *(percent(c.get("false action")) for c in _cells(source, name, must_not, mode)),
             *map(_action, _cells(source, name, commands, mode))]
            for label, source, name, mode in versions if name in source]
    return table(["", "False actions: T1", "T1b part missing", "T5 traps", "Right (wrong) action: T1", "T3 home to car"], rows)


def test_sets(data: dict) -> str:
    """Where every test sentence comes from."""
    rows = []
    for name, source in SOURCES.items():
        found = data["tests"][name]
        kinds = {kind: sum(n for key, n in found.items() if key.endswith(f" {kind}")) for kind in ("act", "ask", "decline")}
        rows.append([f"T{name[1:]}: {source}", str(found["sentences"]), *(str(kinds[k]) for k in ("act", "ask", "decline"))])
    return table(["Test", "Sentences", "Act", "Ask", "Decline"], rows)


def waiting(speed: dict) -> str:
    """Waiting time and memory; if a system was measured several times, the middle one of the values."""
    keys = ("median ms", "95 % faster than ms", "median ms without the stored prompt", "memory MB", "file MB")
    rows = []
    for name, run in middle_values(speed).items():
        numbers = [f"{run[key]:,}" if key in run else "–" for key in keys]
        rows.append([NAMES[name].replace(" (in the demo)", ""), *numbers])
    header = ["One sentence after the other", "Half of the answers within (ms)", "95 % within (ms)",
              "Half within, prompt not stored (ms)", "Memory (MB)", "File (MB)"]
    return table(header, rows)


def card(scores: dict) -> str:
    """The most important numbers of the published file for the model card."""
    rows = []
    for test, group, title in (*MUST_NOT, *MORE):
        cell = scores["tests"][OURS].get(test, {}).get(group, {}).get("threshold", {})
        if cell:
            shares = (percent(cell[name]) for name in ("false action", "wrong action", "coverage"))
            rows.append([title, f"{cell['sentences']:,}", *shares])
    header = ["Test (4 bit file, with threshold and validator)", "Sentences", "False actions", "Wrong actions", "Coverage"]
    return table(header, rows)


def parity(found: dict) -> str:
    """How much the smaller files differ from the 16 bit model."""
    rows = [[name, *(f"{v:,}" if isinstance(v, int) else str(v) for v in values.values())] for name, values in found.items()]
    *others, last = next(iter(found.values()))
    return table(["File", *others, f"{last} (only the same answers)"], rows)


def functions() -> str:
    """All functions with their arguments."""
    lines = ["| Function | What it does | Arguments |", "| --- | --- | --- |"]
    for f in FUNCTIONS:
        args = "; ".join(f"`{a.name}`: " + (", ".join(a.choices) if a.choices else a.about if a.kind == "text"
                                            else f"{a.low:g} to {a.high:g}") for a in f.args)
        lines.append(f"| `{f.name}` | {f.about} | {args or '–'} |")
    return "\n".join(lines)


def checked_by_a_person() -> str:
    """The result of `car_llm.agreement`, or the sentence that this check is still open."""
    if not AGREEMENT.exists():
        return "- The labels of T5 and the selection of the sentences for T1b are **not reviewed by a person yet**."
    found = json.loads(AGREEMENT.read_text(encoding="utf-8"))
    return (f"- A person decided {found['sentences']} sentences of T5 without seeing the labels: the same decision for "
            f"{percent(found['same decision'])} (kappa {found['kappa']}). The selection of the sentences for T1b is not reviewed "
            "by a person yet.")


def blocks() -> dict[str, str]:
    """All parts of the README that are made by this script."""
    scores, data, speed, settings, same, patterns = (json.loads(path.read_text(encoding="utf-8")) for path in (
        SCORES, RESULTS / "data.json", RESULTS / "speed.json", SETTINGS, RESULTS / "parity.json", RESULTS / "patterns.json"))
    return {"FALSE": false_actions(scores, settings), "NOTES": notes(scores, settings), "MORE": more_false_actions(scores),
            "COMPARE": comparisons(scores), "FALSEPAIRS": by_language(scores, "false action", BY_LANGUAGE),
            "RIGHTPAIRS": by_language(scores, "right action", RIGHT_PAIRS), "OPEN": without_threshold(scores),
            "TRAINING": training(data, patterns), "RIGHT": right_actions(scores),
            "TWINS": twins(scores), "TRAPS": traps(scores),
            "EFFECTS": effects(scores), "PARTS": parts(scores), "CHECKS": checks(scores, settings),
            "TESTS": test_sets(data), "SPEED": waiting(speed),
            "FUNCTIONS": functions(), "CHECK": checked_by_a_person(), "CARD": card(scores), "PARITY": parity(same)}


def fill(text: str, tables: dict[str, str]) -> str:
    """The text with fresh tables."""
    for name, content in tables.items():
        place = re.compile(f"(<!-- {name}:START -->\n).*?(<!-- {name}:END -->)", re.S)
        text, found = place.subn(lambda m, c=content: f"{m[1]}{c}\n{m[2]}", text)
        assert found == 1, f"there is no place for {name}"
    return text


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args, tables = parser.parse_args(), blocks()
    check(README.read_text(encoding="utf-8") + CARD.read_text(encoding="utf-8"))
    for path in (README, CARD):
        old = path.read_text(encoding="utf-8")
        new = fill(old, {name: text for name, text in tables.items() if (name in IN_CARD) == (path == CARD)})
        if args.check and new != old:
            raise SystemExit(f"{path.name} does not show the numbers from results/; run python -m car_llm.readme")
        if not args.check:
            path.write_bytes(new.encode("utf-8"))
    print("README.md and MODEL_CARD.md show the numbers from results/")


if __name__ == "__main__":
    main()
