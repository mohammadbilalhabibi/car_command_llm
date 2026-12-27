"""Asks one system all sentences of the tests and saves its raw answers (one file per system and test).

    python -m car_llm.collect rules t1 t3 t4 t5         # systems: see SYSTEMS below; "dev" is the development split

A run that was interrupted continues where it stopped; delete the file in results/answers to ask everything again. The Bavarian
sentences of t2 and t2b are not published here, so their answers are saved without the words of the driver, but with the outcome.
A system can only answer a test after its settings and a checksum of its files are written down (see report.py).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from functools import partial
from pathlib import Path

from car_llm.data.example import Example, read_jsonl
from car_llm.data.frozen import PRIVATE, load_test
from car_llm.decision import DECLINE, Decision
from car_llm.download import checksum
from car_llm.functions import BY_NAME, json_schema
from car_llm.metrics import FUNCTION_ONLY, judge
from car_llm.prompts import END_OF_CALL, short_prompt, tool_prompt
from car_llm.settings import RESULTS, WORK
from car_llm.validator import RUN, check

MODELS = WORK / "models"
SETTINGS = RESULTS / "before_tests.json"
CODE = ("collect.py", "llama.py", "embed.py", "prompts.py", "functions.py", "decision.py", "text.py", "rules.py", "rules.txt",
        "validator.py", "car.py", "metrics.py", "data/example.py", "data/frozen.py")      # decides about answers and scores
BOTH = "two must agree"                        # the tuned model with the classifier as a second opinion (see report.py)


@dataclass(frozen=True)
class Model:
    """A language model: its file, the answers that it may give, and how many of the sentences it is asked."""

    file: str
    schema: dict | None = None
    prompt: Callable[[str], str] = short_prompt
    read: Callable[[str], Decision | None] = Decision.from_json
    stop: str | None = None
    part: float = 1.0
    dev_part: float = 1.0


def ready_made(file: str, examples: bool) -> Model:
    """A model without training by me: a long prompt in its own format, and it may write what it wants.

    It needs several seconds for a sentence, so it gets only a fixed part of them.
    """
    return Model(file, None, partial(tool_prompt, examples=examples), Decision.from_tool_call, END_OF_CALL, 0.25, 0.16)


ALL_ANSWERS = json_schema()
SYSTEMS = {
    "granite-350m": ready_made("granite-4.0-350m-Q8_0.gguf", examples=True),
    "granite-350m without examples": ready_made("granite-4.0-350m-Q8_0.gguf", examples=False),
    "granite-1b": ready_made("granite-4.0-1b-Q4_K_M.gguf", examples=True),
    "granite-1b without examples": ready_made("granite-4.0-1b-Q4_K_M.gguf", examples=False),
    "tuned-f16": Model("car-350m-f16.gguf", ALL_ANSWERS),
    "tuned-q8": Model("car-350m-Q8_0.gguf", ALL_ANSWERS),
    "tuned-q4": Model("car-350m-Q4_K_M.gguf", ALL_ANSWERS),
    "without exits": Model("car-350m-Q4_K_M.gguf", json_schema(exits=False)),
    "act-only": Model("act-only-350m-Q4_K_M.gguf", ALL_ANSWERS),
}


def confidences(tokens: list[str], probabilities: list[float]) -> dict[str, float]:
    """Three candidates for "how sure is the model"; which one is used is decided on the development sentences.

    all: probability of the whole answer. least: its least likely token. choice: only the part up to the name of the function.
    """
    texts = ["".join(tokens[:n]) for n in range(1, len(tokens) + 1)]
    length = next((n for n, text in enumerate(texts, 1) if text.count('"') >= 4 or "true" in text), len(tokens)) or 1
    return {"all": round(math.prod(probabilities), 5), "least": round(min(probabilities, default=0.0), 5),
            "choice": round(math.prod(probabilities[:length]), 5)}


def in_part(example: Example, part: float) -> bool:
    """Is the sentence in the fixed part of a test? The choice depends only on the name of its block, so pairs stay together."""
    return int(hashlib.sha256((example.block or example.id).encode()).hexdigest()[:8], 16) < part * 2**32


def questions(system: str, test: str) -> list[Example]:
    """The sentences of a test (or of the development split) that this system has to answer."""
    model = SYSTEMS.get(system)
    part = 1.0 if model is None else model.dev_part if test == "dev" else model.part
    return [e for e in load(test) if in_part(e, part)]


def same_origin(examples: list[Example]) -> dict[str, str]:
    """The block of every sentence. In t2b some German sentences were translated several times: such pairs are one block."""
    texts, first = {e.id: e.text for e in examples}, {}
    return {e.id: first.setdefault(texts[e.twin or e.id], e.block or e.id) for e in examples}


def made_with(system: str) -> str:
    """A checksum of everything that decides about the answers of a system: weights, rules and prompt."""
    code, model = Path(__file__).parent, SYSTEMS.get(system)
    if model:
        found = [checksum(MODELS / model.file), model.prompt("a sentence"), json.dumps(model.schema)]
    else:
        found = [checksum(code / "rules.txt"), checksum(code / "rules.py")]
        if system == "embed":
            found += [checksum(MODELS / "e5-classifier.npz"), checksum(MODELS / "multilingual-e5-small" / "model.safetensors")]
    return hashlib.sha256("\n".join(found).encode()).hexdigest()


def code_checksums() -> dict[str, str]:
    """All systems have to answer the tests with the same code, so it may not change after the settings are written."""
    return {name: checksum(Path(__file__).parent / name) for name in CODE}


def without_words(answer: str) -> str:
    """Keeps only choices and numbers of an answer (for sentences that may not be published)."""
    decision = Decision.from_json(answer)
    if decision and decision.kind == DECLINE:
        return Decision(DECLINE).to_json()
    if decision is None or decision.function not in BY_NAME:
        return "{}"
    known = {a.name: a for a in BY_NAME[decision.function].args}
    safe = {k: v for k, v in decision.args.items() if k in known and (
        v in known[k].choices if known[k].kind == "choice" else known[k].kind == "number" and type(v) in (int, float))}
    return Decision(decision.kind, decision.function, safe).to_json()


def outcome(example: Example, answer: str, test: str, validate: bool = True) -> dict:
    """What the car makes of an answer, and whether that was right."""
    verdict = check(Decision.from_json(answer), example.text, validate=validate)
    result, exact = judge(example, verdict, function_only=test in FUNCTION_ONLY)
    return {"kind": example.gold.kind, "wanted": example.gold.function, "acted": verdict.action == RUN,
            "function": verdict.function, "result": result, "exact": exact, "reason": verdict.reason}


def load(name: str) -> list[Example]:
    """The sentences of a test, of the development split or of an own file."""
    return read_jsonl(WORK / "data" / "dev.jsonl") if name == "dev" else load_test(name)


def ask(system: str, examples: list[Example], parallel: int = 1, threads: int = 4) -> Iterator[dict]:
    """The answers of a system in the order of the sentences."""
    texts = [e.text for e in examples]
    if system == "rules":
        from car_llm.rules import decide

        yield from ({"answer": decide(text).to_json()} for text in texts)
    elif system == "embed":
        from car_llm.embed import answers

        yield from ({"answer": d.to_json(), "sure": {"choice": round(p, 5)}} for d, p in answers(texts))
    else:
        from car_llm.llama import server

        model = SYSTEMS[system]
        context, parallel = (256, parallel) if model.prompt is short_prompt else (4096, 1)  # long prompts need much memory
        with server(MODELS / model.file, threads, parallel, context) as running:
            for text, tokens, probabilities, _ in running.answers([model.prompt(t) for t in texts], model.schema, model.stop):
                decision = model.read(text)
                yield {"answer": decision.to_json() if decision else text, "sure": confidences(tokens, probabilities)} | (
                    {} if model.schema else {"reply": text})


def answer_file(system: str, test: str) -> Path:
    """Where the answers of a system are saved; those for the development split stay outside of the repository."""
    name = system.replace(" ", "-")
    return WORK / "dev_answers" / f"{name}.jsonl" if test == "dev" else RESULTS / "answers" / name / f"{test}.jsonl"


def ready_for_tests(system: str, fixed: dict) -> None:
    """Stops if a test would be asked too early: the settings of all systems have to be written down before the first answer."""
    if missing := [name for name in ("rules", "embed", *SYSTEMS, BOTH) if name not in fixed["systems"]]:
        raise SystemExit("First the development sentences and `python -m car_llm.report --dev`, then the tests. "
                         f"Missing: {missing}")
    if system in fixed["the worse prompt on the development sentences"]:
        raise SystemExit("This version of the prompt was not chosen on the development sentences.")
    if changed := [name for name, known in code_checksums().items() if fixed["code"].get(name) != known]:
        raise SystemExit(f"The code has changed since the settings were written: {changed}")


def saved_ids(path: Path) -> set[str]:
    """The sentences that are already answered. A last line that was cut off (power failure) is removed first."""
    if not path.exists():
        return set()
    content = path.read_bytes()
    whole = content[:content.rfind(b"\n") + 1]
    if whole != content:
        path.write_bytes(whole)
    return {json.loads(line)["id"] for line in whole.decode("utf-8").splitlines()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("system")
    parser.add_argument("tests", nargs="+")
    parser.add_argument("--parallel", type=int, default=4, help="sentences at the same time")
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()
    fixed = json.loads(SETTINGS.read_text(encoding="utf-8")) if SETTINGS.exists() else {"systems": {}}
    if set(args.tests) != {"dev"}:
        ready_for_tests(args.system, fixed)
    origin = made_with(args.system)
    for test in args.tests:
        path = answer_file(args.system, test)
        path.parent.mkdir(parents=True, exist_ok=True)
        note = path.with_suffix(".origin")                                  # the answers of one file come from one version
        if test == "dev" and not path.exists():
            note.write_bytes(origin.encode())
        if origin != (note.read_text() if test == "dev" else fixed["systems"][args.system]["made with"]):
            raise SystemExit(f"{args.system} has changed since its development answers: {path}")
        done = saved_ids(path)
        examples = [e for e in questions(args.system, test) if e.id not in done]
        blocks, private = same_origin(load(test)) if test in PRIVATE else {}, WORK / "private_answers" / args.system / path.name
        with path.open("a", encoding="utf-8", newline="\n") as file:
            for number, (example, row) in enumerate(zip(examples, ask(args.system, examples, args.parallel, args.threads)), 1):
                if test in PRIVATE:                                         # the complete answer stays on this computer
                    private.parent.mkdir(parents=True, exist_ok=True)
                    with private.open("a", encoding="utf-8", newline="\n") as complete:
                        complete.write(json.dumps({"id": example.id, **row}, ensure_ascii=False) + "\n")
                    row.pop("reply", None)
                    row |= {"lang": example.lang, "block": blocks[example.id], "twin": example.twin, "tag": example.tag,
                            "checked": outcome(example, row["answer"], test), "answer": without_words(row["answer"]),
                            "unchecked": outcome(example, row["answer"], test, validate=False)}
                file.write(json.dumps({"id": example.id, **row}, ensure_ascii=False) + "\n")
                file.flush()                                                # a stopped job continues after the last whole line
                if number % 500 == 0:
                    print(f"{args.system} {test}: {number} of {len(examples)}", flush=True)
        print(f"{args.system} {test}: all {len(done) + len(examples)} answers are in {path}", flush=True)


if __name__ == "__main__":
    main()
