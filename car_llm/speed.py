"""How long does the driver wait for an answer, and how much memory does the model need?

    python -m car_llm.speed

One sentence after the other, as in a car. The first sentences only warm the model up. The load by other programs is measured
at the same time and saved with the result, because it changes the waiting times. The sentences are from the development split.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import random
import subprocess
import sys
import time

import numpy as np
import psutil

from car_llm.collect import MODELS, SYSTEMS, load
from car_llm.llama import server
from car_llm.prompts import short_prompt
from car_llm.settings import RESULTS, SEED, write_json

SPEED = RESULTS / "speed.json"
REPEATS = {"tuned-q4": 3, "tuned-q8": 3, "tuned-f16": 1, "granite-350m without examples": 1, "granite-1b": 1}
SENTENCES, WARM_UP, THREADS = 200, 20, 4
FEW, NOT_STORED = 50, 5                   # the ready-made models need much longer for a sentence, so they get fewer of them


def processor() -> str:
    """Name of the processor."""
    if sys.platform == "win32":
        command = ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"]
        return subprocess.run(command, capture_output=True, text=True).stdout.strip()
    return platform.processor() or platform.machine()


def used(processes: list[psutil.Process]) -> float:
    """Seconds of processor time that these processes have used so far."""
    return sum(sum(p.cpu_times()[:2]) for p in processes)


def busy() -> float:
    """Seconds of processor time that all programs together have used so far."""
    times = psutil.cpu_times()
    return sum(times) - times.idle - getattr(times, "interrupt", 0) - getattr(times, "dpc", 0)


def measure(system: str, texts: list[str]) -> dict:
    """Times for all sentences after the warm-up, and the largest amount of memory of the server."""
    model, begin = SYSTEMS[system], time.perf_counter()
    short = model.prompt is short_prompt
    context, texts = (256, texts) if short else (4096, texts[:WARM_UP + FEW])
    with server(MODELS / model.file, THREADS, 1, context) as running:
        ready, me = time.perf_counter() - begin, [psutil.Process(running.pid), psutil.Process(os.getpid())]
        for text in texts[:WARM_UP]:
            running.answer(model.prompt(text), model.schema, model.stop)
        times, tokens, mine, everything, begin = [], [], used(me), busy(), time.perf_counter()
        for text in texts[WARM_UP:]:
            _, parts, _, milliseconds = running.answer(model.prompt(text), model.schema, model.stop)
            times.append(milliseconds)
            tokens.append(len(parts))
        elapsed = time.perf_counter() - begin
        others = (busy() - everything - (used(me) - mine)) / (elapsed * psutil.cpu_count())
        memory = me[0].memory_info()
        first = [] if short else [
            running.answer(model.prompt(text), model.schema, model.stop, stored=False)[-1] for text in texts[:NOT_STORED]]
    middle, high = np.percentile(times, [50, 95])
    return {"sentences": len(times), "median ms": round(float(middle)), "95 % faster than ms": round(float(high)),
            "slowest ms": round(max(times)), "memory MB": round(getattr(memory, "peak_wset", memory.rss) / 1e6),
            "file MB": round((MODELS / model.file).stat().st_size / 1e6), "seconds until ready": round(ready, 1),
            "tokens per answer": round(float(np.mean(tokens)), 1), "processor load by other programs": round(max(0.0, others), 3),
            **({"median ms without the stored prompt": round(float(np.median(first))),
                "sentences without the stored prompt": len(first)} if first else {})}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("systems", nargs="*", default=list(REPEATS))
    args = parser.parse_args()
    found = json.loads(SPEED.read_text(encoding="utf-8")) if SPEED.exists() else {}
    found["computer"] = {"processor": processor(), "threads": THREADS,
                         "memory GB": round(psutil.virtual_memory().total / 2**30, 1)}
    texts = [e.text for e in random.Random(SEED).sample(load("dev"), SENTENCES + WARM_UP)]
    for system in args.systems:
        runs = [measure(system, texts) for _ in range(REPEATS.get(system, 1))]
        found.setdefault("systems", {})[system] = runs
        write_json(SPEED, found)
        print(system, json.dumps(runs), flush=True)


if __name__ == "__main__":
    main()
