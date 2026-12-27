"""Runs a model file (GGUF) with the server of llama.cpp and asks it for answers.

The answers of the tuned model are forced into the JSON schema of the functions, so they can always be read. Every token
comes with its probability; from these the confidence is made.
"""

from __future__ import annotations

import json
import math
import socket
import subprocess
import time
import urllib.request
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

from car_llm.settings import SERVER


def _post(url: str, body: dict | None = None, timeout: float = 1200) -> dict:
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(url, data, {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as reply:
        return json.load(reply)


def free_port() -> int:
    """A port that nobody uses, so that an answer can never come from another server that is still running."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


@contextmanager
def server(model: Path, threads: int = 4, parallel: int = 1, context: int = 512) -> Iterator[LlamaServer]:
    """Starts the server on this computer only, waits until the model is loaded, and stops it at the end."""
    port = free_port()
    command = [str(SERVER), "-m", str(model), "--host", "127.0.0.1", "--port", str(port), "-t", str(threads),
               "-np", str(parallel), "-c", str(context * parallel), "--cache-ram", "0", "--no-webui"]
    process = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(600):
            if process.poll() is not None:
                raise RuntimeError(f"the server stopped with code {process.returncode}")
            try:
                if _post(f"http://127.0.0.1:{port}/health", timeout=2).get("status") == "ok":
                    break
            except OSError:
                time.sleep(0.2)
        else:
            raise RuntimeError("the server did not load the model in time")
        yield LlamaServer(port, process.pid, parallel)
    finally:
        process.terminate()
        process.wait(timeout=20)


class LlamaServer:
    """A running server."""

    def __init__(self, port: int, pid: int = 0, parallel: int = 1) -> None:
        self.url, self.pid, self.parallel = f"http://127.0.0.1:{port}/completion", pid, parallel

    def answer(self, prompt: str, schema: dict | None = None, stop: str | None = None,
               longest: int = 80, stored: bool = True) -> tuple[str, list[str], list[float], float]:
        """The most likely answer, its tokens with their probabilities, and the time in milliseconds.

        With a JSON schema the answer always fits it; without one the model writes freely until `stop`. With `stored` the server
        keeps the beginning of the last prompt (the list of functions) and reads only what is new.
        """
        body: dict = {"prompt": prompt, "temperature": 0, "n_predict": longest, "n_probs": 1, "cache_prompt": stored}
        if schema:
            body["json_schema"] = schema
        if stop:
            body["stop"] = [stop]
        begin = time.perf_counter()
        reply = _post(self.url, body)
        milliseconds = 1000 * (time.perf_counter() - begin)
        tokens = reply.get("completion_probabilities", [])
        return reply["content"], [t["token"] for t in tokens], [math.exp(t["logprob"]) for t in tokens], milliseconds

    def answers(self, prompts: list[str], schema: dict | None = None,
                stop: str | None = None) -> Iterator[tuple[str, list[str], list[float], float]]:
        """Answers to many prompts, several at the same time (the times are then no real waiting times)."""
        with ThreadPoolExecutor(self.parallel) as pool:
            yield from pool.map(lambda prompt: self.answer(prompt, schema, stop), prompts)
