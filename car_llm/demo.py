"""The demo: a small web page on this computer with a simulated car.

    python -m car_llm.demo              # then open http://127.0.0.1:8000
    python -m car_llm.demo --record     # asks the model all examples again and saves its answers

With the model file and llama.cpp every sentence works. Without them the page answers the examples with the saved, real
answers of the model.
"""

from __future__ import annotations

import argparse
import json
import webbrowser
from contextlib import nullcontext
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock

from car_llm.car import Car
from car_llm.collect import MODELS, SETTINGS, SYSTEMS, confidences
from car_llm.decision import Decision
from car_llm.functions import json_schema
from car_llm.llama import LlamaServer, server
from car_llm.prompts import short_prompt
from car_llm.replies import reply
from car_llm.report import OURS
from car_llm.settings import SERVER, write_json
from car_llm.text import language, normalise
from car_llm.validator import RUN, check

HERE = Path(__file__).parent / "page"
SAVED = HERE / "answers.json"
EXAMPLES = HERE / "examples.json"


class Assistant:
    """Sentence in, decision and new state of the car out."""

    def __init__(self, model: LlamaServer | None) -> None:
        self.model, self.car, self.lock = model, Car(), Lock()
        self.saved = json.loads(SAVED.read_text(encoding="utf-8")) if SAVED.exists() else {"threshold": 0, "answers": {}}
        # The language of a short sentence is only a guess, but for the examples it is known. Bavarian gets German replies.
        self.known = {normalise(e, language(e)): "en" if group == "English" else "de"
                      for group, examples in json.loads(EXAMPLES.read_text(encoding="utf-8")).items() for e in examples}

    def ask_model(self, text: str) -> dict | None:
        """The answer of the running model, or the saved one."""
        if self.model is None:
            return self.saved["answers"].get(text)
        answer, tokens, probabilities, milliseconds = self.model.answer(short_prompt(text), json_schema())
        return {"answer": answer, "sure": confidences(tokens, probabilities), "ms": round(milliseconds)}

    def say(self, sentence: str) -> dict:
        """Everything that the page shows for one sentence."""
        lang = language(sentence)
        text = normalise(sentence[:200], lang)
        if not text:
            return {"error": "I did not hear any words.", "car": self.car.state()}
        with self.lock:
            found = self.ask_model(text)
            if found is None:
                return {"error": "The model is not running, so only the examples work here. The README says how to start it.",
                        "car": self.car.state()}
            sure, threshold = found["sure"][self.saved.get("sure", "all")], self.saved["threshold"]
            verdict = check(Decision.from_json(found["answer"]), text, self.car, sure, threshold)
            if verdict.action == RUN:
                self.car.apply(verdict.function, verdict.args)
            return {"heard": text, "answer": found["answer"], "action": verdict.action, "reason": verdict.reason, "sure": sure,
                    "threshold": threshold, "ms": found["ms"], "car": self.car.state(),
                    "reply": reply(verdict, self.known.get(text, lang))}

    def record(self) -> None:
        """Saves the answers of the running model to all examples, and the settings from the development sentences."""
        texts = [normalise(e, language(e)) for group in json.loads(EXAMPLES.read_text(encoding="utf-8")).values() for e in group]
        self.ask_model(texts[0])                                            # the first answer is slower (loading)
        chosen = json.loads(SETTINGS.read_text(encoding="utf-8"))["systems"][OURS]
        write_json(SAVED, {"sure": chosen["confidence"], "threshold": chosen["threshold"],
                           "answers": {text: self.ask_model(text) for text in texts}})


def handler(assistant: Assistant) -> type[BaseHTTPRequestHandler]:
    """The few addresses of the web page."""

    class Handler(BaseHTTPRequestHandler):
        def send(self, body: bytes, kind: str = "application/json", code: int = 200) -> None:
            self.send_response(code)
            self.send_header("Content-Type", f"{kind}; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:                                           # noqa: N802
            if self.path.split("?")[0] == "/":
                self.send((HERE / "index.html").read_bytes(), "text/html")
            elif self.path == "/start":
                examples = json.loads(EXAMPLES.read_text(encoding="utf-8"))
                state = {"car": assistant.car.state(), "live": assistant.model is not None, "examples": examples}
                self.send(json.dumps(state).encode())
            else:
                self.send(b"{}", code=404)

        def do_POST(self) -> None:                                          # noqa: N802
            length = int(self.headers.get("Content-Length", 0))
            try:
                body = json.loads(self.rfile.read(min(length, 10_000)))
            except ValueError:
                body = {}
            if self.path == "/say":
                self.send(json.dumps(assistant.say(str(body.get("text", "")))).encode())
            elif self.path == "/car":                                       # the two controls for the rules of the validator
                if body.get("reset"):
                    assistant.car = Car()
                assistant.car.speed = max(0, min(200, int(body.get("speed", assistant.car.speed))))
                assistant.car.child_lock = bool(body.get("child_lock", assistant.car.child_lock))
                self.send(json.dumps({"car": assistant.car.state()}).encode())
            else:
                self.send(b"{}", code=404)

        def log_message(self, *args: object) -> None:
            """No line on the console for every request."""

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--model", type=Path, default=MODELS / SYSTEMS[OURS].file)
    parser.add_argument("--saved", action="store_true", help="use the saved answers even if the model is there")
    parser.add_argument("--record", action="store_true", help="save the answers to all examples and stop")
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    live = args.model.exists() and SERVER.exists() and not args.saved
    with server(args.model, context=1024) if live else nullcontext() as model:
        assistant = Assistant(model)
        if args.record:
            if not live:
                raise SystemExit("The model file or llama.cpp is missing, so there is nothing to record.")
            assistant.record()
            return
        address = f"http://127.0.0.1:{args.port}"
        print(f"{address}  ({'model ' + args.model.name if live else 'saved answers, only the examples work'}; stop with Ctrl+C)")
        if not args.no_browser:
            webbrowser.open(address)
        try:
            ThreadingHTTPServer(("127.0.0.1", args.port), handler(assistant)).serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
