"""The demo: a small web page on this computer with a simulated car that you can talk to.

    python -m car_llm.demo              # opens http://127.0.0.1:8000
    python -m car_llm.demo --record     # asks the model all examples again and saves its answers

With the model file and llama.cpp you can write your own sentences. Without them the page answers only the examples, with the
saved, real answers of the model.
"""

from __future__ import annotations

import argparse
import json
import os
import traceback
import webbrowser
from contextlib import ExitStack, suppress
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from car_llm.collect import MODELS, SYSTEMS
from car_llm.dialog import EXAMPLES, Dialog
from car_llm.llama import LlamaServer, server
from car_llm.reader import PAGE
from car_llm.report import OURS
from car_llm.settings import SERVER

STOPPED = "The model has stopped. Please start the demo again."
BROKEN = "Something went wrong in the program of the demo. Please try it with other words."
NOT_STARTED = ("The model could not be started ({}). Is the file complete, and is enough memory free? "
               "With --saved the examples also work without the model.")


class PageServer(ThreadingHTTPServer):
    """On Windows two programs could otherwise use the same address, and the browser would still show the older one."""

    allow_reuse_address = os.name != "nt"


def handler(dialog: Dialog) -> type[BaseHTTPRequestHandler]:
    """The few addresses of the web page."""

    class Handler(BaseHTTPRequestHandler):
        def handle(self) -> None:
            with suppress(ConnectionError):                                 # the page was closed while it still sent something
                super().handle()

        def is_own_page(self) -> bool:
            """Another web page in the same browser must not talk to the car, also not under a borrowed address or with a link."""
            host = self.headers.get("Host", "")
            name, _, port = host.partition(":")
            link = self.path != "/" and self.headers.get("Sec-Fetch-Site") not in (None, "none", "same-origin")
            return (name in ("127.0.0.1", "localhost") and (port or "80") == str(self.server.server_port)
                    and self.headers.get("Origin") in (None, f"http://{host}") and not link)

        def send(self, body: bytes, kind: str = "application/json", code: int = 200) -> None:
            with suppress(ConnectionError):                                 # the page was closed or loaded again
                self.send_response(code)
                self.send_header("Content-Type", f"{kind}; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        def do_GET(self) -> None:                                           # noqa: N802
            if not self.is_own_page():
                self.send(b"{}", code=403)
            elif self.path.split("?")[0] == "/":
                self.send((PAGE / "index.html").read_bytes(), "text/html")
            elif self.path == "/start":
                examples, live = json.loads(EXAMPLES.read_text(encoding="utf-8")), dialog.reader.model is not None
                self.send(json.dumps({"car": dialog.start(), "live": live, "examples": examples}).encode())
            else:
                self.send(b"{}", code=404)

        def do_POST(self) -> None:                                          # noqa: N802
            try:
                length = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(max(0, min(length, 10_000))))
            except (ValueError, RecursionError):                            # no JSON, or thousands of brackets
                body = None
            if not self.is_own_page():
                self.send(b"{}", code=403)
            elif not isinstance(body, dict):
                self.send(b"{}", code=400)
            elif self.path == "/say":
                try:
                    answer = dialog.say(str(body.get("text", "")))
                except Exception as error:                                  # the page must not look as if the program were dead
                    stopped = isinstance(error, OSError)                    # llama.cpp was closed
                    if not stopped:
                        traceback.print_exc()
                    answer = {"error": STOPPED if stopped else BROKEN, "car": dialog.state()}
                self.send(json.dumps(answer).encode())
            elif self.path == "/car":
                car = dialog.set_car(bool(body.get("reset")), body.get("speed"), body.get("child_lock"))
                self.send(json.dumps({"car": car}).encode())
            else:
                self.send(b"{}", code=404)

        def log_message(self, *args: object) -> None:
            """No line on the console for every request."""

    return Handler


def open_page(dialog: Dialog, port: int) -> PageServer:
    """The page at this port, or at one of the next ones if another program uses it."""
    for number in range(port, port + 20):
        try:
            return PageServer(("127.0.0.1", number), handler(dialog))
        except OSError:
            continue
    raise SystemExit(f"The ports {port} to {port + 19} are all in use. Choose another one with --port.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--model", type=Path, default=MODELS / SYSTEMS[OURS].file)
    parser.add_argument("--saved", action="store_true", help="use the saved answers even if the model is there")
    parser.add_argument("--record", action="store_true", help="save the answers to all examples and stop")
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    with ExitStack() as stack:
        model: LlamaServer | None = None
        if args.saved:
            print("Saved answers: only the examples work.")
        elif not (args.model.exists() and SERVER.exists()):
            print(f"Only the examples work, because one of these files is missing:\n  {args.model}\n  {SERVER}")
        else:
            print("Loading the model ...", flush=True)
            try:
                model = stack.enter_context(server(args.model, context=1024))
            except (RuntimeError, OSError) as error:                        # also if the download was not complete
                raise SystemExit(NOT_STARTED.format(error)) from None
        dialog = Dialog(model)
        if args.record:
            if model is None:
                raise SystemExit("Without the model there is nothing to record.")
            dialog.record()
            return
        page = stack.enter_context(open_page(dialog, args.port))
        address = f"http://127.0.0.1:{page.server_port}"
        print(f"The demo is at {address} - stop it with Ctrl+C or close this window.", flush=True)
        if not args.no_browser:
            webbrowser.open(address)
        try:
            page.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
