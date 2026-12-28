"""The web page of the demo."""

import json
import re
import threading
from contextlib import closing, nullcontext
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from time import sleep
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest
from table import TableModel

from car_llm import actions, answers, conversation, demo, dialog, overlooked, reader, settings, validator
from car_llm.car import Car
from car_llm.demo import open_page
from car_llm.dialog import EXAMPLES, Dialog
from car_llm.llama import free_port
from car_llm.reader import PAGE, SAVED
from car_llm.replies import CONFIRM, REASONS
from car_llm.text import normalise
from car_llm.words import spoken

GROUPS = json.loads(EXAMPLES.read_text(encoding="utf-8"))
PAGE_TEXT = (PAGE / "index.html").read_text(encoding="utf-8")


def test_the_examples_work_without_a_model():
    """Every example of the page has a saved, real answer of the model, and a reply in its own language."""
    examples = {sentence: "de" if name == "Deutsch" else "en" for name, group in GROUPS.items() for sentence in group}
    assert set(GROUPS) == {"Deutsch", "English"}
    assert {normalise(e, language) for e, language in examples.items()} == set(json.loads(SAVED.read_text(encoding="utf-8")))
    car = Dialog(None)
    for sentence, language in examples.items():
        answer = car.say(sentence)
        assert answer["action"] in ("run", "tell", "ask", "refuse") and answer["reply"]
        assert car.language == language == spoken(answer["reply"], "")


def test_without_a_model_other_sentences_get_no_answer():
    assert Dialog(None).say("a sentence that nobody has saved")["error"].startswith("The model is not running")


def test_the_page_can_explain_every_reason():
    """The code gives reasons like (ASK, "unsure"). The page has a sentence for each of them, and no other ones."""
    modules = (actions, answers, conversation, dialog, overlooked, reader, validator)
    code = "".join(Path(module.__file__).read_text(encoding="utf-8") for module in modules)
    given = re.findall(r'[(=]\s?(?:RUN|ASK|REFUSE|"tell"), "(\w+)"', code)
    reasons = {*given, *CONFIRM, *REASONS}
    explained = set(re.findall(r'(\w+):"', PAGE_TEXT[PAGE_TEXT.index("const REASONS"):PAGE_TEXT.index("const HEAT")]))
    assert explained == reasons - {"no_answer", "other_part"} | {"two_commands"}                 # these two are only notes


def test_the_script_of_the_page_only_uses_parts_that_exist():
    used = set(re.findall(r'\$\("([\w-]+)"\)', PAGE_TEXT))
    parts = {f"{start}-{area}" for start in ("temp", "fan", "seat", "light") for area in Car().temperature}
    parts |= {f"{start}-{window}" for start in ("win", "open") for window in Car().windows if window != "sunroof"}
    parts |= {f"c-{card}" for card in re.findall(r'card\("(\w+)"', PAGE_TEXT)}
    assert used and used | parts <= set(re.findall(r'id="([\w-]+)"', PAGE_TEXT))


@pytest.fixture
def car():
    return Dialog(None)


@pytest.fixture
def address(car):
    """A running page without a model."""
    with open_page(car, free_port()) as page:
        threading.Thread(target=page.serve_forever, args=(0.01,), daemon=True).start()               # so it stops at once
        yield f"http://127.0.0.1:{page.server_port}"
        page.shutdown()


def get(address, content=None):
    data = content if content is None or isinstance(content, bytes) else json.dumps(content).encode()
    with urlopen(Request(address, data), timeout=10) as answer:
        return answer.read().decode()


def test_the_web_server(address):
    assert "<title>Car commands</title>" in get(f"{address}/?say=hello")
    start = json.loads(get(f"{address}/start"))
    assert (start["live"], start["examples"]) == (False, GROUPS)
    assert json.loads(get(f"{address}/say", {"text": "Play some jazz"}))["car"]["media"] == "jazz"
    assert json.loads(get(f"{address}/car", {"speed": 999, "child_lock": True}))["car"]["speed"] == 200
    assert json.loads(get(f"{address}/car", {"speed": 5}))["car"]["child_lock"]                  # it was not mentioned
    assert json.loads(get(f"{address}/car", {"reset": True}))["car"]["media"] == "radio"


@pytest.mark.parametrize("path, content, code", [
    ("/other", None, 404), ("/other", {"text": "hello"}, 404), ("/say", b"this is not JSON", 400), ("/say", b"\xff\xfe", 400),
    ("/say", ["a", "list"], 400), ("/car", b"", 400), ("/say", b"[" * 9999, 400),
])
def test_requests_that_the_page_never_sends(address, path, content, code):
    with pytest.raises(HTTPError) as error:
        get(address + path, content)
    with closing(error.value):
        assert error.value.code == code
    assert json.loads(get(f"{address}/say", {"text": "Play some jazz"}))["car"]["media"] == "jazz"              # it still works


@pytest.mark.parametrize("length", ["-1", "many"])
def test_a_request_with_a_wrong_length(address, length):
    with closing(HTTPConnection(address.partition("//")[2], timeout=10)) as connection:
        connection.putrequest("POST", "/say")
        connection.putheader("Content-Length", length)
        connection.endheaders()
        assert connection.getresponse().status == 400


def test_the_page_says_that_the_model_has_stopped(address, car):
    class Closed:
        def answer(self, *args, **options):
            raise ConnectionRefusedError

    car.reader.model = Closed()
    answer = json.loads(get(f"{address}/say", {"text": "Open the window"}))
    assert answer["error"] == "The model has stopped. Please start the demo again."
    assert answer["car"]["media"] == "radio"


def test_the_page_says_that_the_program_has_a_mistake(address, car, monkeypatch, capsys):
    monkeypatch.setattr(car, "say", lambda text: {}["a mistake"])
    assert json.loads(get(f"{address}/say", {"text": "Open the window"}))["error"].startswith("Something went wrong")
    assert "KeyError: 'a mistake'" in capsys.readouterr().err                   # with the details on the console


@pytest.mark.parametrize("names", [
    {"Host": "example.org"}, {"Host": "example.org:{port}"}, {"Host": "127.0.0.1:1"}, {"Host": "127.0.0.1"}, {"Host": ""},
    {"Origin": "http://example.org"}, {"Origin": "null"}, {"Origin": "http://127.0.0.1:1"}, {"Origin": "https://127.0.0.1:{port}"},
    {"Sec-Fetch-Site": "cross-site"}, {"Sec-Fetch-Site": "same-site"},
])
@pytest.mark.parametrize("path", ["/start", "/say", "/car"])
def test_other_web_pages_cannot_talk_to_the_car(address, car, names, path):
    """A page from the internet, open in the same browser, could otherwise send commands and read the calendar."""
    port = address.rpartition(":")[2]
    names = {name: value.format(port=port) for name, value in names.items()}
    content = None if path == "/start" else b'{"text": "Play some jazz", "speed": 50}'
    with pytest.raises(HTTPError) as error:
        urlopen(Request(address + path, content, names), timeout=10)
    with closing(error.value):
        assert (error.value.code, error.value.read()) == (403, b"{}")
    assert (car.car.media, car.car.speed) == ("radio", 0)


def test_the_page_can_talk_to_the_car_under_both_names(address):
    port = address.rpartition(":")[2]
    for host in (f"127.0.0.1:{port}", f"localhost:{port}"):
        names = {"Host": host, "Origin": f"http://{host}"}
        with urlopen(Request(f"{address}/say", b'{"text": "Play some jazz"}', names), timeout=10) as answer:
            assert json.load(answer)["car"]["media"] == "jazz"


def test_a_link_on_another_web_page_can_open_the_page(address):
    with urlopen(Request(address, headers={"Sec-Fetch-Site": "cross-site"}), timeout=10) as answer:
        assert "<title>Car commands</title>" in answer.read().decode()


def test_a_page_that_was_closed_before_the_answer(car):
    """No long error message on the console: the browser does that whenever somebody loads the page again."""
    class Closed(demo.handler(car)):
        path, server, close_connection = "/start", type("Server", (), {"server_port": 80}), True
        headers, request_version, requestline = {"Host": "localhost"}, "HTTP/1.1", ""

        def __init__(self):
            self.wfile = self

        def write(self, data):
            raise ConnectionAbortedError

    Closed().do_GET()


def test_a_page_that_was_closed_before_its_request(car, monkeypatch):
    def reset(self):
        raise ConnectionResetError

    monkeypatch.setattr(BaseHTTPRequestHandler, "handle", reset)
    page = demo.handler(car)
    page.handle(page.__new__(page))                                         # again no long error message


def test_only_this_computer_can_open_the_page():
    with open_page(Dialog(None), free_port()) as page:
        assert page.server_address[0] == "127.0.0.1"


def test_a_very_long_request(address):
    with pytest.raises(HTTPError) as error:
        get(f"{address}/say", {"text": "open " * 5000})
    with closing(error.value):
        assert error.value.code == 400


def test_one_sentence_after_the_other(car):
    """Two tabs of the browser talk to the same car. The second sentence waits until the car has done the first one."""
    inside, both = threading.Event(), []

    class Slow(TableModel):
        def answer(self, *args, **options):
            both.append(inside.is_set())
            inside.set()
            sleep(0.05)
            inside.clear()
            return super().answer(*args, **options)

    car.reader.model = Slow({})
    threads = [threading.Thread(target=car.say, args=(f"Do something {name}",)) for name in ("nice", "good", "new")]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(both) >= 3 and not any(both)


def test_a_second_demo_takes_the_next_free_port(address):
    port = int(address.rsplit(":", 1)[1])
    with open_page(Dialog(None), port) as second:
        assert port < second.server_port < port + 20


@pytest.fixture
def start(tmp_path, monkeypatch, capsys):
    """Starts the program with a table instead of the model. Returns what it printed and which pages it opened."""
    def run(*options, files=("model.gguf", "llama-server.exe"), load=lambda file, context: nullcontext(TableModel({}))):
        for file in files:
            (tmp_path / file).touch()
        opened = []
        monkeypatch.setattr("sys.argv", ["demo", "--port", str(free_port()), "--model", str(tmp_path / "model.gguf"), *options])
        monkeypatch.setattr(demo, "SERVER", tmp_path / "llama-server.exe")
        monkeypatch.setattr(demo, "server", load)
        monkeypatch.setattr(demo.webbrowser, "open", opened.append)
        monkeypatch.setattr(demo.PageServer, "serve_forever", lambda self: (_ for _ in ()).throw(KeyboardInterrupt))
        demo.main()
        return capsys.readouterr().out, opened
    return run


def test_the_program_opens_the_page_with_the_model(start):
    words, opened = start()
    assert words.startswith("Loading the model ...") and len(opened) == 1 and f"The demo is at {opened[0]} -" in words


@pytest.mark.parametrize("options, files, words", [
    (["--saved"], ("model.gguf", "llama-server.exe"), "Saved answers: only the examples work."),
    ([], ("model.gguf",), "Only the examples work, because one of these files is missing:"),
    ([], ("llama-server.exe",), "Only the examples work, because one of these files is missing:"),
])
def test_the_program_works_without_the_model(start, options, files, words):
    printed, opened = start("--no-browser", *options, files=files)
    assert printed.startswith(words) and "Loading" not in printed and not opened


@pytest.mark.parametrize("error", [RuntimeError("it stopped with code 1"), OSError("it stopped with code 1")])
def test_a_model_that_does_not_start(start, error):
    """Windows says OSError if llama-server.exe is not complete."""
    def broken(file, context):
        raise error

    with pytest.raises(SystemExit, match="could not be started .it stopped with code 1.. Is the file complete"):
        start(load=broken)


def test_the_program_can_save_new_answers(start, tmp_path, monkeypatch):
    monkeypatch.setattr(dialog, "SAVED", tmp_path / "answers.json")
    with pytest.raises(SystemExit, match="nothing to record"):
        start("--record", files=())
    assert start("--record")[1] == []
    assert set(json.loads((tmp_path / "answers.json").read_text(encoding="utf-8"))) == set(Dialog(None).reader.saved)


def test_the_work_folder_can_stand_in_a_file(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "REPO", tmp_path)
    monkeypatch.delenv("CAR_LLM_WORK", raising=False)
    assert settings._folder("CAR_LLM_WORK", tmp_path / "work") == tmp_path / "work"
    (tmp_path / ".env").write_text("# my folder\nCAR_LLM_WORK = D:/car_llm\n", encoding="utf-8")
    assert settings._folder("CAR_LLM_WORK", tmp_path / "work").as_posix() == "D:/car_llm"
    (tmp_path / ".env").write_text('CAR_LLM_WORK="D:/my folder"\n', encoding="utf-16")          # by "echo ... > .env"
    assert settings._folder("CAR_LLM_WORK", tmp_path / "work").as_posix() == "D:/my folder"
    monkeypatch.setenv("CAR_LLM_WORK", "E:/other")
    assert settings._folder("CAR_LLM_WORK", tmp_path / "work").as_posix() == "E:/other"
