import json

from car_llm.demo import EXAMPLES, SAVED, Assistant
from car_llm.text import language, normalise


def test_the_page_works_without_a_model():
    """Every example of the page has a saved, real answer of the model."""
    examples = [e for group in json.loads(EXAMPLES.read_text(encoding="utf-8")).values() for e in group]
    saved = json.loads(SAVED.read_text(encoding="utf-8"))
    assert {normalise(e, language(e)) for e in examples} == set(saved["answers"])
    assistant = Assistant(None)
    for sentence in examples:
        answer = assistant.say(sentence)
        assert "error" not in answer and answer["action"] in ("run", "ask", "refuse") and answer["reply"]


def test_the_examples_get_replies_in_their_language():
    assistant = Assistant(None)
    assert assistant.say("Play some jazz")["reply"] == "now playing: jazz"
    assert assistant.say("Ruaf an Sepp o")["reply"].startswith("Das kann ich nicht")


def test_input_that_cannot_be_answered():
    assistant = Assistant(None)
    assert assistant.say("?!")["error"].startswith("I did not hear")
    assert assistant.say("a sentence that nobody has saved")["error"].startswith("The model is not running")
