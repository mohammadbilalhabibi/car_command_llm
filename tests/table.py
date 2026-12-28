"""A table instead of the language model, for tests of the code around it."""

import json

from car_llm.functions import json_schema


class TableModel:
    """Gives fixed answers: sentence -> (answer, how sure it is). It declines everything else, and is sure about it."""

    def __init__(self, answers, guesses=None):
        self.answers, self.guesses, self.asked = answers, guesses or {}, []

    def answer(self, prompt, schema, stored=True):
        text, again = prompt.split(">", 1)[1].rsplit("<", 1)[0], schema != json_schema()
        self.asked.append((text, again, stored))
        call, sure = (self.guesses.get(text), 1.0) if again else self.answers.get(text, ({"decline": True}, 1.0))
        return json.dumps(call), [json.dumps(call)], [sure], 100.0


def act(function, sure=0.99, **args):
    """An answer of the model that calls a function."""
    return {"act": function, **args}, sure
