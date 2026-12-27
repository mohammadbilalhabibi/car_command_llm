"""Prompts: the plain sentence for the tuned model, and a long explanation for the models without training.

The untuned models get the functions, the rules and the examples in the format for function calls that they know from their
own training. They may also answer with plain words; then the car does nothing.
"""

from __future__ import annotations

import json

from car_llm.decision import ASK, DECLINE, Decision
from car_llm.functions import CAN_ASK, FUNCTIONS, properties

TURN = "<|start_of_role|>{}<|end_of_role|>{}<|end_of_text|>\n"
ANSWER = "<|start_of_role|>assistant<|end_of_role|>"
END = "<|end_of_text|>"
END_OF_CALL = "</tool_call>"

# Written for this prompt; none of these sentences is in the development data or in a test.
EXAMPLES = (
    ("mach mir bitte auf 23 grad", '{"act":"set_temperature","value":23}'),
    ("could you open the rear windows a tiny bit", '{"act":"set_window","change":"ajar","zone":"rear"}'),
    ("bring mich zum alten rathaus", '{"act":"navigate","destination":"alten rathaus"}'),
    ("change the seat heating please", '{"ask":"set_seat_heating"}'),
    ("trag was in den kalender ein", '{"ask":"add_event"}'),
    ("put on some smooth jazz", '{"act":"play_media","kind":"music","what":"smooth jazz"}'),
    ("schreib meiner chefin dass ich krank bin", '{"decline":true}'),
    ("leave the sunroof closed", '{"decline":true}'),
    ("als kind hatte ich immer angst im dunkeln", '{"decline":true}'),
    ("musik leiser", '{"act":"set_volume","change":"down"}'),
    ("wake me at half past five tomorrow", '{"act":"set_alarm","when":"half past five tomorrow"}'),
    ("regnet es heute noch in ulm", '{"act":"get_weather","when":"heute","place":"ulm"}'),
)


_RULES = """You are the voice control of a car. The driver speaks German, English or a German dialect. Answer every \
sentence with exactly one tool call. Call a function of the car if the driver wants it now and said everything that is needed. \
Call ask_driver if the driver wants a function, but the needed part is missing. Call decline for everything else: no function \
fits, the thing is not in the car (home, shopping, messages, wipers, mirrors), the sentence is only small talk, a story or a \
question about cars, or the driver says that something must NOT be done.
Use an argument only if the driver said it. Copy places, names, titles and times word for word from the sentence.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{}
</tools>

For each tool call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{{"name": <function-name>, "arguments": <args-json-object>}}
</tool_call>."""


def tool_list() -> str:
    """The functions of the car as JSON, one per line, and the two ways out."""
    tools = []
    for f in FUNCTIONS:
        content = {a.name: {**schema, "description": a.about} for a, schema in zip(f.args, properties(f).values())}
        about = f"{f.about}; needed: {' or '.join(f.needs)}" if f.needs else f.about
        tools.append({"name": f.name, "description": about, "parameters": {"type": "object", "properties": content}})
    tools.append({"name": "ask_driver", "description": "ask for the missing part of a function",
                  "parameters": {"type": "object", "properties": {"function": {"enum": list(CAN_ASK)}}}})
    tools.append({"name": "decline", "description": "do nothing", "parameters": {"type": "object", "properties": {}}})
    return "\n".join(json.dumps({"type": "function", "function": t}) for t in tools)


def tool_call(decision: Decision) -> str:
    """A decision in the format of the original Granite models."""
    name = {ASK: "ask_driver", DECLINE: "decline"}.get(decision.kind, decision.function)
    args = {"function": decision.function} if decision.kind == ASK else decision.args
    return json.dumps({"name": name, "arguments": args}, ensure_ascii=False)


def tool_prompt(text: str, examples: bool = True) -> str:
    """Rules, function list and (if wanted) examples in front of the sentence. Only the last lines differ between sentences."""
    turns = [TURN.format("system", _RULES.format(tool_list()))]
    for sentence, answer in EXAMPLES if examples else ():
        call = tool_call(Decision.from_json(answer))
        turns += [TURN.format("user", sentence), TURN.format("assistant", f"<tool_call>\n{call}\n{END_OF_CALL}")]
    return "".join(turns) + TURN.format("user", text) + ANSWER


def short_prompt(text: str) -> str:
    """The sentence between two special tokens: the tuned model has learned the functions, and every token costs time."""
    return f"<|start_of_role|>{text}<|end_of_role|>"
