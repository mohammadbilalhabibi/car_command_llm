"""The answer of a system: act (call a function), ask (something is missing) or decline."""

from __future__ import annotations

import json
from dataclasses import dataclass, field

from car_llm.functions import BY_NAME
from car_llm.text import normalise

ACT, ASK, DECLINE = "act", "ask", "decline"


@dataclass(frozen=True)
class Decision:
    """One decision, for example Decision("act", "set_window", {"change": "open"})."""

    kind: str
    function: str | None = None
    args: dict = field(default_factory=dict)

    def to_json(self) -> str:
        """Short JSON with a fixed order of the arguments: {"act":"set_window","change":"open"}.

        Arguments that the function does not have become the mark "unknown", so that the validator refuses the call.
        """
        if self.kind == DECLINE:
            return '{"decline":true}'
        order = [a.name for a in BY_NAME[self.function].args] if self.function in BY_NAME else list(self.args)
        body = {self.kind: self.function, **{n: self.args[n] for n in order if n in self.args}}
        if self.args.keys() - set(order):
            body["unknown"] = True
        return json.dumps(body, ensure_ascii=False, separators=(",", ":"))

    @classmethod
    def from_json(cls, text: str) -> Decision | None:
        """Reads an answer; None if it is not a JSON object of the expected form."""
        try:
            body = json.loads(text)
        except (json.JSONDecodeError, RecursionError):
            return None
        if not isinstance(body, dict):
            return None
        if body.get("decline") is True:
            return cls(DECLINE)
        for kind in (ACT, ASK):
            if isinstance(body.get(kind), str):
                args = {k: _number(v) for k, v in body.items() if k != kind} if kind == ACT else {}
                return cls(kind, body[kind], args)
        return None

    @classmethod
    def from_tool_call(cls, text: str) -> Decision | None:
        """Reads the first call in the format of the untuned models: {"name": "set_window", "arguments": {"change": "open"}}.

        None if there is no call that can be read, for example because the model answered with plain words.
        """
        try:
            call, _ = json.JSONDecoder().raw_decode(text[text.index("{"):])
            name, args = call["name"], dict(call.get("arguments") or {})
        except (ValueError, KeyError, TypeError, RecursionError):
            return None
        if name == "decline":
            return cls(DECLINE)
        if name == "ask_driver":
            function = args.get("function")
            return cls(ASK, function) if isinstance(function, str) else None
        if not isinstance(name, str):
            return None
        texts = {a.name for a in BY_NAME[name].args if a.kind == "text"} if name in BY_NAME else set()
        return cls(ACT, name, {k: normalise(v) if k in texts and isinstance(v, str) else _number(v) for k, v in args.items()})


def _number(value: object) -> object:
    """21.0 and 21 are the same value."""
    return int(value) if isinstance(value, float) and value.is_integer() else value
