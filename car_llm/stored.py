"""Does the same sentence always get the same answer? Writes results/stored_prompt.json.

    python -m car_llm.stored            # after `python -m car_llm.collect tuned-q4 dev`

In the tests llama.cpp kept the beginning of the last prompt and only read the new words. This changes the probabilities a
little, so an answer also depends on the sentence before. Here the model of the demo reads development sentences from the
beginning, like in the demo, and what the car would do is compared with the saved answers.
"""

from __future__ import annotations

import argparse
import json
import random

from car_llm.collect import MODELS, SETTINGS, SYSTEMS, answer_file, confidences, load
from car_llm.decision import Decision
from car_llm.functions import json_schema
from car_llm.llama import server
from car_llm.prompts import short_prompt
from car_llm.report import OURS
from car_llm.settings import RESULTS, SEED, write_json
from car_llm.validator import RUN, check


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sentences", type=int, default=300)
    args = parser.parse_args()
    chosen = json.loads(SETTINGS.read_text(encoding="utf-8"))["systems"][OURS]
    saved = {row["id"]: row for row in map(json.loads, answer_file(OURS, "dev").read_text(encoding="utf-8").splitlines())}
    pairs = []
    with server(MODELS / SYSTEMS[OURS].file, context=256) as running:
        for example in random.Random(SEED).sample(load("dev"), args.sentences):
            before = saved[example.id]
            answer, tokens, probabilities, _ = running.answer(short_prompt(example.text), json_schema(), stored=False)
            pairs.append([check(Decision.from_json(text), example.text, None, sure[chosen["confidence"]], chosen["threshold"])
                          for text, sure in ((before["answer"], before["sure"]), (answer, confidences(tokens, probabilities)))])
    found = {"sentences": len(pairs), "other decision": sum(a != b for a, b in pairs),
             "acts in only one case": sum((a.action == RUN) != (b.action == RUN) for a, b in pairs)}
    write_json(RESULTS / "stored_prompt.json", found)
    print(json.dumps(found, indent=1))


if __name__ == "__main__":
    main()
