"""Where things are. Everything big lives in one work folder outside of git."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
WORK = Path(os.environ.get("CAR_LLM_WORK", REPO / "work"))      # downloads, training data, models, runs
FROZEN = REPO / "data"                                          # the frozen test sentences
RESULTS = REPO / "results"                                      # everything that was measured
# The server program of llama.cpp: from the download script, or an installed one.
SERVER = Path(shutil.which("llama-server") or WORK / "tools" / "llama-b13710" / "llama-server.exe")
SEED = 7


def write_json(path: Path, content: object) -> None:
    """Writes a readable JSON file with the same line ends on every system."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as file:
        file.write(json.dumps(content, indent=1, ensure_ascii=False) + "\n")
