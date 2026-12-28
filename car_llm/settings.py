"""Where things are. Everything big lives in one work folder outside of git."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def read_env(file: Path) -> dict[str, str]:
    """The lines of a file like CAR_LLM_WORK=D:/car_llm. In PowerShell, "echo ... > .env" writes it as UTF-16."""
    raw = file.read_bytes() if file.exists() else b""
    text = raw.decode("utf-16" if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig", errors="replace")
    pairs = (line.partition("=") for line in text.splitlines())
    return {key.strip(): value.strip().strip("\"'") for key, _, value in pairs}


def _folder(name: str, default: Path) -> Path:
    """A folder from the environment, or from the file .env in the project folder (which is not in git)."""
    return Path(os.environ.get(name) or read_env(REPO / ".env").get(name) or default)


WORK = _folder("CAR_LLM_WORK", REPO / "work")                   # downloads, training data, models, runs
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
