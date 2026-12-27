"""Downloads data, model and tools from their original places and checks every file (SHA-256).

    python -m car_llm.download model llama      # to build and run the model (about 740 MB)
    python -m car_llm.download data             # to train or to run the tests again (about 57 MB)
    python -m car_llm.download baselines        # the models for the comparison (about 1.5 GB)

A download that was interrupted continues at the next start. Nothing needs an account.
"""

from __future__ import annotations

import csv
import hashlib
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path

from car_llm.settings import WORK

LIST = Path(__file__).with_name("downloads.tsv")


def checksum(path: Path) -> str:
    """SHA-256 of a file."""
    found = hashlib.sha256()
    with path.open("rb") as file:
        while block := file.read(1 << 20):
            found.update(block)
    return found.hexdigest()


def download(url: str, path: Path, size: int, sha256: str) -> None:
    """Loads one file; continues if a part of it is already there."""
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    have = part.stat().st_size if part.exists() else 0
    if have < size:                                     # if not, only the check was interrupted
        headers = {"User-Agent": "python-urllib"} | ({"Range": f"bytes={have}-"} if have else {})
        request = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(request, timeout=60) as source:
            with part.open("ab" if have and source.status == 206 else "wb") as file:
                while block := source.read(1 << 18):
                    file.write(block)
                    print(f"\r{path.name}: {file.tell() / 1e6:.1f} MB", end="", flush=True)
        print()
    if part.stat().st_size < size:
        raise SystemExit(f"{path.name}: the connection was interrupted, please start again (it continues)")
    if checksum(part) != sha256:
        part.unlink()
        raise SystemExit(f"{path.name} is damaged or was changed by its owner; please start again")
    part.replace(path)


def unpack() -> None:
    """Unpacks the two archives that are used as folders."""
    massive, program = WORK / "raw" / "amazon-massive-dataset-1.1.tar.gz", WORK / "tools" / "llama-b13710-bin-win-cpu-x64.zip"
    if massive.exists() and not (WORK / "raw" / "massive").exists():
        with tarfile.open(massive) as archive:
            for language in ("de-DE", "en-US"):
                member = next(m for m in archive.getmembers() if m.name.endswith(f"data/{language}.jsonl"))
                member.name = f"{language}.jsonl"
                archive.extract(member, WORK / "raw" / "massive")
    if program.exists() and sys.platform == "win32" and not (WORK / "tools" / "llama-b13710").exists():
        with zipfile.ZipFile(program) as archive:
            archive.extractall(WORK / "tools" / "llama-b13710")


def main() -> None:
    with LIST.open(encoding="utf-8", newline="") as file:
        files = list(csv.DictReader(file, delimiter="\t"))
    groups = set(sys.argv[1:])
    if not groups or not groups <= {f["group"] for f in files}:
        raise SystemExit(__doc__)
    for file in files:
        if file["group"] in groups and not (file["file"].endswith("win-cpu-x64.zip") and sys.platform != "win32"):
            download(file["url"], WORK / file["file"], int(file["bytes"]), file["sha256"])
    unpack()
    if "llama" in groups and sys.platform != "win32":
        print("On Linux and macOS please install llama.cpp yourself (for example: brew install llama.cpp).")
    print(f"All files are in {WORK}")


if __name__ == "__main__":
    main()
