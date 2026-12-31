from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from pathlib import Path
from typing import TextIO

PROJECT = Path(os.environ.get("MUSETRIC_STEM_PROJECT", ".")).resolve()
TREE = "MUSETRIC_STEM_PROJECT" in os.environ
CATALOG = Path(
    os.environ.get(
        "MUSETRIC_STEM_DATA", PROJECT / "tools" / "train" if TREE else PROJECT
    )
).resolve()
DATA = Path(
    os.environ.get(
        "MUSETRIC_STEM_AUDIO",
        (
            PROJECT / "audio"
            if TREE and "MUSETRIC_STEM_DATA" not in os.environ
            else CATALOG
        ),
    )
).resolve()
AUTHORS_FILE = next(
    filter(
        Path.is_file,
        (
            CATALOG / "authors.json",
            CATALOG.parent / "fetch" / "authors.json",
            PROJECT / "tools" / "fetch" / "authors.json",
        ),
    ),
    CATALOG / "authors.json",
)
WORKSPACE = Path(os.environ.get("MUSETRIC_STEM_WORKSPACE", DATA)).resolve()
ROUNDS = PROJECT / "rounds"
SHA256 = re.compile("[0-9a-f]{64}")


def say(
    *values: object,
    sep: str = " ",
    end: str = "\n",
    flush: bool = False,
    file: TextIO | None = None,
) -> None:
    stream = sys.stdout if file is None else file
    stream.write(sep.join(map(str, values)) + end)
    if flush:
        stream.flush()


def write_rows(path: Path, rows: list[dict]) -> None:
    lines = ",\n".join(" " + json.dumps(row, ensure_ascii=False) for row in rows)
    path.write_text(f"[\n{lines}\n]\n", encoding="utf-8", newline="\n")


def told_by(path: Path, what: str) -> dict | list:
    if not path.is_file():
        raise SystemExit(f"{path} is missing: {what}")
    return json.loads(path.read_text(encoding="utf-8"))


def setting(module: str, key: str, what: str) -> dict | list:
    path = CATALOG / f"{module}.settings.json"
    told = told_by(path, f'it holds "{key}", {what}')
    if key not in told:
        raise SystemExit(f'{path} does not say "{key}", {what}')
    return told[key]


def from_workspace(name: str) -> Path:
    path = WORKSPACE / name
    if not path.exists():
        raise SystemExit(
            f"{name} is not under {WORKSPACE}: set MUSETRIC_STEM_WORKSPACE to the "
            f"folder from which the lists name their files"
        )
    return path


def of_the_rounds(name: str) -> list[Path]:
    if not (found := sorted(ROUNDS.glob(f"round-*/{name}"))):
        raise SystemExit(f"no {name} in the rounds of {ROUNDS}")
    return found


def revision() -> str:
    if known := os.environ.get("MUSETRIC_STEM_REVISION"):
        return known
    digest = hashlib.sha256()
    for source in sorted(Path(__file__).parent.glob("*.py")):
        digest.update(source.name.encode("utf-8"))
        digest.update(hashlib.sha256(source.read_bytes()).digest())
    return "sha256:" + digest.hexdigest()


def checked_pin(row: dict) -> None:
    if (
        not isinstance(row, dict)
        or not isinstance(row.get("sha256"), str)
        or not SHA256.fullmatch(row["sha256"])
    ):
        raise ValueError("Each file needs a lowercase SHA-256 digest")


def checked_file(root: Path, row: dict) -> Path:
    name = row.get("file")
    if not isinstance(name, str) or not name or "\x00" in name:
        raise ValueError("Expected a stem file name")
    path = (root / name).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f"File is outside the data directory: {name}")
    return path


def names(heard: dict, part: str, song: str) -> list[str]:
    if not isinstance(heard, dict):
        raise ValueError(f"{song}: missing credits for {part}")
    listed = heard.get(part)
    if not isinstance(listed, list) or any(
        not isinstance(name, str) or not name.strip() for name in listed
    ):
        raise ValueError(f"{song}: expected a list of names for {part}")
    return listed
