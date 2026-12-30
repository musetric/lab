from __future__ import annotations

import hashlib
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
AUTHORS_FILE = (
    PROJECT / "tools" / "fetch" / "authors.json"
    if TREE and "MUSETRIC_STEM_DATA" not in os.environ
    else CATALOG / "authors.json"
)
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
