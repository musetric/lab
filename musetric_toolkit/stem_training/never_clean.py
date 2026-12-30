from __future__ import annotations

import json
import re
from functools import cache
from typing import TYPE_CHECKING

from musetric_toolkit.stem_training.manifest import CATALOG

if TYPE_CHECKING:
    from pathlib import Path

RECORDINGS = CATALOG / "never_clean.json"


@cache
def listed() -> list[dict]:
    return json.loads(RECORDINGS.read_text(encoding="utf-8"))


def file_of(recording: str) -> str:
    return recording.replace("\\", "/").rpartition("/")[2]


def recording_of(take: Path) -> str:
    told = take.with_suffix(".json")
    if told.exists():
        return json.loads(told.read_text(encoding="utf-8")).get("recording", "")
    return take.name if take.stem.rpartition("-")[2].isdigit() else ""


def never_clean(row: dict, refused: list[dict] | None = None) -> str:
    recordings = [file_of(recording) for recording in row.get("recordings") or ()]
    for some in listed() if refused is None else refused:
        known = re.fullmatch(some["known_as"], row.get("song", ""))
        if known and some.get("however_made"):
            return f"{row['song']} is never clean: {some['why']}"
        if named := [
            name for name in recordings if re.fullmatch(some.get("files", ""), name)
        ]:
            return f"{', '.join(named)} is never clean: {some['why']}"
        if known and (not (recordings and all(recordings))):
            return (
                f"nobody says which recording it is from, and some of "
                f"these are never clean: {some['why']}"
            )
    return ""
