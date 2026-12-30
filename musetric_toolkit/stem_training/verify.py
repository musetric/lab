from __future__ import annotations

import hashlib
import json
import math
from typing import TYPE_CHECKING

import soundfile as sf

from musetric_toolkit.stem_sources.fetch import authors
from musetric_toolkit.stem_training.examples import LONGEST
from musetric_toolkit.stem_training.kept_back import kept_back, names_of, pins
from musetric_toolkit.stem_training.kept_voices import kept_voices, marked
from musetric_toolkit.stem_training.manifest import (
    AUTHORS_FILE,
    CATALOG,
    DATA,
    checked_file,
    checked_pin,
    names,
)
from musetric_toolkit.stem_training.song_unet import RATE, STEMS

if TYPE_CHECKING:
    from pathlib import Path

PARTS = frozenset((*STEMS, "voices"))


def refresh_reservations() -> None:
    pins.cache_clear()
    names_of.cache_clear()
    marked.cache_clear()


def indexed(rows: list[dict]) -> dict[str, dict]:
    if not isinstance(rows, list) or not rows:
        raise ValueError("Expected a nonempty song list")
    known = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Expected a song object")
        key = row.get("song")
        if not isinstance(key, str) or not key.strip():
            raise ValueError("Expected a nonempty song ID")
        if key in known:
            raise ValueError(f"Repeated song: {key}")
        known[key] = row
    return known


def credited(row: dict, original: dict | None) -> dict:
    if original is None or row is original:
        return row
    heard = original["heard"]
    if "heard" in row:
        heard = {
            part: list(
                dict.fromkeys(
                    names(heard, part, original["song"])
                    + names(row["heard"], part, original["song"])
                )
            )
            for part in ("voices", "band")
        }
    return {**row, "heard": heard}


def studied(table: list[dict]) -> dict[str, dict]:
    if not isinstance(table, list) or not table:
        raise ValueError("Expected a nonempty authors.json array")
    states = set(authors.SHUT + authors.OPEN + authors.UNKNOWN)
    found = {}
    for row in table:
        if not isinstance(row, dict) or row.get("state") not in states:
            raise ValueError("Unknown training permission state")
        if "also" in row and not isinstance(row["also"], list):
            raise ValueError("Expected a list of contributor aliases")
        for name in (row.get("author"), *row.get("also", ())):
            if not isinstance(name, str) or not name.strip():
                raise ValueError("Expected nonempty credit names")
            key = authors.plain(name)
            if key in found and found[key] != row:
                raise ValueError(f"Ambiguous credit: {name}")
            found[key] = row
    return found


def credits(row: dict, entries: dict[str, dict]) -> None:
    title = row["song"]
    for part in ("voices", "band"):
        listed = names(row.get("heard"), part, title)
        needed = (
            "instrumental" in row["stems"]
            if part == "band"
            else bool(row["stems"].keys() - {"instrumental"})
        )
        if needed and not listed:
            raise ValueError(f"{title}: missing contributors for {part}")
        for name in listed:
            entry = entries.get(authors.plain(name))
            if entry is None or entry["state"] in authors.SHUT:
                raise ValueError(f"{title}: contributor not cleared for {part}: {name}")


def recording(row: dict, entries: dict[str, dict]) -> int:  # noqa: C901
    for key in ("song", "singer"):
        if not isinstance(row.get(key), str) or not row[key].strip():
            raise ValueError(f"Expected a nonempty {key}")
    stems = row.get("stems")
    if not isinstance(stems, dict) or not stems or not stems.keys() <= PARTS:
        raise ValueError("Expected a nonempty object of known stems")
    if "voices" in stems and stems.keys() - {"voices", "instrumental"}:
        raise ValueError("Unsplit voices cannot accompany individual vocal labels")
    credits(row, entries)
    if kept_back(row) or kept_voices(row):
        raise ValueError(f"{row['song']}: reserved for testing")
    if not math.isfinite(row.get("gain_db", 0.0)):
        raise ValueError("Expected a finite gain in dB")
    for item in (*stems.values(), *row.get("rooms", ())):
        checked_pin(item)
        path = checked_file(DATA, item)
        with path.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        if digest != item["sha256"]:
            raise ValueError(f"Changed input: {item['file']}")
        info = sf.info(path)
        if (
            info.samplerate != RATE
            or not 0 < info.frames <= LONGEST
            or info.channels not in (1, 2)
        ):
            raise ValueError(
                f"Expected mono or stereo 44.1 kHz, at most seven "
                f"minutes: {item['file']}"
            )
        if "sounds" in item and not 0 <= item["sounds"] <= info.duration + 0.1:
            raise ValueError(f"Invalid duration of active material: {item['file']}")
    return len(stems)


def verify(path: Path | None = None) -> dict[str, int]:
    refresh_reservations()
    entries = studied(authors.load(AUTHORS_FILE))
    catalog = CATALOG / "songs.json"
    rows = indexed(json.loads((path or catalog).read_text(encoding="utf-8")))
    originals = indexed(authors.load(catalog)) if path and catalog.is_file() else {}
    tracks = 0
    for key, row in rows.items():
        original = originals.get(key)
        if original and (kept_back(original) or kept_voices(original)):
            raise ValueError(f"{key}: reserved for testing")
        tracks += recording(credited(row, original), entries)
    return dict(songs=len(rows), stems=tracks)
