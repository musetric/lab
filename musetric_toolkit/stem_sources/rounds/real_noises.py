# ruff: noqa: PLR0913, PLR2004
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import musetric_toolkit.stem_sources.rounds.noise_audit as audit
import musetric_toolkit.stem_sources.rounds.noise_in_voices as noise
from musetric_toolkit.stem_sources.locations import FFMPEG
from musetric_toolkit.stem_sources.output import emit

STEADY_SECONDS = 0.5
EVEN_DB = 6.0
ALIKE_DB = 4.0
UNDER_VOICE_DB, SILENT_DB = (-30.0, -78.0)
FRAME = 2048
MOST_PLACES = 12
SMALLEST = {"line", "mains", "hiss", "rumble"}


def even_places(voice: np.ndarray) -> list[dict]:
    level = noise.decibels(
        np.maximum(
            noise.levels(voice, FRAME, FRAME // 2, 1)[:, 0] / noise.loudness(voice),
            1e-12,
        )
    )
    rate = noise.RATE / (FRAME // 2)
    found = []
    for first, last in noise.runs((level < UNDER_VOICE_DB) & (level > SILENT_DB)):
        start = first
        for at in range(first + 1, last + 1):
            if at == last or np.ptp(level[start : at + 1]) > EVEN_DB:
                if at - start >= STEADY_SECONDS * rate:
                    found.append(
                        {
                            "from": round(start / rate, 2),
                            "to": round(at / rate, 2),
                            "db": round(float(level[start:at].mean()), 1),
                        }
                    )
                start = at
    if not found:
        return []
    floor = np.percentile([place["db"] for place in found], 25)
    alike = [place for place in found if abs(place["db"] - floor) < ALIKE_DB]
    return sorted(alike, key=lambda place: place["from"] - place["to"])[:MOST_PLACES]


def kinds_of_steady(words: set[str], steady: dict | None) -> list[str]:
    named = {kind for kind in words if kind in SMALLEST}
    line = (steady or {}).get("line")
    if line and "line" in steady["signs"]:
        named.add(
            "mains"
            if min(
                abs(line["hz"] / base - round(line["hz"] / base)) for base in (50, 60)
            )
            < 0.02
            and line["hz"] > 40
            else "line"
        )
    return sorted(named) or ["steady"]


def rows_of(
    tracks: list[dict],
    marks: list[dict],
    steady: dict,
    lines: dict,
    singles: dict,
    read,
) -> list[dict]:
    rows = []
    for track in tracks:
        key = (track["song"], track["track"])
        said = [mark for mark in marks if (mark["song"], mark["track"]) == key]
        words = {kind for mark in said for kind in mark["kinds"]}
        about = {
            "song": track["song"],
            "track": track["track"],
            "file": track["file"],
            "half": track["half"],
        }
        found = steady.get(key)
        by_ear = bool(words & set(audit.STEADY))
        if by_ear or (found and found["signs"] and lines.get(key)):
            rows.append(
                {
                    **about,
                    "kinds": kinds_of_steady(words, found),
                    "by": "his ear" if by_ear else "two measures, unheard",
                    "places": even_places(read(track["file"])),
                }
            )
        for mark in said:
            for kind in mark["kinds"]:
                if kind not in audit.STEADY and "from" in mark:
                    inside = [
                        sound
                        for sound in singles.get(key, [])
                        if sound["to"] > mark["from"] and sound["from"] < mark["to"]
                    ]
                    exact = [
                        {name: sound[name] for name in ("from", "to", "db")}
                        for sound in inside
                    ]
                    rows.append(
                        {
                            **about,
                            "kinds": [kind],
                            "by": "his ear",
                            "said": [mark["from"], mark["to"]],
                            "places": exact,
                        }
                    )
        if not words & set(audit.EVENTS) and (
            loud := sorted(
                (
                    sound
                    for sound in singles.get(key, [])
                    if not sound["mouth"] and (not sound["edge"])
                ),
                key=lambda sound: -sound["db"],
            )[:MOST_PLACES]
        ):
            rows.append(
                {
                    **about,
                    "kinds": ["event"],
                    "by": "one measure, unheard",
                    "places": [
                        {name: sound[name] for name in ("from", "to", "db")}
                        for sound in loud
                    ],
                }
            )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "The real noises of our recordings with their places, "
            "by kind and by half: what the listener named, and what "
            "the measures found and nobody has heard."
        )
    )
    parser.add_argument(
        "--data",
        type=Path,
        required=True,
        help="folder with tracks-, steady- and single-<half>.json",
    )
    parser.add_argument(
        "--lines", type=Path, required=True, help="output of noise_in_voices.py"
    )
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--ffmpeg", default=FFMPEG)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    lines: dict[tuple[str, str], bool] = {}
    for row in audit.load(args.lines):
        if row["kind"] in ("line", "floor"):
            lines[row["song"], row["track"]] = True
    rows = []
    for half in audit.SIDES:
        steady = {
            (row["song"], row["track"]): row["steady"]
            for row in audit.load(args.data / f"steady-{half}.json")
        }
        singles = {
            (row["song"], row["track"]): row["found"]["sounds"]
            for row in audit.load(args.data / f"single-{half}.json")
            if row["found"]
        }
        rows += rows_of(
            audit.load(args.data / f"tracks-{half}.json"),
            audit.load(audit.MARKS),
            steady,
            lines,
            singles,
            lambda file: noise.read(args.ffmpeg, args.root / file),
        )
    args.out.write_text(
        "[\n" + ",\n".join(json.dumps(row) for row in rows) + "\n]\n",
        encoding="utf-8",
        newline="\n",
    )
    emit(len(rows), "rows,", sum(len(row["places"]) for row in rows), "places")


if __name__ == "__main__":
    main()
