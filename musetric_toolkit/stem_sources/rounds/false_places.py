# ruff: noqa: PLR2004
from __future__ import annotations

import argparse
import json
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np

from musetric_toolkit.stem_sources.locations import FFMPEG, STEM_AUDIO, STEM_PROJECT
from musetric_toolkit.stem_sources.output import emit

ROOT = STEM_PROJECT
DATA = STEM_AUDIO
HEARS, NONE = (-18.0, -35.0)
LEAST, GAP, LONGEST, CLIP = (3, 2, 20, 16.0)
SILENT_DB = -70.0
CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def runs(hit: np.ndarray) -> list[tuple[int, int]]:
    found = []
    for at in np.flatnonzero(hit):
        if found and at - found[-1][1] <= GAP:
            found[-1][1] = at + 1
        else:
            found.append([at, at + 1])
    return [(int(start), int(end)) for start, end in found if end - start >= LEAST]


def power(decibels: np.ndarray) -> np.ndarray:
    return 10 ** (decibels / 10)


def mean_db(decibels: np.ndarray) -> float:
    return round(float(10 * np.log10(power(decibels).mean())), 1)


def loudest(level: np.ndarray, start: int, end: int) -> tuple[int, int]:
    if end - start <= LONGEST:
        return (start, end)
    best = start + int(
        np.argmax(np.convolve(power(level[start:end]), np.ones(LONGEST), "valid"))
    )
    return (best, best + LONGEST)


def clip_of(first: float, last: float, seconds: float) -> list[float]:
    length = min(CLIP, seconds)
    start = min(max(0.0, (first + last - length) / 2), seconds - length)
    return [round(start, 2), round(start + length, 2)]


def halves(path: Path, ffmpeg: str) -> np.ndarray:
    told = subprocess.run(  # noqa: S603
        [
            ffmpeg,
            "-nostdin",
            "-v",
            "error",
            "-i",
            str(path),
            "-map",
            "0:a:0",
            "-ac",
            "2",
            "-ar",
            "22050",
            "-f",
            "f32le",
            "-",
        ],
        capture_output=True,
        check=True,
        creationflags=CREATE_NO_WINDOW,
    )
    wave = np.frombuffer(told.stdout, dtype="<f4")
    return (wave[: len(wave) // 22050 * 22050].reshape(-1, 22050) ** 2).mean(1)


def voices_of(track: dict, length: int, ffmpeg: str) -> np.ndarray | None:
    if not track.get("voices"):
        return None
    total = np.zeros(length)
    for name in track["voices"]:
        voice = halves(DATA / name, ffmpeg)[:length]
        total[: len(voice)] += voice
    return 10 * np.log10(total + 1e-12)


def places(row: dict, old: str, new: str) -> list[dict]:
    before, now = (np.array(row["found"][name]["voices"]) for name in (old, new))
    kinds = {
        "new": (now > HEARS) & (before < NONE),
        "old": (now > HEARS) & (before > HEARS),
        "mended": (before > HEARS) & (now < NONE),
    }
    out = []
    for kind, hit in kinds.items():
        for start, end in runs(hit):
            first, last = loudest(now, start, end)
            clip = clip_of(first / 2, last / 2, row["seconds"])
            inside = np.arange(len(now))
            around = (
                (inside / 2 >= clip[0])
                & (inside / 2 < clip[1])
                & ((inside < start) | (inside >= end))
            )
            out.append(
                {
                    "kind": kind,
                    "place": [first / 2, last / 2],
                    "whole": [start / 2, end / 2],
                    "clip": clip,
                    "level_db": mean_db(now[first:last]),
                    "before_db": mean_db(before[first:last]),
                    "elsewhere_db": (
                        round(float(max(now[around].max(), before[around].max())), 1)
                        if around.any()
                        else None
                    ),
                }
            )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "From the levels that tools/train/voice_levels.py "
            "wrote, list the places where the newer weights hear a "
            "voice and the older none (new), where both do (old), "
            "and where only the older do (mended), and count them. "
            "Where a track names its voices as files, a place is "
            "proven when all of them are silent through its clip."
        )
    )
    parser.add_argument("levels", type=Path, nargs="+")
    parser.add_argument("--tracks", type=Path, nargs="+", required=True)
    parser.add_argument("--old", default="weights-0020000")
    parser.add_argument("--new", default="weights-0040000")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ffmpeg", default=FFMPEG)
    args = parser.parse_args()
    tracks = {
        track["name"]: track
        for path in args.tracks
        for track in json.loads(path.read_text(encoding="utf-8"))
    }
    rows = {}
    for path in args.levels:
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if row["name"] in tracks:
                rows[row["name"]] = row
    out, heard, shares = ([], Counter(), {})
    for name, row in rows.items():
        now = np.array(row["found"][args.new]["voices"])
        voices = voices_of(tracks[name], len(now), args.ffmpeg)
        fit = None
        if voices is not None:
            heard_now, there = (now > HEARS, voices > -45)
            fit = round(float((heard_now & there).sum() / max(1, there.sum())), 2)
        for place in places(row, args.old, args.new):
            if voices is not None:
                inside = voices[
                    int(place["clip"][0] * 2) : int(np.ceil(place["clip"][1] * 2))
                ]
                place |= {  # noqa: PLW2901
                    "voices_db": round(float(inside.max()), 1),
                    "fit": fit,
                    "proven": bool(inside.max() < SILENT_DB),
                }
            out.append(
                {
                    "name": name,
                    "author": tracks[name]["author"],
                    "seconds": row["seconds"],
                    **place,
                }
            )
        shares[name] = [
            sum(level > HEARS for level in row["found"][weights]["voices"]) / 2
            for weights in (args.old, args.new)
        ]
        heard.update(
            {"total": row["seconds"], "old": shares[name][0], "new": shares[name][1]}
        )
    args.out.write_text(
        json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    emit(
        f"{len(rows)} tracks, {heard['total'] / 60:.0f} min; a voice is heard in {100 * heard['old'] / heard['total']:.1f}% by {args.old}, {100 * heard['new'] / heard['total']:.1f}% by {args.new}"  # noqa: E501
    )
    order = sorted(shares, key=lambda name: -shares[name][1])
    whole = max(1e-09, sum(share[1] for share in shares.values()))
    emit(
        f"the quarter of the tracks with most holds {100 * sum(shares[name][1] for name in order[:max(1, len(order) // 4)]) / whole:.0f}% of it, the first ten {100 * sum(shares[name][1] for name in order[:10]) / whole:.0f}%; none at all in {sum(share[1] == 0 for share in shares.values())}"  # noqa: E501
    )
    for name in order[:12]:
        emit(
            f"   {name} {tracks[name]['author']}: {shares[name][1]:g} s of {rows[name]['seconds']:.0f}, {100 * shares[name][1] / whole:.0f}%"  # noqa: E501
        )
    for kind in ("new", "old", "mended"):
        listed = [place for place in out if place["kind"] == kind]
        emit(
            f"{kind}: {len(listed)} places, {sum(place['whole'][1] - place['whole'][0] for place in listed):.0f} s, in {len({place['name'] for place in listed})} tracks by {len({place['author'] for place in listed})} authors"  # noqa: E501
            + (
                f"; proven by files {sum(place['proven'] for place in listed if 'proven' in place)}"  # noqa: E501
                if any("proven" in place for place in listed)
                else ""
            )
        )


if __name__ == "__main__":
    main()
