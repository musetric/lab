# ruff: noqa: PLR2004
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.ndimage import median_filter
from scipy.signal import resample_poly

from musetric_toolkit.stem_sources.clean.beside import give_way
from musetric_toolkit.stem_sources.locations import STEM_AUDIO, STEM_PROJECT
from musetric_toolkit.stem_sources.output import emit

ROOT = STEM_PROJECT
if __name__ == "__main__":
    give_way()
DATA = STEM_AUDIO
RATE, SIZE, HOP = (16000, 4096, 512)
LOW_HZ, HIGH_HZ, TOLD_FROM_HZ = (60.0, 6000.0, 150.0)
AROUND, HELD, LEAST_DB, KEPT_DB = (41, 16, 12.0, 7.0)
LINE_DB, LINE_SHARE, MAINS_SHARE, ALWAYS_DB = (5.0, 0.5, 0.2, 3.0)
MAINS, MAINS_OFF_HZ, MAINS_TO_HZ = ((50.0, 60.0), 3.0, 1500.0)
OF_THE_VOICE = ("voice", "tail", "consonant", "breath")
SHY, BEFORE_S, FALLS_DB = (SIZE / 2 / RATE + 0.02, 0.3, 6.0)
QUIET_FILE_DB = -110.0


def powers(wave: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    hertz = np.fft.rfftfreq(SIZE, 1 / RATE)
    band = (hertz > LOW_HZ) & (hertz < HIGH_HZ)
    if len(wave) < SIZE:
        return (np.empty((0, band.sum()), np.float32), hertz[band], np.empty(0))
    view, shape = (
        np.lib.stride_tricks.sliding_window_view(wave, SIZE)[::HOP],
        np.hanning(SIZE).astype(np.float32),
    )
    power = np.concatenate(
        [
            np.abs(np.fft.rfft(view[first : first + 512] * shape, axis=1))[
                :, band
            ].astype(np.float32)
            ** 2
            for first in range(0, len(view), 512)
        ]
    )
    return (power, hertz[band], (np.arange(len(power)) * HOP + SIZE / 2) / RATE)


def over_the_noise(power: np.ndarray) -> np.ndarray:
    return 10 * np.log10(
        (power + 1e-20) / (median_filter(power, size=(1, AROUND)) + 1e-20)
    )


def stands(power: np.ndarray, hertz: np.ndarray) -> np.ndarray:
    share = (over_the_noise(power) > LINE_DB).mean(0)
    always = over_the_noise(np.median(power, 0)[None])[0] > ALWAYS_DB
    always |= np.roll(always, 1) | np.roll(always, -1)
    share = np.maximum(share, np.maximum(np.roll(share, 1), np.roll(share, -1)))
    mains = np.zeros(len(hertz), bool)
    for base in MAINS:
        mains |= (np.abs(hertz - np.round(hertz / base) * base) <= MAINS_OFF_HZ) & (
            hertz < MAINS_TO_HZ
        )
    return (share > LINE_SHARE) | always | mains & (share > MAINS_SHARE)


def runs(rests: np.ndarray) -> list[tuple[int, int]]:
    edges = np.flatnonzero(np.diff(np.r_[0, rests.astype(np.int8), 0]))
    return [
        (int(first), int(last))
        for first, last in zip(edges[::2], edges[1::2], strict=False)
    ]


def notes(wave: np.ndarray, pauses: list[tuple[float, float]]) -> list[dict]:
    power, hertz, at = powers(wave)
    rests = np.zeros(len(at), bool)
    for first, last in pauses:
        rests |= (at > first + SHY) & (at < last - SHY)
    if rests.sum() < HELD or 10 * np.log10(power[rests].mean() + 1e-20) < QUIET_FILE_DB:
        return []
    lines, found = (stands(power[rests], hertz) | (hertz < TOLD_FROM_HZ), [])
    for first, last in runs(rests):
        if last - first < HELD:
            continue
        summed = np.cumsum(
            np.concatenate([np.zeros((1, power.shape[1])), power[first:last]]), 0
        )
        held = over_the_noise(
            ((summed[HELD:] - summed[:-HELD]) / HELD).astype(np.float32)
        )
        held[:, lines] = -99.0
        free = np.ones(held.shape, bool)
        for step, line in sorted(
            zip(*np.where(held >= LEAST_DB), strict=False),
            key=lambda place: -held[place],
        ):
            if not free[step, line]:
                continue
            near = slice(max(0, line - 1), line + 2)
            begins, ends = (step, step)
            while begins > 0 and held[begins - 1, near].max() > KEPT_DB:
                begins -= 1
            while ends < len(held) - 1 and held[ends + 1, near].max() > KEPT_DB:
                ends += 1
            free[max(0, begins - HELD) : ends + HELD, max(0, line - 4) : line + 5] = (
                False
            )
            here = float(power[first + step : first + step + HELD, near].mean())
            before = power[
                max(0, first + begins - round(BEFORE_S * RATE / HOP)) : first + begins,
                near,
            ]
            tail = (
                first + begins - first < 3
                and len(before) > 0
                and (
                    10 * np.log10(float(before.mean()) + 1e-20)
                    > 10 * np.log10(here + 1e-20) + FALLS_DB
                )
            )
            found.append(
                {
                    "from": round(float(at[first + begins]), 2),
                    "to": round(float(at[min(first + ends + HELD, last) - 1]), 2),
                    "hertz": round(float(hertz[line]), 1),
                    "over_db": round(float(held[step, line]), 1),
                    "whole_pause": bool(begins == 0 and ends >= len(held) - 1),
                    "after_the_voice": bool(tail),
                }
            )
    return sorted(found, key=lambda note: note["from"])


def sharp_of(hertz: float) -> tuple[int, float]:
    pitch = 69 + 12 * np.log2(hertz / 440)
    return (round(pitch), round(float(100 * (pitch - round(pitch)))))


def pauses_of(path: Path) -> dict[tuple[str, str], dict]:
    found: dict[tuple[str, str], dict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        track = found.setdefault(
            (row["song"], row["track"]), {"file": row["file"], "pauses": []}
        )
        if row["kind"] in OF_THE_VOICE:
            continue
        if track["pauses"] and abs(track["pauses"][-1][1] - row["from"]) < 0.02:
            track["pauses"][-1][1] = row["to"]
        else:
            track["pauses"].append([row["from"], row["to"]])
    return found


def read(path: Path) -> np.ndarray:
    wave, rate = sf.read(path, dtype="float32", always_2d=True)
    common = np.gcd(rate, RATE)
    return resample_poly(wave.mean(1), RATE // common, rate // common).astype(
        np.float32
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Notes in the pauses of a voice, found without its "
            "band: a steady tone that begins and ends inside the "
            "pauses, or steps to another pitch, and so is no line "
            "of the mains or of a machine. A song's own stems may "
            "lack the part that stands in the singer's headphones."
        )
    )
    parser.add_argument(
        "--map", type=Path, default=DATA / "eyes" / "pauses" / "map.jsonl"
    )
    parser.add_argument("--songs", nargs="*", help="only these songs")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows, told = ([], defaultdict(float))
    for (song, track), about in pauses_of(args.map).items():
        if args.songs and song not in args.songs:
            continue
        places = [tuple(place) for place in about["pauses"]]
        found = [
            note
            for note in notes(read(DATA / about["file"]), places)
            if not note["after_the_voice"]
        ]
        rows.append(
            {
                "song": song,
                "track": track,
                "pauses_s": round(sum((last - first for first, last in places)), 1),
                "notes": found,
            }
        )
        told[bool(found)] += 1
        emit(
            song,
            track,
            f"{rows[-1]['pauses_s']} s of pauses,",
            len(found),
            "notes",
            [
                (note["from"], note["to"], note["hertz"], note["over_db"])
                for note in sorted(found, key=lambda note: -note["over_db"])[:4]
            ],
            flush=True,
        )
    args.out.write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8", newline="\n"
    )
    emit("voices with a note", round(told[True]), "without", round(told[False]))


if __name__ == "__main__":
    main()
