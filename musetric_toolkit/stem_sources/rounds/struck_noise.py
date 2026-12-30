from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.ndimage import median_filter

from musetric_toolkit.stem_sources.clean.beside import give_way
from musetric_toolkit.stem_sources.locations import STEM_PROJECT
from musetric_toolkit.stem_sources.output import emit
from musetric_toolkit.stem_sources.rounds.noise_bank import decibels, in_bands, spectra
from musetric_toolkit.stem_sources.rounds.noise_in_voices import runs
from musetric_toolkit.stem_sources.rounds.outside_noise import (
    AFTER_S,
    BEFORE_S,
    EDGE_S,
    GRID_S,
    PATCH_SIZE_S,
    STROKE_BANDS,
    TONE_BESIDE,
    TONE_FROM_HZ,
    TONE_SIZE_S,
    UNHEARD_DB,
    bound_of,
    dead_times,
    on_grid,
    running_middle,
    third_edges,
    uniform_filter1d,
)

HERE = STEM_PROJECT / "tools" / "rounds"
FRAME_S, HOP_S, FLOOR_S, WANDERS_DB, SAME_S = (0.005, 0.0025, 0.5, 2.0, 0.012)
BEHIND_S, BEHIND_BAND = ((0.03, 0.05), (3000, 6000))
LASTS_TONE, LASTS_PATCH, TONE_OVER_DB, PATCH_OVER_DB = (17, 17, 9.0, 5.0)
LEAST_S, READ_S = (5.0, 300.0)
RINGS_DB, RINGS_S = (15.0, 0.4)


def strokes(wave: np.ndarray, rate: int) -> list[dict]:
    size, hop = (round(FRAME_S * rate) // 2 * 2, round(HOP_S * rate))
    bands = [(low, min(high, rate / 2)) for low, high in (*STROKE_BANDS, BEHIND_BAND)]
    level = decibels(in_bands(spectra(wave, rate, size, hop), rate, bands))
    each, wide = (max(1, round(0.05 * rate / hop)), round(FLOOR_S * rate / hop))
    floor = np.repeat(
        np.stack(
            [
                np.median(level[max(0, at - wide) : at + wide + 1], 0)
                for at in range(0, len(level), each)
            ]
        ),
        each,
        0,
    )[: len(level)]
    over = level - floor
    bounds = np.array(
        [WANDERS_DB + bound_of((high - low) * size / rate) for low, high in bands[:3]]
    )
    height = (over[:, :3] - bounds).max(1)
    near, out = (round(SAME_S / HOP_S), [])
    for at in np.flatnonzero(height > 0):
        if height[at] < height[max(0, at - near) : at + near + 1].max() or (
            out and at - out[-1]["frame"] <= near
        ):
            continue
        part = over[max(0, at - 1) : at + 2, :3].max(0)
        after = over[
            at + round(BEHIND_S[0] / HOP_S) : at + round(BEHIND_S[1] / HOP_S) + 1, 3
        ]
        best = int(part.argmax())
        sinks = np.flatnonzero(over[at : at + 80, best] < part[best] - 10)
        out.append(
            {
                "frame": int(at),
                "at": round((at * hop + size / 2) / rate, 4),
                "over": [round(float(value), 1) for value in part],
                "behind": round(float(after.mean()), 1) if len(after) else 0.0,
                "long": round(float(sinks[0] if len(sinks) else 80) * HOP_S, 4),
            }
        )
    return [
        {key: value for key, value in stroke.items() if key != "frame"}
        for stroke in out
    ]


def lasting(wave: np.ndarray, rate: int) -> np.ndarray:
    size = round(TONE_SIZE_S * rate) // 2 * 2
    power = spectra(wave, rate, size, size // 4)
    heard = float(power[:, round(40 * size / rate) :].sum(1).mean())
    power = median_filter(
        power[:, round(TONE_FROM_HZ * size / rate) :], (LASTS_TONE, 1), mode="nearest"
    )
    middle = running_middle(power, size / 4 / rate)
    beside = uniform_filter1d(
        running_middle(power, size / 4 / rate, np.mean), TONE_BESIDE, axis=1
    )
    usual = np.maximum(middle, beside) + heard * 10 ** (UNHEARD_DB / 10)
    tones = (
        np.flatnonzero(
            (power / np.maximum(usual, 1e-20) > 10 ** (TONE_OVER_DB / 10)).any(1)
        )
        * (size // 4)
        + size / 2
    ) / rate
    size, hop = (round(PATCH_SIZE_S * rate) // 2 * 2, round(GRID_S * rate))
    bands = third_edges(rate)
    power = in_bands(spectra(wave, rate, size, hop), rate, bands)
    level = decibels(
        median_filter(power, (LASTS_PATCH, 1), mode="nearest")
        + power.sum(1).mean() * 10 ** (UNHEARD_DB / 10)
    )
    bounds = np.array(
        [
            PATCH_OVER_DB + bound_of((high - low) * LASTS_PATCH * GRID_S / 2)
            for low, high in bands
        ]
    )
    patches = (
        np.flatnonzero((level - running_middle(level, hop / rate) > bounds).any(1))
        * hop
        + size / 2
    ) / rate
    return np.sort(np.concatenate([tones, patches]))


def no_ring(times: np.ndarray, found: list[dict]) -> np.ndarray:
    loud = np.array(
        [stroke["at"] for stroke in found if max(stroke["over"]) >= RINGS_DB]
    )
    if not len(loud):
        return times
    since = times[:, None] - loud[None]
    return times[~((since > -RINGS_S / 2) & (since < RINGS_S)).any(1)]


def places(
    times: np.ndarray, dead: np.ndarray, seconds: float, least_s: float
) -> list[tuple[float, float]]:
    count = int(seconds / GRID_S) + 1
    free = ~(
        on_grid(times, BEFORE_S, AFTER_S, count) | on_grid(dead, EDGE_S, EDGE_S, count)
    )
    free[: round(EDGE_S / GRID_S)] = False
    free[int(seconds / GRID_S) - round(EDGE_S / GRID_S) :] = False
    return [
        (round(float(a * GRID_S), 2), round(float(b * GRID_S), 2))
        for a, b in runs(free)
        if (b - a) * GRID_S >= least_s
    ]


def told_of(found: list[dict], begin: float, end: float) -> dict:
    inside = [stroke for stroke in found if begin <= stroke["at"] < end]
    heights = (
        np.array([max(stroke["over"]) for stroke in inside]) if inside else np.zeros(1)
    )
    return {
        "strokes": len(inside),
        "per_s": round(len(inside) / (end - begin), 2),
        "over_db": [
            round(float(np.percentile(heights, share)), 1) for share in (50, 95)
        ],
    }


def measured(job: tuple[dict, str, float]) -> dict:
    row, root, least_s = job
    path = Path(root) / row["file"]
    try:
        with sf.SoundFile(path) as file:
            rate = file.samplerate
            wave = file.read(
                round(min(READ_S, len(file) / rate) * rate),
                dtype="float32",
                always_2d=True,
            )[:, :2]
    except sf.LibsndfileError as error:
        return {
            "file": row["file"],
            "seconds": 0.0,
            "unread": str(error),
            "places": [],
            "strokes": [],
        }
    found = strokes(wave, rate)
    out = {
        "file": row["file"],
        "seconds": round(len(wave) / rate, 2),
        "rate": rate,
        "places": [],
    }
    times, dead = (lasting(wave, rate), dead_times(wave, rate))
    whole = places(times, dead, out["seconds"], least_s)
    ringing = [
        place
        for place in places(no_ring(times, found), dead, out["seconds"], least_s)
        if not any((place[0] < end and place[1] > begin for begin, end in whole))
    ]
    for begin, end in sorted(whole + ringing):
        out["places"].append(
            {
                "from": begin,
                "to": end,
                "passed": (
                    "but for the ring of its strokes"
                    if (begin, end) in ringing
                    else "whole"
                ),
                **told_of(found, begin, end),
            }
        )
    out["strokes"] = found
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Noise that is not steady: rain with its drops, clocks, "
            "crackle, light knocks. Finds every short stroke with "
            "its height over the steady part under it, and the "
            "stretches where nothing lasts: no tone, no patch, no "
            "silence longer than a stroke."
        )
    )
    parser.add_argument("recordings", type=Path)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--least", type=float, default=LEAST_S)
    args = parser.parse_args()
    done = (
        {
            json.loads(line)["file"]
            for line in args.out.read_text(encoding="utf-8").splitlines()
        }
        if args.out.exists()
        else set()
    )
    rows = [
        row
        for row in json.loads(args.recordings.read_text(encoding="utf-8"))
        if row["file"] not in done
    ]
    with (
        ProcessPoolExecutor(args.jobs, initializer=give_way) as pool,
        args.out.open("a", encoding="utf-8", newline="\n") as out,
    ):
        for row in pool.map(
            measured, [(row, str(args.root), args.least) for row in rows]
        ):
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()
            emit(
                row["file"][-50:],
                len(row["strokes"]),
                [
                    (place["from"], place["to"], place["per_s"], place["over_db"])
                    for place in row["places"]
                ],
                flush=True,
            )


if __name__ == "__main__":
    main()
