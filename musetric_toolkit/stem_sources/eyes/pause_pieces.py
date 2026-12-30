# ruff: noqa: PLR0913, PLR2004
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np

from musetric_toolkit.stem_sources.eyes import pauses
from musetric_toolkit.stem_sources.eyes.pauses import CENTRES, FRAMES, PARTS, runs
from musetric_toolkit.stem_sources.output import emit

WIDE_HZ = (20, 100, 300, 800, 2000, 4000, 7000, 16000)
WIDE = [
    (low <= CENTRES) & (high > CENTRES) for low, high in itertools.pairwise(WIDE_HZ)
]
NAMES = ("deep", "low", "words", "middle", "bright", "hiss", "top")
FLOOR_SHARE, FLOOR_REACH, FLOOR_LEAST = (15, 12.0, 150)
OWN_FLOOR_SECONDS = 2.0
LOWEST_DB = -110.0
ATOM, MOST_ATOMS, COST = (2, 600, 420.0)
STROKE_DB, STROKE_PARTS, STROKE_NEAR = (12.0, 6, 24)


def in_wide(level: np.ndarray) -> np.ndarray:
    power = 10 ** (np.maximum(level.astype("float32"), LOWEST_DB) / 10)
    return np.stack([10 * np.log10(power[:, among].sum(1)) for among in WIDE], 1)


def floors(
    wide: np.ndarray, places: list[tuple[int, int]], muted: np.ndarray
) -> np.ndarray:
    near_mute = np.convolve(muted, np.ones(9), "same") > 0
    usable = np.zeros(len(wide), bool)
    for start, stop in places:
        usable[start:stop] = True
    usable &= ~near_mute
    rows, out = (
        np.flatnonzero(usable),
        np.empty((len(places), wide.shape[1]), "float32"),
    )
    for index, (start, stop) in enumerate(places):
        own = rows[(rows >= start) & (rows < stop)]
        chosen = own
        if len(own) < OWN_FLOOR_SECONDS * FRAMES:
            for reach in (FLOOR_REACH, 3 * FLOOR_REACH, 1000000000.0):
                chosen = rows[
                    (rows >= start - reach * FRAMES) & (rows < stop + reach * FRAMES)
                ]
                if len(chosen) >= FLOOR_LEAST:
                    break
        if not len(chosen):
            chosen = np.arange(start, stop)
        out[index] = np.percentile(wide[chosen], FLOOR_SHARE, axis=0)
        if len(own):
            out[index] = np.minimum(out[index], np.percentile(wide[own], 60, axis=0))
    return out


def split(values: np.ndarray, cost: float = COST) -> list[tuple[int, int]]:
    starts = list(range(0, len(values), ATOM))
    ends = starts[1:] + [len(values)]  # noqa: RUF005
    sums = [values[start:end].sum(0) for start, end in zip(starts, ends, strict=False)]
    sizes = [end - start for start, end in zip(starts, ends, strict=False)]

    def price(left: int) -> float:
        apart = sums[left] / sizes[left] - sums[left + 1] / sizes[left + 1]
        return (
            float((apart**2).sum())
            * sizes[left]
            * sizes[left + 1]
            / (sizes[left] + sizes[left + 1])
        )

    prices = [price(left) for left in range(len(starts) - 1)]
    while prices:
        left = int(np.argmin(prices))
        if prices[left] > cost:
            break
        sums[left] = sums[left] + sums[left + 1]
        sizes[left] += sizes[left + 1]
        ends[left] = ends[left + 1]
        for each in (starts, ends, sums, sizes):
            del each[left + 1]
        del prices[left]
        if left < len(prices):
            prices[left] = price(left)
        if left:
            prices[left - 1] = price(left - 1)
    return list(zip(starts, ends, strict=False))


def pieces_in(
    wide: np.ndarray, floor: np.ndarray, start: int, stop: int
) -> list[tuple[int, int]]:
    values = np.maximum(wide[start:stop], np.maximum(floor, LOWEST_DB) - 2)
    smooth = np.stack(
        [
            np.convolve(np.pad(line, 1, mode="edge"), np.ones(3) / 3, "valid")
            for line in values.T
        ],
        1,
    )
    out = []
    for first in range(0, len(smooth), MOST_ATOMS * ATOM):
        out += [
            (start + first + a, start + first + b)
            for a, b in split(smooth[first : first + MOST_ATOMS * ATOM])
        ]
    return out


def short_strokes(strokes: np.ndarray, start: int, stop: int) -> list[dict]:
    part, found = (strokes[start * PARTS : stop * PARTS].astype("float32"), [])
    for band in range(part.shape[1]):
        line = part[:, band]
        if len(line) < 2 * STROKE_NEAR:
            continue
        padded = np.pad(line, STROKE_NEAR, mode="reflect")
        around = np.median(
            np.lib.stride_tricks.sliding_window_view(padded, 2 * STROKE_NEAR + 1),
            axis=1,
        )
        for first, last in runs(line > around + STROKE_DB):
            peak = first + int(line[first:last].argmax())
            wide = [int(peak), int(peak) + 1]
            while wide[0] > 0 and line[wide[0] - 1] > line[peak] - 10:
                wide[0] -= 1
            while wide[1] < len(line) and line[wide[1]] > line[peak] - 10:
                wide[1] += 1
            if wide[1] - wide[0] <= STROKE_PARTS:
                found.append(
                    {
                        "at": start / FRAMES + peak / PARTS / FRAMES,
                        "long": (wide[1] - wide[0]) / PARTS / FRAMES,
                        "band": band,
                        "db": float(line[peak]),
                        "over": float(line[peak] - around[peak]),
                    }
                )
    return sorted(found, key=lambda row: row["at"])


def told(
    track: dict,
    wide: np.ndarray,
    floor: np.ndarray,
    pause: tuple[int, int],
    first: int,
    last: int,
    strokes: list[dict],
) -> dict:
    level, over = (wide[first:last], wide[first:last] - floor)
    excess = 10 * np.log10(np.maximum(10 ** (level / 10) - 10 ** (floor / 10), 1e-12))
    mean = 10 * np.log10((10 ** (level / 10)).mean(0))
    loud = 10 * np.log10((10 ** (level[:, 1:] / 10)).sum(1))
    before, after = (wide[max(0, first - 3) : first], wide[last : last + 3])
    inside = [
        stroke for stroke in strokes if first / FRAMES <= stroke["at"] < last / FRAMES
    ]
    size = last - first
    times = np.arange(size) / FRAMES
    slope = float(np.polyfit(times, loud, 1)[0]) if size >= 5 else 0.0
    voiced = track["periodic"][first:last]
    row = {
        "long": size / FRAMES,
        "since": (first - pause[0]) / FRAMES,
        "until": (pause[1] - last) / FRAMES,
        "pause": (pause[1] - pause[0]) / FRAMES,
        "after_voice": (
            float(track["singing"][max(0, pause[0] - 1)]) if pause[0] else 0.0
        ),
        "before_voice": (
            float(track["singing"][pause[1]])
            if pause[1] < len(track["singing"])
            else 0.0
        ),
        "level": float(np.median(loud)),
        "loudest": float(loud.max()),
        "slope": slope,
        "moves": float(loud.std()),
        "steps": float(np.abs(np.diff(loud)).mean()) if size > 1 else 0.0,
        "rise": (
            float(
                np.median(loud[:3])
                - 10 * np.log10((10 ** (before[:, 1:] / 10)).sum(1)).mean()
            )
            if len(before)
            else 0.0
        ),
        "fall": (
            float(
                np.median(loud[-3:])
                - 10 * np.log10((10 ** (after[:, 1:] / 10)).sum(1)).mean()
            )
            if len(after)
            else 0.0
        ),
        "peak_at": float(loud.argmax() / max(1, size - 1)),
        "periodic": float(np.median(voiced)),
        "pitched": float((voiced > 0.5).mean()),
        "strokes": len(inside),
        "stroke_over": max((stroke["over"] for stroke in inside), default=0.0),
        "stroke_rate": len(inside) / (size / FRAMES),
    }
    lined = track["lined"][first:last]
    for index, name in enumerate(NAMES):
        row[f"over_{name}"] = float(np.median(over[:, index]))
        row[f"most_{name}"] = float(over[:, index].max())
        row[f"level_{name}"] = float(mean[index])
        row[f"excess_{name}"] = float(
            np.median(excess[:, index]) - np.median(excess, 0).max()
        )
    for index in range(lined.shape[1]):
        row[f"lined_{index}"] = float(np.mean(lined[:, index]))
    row["top_ratio"] = float(mean[4:].max() - mean[1:4].max())
    row["deep_ratio"] = float(mean[0] - mean[1:].max())
    return row


def of_track(path: Path) -> list[dict]:
    track = dict(np.load(path))
    track["singing"] = pauses.sung(
        track["level"], track["hz"], track["periodic"], track["lined"]
    )
    places = pauses.cut(track["singing"], track["muted"])
    if not places:
        return []
    wide = in_wide(track["level"])
    rows = []
    for index, (pause, floor) in enumerate(
        zip(places, floors(wide, places, track["muted"]), strict=False)
    ):
        strokes = short_strokes(track["strokes"], *pause)
        for first, last in pieces_in(wide, floor, *pause):
            rows.append(
                {
                    "pause": index,
                    "from": first / FRAMES,
                    "to": last / FRAMES,
                    "in": [place / FRAMES for place in pause],
                    "told": told(track, wide, floor, pause, first, last, strokes),
                }
            )
    return rows


if __name__ == "__main__":
    emit(json.dumps(of_track(Path(sys.argv[1]))[:3], indent=1))
