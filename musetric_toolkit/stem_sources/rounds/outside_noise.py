# ruff: noqa: PLR2004
from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.ndimage import uniform_filter1d
from scipy.optimize import brentq

from musetric_toolkit.stem_sources.clean.beside import give_way
from musetric_toolkit.stem_sources.clean.coder_grid import wall_of
from musetric_toolkit.stem_sources.locations import STEM_PROJECT
from musetric_toolkit.stem_sources.output import emit
from musetric_toolkit.stem_sources.rounds.noise_bank import (
    decibels,
    in_bands,
    spectra,
    told,
)
from musetric_toolkit.stem_sources.rounds.noise_in_voices import runs

HERE = STEM_PROJECT / "tools" / "rounds"
LEAST_S, BLOCK_S, OVERLAP_S, GRID_S = (5.0, 120.0, 10.0, 0.02)
BEFORE_S, AFTER_S, EDGE_S = (0.25, 0.4, 0.15)
TONE_SIZE_S, TONE_HELD, TONE_DB, TONE_FROM_HZ = (0.0929, 9, 9.0, 120.0)
PATCH_SIZE_S, PATCH_OVER, PATCH_WANDERS_DB = (0.0464, 6, 2.5)
STROKE_S, STROKE_BLOCK, STROKE_WANDERS_DB = (0.005, 4, 1.5)
STROKE_BANDS = ((200, 1000), (1000, 4000), (4000, 16000))
CHANCE, LOOSER_DB = (1e-07, 3.0)
AROUND_S = 5.0
HEARD_FROM_HZ, UNHEARD_DB, TONE_BESIDE = (40.0, -60.0, 31)
DRIFT_BANDS, DRIFT_DB, DRIFT_OVER_S = (
    ((40, 200), (200, 1000), (1000, 4000), (4000, 16000)),
    (6.0, 4.0, 4.0, 4.0),
    1.0,
)
DEAD_DB = -96.0
THIRDS = tuple(round(1000 * 2 ** (step / 3), 1) for step in range(-15, 13))
LINE_FRAME_S, LINE_DB, LINE_BESIDE_HZ, MAINS = (0.7, 10.0, 25.0, (50, 60))
MAINS_TO_HZ, MAINS_NEAR_HZ, MAINS_DRIFT, MAINS_ALONE, MAINS_LOW_HZ = (
    1500.0,
    0.8,
    0.001,
    0.1,
    450.0,
)
HOLE_DB, HOLES_BY_CHANCE = (-25.0, 0.0022)
HOLE_AREAS = ((1000, 4000), (4000, 8000), (8000, 12000), (12000, 16000), (16000, 20000))
TOP_BAND_HZ, TOP_FIRST_HZ, TOP_LAST_HZ, TOP_WHOLE_HZ, TOP_FALLS_DB, TOP_WALL_DB = (
    250.0,
    4000.0,
    21500.0,
    19500.0,
    6.0,
    20.0,
)
LOOP_FROM_S, OWN_FROM_HZ = (0.25, 100.0)


def bound_of(freedom: float, chance: float = CHANCE) -> float:
    wanted = -np.log(chance) / max(freedom, 0.5)
    return float(
        decibels(
            brentq(lambda ratio: ratio - 1 - np.log(ratio) - wanted, 1.0001, 1000000.0)
        )
    )


def third_edges(rate: int) -> list[tuple[float, float]]:
    return [
        (middle / 2 ** (1 / 6), middle * 2 ** (1 / 6))
        for middle in THIRDS
        if middle * 2 ** (1 / 6) < rate / 2
    ]


def running_middle(level: np.ndarray, hop_s: float, of=np.median) -> np.ndarray:
    each, wide = (max(1, round(1 / hop_s)), round(AROUND_S / hop_s))
    out = np.empty_like(level)
    for start in range(0, len(level), each):
        out[start : start + each] = of(
            level[max(0, start - wide) : start + each + wide], 0
        )
    return out


def held(values: np.ndarray, over: int) -> np.ndarray:
    total = np.cumsum(
        np.concatenate([np.zeros((1, *values.shape[1:]), np.float64), values]), 0
    )
    return (total[over:] - total[:-over]) / over


def on_grid(times: np.ndarray, before: float, after: float, count: int) -> np.ndarray:
    mask = np.zeros(count, bool)
    for time in times:
        mask[
            max(0, int((time - before) / GRID_S)) : int((time + after) / GRID_S) + 1
        ] = True
    return mask


def tone_times(wave: np.ndarray, rate: int, looser: float) -> np.ndarray:
    size = round(TONE_SIZE_S * rate) // 2 * 2
    power = spectra(wave, rate, size, size // 4)
    if len(power) <= TONE_HELD:
        return np.empty(0)
    heard = float(power[:, round(HEARD_FROM_HZ * size / rate) :].sum(1).mean())
    power = power[:, round(TONE_FROM_HZ * size / rate) :]
    middle = running_middle(power, size / 4 / rate) / np.log(2)
    beside = uniform_filter1d(
        running_middle(power, size / 4 / rate, np.mean), TONE_BESIDE, axis=1
    )
    usual = np.maximum(middle, beside)[TONE_HELD // 2 :][
        : len(power) - TONE_HELD + 1
    ] + heard * 10 ** (UNHEARD_DB / 10)
    over = held(power, TONE_HELD) / np.maximum(usual, 1e-20)
    return (
        (
            np.flatnonzero((over > 10 ** ((TONE_DB + looser) / 10)).any(1))
            + (TONE_HELD + 3) / 2
        )
        * size
        / 4
        / rate
    )


def patch_times(wave: np.ndarray, rate: int, looser: float) -> np.ndarray:
    size, hop = (round(PATCH_SIZE_S * rate) // 2 * 2, round(GRID_S * rate))
    bands = third_edges(rate)
    power = held(in_bands(spectra(wave, rate, size, hop), rate, bands), PATCH_OVER)
    level = decibels(power + power.sum(1).mean() * 10 ** (UNHEARD_DB / 10))
    seconds = (PATCH_OVER - 1) * hop / rate + size / rate / 2
    bounds = np.array(
        [
            PATCH_WANDERS_DB + looser + bound_of((high - low) * seconds)
            for low, high in bands
        ]
    )
    apart = np.abs(level - running_middle(level, hop / rate)) > bounds
    return (
        np.flatnonzero(apart.any(1)) * hop + size / 2
    ) / rate + PATCH_OVER * GRID_S / 2


def stroke_times(wave: np.ndarray, rate: int, looser: float) -> np.ndarray:
    size = round(STROKE_S * rate) // 2 * 2
    bands = [(low, min(high, rate / 2)) for low, high in STROKE_BANDS if low < rate / 2]
    level = decibels(in_bands(spectra(wave, rate, 2 * size, size), rate, bands))
    count = len(level) // STROKE_BLOCK
    most = level[: count * STROKE_BLOCK].reshape(count, STROKE_BLOCK, -1).max(1)
    second = round(1 / (STROKE_BLOCK * size / rate))
    usual = np.stack(
        [
            np.median(most[max(0, at - second) : at + second + 1], 0)
            for at in range(0, count, max(1, second // 4))
        ]
    )
    usual = np.repeat(usual, max(1, second // 4), 0)[:count]
    bounds = np.array(
        [
            STROKE_WANDERS_DB + looser + bound_of((high - low) * STROKE_S)
            for low, high in bands
        ]
    )
    return np.flatnonzero((most - usual > bounds).any(1)) * STROKE_BLOCK * size / rate


def dead_times(wave: np.ndarray, rate: int) -> np.ndarray:
    size = round(GRID_S * rate)
    count = len(wave) // size
    level = decibels(
        np.square(wave[: count * size].reshape(count, size, -1)).mean((1, 2))
    )
    clipped = (np.abs(wave[: count * size]).reshape(count, size, -1) >= 0.9995).sum(
        (1, 2)
    ) > 2
    return np.flatnonzero((level < DEAD_DB) | clipped) * GRID_S


def events(wave: np.ndarray, rate: int, looser: float = 0.0) -> dict[str, np.ndarray]:
    count = int(len(wave) / rate / GRID_S) + 1
    masks = {
        name: np.zeros(count, bool) for name in ("tone", "patch", "stroke", "dead")
    }
    step, size = (round((BLOCK_S - OVERLAP_S) * rate), round(BLOCK_S * rate))
    for start in range(0, max(1, len(wave) - round(OVERLAP_S * rate)), step):
        part = wave[start : start + size]
        if len(part) < rate:
            break
        offset = start / rate

        def inner(times):
            return (
                times[
                    (times >= (OVERLAP_S / 2 if start else 0))  # noqa: B023
                    & (
                        times
                        < (
                            BLOCK_S - OVERLAP_S / 2
                            if start + size < len(wave)  # noqa: B023
                            else np.inf
                        )
                    )
                ]
                + offset  # noqa: B023
            )

        masks["tone"] |= on_grid(
            inner(tone_times(part, rate, looser)), BEFORE_S + 0.1, AFTER_S, count
        )
        masks["patch"] |= on_grid(
            inner(patch_times(part, rate, looser)), BEFORE_S, AFTER_S, count
        )
        masks["stroke"] |= on_grid(
            inner(stroke_times(part, rate, looser)), EDGE_S, BEFORE_S, count
        )
        masks["dead"] |= on_grid(inner(dead_times(part, rate)), EDGE_S, EDGE_S, count)
    return masks


def even_parts(
    level: np.ndarray, first: int, last: int, least: int
) -> list[tuple[int, int]]:
    if last - first < least:
        return []
    best, start = ((0, first, first), first)
    for end in range(first + 1, last + 1):
        while (np.ptp(level[start:end], 0) > DRIFT_DB[: level.shape[1]]).any():
            start += 1
        best = max(best, (end - start, start, end))
    if best[0] < least:
        return []
    return (
        even_parts(level, first, best[1], least)  # noqa: RUF005
        + [best[1:]]
        + even_parts(level, best[2], last, least)
    )


def stretches(
    wave: np.ndarray, rate: int, masks: dict[str, np.ndarray], least_s: float
) -> list[tuple[float, float]]:
    free = ~np.logical_or.reduce(list(masks.values()))
    free[: round(EDGE_S / GRID_S)] = False
    free[int(len(wave) / rate / GRID_S) - round(EDGE_S / GRID_S) :] = False
    hop, found = (0.25, [])
    bands = [(low, min(high, rate / 2)) for low, high in DRIFT_BANDS if low < rate / 2]
    size = round(0.1 * rate) // 2 * 2
    for a, b in runs(free):
        if (b - a) * GRID_S < least_s:
            continue
        begin, end = (a * GRID_S, b * GRID_S)
        part = wave[round(begin * rate) : round(end * rate)]
        power = in_bands(spectra(part, rate, size, size // 2), rate, bands)
        over = round(DRIFT_OVER_S / (size / 2 / rate))
        level = decibels(held(power, over))[:: round(hop / (size / 2 / rate))]
        for first, last in even_parts(level, 0, len(level), round(least_s / hop)):
            found.append(
                (
                    round(begin + first * hop, 2),
                    round(min(end, begin + (last - 1) * hop + DRIFT_OVER_S), 2),
                )
            )
    apart = [
        (max(a, found[at - 1][1]) if at else a, b) for at, (a, b) in enumerate(found)
    ]
    return [(a, b) for a, b in apart if b - a >= least_s]


def lines_of(wave: np.ndarray, rate: int) -> list[dict]:
    size = round(LINE_FRAME_S * rate) // 2 * 2
    power = spectra(wave, rate, size, size // 4).mean(0)
    level, step = (decibels(power), rate / size)
    beside, near = (round(LINE_BESIDE_HZ / step), 3)
    found = []
    for index in range(
        round(35 / step), min(len(power) - beside - 1, round(18000 / step))
    ):
        if power[index] != power[index - 2 : index + 3].max():
            continue
        around = np.concatenate(
            [
                level[max(1, index - beside) : index - near],
                level[index + near + 1 : index + beside + 1],
            ]
        )
        if (over := (level[index] - np.median(around))) >= LINE_DB:
            found.append(
                {
                    "hz": round(index * step, 1),
                    "over_db": round(float(over), 1),
                    "share": round(
                        float(power[index - 2 : index + 3].sum() / power.sum()), 5
                    ),
                }
            )
    return found


def of_base(line: dict, base: int) -> bool:
    return (
        line["hz"] < MAINS_TO_HZ
        and abs(line["hz"] - base * round(line["hz"] / base))
        < MAINS_NEAR_HZ + MAINS_DRIFT * line["hz"]
    )


def mains_of(lines: list[dict]) -> tuple[int | None, float]:
    alone = {
        base: [
            line
            for line in lines
            if of_base(line, base)
            and (not any(of_base(line, other) for other in MAINS if other != base))
        ]
        for base in MAINS
    }
    alone = {
        base: found if any(line["hz"] <= MAINS_LOW_HZ + 1 for line in found) else []
        for base, found in alone.items()
    }
    of_them = {base: sum(line["share"] for line in alone[base]) for base in MAINS}
    base = max(
        MAINS,
        key=lambda one: (of_them[one] >= MAINS_ALONE, len(alone[one]), of_them[one]),
    )
    return (
        (base, sum(line["share"] for line in lines if of_base(line, base)))
        if len(alone[base]) >= 2 or of_them[base] >= MAINS_ALONE
        else (None, 0.0)
    )


def holes_of(wave: np.ndarray, rate: int) -> list[float | None]:
    out = []
    power = spectra(wave[: 20 * rate, :1], rate, 512, 256)
    hertz = np.arange(power.shape[1]) * rate / 512
    for low, high in HOLE_AREAS:
        part = power[:, (hertz >= low) & (hertz < high)]
        out.append(
            round(
                float(
                    (part < np.median(part, 0) * 10 ** (HOLE_DB / 10)).mean()
                    / HOLES_BY_CHANCE
                ),
                1,
            )
            if part.shape[1] and high <= rate / 2 + 1
            else None
        )
    return out


def top_of(wave: np.ndarray, rate: int, first_hz: float = TOP_FIRST_HZ) -> int | None:
    size, step = (4096, rate / 4096)
    power = spectra(wave, rate, size, size // 2).mean(0)
    width = round(TOP_BAND_HZ / step)
    level = decibels(
        np.array(
            [power[at : at + width].sum() for at in range(0, size // 2 - width, width)]
        )
    )
    hertz = np.arange(len(level)) * width * step
    level, over = (level[hertz < TOP_LAST_HZ], round(1000 / (width * step)))
    falls = {
        at: float(np.median(level[at - over : at]) - level[at + 2 :].max())
        for at in range(over, len(level) - 2)
        if hertz[at] >= first_hz
    }
    ends = [at for at, fall in falls.items() if fall >= TOP_FALLS_DB]
    if not ends:
        return None
    last = next((at for at in ends if falls[at] >= TOP_WALL_DB), ends[-1])
    at = max((at for at in ends if last - over <= at <= last + over), key=falls.get)
    return round(float(hertz[at])) if hertz[at] < TOP_WHOLE_HZ else None


def loop_of(wave: np.ndarray, rate: int) -> dict:
    mono = wave[: 60 * rate].mean(1).astype(np.float64)
    size = 2 ** int(np.ceil(np.log2(2 * len(mono))))
    turned = np.fft.rfft(mono, size)
    power = np.square(np.abs(turned))
    wide = 401
    smooth = np.convolve(power, np.ones(wide) / wide, "same")
    whitened = np.minimum(power / np.maximum(smooth, 1e-30), 4.0)
    hertz = np.arange(len(power)) * rate / size
    whitened[(hertz < 300) | (hertz > 14000)] = 0
    alike = np.fft.irfft(whitened, size)[: len(mono)] / (whitened.sum() * 2 / size)
    alike *= len(mono) / np.maximum(len(mono) - np.arange(len(mono)), 1)
    first, last = (round(LOOP_FROM_S * rate), len(mono) - rate)
    if last <= first:
        return {"lag_s": None, "alike": 0.0}
    at = first + int(alike[first:last].argmax())
    return {"lag_s": round(at / rate, 4), "alike": round(float(alike[at]), 3)}


def described(wave: np.ndarray, rate: int) -> dict:
    kind = told(wave, rate, 0.0)
    lines = lines_of(wave, rate)
    base, share = mains_of(lines)
    others = [
        line
        for line in lines
        if line["hz"] >= OWN_FROM_HZ and (not base or not of_base(line, base))
    ]
    size = round(TONE_SIZE_S * rate) // 2 * 2
    thirds = decibels(
        in_bands(spectra(wave, rate, size, size // 2), rate, third_edges(rate)).mean(0)
    )
    return {
        "kind_by_shares": kind["kind"],
        "shares": kind["shares"],
        "level_db": kind["level_db"],
        "moves_db": kind["moves_db"],
        "thirds_db": [round(float(level), 1) for level in thirds],
        "mains_hz": base,
        "mains_share": round(share, 3),
        "lines": sorted(lines, key=lambda line: -line["over_db"])[:12],
        "other_lines": len(others),
        "other_share": round(sum(line["share"] for line in others), 3),
        "top_hz": top_of(wave, rate),
        "holes": holes_of(wave, rate),
        "loop": loop_of(wave, rate),
    }


def measured(job: tuple[dict, str, float]) -> dict:
    row, root, least_s = job
    path = Path(root) / row["file"]
    try:
        wave, rate = sf.read(path, dtype="float32", always_2d=True)
    except sf.LibsndfileError as error:
        return {
            "file": row["file"],
            "seconds": 0.0,
            "unread": str(error),
            "stretches": [],
        }
    wave = wave[:, :2]
    masks = events(wave, rate)
    found = {place: "whole" for place in stretches(wave, rate, masks, least_s)}
    for passed, others in (
        ("all but the tones", {**masks, "tone": np.zeros_like(masks["tone"])}),
        ("looser bounds", events(wave, rate, LOOSER_DB)),
    ):
        found |= {
            place: passed
            for place in stretches(wave, rate, others, least_s)
            if not any((place[0] < end and place[1] > begin for begin, end in found))
        }
    out = {
        "file": row["file"],
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "seconds": round(len(wave) / rate, 2),
        "rate": rate,
        "channels": wave.shape[1],
        "covered": {name: round(float(mask.mean()), 3) for name, mask in masks.items()},
        "stretches": [],
    }
    if found:
        longest = max(found, key=lambda place: place[1] - place[0])
        cut = wave[round(longest[0] * rate) : round(longest[1] * rate)][
            : 30 * rate, 0
        ].astype(np.float64)
        out["wall_hz"] = wall_of(cut, rate)
    for (begin, end), passed in sorted(found.items()):
        out["stretches"].append(
            {
                "from": begin,
                "to": end,
                "passed": passed,
                **described(
                    wave[round(begin * rate) : round(end * rate)][: 60 * rate], rate
                ),
            }
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Out of recordings from outside the stretches of 5 s "
            "and more in which nothing but a steady noise is heard, "
            "by measure: no pitch that comes and goes, no patch, no "
            "stroke, no silence and no drift. Each with its kind, "
            "its spectrum, how far up it reaches and whether a "
            "lossy coder or a loop is in it. What passes here still "
            "has to be looked at."
        )
    )
    parser.add_argument(
        "recordings",
        type=Path,
        help="a list of recordings, each with file, author, page and licence",
    )
    parser.add_argument(
        "--root", type=Path, required=True, help="the folder the files are named from"
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help=(
            "one line of JSON for each recording is added here, and "
            "none is read twice"
        ),
    )
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument(
        "--least", type=float, default=LEAST_S, help="the shortest stretch, in seconds"
    )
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
        if row["file"] not in done and row["seconds"] >= args.least
    ]
    with (
        ProcessPoolExecutor(args.jobs, initializer=give_way) as pool,
        args.out.open("a", encoding="utf-8", newline="\n") as out,
    ):
        for index, row in enumerate(
            pool.map(measured, [(row, str(args.root), args.least) for row in rows]), 1
        ):
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()
            emit(
                index,
                len(rows),
                len(row["stretches"]),
                round(sum(part["to"] - part["from"] for part in row["stretches"]), 1),
                row["file"][-70:],
                flush=True,
            )


if __name__ == "__main__":
    main()
