# ruff: noqa: PLR2004
from __future__ import annotations

import argparse
import itertools
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf

from musetric_toolkit.stem_sources.output import emit

RATE, HOP, SIZE = (44100, 220, 882)
BANDS = ((80, 400), (400, 2000), (2000, 10000))
THIRDS = (700, 880, 1110, 1400, 1760, 2200, 2800, 3500, 4400, 5600, 7000, 9000)
NARROW = tuple(itertools.pairwise(THIRDS))
HARMONICS, FINE, MOST_DB, NEAR_HZ, SURE, LEAST_OVER_DB, LEAST_PAUSE_S = (
    10,
    4,
    12.0,
    0.25,
    45.0,
    1.0,
    3.0,
)
NARROW_OVER_DB, NARROW_FEWEST, SURE_STRENGTH, OVER_CHANCE = (6.0, 8, 0.6, 0.1)
PAUSE_DB, LEAST_DB, DEAD_DB = (-20.0, -75.0, -95.0)
BESIDE_S, OVER_DB, WIDEST_S, AROUND_S = (0.06, 9.0, 0.05, 0.15)
PERIODS, FEWEST, DRAWS, ONE_BEAT, BEATS = ((0.24, 1.3), 10, 60, (0.3, 1.1), 5)
PASTED_S = 0.004


def envelopes(wave: np.ndarray, bands: tuple = BANDS) -> np.ndarray:
    window = np.hanning(SIZE).astype(np.float32)
    pieces = np.lib.stride_tricks.sliding_window_view(wave, SIZE)[::HOP]
    hertz = np.fft.rfftfreq(SIZE, 1 / RATE)
    out = np.zeros((len(pieces), len(bands) + 1))
    for start in range(0, len(pieces), 2048):
        power = (
            np.abs(np.fft.rfft(pieces[start : start + 2048] * window)) ** 2
            * 2
            / SIZE
            / float((window**2).sum())
        )
        out[start : start + 2048] = np.stack(
            [power[:, (hertz >= low) & (hertz < high)].sum(1) for low, high in bands]
            + [power.sum(1)],
            1,
        )
    return 10 * np.log10(out + 1e-20)


def around(level: np.ndarray, half: int) -> np.ndarray:
    padded = np.pad(level, half, mode="edge")
    return np.median(np.lib.stride_tricks.sliding_window_view(padded, 2 * half + 1), 1)


def resting(level: np.ndarray) -> tuple[np.ndarray, float]:
    second = RATE / HOP
    whole = 10 * np.log10(
        np.convolve(10 ** (level[:, -1] / 10), np.ones(80) / 80, "same") + 1e-20
    )
    loud = float(np.percentile(whole[whole > -60], 90)) if (whole > -60).any() else 0.0
    rest = (
        10
        * np.log10(
            np.convolve(10 ** (level[:, -1] / 10), np.ones(20) / 20, "same") + 1e-20
        )
        < loud + PAUSE_DB
    ) & (level[:, -1] > DEAD_DB)
    return (
        np.convolve(~rest, np.ones(2 * round(BESIDE_S * second) + 1), "same") < 0.5,
        loud,
    )


def peaks(
    own: np.ndarray, rest: np.ndarray, over_db: float, least_db: float
) -> list[tuple[float, float]]:
    second = RATE / HOP
    over = own - around(own, round(AROUND_S * second))
    widest, found = (round(WIDEST_S * second), [])
    for peak in np.flatnonzero(rest & (over > over_db) & (own > least_db)):
        if (
            own[peak] < own[max(0, peak - 8) : peak + 9].max()
            or own[peak] - own[max(0, peak - 5) : peak + 1].min() < over_db - 1
        ):
            continue
        if (
            own[max(0, peak - widest) : peak + widest + 1] > own[peak] - 6
        ).sum() <= widest:
            found.append((peak / second, float(own[peak])))
    return found


def ticks(level: np.ndarray) -> tuple[np.ndarray, float, float]:
    rest, loud = resting(level)
    found = sorted(
        (
            (moment, height - loud)
            for band in range(level.shape[1] - 1)
            for moment, height in peaks(level[:, band], rest, OVER_DB, loud + LEAST_DB)
        )
    )
    kept: list[tuple[float, float]] = []
    for moment, height in found:
        if kept and moment - kept[-1][0] < 0.04:
            kept[-1] = max(kept[-1], (moment, height), key=lambda one: one[1])
        else:
            kept.append((moment, height))
    return (np.array(kept).reshape(-1, 2), loud, float(rest.sum() * HOP / RATE))


def in_one_band(wave: np.ndarray) -> list[dict]:
    level = envelopes(wave, NARROW)
    rest, loud = resting(level)
    if rest.sum() * HOP / RATE < LEAST_PAUSE_S:
        return []
    size = 2 ** int(np.ceil(np.log2(len(level) * FINE)))
    hertz = np.fft.rfftfreq(size, HOP / RATE)
    beats = np.flatnonzero((hertz > 1 / ONE_BEAT[1]) & (hertz < 1 / ONE_BEAT[0]))
    near = round(NEAR_HZ / hertz[1])
    out = []
    for band, edges in enumerate(NARROW):
        over = np.clip(
            level[:, band] - around(level[:, band], round(AROUND_S * RATE / HOP)),
            0,
            MOST_DB,
        )
        power = np.abs(np.fft.rfft((over - over[rest].mean()) * rest, size)) ** 2
        whole = np.concatenate([[0.0], np.cumsum(power)])
        at = beats[:, None] * np.arange(1, HARMONICS + 1)
        beside = (
            whole[np.minimum(at + near, len(power))] - whole[np.maximum(at - near, 0)]
        ) / (2 * near)
        score = (power[at] / beside).sum(1)
        best = int(score.argmax())
        found = np.array(
            peaks(level[:, band], rest, NARROW_OVER_DB, DEAD_DB - 40)
        ).reshape(-1, 2)
        times = (
            without_copies(found[:, 0]) if len(found) >= NARROW_FEWEST else found[:, 0]
        )
        if len(times) >= NARROW_FEWEST:
            asked = regular(times)
            if (
                asked["strength"] >= SURE_STRENGTH
                and asked["strength"] - asked["chance"] >= OVER_CHANCE
            ):
                out.append(
                    {
                        "by": "ticks",
                        "hertz": list(edges),
                        "ticks": len(times),
                        "db": round(float(np.median(found[:, 1])) - loud, 1),
                        **asked,
                        "at": [round(float(moment), 2) for moment in found[:, 0]],
                    }
                )
        if score[best] >= SURE:
            phase = np.arange(len(level)) * HOP / RATE * hertz[beats[best]] % 1
            folded = np.array(
                [
                    (
                        over[rest & (np.floor(phase * 50) == part)].mean()
                        if (rest & (np.floor(phase * 50) == part)).any()
                        else 0.0
                    )
                    for part in range(50)
                ]
            )
            height = float(folded.max() - np.median(folded))
            if height >= LEAST_OVER_DB:
                out.append(
                    {
                        "by": "folding",
                        "hertz": list(edges),
                        "period": round(1 / float(hertz[beats[best]]), 4),
                        "score": round(float(score[best]), 1),
                        "over_db": round(height, 1),
                        "beside_db": round(
                            float(np.median(level[rest, band])) - loud, 1
                        ),
                        "first_s": round(
                            float(folded.argmax() / 50 / hertz[beats[best]]), 3
                        ),
                    }
                )
    return out


def strength(times: np.ndarray, beats: np.ndarray) -> np.ndarray:
    return np.abs(np.exp(2j * np.pi * np.outer(beats, times)).mean(1))


def without_copies(times: np.ndarray) -> np.ndarray:
    steps = np.subtract.outer(times, times)
    far = np.sort(steps[steps > 4])
    if len(far) < 8:
        return times
    same = np.searchsorted(far, far + PASTED_S) - np.arange(len(far))
    kept = np.ones(len(times), bool)
    for lag in {
        round(far[index] / PASTED_S) * PASTED_S
        for index in np.flatnonzero(same >= max(6, 0.1 * len(times)))
    }:
        kept &= ~(np.abs(steps - lag) < PASTED_S).any(1)
    return times[kept] if kept.sum() >= 4 else times


def onsets(level: np.ndarray) -> np.ndarray:
    floor = np.maximum(level[:, :-1], -70)
    rise = np.maximum(np.diff(floor, axis=0, prepend=floor[:1]), 0).sum(1)
    return rise - rise.mean()


def beats_of(rise: np.ndarray) -> list[float]:
    size = 2 ** int(np.ceil(np.log2(len(rise) * 8)))
    power, hertz = (np.abs(np.fft.rfft(rise, size)), np.fft.rfftfreq(size, HOP / RATE))
    inside = np.flatnonzero((hertz > 1 / ONE_BEAT[1]) & (hertz < 1 / ONE_BEAT[0]))
    summed = power[inside] + power[2 * inside] + power[4 * inside]
    found: list[float] = []
    for index in summed.argsort()[::-1]:
        if all(abs(hertz[inside[index]] - other) > 0.02 for other in found):
            found.append(float(hertz[inside[index]]))
        if len(found) == BEATS:
            break
    return found


def regular(times: np.ndarray, seed: int = 0) -> dict:
    span = max(times.max() - times.min(), 10.0)
    beats = np.arange(1 / PERIODS[1], 1 / PERIODS[0], 1 / (4 * span))
    own = strength(times, beats)
    draw = np.random.default_rng(seed)
    chance = [
        strength(times + draw.uniform(-0.35, 0.35, len(times)), beats).max()
        for _ in range(DRAWS)
    ]
    best = int(own.argmax())
    return {
        "period": round(1 / float(beats[best]), 4),
        "strength": round(float(own[best]), 2),
        "chance": round(float(np.percentile(chance, 95)), 2),
    }


def with_band(times: np.ndarray, band: np.ndarray, seed: int = 0) -> dict:
    rise = onsets(band)
    beats = beats_of(rise)
    moves = np.arange(-6, 7) / (8 * max(times.max() - times.min(), 10.0))
    asked = np.concatenate([part * (beat + moves) for beat in beats for part in (1, 2)])
    draw = np.random.default_rng(seed)
    own = strength(times, asked)
    chance = [
        strength(times + draw.uniform(-0.6, 0.6, len(times)), asked).max()
        for _ in range(DRAWS)
    ]
    index = np.round(times * RATE / HOP).astype(int)
    lags = np.arange(-600, 601)
    level = np.array(
        [rise[np.clip(index + lag, 0, len(rise) - 1)].mean() for lag in lags]
    )
    near = np.abs(lags) <= 16
    return {
        "beats": [round(1 / beat, 4) for beat in beats],
        "on_beat": round(float(own.max()), 2),
        "period": round(1 / float(asked[own.argmax()]), 4),
        "chance": round(float(np.percentile(chance, 95)), 2),
        "with_onsets": round(
            float(
                (level[near].max() - level[~near].mean()) / (level[~near].std() + 1e-09)
            ),
            1,
        ),
    }


def of_voice(task: dict) -> dict:
    wave = [
        (
            sf.read(task[key], dtype="float32", always_2d=True)[0].mean(1)
            if task.get(key)
            else None
        )
        for key in ("voice", "band")
    ]
    own, _loud, seconds = ticks(envelopes(wave[0]))
    out = {
        "song": task["song"],
        "track": task["track"],
        "pause_s": round(seconds, 1),
        "ticks": len(own),
        "in_one_band": in_one_band(wave[0]),
    }
    if len(own) < FEWEST:
        return out
    times = without_copies(own[:, 0])
    out.update(
        {
            "without_copies": len(times),
            "db": round(float(np.median(own[:, 1])), 1),
            "alone": regular(times),
        }
    )
    if wave[1] is not None:
        out["band"] = with_band(times, envelopes(wave[1]))
    out["at"] = [round(float(moment), 2) for moment in own[:, 0]]
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Clicks that come regularly in the pauses of a voice, "
            "held against the beat of its band: a metronome or a "
            "guide in the headphones that is in no stem."
        )
    )
    parser.add_argument("--songs", type=Path, required=True)
    parser.add_argument(
        "--root",
        type=Path,
        required=True,
        help="the folder with the data of all rounds",
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    tasks = []
    for song in json.loads(args.songs.read_text(encoding="utf-8")):
        stems = song["stems"]
        band = (
            str(args.root / stems["instrumental"]["file"])
            if "instrumental" in stems
            else None
        )
        tasks += [
            {
                "song": song["song"],
                "track": track,
                "voice": str(args.root / stem["file"]),
                "band": band,
            }
            for track, stem in stems.items()
            if track != "instrumental"
        ]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(of_voice, tasks))
    args.out.write_text(
        "[\n" + ",\n".join(json.dumps(row) for row in rows) + "\n]\n",
        encoding="utf-8",
        newline="\n",
    )
    emit(
        len(rows),
        "voices,",
        sum("alone" in row for row in rows),
        "with enough ticks to ask",
    )


if __name__ == "__main__":
    main()
