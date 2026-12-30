# ruff: noqa: PLC0415, PLR2004
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from musetric_toolkit.stem_sources.output import emit

SHORT, SHORT_HOP, OCTAVES_HZ = (1024, 256, (500.0, 1000.0, 2000.0, 4000.0, 8000.0))
QUIET_NEAR_S, QUIET_SHARE, QUIET_TIMES, QUIET_FRAMES, SILENT = (
    10.0,
    0.05,
    2.8,
    9,
    1e-12,
)
LASTS_S, STANDS_TIMES, STANDS_IN, UNDER_LOUD_DB, NOTE_REACH_S = (
    (0.2, 1.5),
    2.0,
    3,
    20.0,
    0.03,
)
ROOM_LEAST_S, ROOM_WITHIN_S, ROOM_AT_MOST_S, ROOMS_AGREE_DB, ROOMS_A_SIDE = (
    0.1,
    8.0,
    1.0,
    2.0,
    3,
)
SIZE, HOP, FIRST_HZ, LAST_HZ, TOLD_TIMES, CLICK_TIMES = (
    4096,
    512,
    250.0,
    12700.0,
    10**0.15,
    4.0,
)


def db(value: np.ndarray | float) -> np.ndarray | float:
    return 10 * np.log10(np.maximum(value, 1e-20))


def powers(wave: np.ndarray, size: int, hop: int) -> np.ndarray:
    if len(wave) < size:
        return np.zeros((0, size // 2 + 1))
    shape, made = (np.hanning(size), 0)
    for channel in range(wave.shape[1]):
        frames = np.lib.stride_tricks.sliding_window_view(wave[:, channel], size)[::hop]
        made = made + np.concatenate(
            [
                np.square(
                    np.abs(np.fft.rfft(frames[first : first + 512] * shape, axis=1))
                )
                for first in range(0, len(frames), 512)
            ]
        )
    return made / wave.shape[1] / np.square(shape).sum() / size * 2


def in_bands(
    power: np.ndarray, rate: int, middles: np.ndarray, octave: float
) -> np.ndarray:
    hertz = np.arange(power.shape[1]) * rate / (2 * (power.shape[1] - 1))
    return np.stack(
        [
            power[
                :,
                (hertz >= middle * 2 ** (-octave / 2))
                & (hertz < middle * 2 ** (octave / 2)),
            ].sum(1)
            for middle in middles
        ],
        1,
    )


def runs(on: np.ndarray) -> list[tuple[int, int]]:
    edges = np.flatnonzero(np.diff(np.r_[0, on.astype(int), 0]))
    return list(zip(edges[::2].tolist(), edges[1::2].tolist(), strict=False))


def averaged(values: np.ndarray, frames: int) -> np.ndarray:
    summed = np.cumsum(
        np.concatenate(
            [
                np.zeros((1, values.shape[1])),
                np.pad(
                    values,
                    ((frames // 2, frames - 1 - frames // 2), (0, 0)),
                    mode="edge",
                ),
            ]
        ),
        axis=0,
    )
    return (summed[frames:] - summed[:-frames]) / frames


def quietest_near(levels: np.ndarray, near: int) -> np.ndarray:
    steps = np.arange(0, len(levels) + near // 4, max(1, near // 4))
    told = np.stack(
        [
            np.quantile(
                levels[max(0, step - near) : step + near + 1], QUIET_SHARE, axis=0
            )
            for step in np.minimum(steps, len(levels) - 1)
        ]
    )
    return np.stack(
        [
            np.interp(np.arange(len(levels)), steps, told[:, band])
            for band in range(levels.shape[1])
        ],
        1,
    )


def breaths_of(recording: np.ndarray, rate: int, pitched: np.ndarray) -> list[dict]:
    levels = averaged(
        in_bands(powers(recording, SHORT, SHORT_HOP), rate, np.array(OCTAVES_HZ), 1.0),
        QUIET_FRAMES,
    )
    second, whole = (rate / SHORT_HOP, levels.sum(1))
    room = quietest_near(levels, round(QUIET_NEAR_S * second))
    quiet = (levels < QUIET_TIMES * room + SILENT).all(1)
    reach = round(NOTE_REACH_S * second)
    note = (
        np.convolve(
            np.interp(
                np.arange(len(levels)) * SHORT_HOP + SHORT / 2,
                np.linspace(0, len(recording), len(pitched)),
                pitched.astype(float),
            )
            > 0.5,
            np.ones(2 * reach + 1),
            "same",
        )
        > 0
    )
    rooms = [
        (first, last)
        for first, last in runs(quiet & ~note)
        if last - first >= ROOM_LEAST_S * second
    ]
    loud, found = (np.quantile(whole, 0.95), [])
    for first, last in runs(~quiet & ~note):
        over = levels[first:last].mean(0) / np.maximum(room[first:last].mean(0), SILENT)
        if (
            not LASTS_S[0] * second <= last - first <= LASTS_S[1] * second
            or (over > STANDS_TIMES).sum() < STANDS_IN
            or whole[first:last].mean() > loud * 10 ** (-UNDER_LOUD_DB / 10)
        ):
            continue
        within, most = (ROOM_WITHIN_S * second, round(ROOM_AT_MOST_S * second))
        before = [
            (max(start, end - most), end)
            for start, end in rooms
            if end <= first and first - end <= within
        ][-ROOMS_A_SIDE:]
        after = [
            (start, min(end, start + most))
            for start, end in rooms
            if start >= last and start - last <= within
        ][:ROOMS_A_SIDE]
        sides = (
            [
                np.concatenate([levels[start:end] for start, end in side]).mean(0)
                for side in (before, after)
            ]
            if before and after
            else []
        )
        apart = (
            float(np.abs(db(sides[0]) - db(sides[1])).max())
            if sides and min(side.min() for side in sides) > SILENT
            else None
        )

        def seconds(one):
            return [
                round((one[0] * SHORT_HOP + SHORT / 2) / rate, 2),
                round((one[1] * SHORT_HOP + SHORT / 2) / rate, 2),
            ]

        found.append(
            {
                "at_s": seconds((first, last)),
                "rooms_s": [seconds(one) for one in before + after],
                "rooms_apart_db": None if apart is None else round(apart, 1),
                "judged": apart is not None and apart <= ROOMS_AGREE_DB,
            }
        )
    return found


def thirds(rate: int) -> np.ndarray:
    middles = 1000 * 2 ** (np.arange(-6, 12) / 3)
    return middles[
        (middles >= FIRST_HZ * 0.99) & (middles <= min(LAST_HZ, 0.45 * rate))
    ]


def cut_out(wave: np.ndarray, rate: int, place: list[float]) -> np.ndarray:
    return in_bands(
        powers(wave[int(place[0] * rate) : int(place[1] * rate)], SIZE, HOP),
        rate,
        thirds(rate),
        1 / 3,
    )


def by_thirds(
    recording: np.ndarray, cleaned: np.ndarray, rate: int, breath: dict
) -> dict | None:
    heard, left, room = (
        cut_out(recording, rate, breath["at_s"]),
        cut_out(cleaned, rate, breath["at_s"]),
        np.concatenate(
            [cut_out(recording, rate, place) for place in breath["rooms_s"]]
        ),
    )
    if not len(heard) or not len(room):
        return None
    kept = heard.sum(1) <= CLICK_TIMES * np.median(heard.sum(1))
    heard, left, room = (heard[kept].mean(0), left[kept].mean(0), room.mean(0))
    should, told = (heard - room, heard > TOLD_TIMES * room)
    if not told.any():
        return None
    apart, middles = (db(left[told]) - db(should[told]), thirds(rate)[told])
    beside = ~told
    return {
        "median_db": round(float(np.median(apart)), 1),
        "whole_db": round(float(db(left[told].sum()) - db(should[told].sum())), 1),
        "most_noise_db": [
            round(float(apart.max()), 1),
            round(float(middles[apart.argmax()])),
        ],
        "most_lost_db": [
            round(float(apart.min()), 1),
            round(float(middles[apart.argmin()])),
        ],
        "thirds": int(told.sum()),
        "left_where_nothing_stands_db": (
            round(float(db(left[beside].sum()) - db(room[beside].sum())), 1)
            if beside.any()
            else None
        ),
        "by_third": {
            str(round(float(middle))): round(float(one), 1)
            for middle, one in zip(middles, apart, strict=False)
        },
    }


def pitched_in(recording: np.ndarray, rate: int) -> np.ndarray:
    import torch

    from musetric_toolkit.denoise_audio.steady_cut import lowest_partial

    return np.isfinite(np.asarray(lowest_partial(torch.from_numpy(recording), rate)))


def main() -> None:
    import soundfile as sf

    parser = argparse.ArgumentParser(
        description=(
            "Read each breath of a voice by itself. What it should "
            "have is the recording less the room, in power, by "
            "thirds of an octave: over that is noise left, under it "
            "is breath lost. Only a breath with a room on both "
            "sides that agrees is judged. Every folder holds "
            "as-it-was.flac and cleaned.flac of the same voice."
        )
    )
    parser.add_argument("cuts", type=Path, nargs="+")
    given = parser.parse_args()
    recording, rate = sf.read(given.cuts[0] / "as-it-was.flac", always_2d=True)
    found = breaths_of(recording, rate, pitched_in(recording, rate))
    for cut in given.cuts:
        cleaned = sf.read(cut / "cleaned.flac", always_2d=True)[0]
        for breath in found:
            if breath["judged"]:
                breath.setdefault("cuts", {})[cut.as_posix()] = by_thirds(
                    recording, cleaned, rate, breath
                )
    emit(
        json.dumps(
            {
                "breaths": len(found),
                "judged": sum(breath["judged"] for breath in found),
                "places": found,
            }
        )
    )


if __name__ == "__main__":
    main()
