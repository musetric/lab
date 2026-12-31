# ruff: noqa: PLR2004
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

import numpy as np
import soundfile as sf

from musetric_toolkit.stem_sources.clean import plant_faults, shut_rests
from musetric_toolkit.stem_sources.output import emit

THIRDS = np.geomspace(1000, 10000, 21)
OCTAVES = np.array([500, 1000, 2000, 4000, 8000, 11000])
SUNG_HZ = np.array([150, 8000])
SILENT, KNOWN_DB = 1e-20, -150
OPEN_AT_MOST_DB, SHUT_OVER_DB = 6, 10
STEP_DB, STEPS_TOLD = 8, 6


@dataclass(frozen=True)
class Levels:
    power: np.ndarray
    step_s: float

    @property
    def db(self) -> np.ndarray:
        return 10 * np.log10(self.power + SILENT)

    @property
    def whole_db(self) -> np.ndarray:
        return 10 * np.log10(self.power.sum(1) + SILENT)

    def frames(self, seconds: float) -> int:
        return int(seconds / self.step_s)


def levels(
    sound: np.ndarray, rate: int, edges: np.ndarray, window: np.ndarray, hop: int
) -> Levels:
    size = len(window)
    hertz = np.fft.rfftfreq(size, 1 / rate)
    bands = [(hertz >= low) & (hertz < high) for low, high in pairwise(edges)]
    count = max(0, (len(sound) - size) // hop)
    power = np.zeros((count, len(bands)))
    for first in range(0, count, 3000):
        at = np.arange(first, min(count, first + 3000))
        lines = np.abs(np.fft.rfft(sound[at[:, None] * hop + np.arange(size)] * window))
        lines = 2 * lines**2 / (size * np.square(window).sum())
        for band, held in enumerate(bands):
            power[at, band] = lines[:, held].sum(1)
    return Levels(power, hop / rate)


def by_octave(sound: np.ndarray, rate: int, window_s: float, hop_s: float) -> Levels:
    window = np.hanning(int(window_s * rate))
    return levels(sound, rate, OCTAVES, window, int(hop_s * rate))


def runs(marked: np.ndarray) -> list[tuple[int, int]]:
    edges = np.flatnonzero(np.diff(np.r_[0, marked.astype(int), 0]))
    return [(int(a), int(b)) for a, b in edges.reshape(-1, 2)]


def rounded(values: np.ndarray) -> list[int]:
    return np.round(values).astype(int).tolist()


def valleys(recording: np.ndarray, taken: np.ndarray, rate: int) -> dict | None:
    window, hop = np.blackman(int(0.046 * rate)), int(0.023 * rate)
    sung = levels(recording, rate, SUNG_HZ, window, hop)
    heard, noise = (
        levels(sound, rate, THIRDS, window, hop) for sound in (recording, taken)
    )
    whole = sung.whole_db
    if not (whole > -110).any():
        return None
    loud = np.quantile(whole[whole > -110], 0.9)
    lowest = [whole[max(0, at - 3) : at + 4].min() for at in range(len(whole))]
    asked = (np.array(lowest) > loud - 18) & (noise.power.max(1) > 1e-18)
    if asked.sum() * heard.step_s < 3:
        return None
    even = np.stack(
        [np.convolve(band, np.ones(5) / 5, "same") for band in heard.power.T], 1
    )
    over = 10 * np.log10(even[asked] + SILENT) - np.median(noise.db[asked], 0)
    low = np.quantile(over, 0.01, 0)
    deepest = np.argsort(low)[:3]
    return dict(
        loud_s=round(float(asked.sum() * heard.step_s), 1),
        lowest_db=round(float(low[deepest[0]]), 1),
        middle_db=round(float(np.median(low)), 1),
        deepest=[
            dict(hz=round(float(THIRDS[band])), over_db=round(float(low[band]), 1))
            for band in deepest
        ],
    )


def beside_silence(recording: np.ndarray, taken: np.ndarray, rate: int) -> dict:
    heard, noise = (
        by_octave(sound, rate, 0.024, 0.008) for sound in (recording, taken)
    )
    whole = heard.whole_db
    dead = whole < -125
    if dead.all():
        return dict(strips=0)
    loud = np.quantile(whole[whole > -120], 0.9)
    over = []
    for first, last in runs(~dead):
        if (last - first) * heard.step_s < 1.5:
            continue
        for near in (
            np.arange(first + 3, first + heard.frames(0.6)),
            np.arange(last - heard.frames(0.6), last - 3),
        ):
            mean = np.convolve(whole[near], np.ones(8) / 8, "valid")
            strip = near[mean.argmin() : mean.argmin() + 8]
            if noise.db[strip].min() >= KNOWN_DB and mean.min() <= loud - 35:
                level = 10 * np.log10(heard.power[strip].mean(0) + SILENT)
                over.append(level - np.median(noise.db[strip], 0))
    if not over:
        return dict(strips=0)
    return dict(
        strips=len(over),
        middle_db=rounded(np.median(over, 0)),
        highest_quarter_db=rounded(np.quantile(over, 0.75, 0)),
    )


def quietest_sung(recording: np.ndarray, taken: np.ndarray, rate: int) -> dict | None:
    heard, noise = (
        by_octave(sound, rate, 0.024, 0.008) for sound in (recording, taken)
    )
    whole = heard.whole_db
    if not (whole > -120).any():
        return None
    phrases: list[list[int]] = []
    for first, last in runs(whole > np.quantile(whole[whole > -120], 0.9) - 38):
        if phrases and first - phrases[-1][1] < 0.3 / heard.step_s:
            phrases[-1][1] = last
        else:
            phrases.append([first, last])
    asked = np.zeros(len(whole), bool)
    for first, last in phrases:
        if (last - first) * heard.step_s > 0.8:
            asked[first + heard.frames(0.1) : last - heard.frames(0.1)] = True
    asked &= noise.db.min(1) > KNOWN_DB
    if asked.sum() < 100:
        return None
    count, over = max(12, int(0.01 * asked.sum())), []
    for sung, took in zip(heard.db[asked].T, noise.db[asked].T, strict=True):
        quietest = np.argsort(sung)[:count]
        over.append(np.median((sung - took)[quietest]))
    return dict(
        sung_s=round(float(asked.sum() * heard.step_s), 1),
        over_taken_db=rounded(np.array(over)),
    )


def hard_steps(recording: np.ndarray, rate: int) -> list[dict]:
    heard = by_octave(recording, rate, 0.012, 0.004)
    level, side = heard.db, heard.frames(0.03)
    if len(level) < 2 * side + 20:
        return []
    high = level[:, 2:].mean(1)
    loud = np.quantile(heard.whole_db, 0.97)
    total = np.r_[0, np.cumsum(high)]
    at = np.arange(side + 2, len(level) - side - 12)
    drop = (total[at] - total[at - side] - total[at + 4 + side] + total[at + 4]) / side
    told = []
    for sign, name in ((1, "falls"), (-1, "rises")):
        found: list[int] = []
        for place in np.argsort(-sign * drop):
            if sign * drop[place] < STEP_DB or len(found) == STEPS_TOLD:
                break
            step = at[place]
            sides = [slice(step - side, step), slice(step + 4, step + 4 + side)]
            loud_side, quiet_side = sides[::sign]
            sound = np.median(level[loud_side], 0)
            even = high[loud_side].std() <= 4
            alone = all(abs(step - other) * heard.step_s >= 0.3 for other in found)
            if sound.max() <= loud - 45 and even and alone:
                found.append(step)
                told.append(
                    dict(
                        at_s=round(float(step * heard.step_s), 2),
                        step=name,
                        by_db=round(float(abs(drop[place])), 1),
                        beside_db=rounded(sound),
                        past_db=rounded(np.median(level[quiet_side], 0)),
                    )
                )
    return sorted(told, key=lambda row: row["at_s"])


def word(between: dict | None, below: dict) -> str:
    if between and between["lowest_db"] <= OPEN_AT_MOST_DB:
        return "open"
    under = below.get("under_over_taken_db")
    if below.get("can_be_read") and under and under[0] > SHUT_OVER_DB:
        return "shut"
    return "look"


def ask(recording: np.ndarray, taken: np.ndarray, rate: int) -> dict:
    if recording.shape != taken.shape or recording.ndim != 1:
        raise ValueError("Expected the recording and the taken noise on one timeline")
    between = valleys(recording, taken, rate)
    below = shut_rests.asked(recording, taken, rate)
    return dict(
        rests=word(between, below),
        between_formants=between,
        under_lowest_partial=below,
        beside_silence=beside_silence(recording, taken, rate),
        quietest_sung=quietest_sung(recording, taken, rate),
        hard_steps=hard_steps(recording, rate),
    )


def read(recording: Path, taken: Path) -> tuple[np.ndarray, np.ndarray, int]:
    (sound, rate), (noise, other) = (
        sf.read(path, always_2d=True) for path in (recording, taken)
    )
    if rate != other or len(sound) != len(noise):
        raise ValueError("Expected the recording and the taken noise on one timeline")
    return sound.mean(1), noise.mean(1), rate


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Ask a noise cut whether the noise it took is the noise under the "
            "singing. A gate or an editor may have turned the rests down before "
            "the cut learned from them. Open means that the emptiest band "
            "between the formants comes down to the noise that was taken. Shut "
            "means that much more stands under the lowest partial than was "
            "taken. Look means that the numbers cannot tell."
        )
    )
    parser.add_argument("recording", type=Path, help="the sound before the cut")
    parser.add_argument("taken", type=Path, help="the noise that the cut took")
    parser.add_argument(
        "--plant",
        action="store_true",
        help="also ask the same cut with known faults planted in it",
    )
    args = parser.parse_args()
    sound, noise, rate = read(args.recording, args.taken)
    emit(json.dumps(dict(planted=None, **ask(sound, noise, rate))), flush=True)
    if args.plant:
        for name, fault in plant_faults.FAULTS.items():
            told = ask(*fault(sound, noise, rate), rate)
            emit(json.dumps(dict(planted=name, **told)), flush=True)


if __name__ == "__main__":
    main()
