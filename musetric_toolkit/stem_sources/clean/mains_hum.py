# ruff: noqa: PLR2004
from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

from musetric_toolkit.stem_sources.clean.beside import give_way
from musetric_toolkit.stem_sources.output import emit

if __name__ == "__main__":
    give_way()
WINDOW, HOP, TOP_HZ, BATCH, BLOCK = (32768, 8192, 1200.0, 16, 1 << 19)
MAINS, PRETEND, CLEAR_OF_MAINS_HZ = ((50.0, 60.0), (47.6, 53.4, 56.6, 63.5), 5.0)
MUSIC_HZ, WHOLE_HZ, BESIDE_MAINS_HZ = ((100.0, 8000.0), (30.0, 10000.0), 3.0)
LIVE_DB, LOUD_SHARE, REST_DB, PLAYS_DB, FAINTEST_DB = (-110.0, 0.95, 25.0, 20.0, -125.0)
LEAST_RESTS, LEAST_PLAYING, STANDS_OVER_DB, ONE_LEVEL_DB, OPEN_DB, UNDER_LINE_DB = (
    8,
    20,
    8.0,
    5.0,
    6.0,
    3.0,
)
REST_S, REST_SHARE = (1.5, 0.5)
PLAY_OVER_DB, PLAY_SHARE, PLAY_SWING_DB, PLAY_SEEN_DB, PLAY_LOW = (
    10.0,
    0.9,
    7.0,
    6.0,
    0.15,
)
GONE_DB, COVERED_DB, REACH_HZ = (-6.0, 4.0, 200.0)


def decibels(power: np.ndarray) -> np.ndarray:
    return 10 * np.log10(np.maximum(power, 1e-20))


def from_mains(hertz: float) -> float:
    return min(abs(hertz - base * round(hertz / base)) for base in MAINS)


def asked_lines(top: float = TOP_HZ) -> list[tuple[float, bool]]:
    real = {
        round(base * order, 1)
        for base in MAINS
        for order in range(1, int(top / base) + 1)
    }
    pretend = {
        round(base * order, 1)
        for base in PRETEND
        for order in range(1, int(top / base) + 1)
    }
    return sorted(
        [(hertz, True) for hertz in real]
        + [
            (hertz, False)
            for hertz in pretend
            if from_mains(hertz) >= CLEAR_OF_MAINS_HZ
        ]
    )


def within(hertz: float) -> float:
    return min(0.12 + 0.0035 * hertz, 0.8)


@dataclass
class Spectrum:
    lines_db: np.ndarray
    music_db: np.ndarray
    whole_db: np.ndarray
    rate: int

    @property
    def live(self) -> np.ndarray:
        return self.whole_db > LIVE_DB

    @property
    def loud(self) -> float:
        return float(np.quantile(self.whole_db[self.live], LOUD_SHARE))


def spectrum_of(path: Path) -> Spectrum:
    about = sf.info(path)
    hertz, window = (
        np.fft.rfftfreq(WINDOW, 1 / about.samplerate),
        np.hanning(WINDOW + 1)[:-1],
    )
    low = hertz <= TOP_HZ + 20
    beside = (
        np.min(
            [
                np.abs(hertz - base * np.maximum(np.round(hertz / base), 1))
                for base in MAINS
            ],
            axis=0,
        )
        >= BESIDE_MAINS_HZ
    )
    music, whole = (
        (hertz >= first) & (hertz < last) for first, last in (MUSIC_HZ, WHOLE_HZ)
    )
    music &= beside
    of_line, of_noise = (2 / window.sum() ** 2, 2 / (WINDOW * np.square(window).sum()))
    lines, quiet, total, held = ([], [], [], np.zeros((0, about.channels), np.float32))
    for block in sf.blocks(path, BLOCK, dtype="float32", always_2d=True):
        held = np.concatenate([held, block])
        count = max(0, (len(held) - WINDOW) // HOP + 1)
        for first in range(0, count, BATCH):
            frames = np.stack(
                [
                    held[at * HOP : at * HOP + WINDOW]
                    for at in range(first, min(count, first + BATCH))
                ]
            )
            power = np.mean(
                [
                    np.abs(np.fft.rfft(frames[..., side] * window)) ** 2
                    for side in range(about.channels)
                ],
                0,
            )
            lines.append(decibels(power[:, low] * of_line).astype(np.float32))
            quiet.append(decibels(power[:, music].sum(1) * of_noise))
            total.append(decibels(power[:, whole].sum(1) * of_noise))
        held = held[count * HOP :]
    if not lines:
        return Spectrum(
            np.zeros((0, int(low.sum())), np.float32),
            np.zeros(0),
            np.zeros(0),
            about.samplerate,
        )
    return Spectrum(
        np.concatenate(lines),
        np.concatenate(quiet),
        np.concatenate(total),
        about.samplerate,
    )


def top_of(values: np.ndarray, middle: int, share: float) -> tuple[int, float]:
    near = np.quantile(values[:, middle - 2 : middle + 3], share, axis=0)
    at = int(near[1:4].argmax()) + 1
    left, top, right = near[at - 1 : at + 2]
    bend = left - 2 * top + right
    return (
        middle - 2 + at,
        float(np.clip(0.5 * (left - right) / bend, -0.5, 0.5)) if bend < 0 else 0.0,
    )


def in_the_rests(seen: Spectrum, beside: np.ndarray, middle: int) -> dict | None:
    rests = np.flatnonzero(seen.live & (seen.music_db < seen.loud - REST_DB))
    if len(rests) < LEAST_RESTS:
        return None
    best: dict = {}
    for one in (middle - 1, middle, middle + 1):
        level = seen.lines_db[rests, one]
        over = level - beside[rests]
        stands = over >= STANDS_OVER_DB
        if stands.sum() < LEAST_RESTS:
            continue
        ordered = np.sort(level[stands])
        many = np.searchsorted(
            ordered, ordered + ONE_LEVEL_DB, side="right"
        ) - np.arange(len(ordered))
        first = int(many.argmax())
        usual = float(np.median(ordered[first : first + many[first]]))
        there = stands & (np.abs(level - usual) <= UNDER_LINE_DB)
        if there.sum() < LEAST_RESTS or usual <= best.get("db", -np.inf):
            continue
        could = (beside[rests] >= np.median(beside[rests][there]) - OPEN_DB) & (
            beside[rests] < usual - UNDER_LINE_DB
        )
        peak, part = top_of(seen.lines_db[rests[there]], middle, 0.5)
        best = {
            "db": usual,
            "seconds": float(there.sum() * HOP / seen.rate),
            "share": float((there & could).sum() / max(1, could.sum())),
            "over_db": float(np.median(over[there])),
            "hz": (peak + part) * seen.rate / WINDOW,
        }
    return best


def while_it_plays(seen: Spectrum, beside: np.ndarray, middle: int) -> dict | None:
    plays = np.flatnonzero(seen.live & (seen.whole_db > seen.loud - PLAYS_DB))
    if len(plays) < LEAST_PLAYING:
        return None
    peak, part = top_of(seen.lines_db[plays], middle, PLAY_LOW)
    level = seen.lines_db[plays, peak]
    over = level - beside[plays]
    return {
        "db": float(np.quantile(level, PLAY_LOW)),
        "swing_db": float(np.quantile(level, 0.8) - np.quantile(level, 0.1)),
        "share": float((over > PLAY_SEEN_DB).mean()),
        "over_db": float(np.median(over)),
        "hz": (peak + part) * seen.rate / WINDOW,
    }


def stands_in_rests(hertz: float, rests: dict | None) -> bool:
    return (
        bool(rests)
        and rests["seconds"] >= REST_S
        and (rests["share"] >= REST_SHARE)
        and (rests["db"] > FAINTEST_DB)
        and (abs(rests["hz"] - hertz) <= within(hertz))
    )


def stands_in_playing(hertz: float, plays: dict | None) -> bool:
    return (
        bool(plays)
        and plays["swing_db"] <= PLAY_SWING_DB
        and (plays["share"] >= PLAY_SHARE)
        and (plays["over_db"] >= PLAY_OVER_DB)
        and (plays["db"] > FAINTEST_DB)
        and (abs(plays["hz"] - hertz) <= within(hertz))
    )


def under_the_playing(hertz: float, rests: dict | None, plays: dict | None) -> str:
    if stands_in_playing(hertz, plays):
        return "goes on"
    if not rests or not plays:
        return "not known"
    change = plays["db"] - rests["db"]
    return (
        "gone"
        if change < GONE_DB
        else "covered" if change > COVERED_DB else "at its level"
    )


def asked_of(seen: Spectrum) -> dict:
    if seen.live.sum() < LEAST_RESTS:
        return {
            "silent": True,
            "rests_s": 0.0,
            "lines": [],
            "asked": 0,
            "pretend_asked": 0,
            "pretend_found": 0,
        }
    rests_s = float(
        (seen.live & (seen.music_db < seen.loud - REST_DB)).sum() * HOP / seen.rate
    )
    found, count = ([], Counter())
    for hertz, real in asked_lines():
        middle = round(hertz * WINDOW / seen.rate)
        near = np.r_[middle - 9 : middle - 3, middle + 4 : middle + 10]
        beside = np.median(seen.lines_db[:, near[near > 8]], 1)
        rests, plays = (
            in_the_rests(seen, beside, middle),
            while_it_plays(seen, beside, middle),
        )
        stands = stands_in_rests(hertz, rests)
        hit = stands or stands_in_playing(hertz, plays)
        count["asked" if real else "pretend_asked"] += 1
        count["pretend_found"] += hit and (not real)
        if hit and real:
            told = rests if stands else plays
            found.append(
                {
                    "hz": hertz,
                    "db": round(told["db"], 1),
                    "under_loud_db": round(told["db"] - seen.loud, 1),
                    "over_neighbours_db": round(told["over_db"], 1),
                    "in_rests": stands,
                    "under_the_playing": under_the_playing(
                        hertz, rests if stands else None, plays
                    ),
                }
            )
    return {
        "loud_db": round(seen.loud, 1),
        "rests_s": round(rests_s, 1),
        "lines": found,
        **{name: count[name] for name in ("asked", "pretend_asked", "pretend_found")},
    }


def alone(line: dict, lines: list[dict]) -> bool:
    return not any(
        other is not line
        and any(line["hz"] % base == 0 == other["hz"] % base for base in MAINS)
        for other in lines
    )


def told(row: dict) -> str:
    low, high = (
        [line for line in row["lines"] if (line["hz"] < REACH_HZ) == under]
        for under in (True, False)
    )
    said = "  ".join(
        f"{line['hz']:g} Hz {line['under_loud_db']:.0f} dB, {line['under_the_playing']}"
        for line in low
    )
    return f"{row['song']:8s}{row['stem']:16s}{said or 'none under 200 Hz'}" + (
        " | over: "
        + " ".join(
            f"{line['hz']:g}:{line['under_loud_db']:.0f}{('?' if alone(line, row['lines']) else '')}"  # noqa: E501
            for line in high
        )
        if high
        else ""
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Asks every stem of a list of songs where a line of the "
            "mains, 50 or 60 Hz or a multiple of them up to 1,200 "
            "Hz, stands still while nobody plays, how far it lies "
            "under the loud part, and whether it goes on under the "
            "singing or playing. Lines at frequencies that no mains "
            "has are asked the same way and say how often the "
            "answer is wrong. A question mark stands at a line over "
            "200 Hz that is the only one of its mains in the stem: "
            "it may be a held note, such as F4 near 350 Hz or E5 "
            "near 660. Changes no file."
        )
    )
    parser.add_argument(
        "--songs",
        type=Path,
        required=True,
        help="a list like first-training/compare/songs-909e9bb.json",
    )
    parser.add_argument(
        "--data",
        type=Path,
        required=True,
        help="folder the files of the list lie under",
    )
    parser.add_argument("--only", type=lambda said: set(said.split(",")))
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="one line of JSON for every stem; stems already there are not asked again",
    )
    args = parser.parse_args()
    known = (
        [json.loads(line) for line in args.out.read_text(encoding="utf-8").splitlines()]
        if args.out.exists()
        else []
    )
    done, rows = ({(row["song"], row["stem"]) for row in known}, known)
    with args.out.open("a", encoding="utf-8", newline="\n") as out:
        for song in json.loads(args.songs.read_text(encoding="utf-8")):
            for stem, about in song["stems"].items():
                if (args.only and song["song"] not in args.only) or (
                    song["song"],
                    stem,
                ) in done:
                    continue
                rows.append(
                    {
                        "song": song["song"],
                        "stem": stem,
                        **asked_of(spectrum_of(args.data / about["file"])),
                    }
                )
                out.write(json.dumps(rows[-1]) + "\n")
                out.flush()
    for row in sorted(
        (row for row in rows if row["lines"]),
        key=lambda row: -max(line["under_loud_db"] for line in row["lines"]),
    ):
        emit(told(row))
    emit(
        f"{len(rows)} stems, {sum(bool(row['lines']) for row in rows)} with a line; at pretended lines {sum(row['pretend_found'] for row in rows)} of {sum(row['pretend_asked'] for row in rows)} answers are wrong"  # noqa: E501
    )


if __name__ == "__main__":
    main()
