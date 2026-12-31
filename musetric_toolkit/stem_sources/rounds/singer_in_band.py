from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

import musetric_toolkit.stem_sources.rounds.leak_filter as lf
from musetric_toolkit.stem_sources.locations import probe_for
from musetric_toolkit.stem_sources.output import emit
from musetric_toolkit.stem_sources.rounds import rebuild
from musetric_toolkit.stem_sources.rounds.leak_filter_trial import decoded

AHEAD_S, CHANCE_S = (0.01, 7.3)
PLACE_S, MOSTLY = (20.0, 0.6)
SOFT_SHARE = 10
PARTS = 4
WINDOW = 1 << 15
ARRIVES_HZ = (200, 8000)
FARTHEST_MS, APART_MS, ARRIVALS = (120.0, 1.5, 4)


def courses(listens: lf.Voice, found: lf.Filter, own: np.ndarray) -> np.ndarray:
    power = np.zeros((3, listens.count))
    where_found = lf.EAR * lf.over_bins((found.sung.slope > 0).astype(np.float32))
    for begin, end in lf.stretches(listens.count):
        lines = found.known.lines(begin, end)
        one, two = (
            sum(
                (
                    line * half[:, at].astype(np.complex64)
                    for at, line in enumerate(lines)
                )
            )
            for half in found.halves
        )
        power[0, begin:end] = ((one * two.conj()).real * where_found).sum(1)
        for row, wave in enumerate((listens.wave, own), 1):
            power[row, begin:end] = (
                np.abs(lf.spectra(wave, begin, end)) ** 2 * lf.EAR
            ).sum(1)
    return power


def ratio_db(part: np.ndarray, whole: np.ndarray, rows: np.ndarray) -> float:
    return round(
        float(lf.db(max(part[rows].sum(), 1e-20) / max(whole[rows].sum(), 1e-20))), 1
    )


def loudest(power: np.ndarray, sings: np.ndarray) -> list[float] | None:
    size = round(PLACE_S * lf.RATE / lf.HOP)
    if len(sings) <= size:
        return None

    def around(values):
        return np.convolve(np.where(sings, values, 0), np.ones(size), "valid")

    ratio = np.where(
        around(np.ones(len(sings))) > MOSTLY * size,
        around(power[0]) / np.maximum(around(power[1]), 1e-20),
        0,
    )
    at = int(np.argmax(ratio))
    return (
        [round(at * lf.HOP / lf.RATE), round(float(lf.db(ratio[at])), 1)]
        if ratio[at] > 0
        else None
    )


def arrivals(
    singer: np.ndarray, source: np.ndarray, sings: np.ndarray
) -> list[list[float]]:
    window, sums = (np.hanning(WINDOW), [0, 0, 0])
    for begin in range(0, min(len(singer), len(source)) - WINDOW, WINDOW // 2):
        if sings[min((begin + WINDOW // 2) // lf.HOP, len(sings) - 1)]:
            ours, theirs = (
                np.fft.rfft(wave[begin : begin + WINDOW].astype(np.float64) * window)
                for wave in (singer, source)
            )
            for at, one in enumerate(
                (ours.conj() * theirs, np.abs(ours) ** 2, np.abs(theirs) ** 2)
            ):
                sums[at] = sums[at] + one
    if np.ndim(sums[0]) == 0:
        return []
    hertz, even = (
        np.fft.rfftfreq(WINDOW, 1 / lf.RATE),
        lambda power: np.convolve(power, np.ones(33) / 33, "same"),
    )
    heard = (hertz > ARRIVES_HZ[0]) & (hertz < ARRIVES_HZ[1])
    cross = np.fft.irfft(
        sums[0] / np.sqrt(even(sums[1]) * even(sums[2]) + 1e-20) * heard, WINDOW
    )
    power, late = (
        np.convolve(cross**2, np.ones(9) / 9, "same"),
        np.fft.fftfreq(WINDOW, 1 / WINDOW) / lf.RATE * 1000,
    )
    floor, near, told = (
        np.median(power),
        np.where(np.abs(late) < FARTHEST_MS, power, 0),
        [],
    )
    for _ in range(ARRIVALS):
        at = int(np.argmax(near))
        told.append(
            [round(float(late[at]), 1), round(float(lf.db(power[at] / floor)), 1)]
        )
        near[np.abs(late - late[at]) < APART_MS] = 0
    return told


def singer_told(wave: np.ndarray, source: np.ndarray, pool: ThreadPoolExecutor) -> dict:
    voice, length = (lf.voice_of(wave), len(wave))
    singer = lf.moved(wave, -round(AHEAD_S * lf.RATE), length)
    listens, found = lf.singer_to(source, voice, singer, voice.sings, pool)
    chance = lf.singer_to(
        source, voice, np.roll(singer, round(CHANCE_S * lf.RATE)), voice.sings, pool
    )[1]
    power = courses(listens, found, wave)
    soft = voice.sings & (power[1] <= np.percentile(power[1][voice.sings], SOFT_SHARE))
    parts = []
    for frames in np.array_split(np.flatnonzero(voice.sings), PARTS):
        rows = np.isin(np.arange(voice.count), frames)
        by_part, only = lf.singer_to(source, voice, singer, rows, pool)
        parts.append(
            [
                round(frames[0] * lf.HOP / lf.RATE),
                round(only.sung.alike, 2),
                round(only.sung.alike_sure, 1),
                ratio_db(*courses(by_part, only, wave)[[0, 2]], rows),
            ]
        )
    return {
        "alike": [round(found.sung.alike, 2), round(found.sung.alike_sure, 1)],
        "by_chance": [round(chance.sung.alike, 2), round(chance.sung.alike_sure, 1)],
        "halves_db": lf.agreed(listens, found)["song"].left_db,
        "under_source_db": ratio_db(power[0], power[1], voice.sings),
        "under_own_stem_db": ratio_db(power[0], power[2], voice.sings),
        "loudest_place": loudest(power, voice.sings),
        "where_source_is_softest_db": ratio_db(power[0], power[1], soft),
        "parts": parts,
        "arrives_ms_db": arrivals(wave, source, voice.sings),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Tells whether a singer sounds in another stem of the "
            "song, how loud, where, and how late, by a filter from "
            "the singer's own stem."
        )
    )
    parser.add_argument("--songs", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--ffmpeg", required=True)
    parser.add_argument(
        "--stems",
        nargs="+",
        required=True,
        help=(
            "song:stem that may hold a singer, such as "
            "a01:instrumental, and :voice for one voice only"
        ),
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    tools = rebuild.Tools(args.ffmpeg, probe_for(args.ffmpeg))
    songs = {
        song["song"]: song
        for song in json.loads(args.songs.read_text(encoding="utf-8"))
    }
    with (
        ThreadPoolExecutor(lf.THREADS) as pool,
        args.out.open("a", encoding="utf-8", newline="\n") as file,
    ):
        for asked in args.stems:
            name, stem, *only = asked.split(":")
            stems = songs[name]["stems"]
            source = decoded(tools, args.root / stems[stem]["file"]).mean(0)
            for voice in only or [
                one for one in stems if one not in (stem, "instrumental", "mixture")
            ]:
                wave = decoded(tools, args.root / stems[voice]["file"]).mean(0)
                row = {
                    "song": name,
                    "stem": stem,
                    "voice": voice,
                    **singer_told(wave, lf.moved(source, 0, len(wave)), pool),
                }
                emit(json.dumps(row), file=file, flush=True)
                emit(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
