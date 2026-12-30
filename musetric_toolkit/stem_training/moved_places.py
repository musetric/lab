from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import soundfile as sf

from musetric_toolkit.stem_training.manifest import CATALOG, say

RATE = 44100
WINDOW = 484218
HOP, FFT = (441, 4096)
EVERY_S, AWAY_S, APART_S = (3.0, 3.0, 1.0)
MOST_PLACES = 8
LIKE, LEAST_LIKE = (0.6, 0.4)
SAME, SAME_WITHIN_S, COARSER = (0.6, 0.015, 8)
MOST_LOUDER_DB = 8.0
QUIET_DB = 15.0
CHORDS_HZ, STROKES_HZ = ((60, 2000), (60, 180, 550, 1700, 5000))
LONG = 1 << 17
EAR_HZ, SUNG_DB = ((200, 8000), 20.0)
ARRIVES_S, HALL_S, CHANCE_S = (0.12, 0.6, 7.3)
SINGER_DB, OVER_CHANCE_DB, HALL_DB = (21.0, 4.0, 1.9)
STAYS = CATALOG / "bands_that_stay.json"


def decibels(ratio: float) -> float:
    return 10 * math.log10(max(ratio, 1e-20))


def looks(wave: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    hertz = np.fft.rfftfreq(FFT, 1 / RATE)
    heard = np.flatnonzero((hertz > CHORDS_HZ[0]) & (hertz < STROKES_HZ[-1]))
    note = np.round(12 * np.log2(hertz[heard] / 55)).astype(int) % 12
    chorded = hertz[heard] < CHORDS_HZ[1]
    of_note = np.eye(12, dtype=np.float32)[note[chorded]]
    of_range = np.eye(4, dtype=np.float32)[
        np.searchsorted(STROKES_HZ[1:-1], hertz[heard], "right")
    ]
    cuts = np.lib.stride_tricks.sliding_window_view(wave, FFT)[::HOP]
    chords, loud = (
        np.zeros((len(cuts), 12), np.float32),
        np.zeros((len(cuts), 4), np.float32),
    )
    for first in range(0, len(cuts), 1024):
        some = slice(first, first + 1024)
        sizes = np.abs(
            np.fft.rfft(cuts[some] * np.hanning(FFT).astype(np.float32), axis=1)
        )[:, heard]
        chords[some], loud[some] = (
            np.sqrt(sizes[:, chorded]) @ of_note,
            np.log(sizes**2 @ of_range + 1e-06),
        )
    rises = np.clip(np.diff(loud, axis=0, prepend=loud[:1]), 0, 2)
    return (
        chords - chords.mean(1, keepdims=True),
        (rises - rises.mean(0)).astype(np.float32),
    )


class Laid:

    def __init__(self, picture: np.ndarray, frames: int) -> None:
        self.picture, self.frames = (picture, frames)
        self.size = 1 << math.ceil(math.log2(len(picture) + frames))
        self.whole = np.fft.rfft(picture, self.size, 0)
        summed = np.r_[0, np.cumsum((picture**2).sum(1), dtype=float)]
        self.powers = np.maximum(summed[frames:] - summed[:-frames], 1e-09)

    def over_all(self, first: int) -> np.ndarray:
        part = self.picture[first : first + self.frames]
        alike = np.fft.irfft(
            (np.fft.rfft(part, self.size, 0).conj() * self.whole).sum(1), self.size
        )
        return alike[: len(self.powers)] / np.sqrt(
            max(float((part**2).sum()), 1e-09) * self.powers
        )


def same_sound(one: np.ndarray, other: np.ndarray) -> float:
    size, reach = (
        1 << math.ceil(math.log2(2 * len(one))),
        round(SAME_WITHIN_S * RATE / COARSER),
    )
    alike = np.fft.irfft(np.fft.rfft(one, size).conj() * np.fft.rfft(other, size), size)
    return float(
        np.abs(np.r_[alike[:reach], alike[-reach:]]).max()
        / math.sqrt(float((one**2).sum()) * float((other**2).sum()) + 1e-12)
    )


def places_in(wave: np.ndarray, skipped: list[tuple[float, float]]) -> list:
    frames, seconds = (
        (WINDOW - FFT) // HOP + 1,
        lambda count: round(count * HOP / RATE, 2),
    )
    if len(wave) < WINDOW + AWAY_S * RATE:
        return []
    chords, strokes = (Laid(picture, frames) for picture in looks(wave))
    count = (len(wave) - WINDOW) // HOP + 1
    starts = np.arange(count) * HOP
    summed = np.r_[0, np.cumsum(wave.astype(float) ** 2)]
    power = summed[starts + WINDOW] - summed[starts]
    barred = np.zeros(count, bool)
    for first, end in skipped:
        barred |= (starts < end * RATE) & (starts + WINDOW > first * RATE)
    coarse = (
        wave[: len(wave) // COARSER * COARSER]
        .reshape(-1, COARSER)
        .mean(1)
        .astype(float)
    )

    def at(place):
        return coarse[starts[place] // COARSER : (starts[place] + WINDOW) // COARSER]

    rows, quiet = ([], np.percentile(power, 90) * 10 ** (-QUIET_DB / 10))
    for first in range(0, count, round(EVERY_S * RATE / HOP)):
        if barred[first] or power[first] <= quiet:
            continue
        both = np.stack(
            (chords.over_all(first)[:count], strokes.over_all(first)[:count])
        )
        likeness = np.where(both.min(0) >= LEAST_LIKE, both.mean(0), 0)
        likeness[
            barred
            | (power < power[first] * 10 ** (-MOST_LOUDER_DB / 10))
            | (np.abs(starts - starts[first]) < AWAY_S * RATE)
        ] = 0
        lags = []
        while (
            len(lags) < MOST_PLACES
            and likeness[(place := int(np.argmax(likeness)))] >= LIKE
        ):
            if same_sound(at(first), at(place)) < SAME:
                lags.append(seconds(place - first))
            likeness[
                max(0, place - round(APART_S * RATE / HOP)) : place
                + round(APART_S * RATE / HOP)
                + 1
            ] = 0
        if lags:
            rows.append([seconds(first), lags])
    return rows


def arrival(voice: np.ndarray, band: np.ndarray, late_by: int) -> tuple[float, float]:
    length, taper = (min(len(voice), len(band)), np.hanning(LONG).astype(np.float32))
    hertz, even = (
        np.fft.rfftfreq(LONG, 1 / RATE),
        lambda power: np.convolve(power, np.ones(129) / 129, "same"),
    )
    firsts = range(0, length - LONG, LONG // 2)
    loud = np.array(
        [float((voice[first : first + LONG] ** 2).sum()) for first in firsts]
    )
    sums = [0, 0, 0]
    for first in (
        first
        for first, power in zip(firsts, loud, strict=False)
        if power > np.percentile(loud, 90) * 10 ** (-SUNG_DB / 10)
    ):
        there = (first + late_by) % (len(band) - LONG)
        ours, theirs = (
            np.fft.rfft(wave * taper)
            for wave in (voice[first : first + LONG], band[there : there + LONG])
        )
        ours, theirs = (
            one / (np.sqrt(np.mean(np.abs(one) ** 2)) + 1e-09) for one in (ours, theirs)
        )
        for index, one in enumerate(
            (ours.conj() * theirs, np.abs(ours) ** 2, np.abs(theirs) ** 2)
        ):
            sums[index] = sums[index] + one
    if np.ndim(sums[0]) == 0:
        return (0.0, 0.0)
    cross = (
        np.fft.irfft(
            sums[0]
            / np.sqrt(even(sums[1]) * even(sums[2]) + 1e-12)
            * ((hertz > EAR_HZ[0]) & (hertz < EAR_HZ[1])),
            LONG,
        )
        ** 2
    )
    near, from_ms, to = (
        round(ARRIVES_S * RATE),
        round(0.002 * RATE),
        round(HALL_S * RATE),
    )
    peak = max(float(cross[:near].max()), float(cross[-near:].max()))
    return (
        decibels(peak / float(cross[RATE:-RATE].mean())),
        decibels(float(cross[from_ms:to].mean()) / float(cross[-to:-from_ms].mean())),
    )


def singer_there(voice: np.ndarray, band: np.ndarray) -> str | None:
    (peak, hall), (by_chance, _) = (
        arrival(voice, band, round(late * RATE)) for late in (0, CHANCE_S)
    )
    if peak >= SINGER_DB and peak - by_chance >= OVER_CHANCE_DB:
        return f"arrives {peak:.1f} dB over the rest, by chance {by_chance:.1f}"
    return (
        f"{hall:.1f} dB more of it after the voice than before"
        if hall > HALL_DB
        else None
    )


def seconds_of(told: str | float) -> float:
    return sum(
        (
            float(part) * 60**index
            for index, part in enumerate(reversed(str(told).split(":")))
        )
    )


def row_of(song: dict, root: Path, stays: dict[str, str]) -> dict:
    stems = {name: root / stem["file"] for name, stem in song["stems"].items()}
    row = {"song": song["song"], "band": song["stems"]["instrumental"]["sha256"]}
    if song["song"] in stays:
        return {**row, "stays": stays[song["song"]]}

    def read(path):
        return sf.read(path, dtype="float32", always_2d=True)[0].mean(1)

    band = read(stems.pop("instrumental"))
    for name, path in stems.items():
        if told := singer_there(read(path), band):
            return {**row, "stays": f"{name} and the band hold one sound: {told}"}
    return {
        **row,
        "places": places_in(
            band,
            [
                (seconds_of(first), seconds_of(end))
                for first, end in song.get("skip", [])
            ],
        ),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Finds for the bands of a list of songs, by windows, "
            "where the same band plays the same chords and "
            "strokes at another time. Songs whose band shares a "
            "sound with a voice are left out: moved, it would "
            "leave that sound behind."
        )
    )
    parser.add_argument("list", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--root",
        type=Path,
        required=True,
        help="folder that the files of the list lie in",
    )
    parser.add_argument("--songs", nargs="*", help="only these")
    args = parser.parse_args(argv)
    stays, rows = (json.loads(STAYS.read_text(encoding="utf-8")), [])
    for song in json.loads(args.list.read_text(encoding="utf-8")):
        if "instrumental" in song["stems"] and (
            not args.songs or song["song"] in args.songs
        ):
            rows.append(row_of(song, args.root, stays))
            say(
                song["song"],
                rows[-1].get("stays")
                or f"{len(rows[-1]['places'])} windows, {sum((len(lags) for _, lags in rows[-1]['places']))} places",  # noqa: E501
                flush=True,
            )
    args.out.write_text(
        "[\n"
        + ",\n".join(json.dumps(row, separators=(",", ":")) for row in rows)
        + "\n]\n",
        encoding="utf-8",
        newline="\n",
    )


if __name__ == "__main__":
    main()
