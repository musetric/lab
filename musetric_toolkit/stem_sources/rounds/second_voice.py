# ruff: noqa: PLR2004
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

import musetric_toolkit.stem_sources.rounds.split_roles as split
import musetric_toolkit.stem_sources.rounds.voice_signal as signal
from musetric_toolkit.stem_sources.output import emit

RATE = split.RATE
FRAMES = signal.RATE // signal.HOP
PERIOD = 128
SOUNDS_WITHIN_DB = 26
STEADY_OCTAVES = 0.04
SHORTEST_RUN = 30
GUIDES = range(1, 9)
MOST_BEND = 0.03
WINDOW_SECONDS = 0.25
HOP_SECONDS = 0.1
BAND_HZ = (1200, 6000)
CENTS = np.arange(-60, 61, 2)
NEAREST_CENTS = 8
LEAST_HARMONICS = 6
COMB_SECONDS = 0.12
COMB_SIZE = 1 << 15
COMB_HZ = 80 * 2 ** (np.arange(210) / 60)
COMB_TOP_HZ = 4000
FLOOR_HZ = 200
APART_HZ = 18
SIDE_HZ = 14
CLEAR_DB = 10
SAME = 0.95
MOST_PLACES = 24


def pitch_of(samples: np.ndarray) -> signal.Pitch:
    count = int(len(samples) * signal.RATE / RATE)
    spectrum = np.fft.rfft(samples)[: count // 2 + 1]
    return signal.pitch_of(np.fft.irfft(spectrum, count) * signal.RATE / RATE)


def sung(pitch: signal.Pitch) -> np.ndarray:
    return (pitch.hz > 0) & (pitch.level > pitch.level.max() - SOUNDS_WITHIN_DB)


def steady_runs(pitch: signal.Pitch) -> list[tuple[int, int]]:
    octaves = np.log2(np.maximum(pitch.hz, 1))
    steady = sung(pitch) & (
        np.abs(np.diff(octaves, append=octaves[-1])) < STEADY_OCTAVES
    )
    return [
        (start, end)
        for start, end in signal.runs(steady)
        if end - start >= SHORTEST_RUN
    ]


def at_one_pitch(
    samples: np.ndarray, times: np.ndarray, hz: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    phase = np.cumsum(hz) / RATE
    places = np.interp(np.arange(phase[0], phase[-1], 1 / PERIOD), phase, times)
    even = signal.interpolated(samples, places * RATE)
    return (even, places[: len(even)])


def bend_left(even: np.ndarray, hz: float) -> np.ndarray:
    width = int(PERIOD * max(4, hz * 0.04)) | 1
    window = np.hanning(width) / np.hanning(width).sum()
    turned, weight = (np.zeros(len(even) - 1), np.full(len(even) - 1, 1e-20))
    for harmonic in GUIDES:
        line = np.convolve(
            even * np.exp(-2j * np.pi * harmonic * np.arange(len(even)) / PERIOD),
            window,
            "same",
        )
        step = line[1:] * line[:-1].conj()
        turned += np.angle(step) / (2 * np.pi) * PERIOD * harmonic * np.abs(step)
        weight += np.abs(step) * harmonic**2
    flat = np.ones(width) / width
    return np.clip(
        np.convolve(turned, flat, "same") / np.convolve(weight, flat, "same"),
        -MOST_BEND,
        MOST_BEND,
    )


def flattened(
    samples: np.ndarray, hz: np.ndarray, start: int
) -> tuple[np.ndarray, np.ndarray]:
    frames = np.arange(start, start + len(hz)) / FRAMES
    times = np.arange(int(frames[0] * RATE), int(frames[-1] * RATE)) / RATE
    course = np.interp(times, frames, signal.smoothed(hz, 2))
    for _ in range(3):
        even, places = at_one_pitch(samples, times, course)
        course = course * (
            1 + np.interp(times, places[1:], bend_left(even, float(np.median(hz))))
        )
    return at_one_pitch(samples, times, course)


def second_line(piece: np.ndarray, hz: float) -> tuple[float, float] | None:
    fine = 4 * PERIOD
    size = 4 * len(piece)
    per = size // PERIOD
    power = np.abs(np.fft.rfft(piece * np.hanning(len(piece)), size)) ** 2
    harmonics = np.arange(
        max(3, int(np.ceil(BAND_HZ[0] / hz))),
        min(int(BAND_HZ[1] / hz), PERIOD // 2 - 2) + 1,
    )
    if len(harmonics) < LEAST_HARMONICS or len(piece) < 8 * PERIOD:
        return None
    main = np.array(
        [power[harmonic * per - 4 : harmonic * per + 5].max() for harmonic in harmonics]
    )
    places = np.round(harmonics[:, None] * per * 2 ** (CENTS / 1200)).astype(int)
    beside = (
        signal.decibels(power[np.minimum(places, len(power) - 1)])
        - signal.decibels(main)[:, None]
    )
    beside[
        1200 * np.log2(1 + 2 * fine / (harmonics * len(piece)))[:, None] > np.abs(CENTS)
    ] = np.nan
    known = (~np.isnan(beside)).sum(0) >= LEAST_HARMONICS - 1
    known &= np.abs(CENTS) >= NEAREST_CENTS
    floor = [
        np.median(power[int((harmonic + 0.35) * per) : int((harmonic + 0.65) * per)])
        for harmonic in harmonics
    ]
    best = max(np.nanmedian(beside[:, place]) for place in np.flatnonzero(known))
    return (
        float(best),
        float(np.median(signal.decibels(floor) - signal.decibels(main))),
    )


def unison(samples: np.ndarray, pitch: signal.Pitch) -> np.ndarray:
    found = []
    for start, end in steady_runs(pitch):
        even, places = flattened(samples, pitch.hz[start:end], start)
        hz = float(np.median(pitch.hz[start:end]))
        length = int(WINDOW_SECONDS * hz) * PERIOD
        for place in range(0, len(even) - length + 1, int(HOP_SECONDS * hz) * PERIOD):
            levels = second_line(even[place : place + length], hz)
            if levels:
                found.append((places[place + length // 2], *levels))
    return np.array(found)


def comb(samples: np.ndarray, centre: int, hz: float) -> tuple[float, int] | None:
    length = int(COMB_SECONDS * RATE)
    piece = samples[max(centre - length // 2, 0) : centre - length // 2 + length]
    if len(piece) < length:
        return None
    level = signal.decibels(
        np.abs(np.fft.rfft(piece * np.hanning(length), COMB_SIZE)) ** 2
    )
    width, block = (RATE / COMB_SIZE, int(FLOOR_HZ * COMB_SIZE / RATE))
    blocks = int(COMB_TOP_HZ / width) // block + 3
    floor = np.interp(
        np.arange(blocks * block),
        (np.arange(blocks) + 0.5) * block,
        np.percentile(level[: blocks * block].reshape(blocks, block), 30, axis=1),
    )
    lines = COMB_HZ[:, None] * np.arange(1, 11)
    near = np.maximum(np.round(lines / hz), 1) * hz
    used = (np.abs(lines - near) > APART_HZ) & (lines > 150) & (lines < COMB_TOP_HZ)
    places = np.clip(
        np.round(lines / width).astype(int), SIDE_HZ, len(floor) - SIDE_HZ - 1
    )
    away = round(SIDE_HZ / width)
    top = np.max([level[places + shift] for shift in range(-2, 3)], axis=0)
    sides = np.maximum(level[places - away], level[places + away])
    clear = np.where(used, np.minimum(top - floor[places], top - sides + 6), np.nan)
    rows = np.flatnonzero(used.sum(1) >= LEAST_HARMONICS - 1)
    scores = np.nanmedian(clear[rows], axis=1)
    return (
        float(scores.max()),
        round(12 * np.log2(COMB_HZ[rows[scores.argmax()]] / hz)),
    )


def other_pitch(samples: np.ndarray, pitch: signal.Pitch) -> np.ndarray:
    found = []
    for frame in np.flatnonzero(sung(pitch))[::5]:
        score = comb(samples, round(frame / FRAMES * RATE), float(pitch.hz[frame]))
        if score:
            found.append((frame / FRAMES, *score))
    return np.array(found)


def part_of(samples: np.ndarray, passage: tuple[float, float]) -> slice:
    return slice(*(round(edge * RATE) for edge in passage))


def heard(args: argparse.Namespace, passages: list[tuple[float, float]]) -> np.ndarray:
    folder = args.round / "clips" / args.song
    samples = signal.decoded(args.ffmpeg, folder / f"{args.track}.flac", RATE, 2).mean(
        1
    )
    if args.plant:
        other, whole = (
            signal.decoded(args.ffmpeg, folder / f"{args.plant}.flac", RATE, 2).mean(1),
            samples.copy(),
        )
        for passage in passages:
            part = part_of(samples, passage)
            gain = np.sqrt(
                np.mean(whole[part] ** 2) / np.mean(other[part] ** 2)
            ) * 10 ** (args.level / 20)
            samples[part] += gain * other[part]
    return samples


def show(args: argparse.Namespace) -> None:
    passages = [
        tuple(split.seconds_of(edge) for edge in passage.split("-"))
        for passage in args.passages
    ]
    samples = heard(args, passages)
    pitch = pitch_of(samples)
    beside, other = (unison(samples, pitch), other_pitch(samples, pitch))
    name = (
        f"{args.track} with {args.plant} at {args.level:.0f} dB"
        if args.plant
        else args.track
    )
    for passage, (start, end) in zip(args.passages, passages, strict=False):
        lines = beside[(beside[:, 0] >= start) & (beside[:, 0] < end)]
        combs = other[(other[:, 0] >= start) & (other[:, 0] < end)]
        clear = combs[combs[:, 1] > CLEAR_DB]
        common = Counter(int(interval) for interval in clear[:, 2]).most_common(2)
        places = ", ".join(
            (
                f"{split.clock(at)} {interval:+.0f}"
                for at, _, interval in clear[:MOST_PLACES]
            )
        )
        emit(
            f"{name}, {passage}: beside its lines {np.median(lines[:, 1]):.1f} dB, between them {np.median(lines[:, 2]):.1f} dB ({len(lines)} windows); another pitch in {len(clear) / len(combs):.0%} of {len(combs)} frames, semitones {common}, at {places or 'no place'}",  # noqa: E501
            flush=True,
        )


def places_of(samples: np.ndarray, piece: np.ndarray) -> list[tuple[float, float]]:
    size = len(samples) + len(piece)
    match = np.fft.irfft(
        np.fft.rfft(samples, size) * np.fft.rfft(piece, size).conj(), size
    )[: len(samples)]
    energy = np.concatenate([[0], np.cumsum(samples**2)])
    ends = np.minimum(np.arange(len(samples)) + len(piece), len(samples))
    match = match / np.sqrt(
        (energy[ends] - energy[: len(samples)] + 1e-09) * np.sum(piece**2)
    )
    found = []
    while match.max() >= SAME:
        best = int(match.argmax())
        found.append((best / RATE, float(match[best])))
        match[max(0, best - RATE) : best + RATE] = 0
    return sorted(found)


def show_again(args: argparse.Namespace) -> None:
    samples = signal.decoded(
        args.ffmpeg, args.round / "clips" / args.song / f"{args.track}.flac", RATE, 2
    ).mean(1)
    for passage in args.passages:
        piece = samples[
            part_of(
                samples, tuple(split.seconds_of(edge) for edge in passage.split("-"))
            )
        ]
        emit(
            f"{args.track}, {passage}:",
            ", ".join(
                (
                    f"{split.clock(at)} ({alike:.3f})"
                    for at, alike in places_of(samples, piece)
                )
            ),
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Look for a second voice inside one file, and for a "
            "recording that comes again in it, on the clips of a "
            "round's page. Plays nothing and writes nothing."
        )
    )
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")
    options = argparse.ArgumentParser(add_help=False)
    options.add_argument(
        "--round", type=Path, required=True, help="the round's data folder"
    )
    options.add_argument("--ffmpeg", required=True, help="ffmpeg executable")
    options.add_argument("--song", required=True, metavar="ID")
    options.add_argument("--track", required=True)
    options.add_argument("--passages", nargs="+", required=True, metavar="FROM-TO")
    second = commands.add_parser(
        "second",
        parents=[options],
        help=(
            "the voice is brought to one pitch; then the loudest "
            "second set of lines 8 to 60 cents beside its "
            "harmonics, against them, and the level halfway between "
            "them; and the share of frames with clear lines of "
            "another pitch"
        ),
    )
    second.add_argument(
        "--plant",
        metavar="TRACK",
        help="add this track first, to see what a second voice would give",
    )
    second.add_argument(
        "--level",
        type=float,
        default=0.0,
        help="the level of the planted track in each passage, dB of the track's",
    )
    second.set_defaults(run=show)
    again = commands.add_parser(
        "again", parents=[options], help="where the same samples come again in the file"
    )
    again.set_defaults(run=show_again)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
