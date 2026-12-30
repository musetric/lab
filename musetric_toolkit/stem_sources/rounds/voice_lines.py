from __future__ import annotations

import argparse
import subprocess
from itertools import combinations
from pathlib import Path

import numpy as np

import musetric_toolkit.stem_sources.rounds.split_roles as split
import musetric_toolkit.stem_sources.rounds.voice_signal as signal
from musetric_toolkit.stem_sources.output import emit

FRAMES = signal.RATE // signal.HOP
SOUNDS_WITHIN_DB = 25
PAUSE_FRAMES = 40
SHORTEST_PHRASE = 20
SHORTEST_SHARE = 0.05
SAME_LINE = 5
SHIFTS = range(-10, 11)
LEAST_FRAMES = 100
NOISE_SIZE = 8192
NOISE_BANDS_HZ = ((300, 1000), (1000, 3000))
SILENCE = 1e-14
TOGETHER = range(-15, 16)
LATER = range(50, 301)


class Line:

    def __init__(self, samples: np.ndarray):
        count = len(samples) // signal.HOP
        power = np.mean(
            np.square(samples[: count * signal.HOP].reshape(count, signal.HOP)), axis=1
        )
        pitch = signal.Voice(samples).pitch
        self.levels = signal.decibels(power + SILENCE)
        self.active = split.active_db(power)
        self.sounds = self.levels > self.active - SOUNDS_WITHIN_DB
        self.cents = np.full(count, np.nan)
        kept = min(count, len(pitch.hz))
        sung = pitch.voiced[:kept] & self.sounds[:kept]
        self.cents[:kept][sung] = 1200 * np.log2(pitch.hz[:kept][sung] / 440)

    def level(self, start: int, end: int) -> float:
        heard = self.levels[start:end][self.sounds[start:end]]
        return 10 * np.log10(np.mean(10 ** (heard / 10)))


def phrases(lines: dict[str, Line]) -> list[tuple[int, int]]:
    count = min(len(line.levels) for line in lines.values())
    heard = np.any([line.sounds[:count] for line in lines.values()], axis=0)
    return [
        run
        for run in split.true_runs(split.bridged(heard, PAUSE_FRAMES))
        if run[1] - run[0] >= SHORTEST_PHRASE
    ]


def phrase_cell(line: Line, lead: Line, start: int, end: int) -> str:
    if line.sounds[start:end].mean() < SHORTEST_SHARE:
        return ""
    apart = line.cents[start:end] - lead.cents[start:end]
    known = apart[~np.isnan(apart)]
    line_apart = (
        f"{round(np.median(known) / 100) + 0:+d}" if len(known) >= SAME_LINE else "?"
    )
    return f"{round(line.level(start, end) - lead.level(start, end)) + 0:+d} dB, {line_apart}"  # noqa: E501


def voice_lines(args: argparse.Namespace) -> dict[str, Line]:
    folder = args.round / "clips" / args.song
    return {
        name: Line(signal.decoded(args.ffmpeg, folder / f"{name}.flac")[:, 0])
        for name in args.tracks
    }


def show_phrases(args: argparse.Namespace) -> None:
    lines = voice_lines(args)
    lead, *others = lines
    emit(
        "| From | To | "
        + " | ".join([f"{lead}, dB of its active level", *others])
        + " |"
    )
    emit("| --- | --- | ---: |" + " --- |" * len(others))
    for start, end in phrases(lines):
        own = lines[lead].level(start, end) - lines[lead].active
        cells = [phrase_cell(lines[name], lines[lead], start, end) for name in others]
        edges = f"{split.clock(start / FRAMES)} | {split.clock(end / FRAMES)}"
        emit(f"| {edges} | {round(own) + 0:+d} | {' | '.join(cells)} |")


def apart(first: Line, second: Line) -> tuple[float, float, int] | None:
    found = []
    count = min(len(first.cents), len(second.cents))
    for shift in SHIFTS:
        cents = (
            first.cents[10 : count - 10] - second.cents[10 + shift : count - 10 + shift]
        )
        cents = cents[~np.isnan(cents)]
        if len(cents) >= LEAST_FRAMES:
            middle = float(np.median(cents))
            found.append((float(np.median(np.abs(cents - middle))), middle, len(cents)))
    return min(found, default=None)


def show_pairs(args: argparse.Namespace) -> None:
    lines = voice_lines(args)
    if args.lowered:
        path = args.round / "clips" / args.song / f"{args.lowered}.flac"
        lines[f"{args.lowered} lowered by an octave"] = Line(lowered(args.ffmpeg, path))
    for first, second in combinations(lines, 2):
        found = apart(lines[first], lines[second])
        if found:
            emit(
                f"{first} and {second}: {found[1]:.0f} cents apart, half the frames within {found[0]:.1f}, {found[2] / FRAMES:.1f} s"  # noqa: E501
            )


def alike(
    lead: np.ndarray, voice: np.ndarray, start: int, end: int, lags: range
) -> tuple[float, int]:
    piece = voice[start:end] - voice[start:end].mean(0)
    found = []
    for late in lags:
        other = lead[max(start - late, 0) : end - late]
        if len(other) == len(piece):
            other = other - other.mean(0)
            found.append(
                (
                    float(
                        (piece * other).sum()
                        / np.sqrt((piece**2).sum() * (other**2).sum() + SILENCE)
                    ),
                    late,
                )
            )
    return max(found)


def show_words(args: argparse.Namespace) -> None:
    folder, lines = (args.round / "clips" / args.song, voice_lines(args))
    lead, voice = (
        signal.Voice(signal.decoded(args.ffmpeg, folder / f"{name}.flac")[:, 0]).words
        for name in args.tracks
    )
    lead_line, line = lines.values()
    for passage in args.passages:
        start, end = (
            round(split.seconds_of(edge) * FRAMES) for edge in passage.split("-")
        )
        now, late = (
            alike(lead, voice, start, end, TOGETHER),
            alike(lead, voice, start, end, LATER),
        )
        emit(
            f"{passage}: with the lead {now[0]:.2f}; {late[1] / FRAMES:.2f} s after it {late[0]:.2f}; the lead sounds {lead_line.sounds[start:end].mean():.0%}; {line.level(start, end):.1f} dB"  # noqa: E501
        )


def lowered(ffmpeg: str, path: Path) -> np.ndarray:
    command = [
        ffmpeg,
        "-nostdin",
        "-v",
        "error",
        "-i",
        str(path),
        "-af",
        "rubberband=pitch=0.5",
        "-ac",
        "1",
        "-ar",
        str(signal.RATE),
        "-f",
        "f32le",
        "-",
    ]
    return np.frombuffer(
        subprocess.run(command, capture_output=True, check=True).stdout,  # noqa: S603
        "<f4",
    ).astype(float)


def noise_db(samples: np.ndarray, start: int, hertz: tuple[int, int]) -> float:
    window = np.hanning(NOISE_SIZE)
    power = np.abs(np.fft.rfft(samples[start : start + NOISE_SIZE] * window)) ** 2 / (
        NOISE_SIZE * window.sum() / 2
    )
    frequencies = np.fft.rfftfreq(NOISE_SIZE, 1 / split.RATE)
    chosen = (frequencies >= hertz[0]) & (frequencies < hertz[1])
    return 10 * np.log10(np.median(power[chosen]) * chosen.sum() + SILENCE)


def show_noise(args: argparse.Namespace) -> None:
    path = args.round / "clips" / args.song / f"{args.tracks[0]}.flac"
    stereo = signal.decoded(args.ffmpeg, path, split.RATE, 2)
    sides, both = ((stereo[:, 0] - stereo[:, 1]) / 2, stereo.mean(axis=1))
    for seconds in np.arange(args.start, args.end, args.step):
        start = round(seconds * split.RATE)
        found = [
            noise_db(channel, start, hertz)
            for channel in (sides, both)
            for hertz in NOISE_BANDS_HZ
        ]
        emit(
            split.clock(seconds),
            " ".join(f"{level:.0f}" for level in found),
            flush=True,
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Print the measurements that round 5's split.md rests "
            "on, from the clips of its page. Plays nothing and "
            "writes nothing."
        )
    )
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")
    options = argparse.ArgumentParser(add_help=False)
    options.add_argument(
        "--round", type=Path, required=True, help="the round's data folder"
    )
    options.add_argument("--ffmpeg", required=True, help="ffmpeg executable")
    options.add_argument("--song", required=True, metavar="ID")
    options.add_argument(
        "--tracks", nargs="+", required=True, help="the voices, the lead first"
    )
    table = commands.add_parser(
        "phrases",
        parents=[options],
        help="every voice against the lead, phrase by phrase: level and semitones",
    )
    table.set_defaults(run=show_phrases)
    pairs = commands.add_parser(
        "pairs",
        parents=[options],
        help=(
            "how steadily two voices keep their interval; a copy "
            "moved in pitch keeps it best"
        ),
    )
    pairs.add_argument(
        "--lowered",
        metavar="TRACK",
        help="add this track lowered by an octave, to compare with",
    )
    pairs.set_defaults(run=show_pairs)
    words = commands.add_parser(
        "words",
        parents=[options],
        help=(
            "how alike the second track's words are to the first's, "
            "by the course of the spectrum: at the same moment, "
            "within 0.15 s, and 0.5 to 3 s after them"
        ),
    )
    words.add_argument("--passages", nargs="+", required=True, metavar="FROM-TO")
    words.set_defaults(run=show_words)
    noise = commands.add_parser(
        "noise",
        parents=[options],
        help=(
            "the noise between the harmonics of the first track at "
            "0.3 to 1 and 1 to 3 kHz: in the difference of its "
            "channels, then in their mean, dB"
        ),
    )
    noise.add_argument("--start", type=float, required=True, help="seconds")
    noise.add_argument("--end", type=float, required=True, help="seconds")
    noise.add_argument("--step", type=float, default=0.5, help="seconds")
    noise.set_defaults(run=show_noise)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
