from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import musetric_toolkit.stem_sources.rounds.split_roles as split
import musetric_toolkit.stem_sources.rounds.voice_signal as signal
from musetric_toolkit.stem_sources.output import emit

LOWEST_HZ = 80
SOUNDS_WITHIN_DB = 25
PAUSE_FRAMES = 40
LEAST_SHARE = 0.8
CLEARLY_DB = 3.0
SAME_NOTE_CENTS = 70
AROUND_SECONDS = 10
FRAMES = split.RATE // split.FRAME


@dataclass(frozen=True)
class Voice:
    levels: np.ndarray
    sounds: np.ndarray
    sings: np.ndarray
    cents: np.ndarray


def above(samples: np.ndarray, hertz: float) -> np.ndarray:
    size = 1 << int(np.ceil(np.log2(len(samples))))
    spectrum = np.fft.rfft(samples, size, axis=0)
    spectrum[np.fft.rfftfreq(size, 1 / split.RATE) < hertz] = 0
    return np.fft.irfft(spectrum, size, axis=0)[: len(samples)]


def voice_of(ffmpeg: str, path: Path) -> Voice:
    power = split.frame_power(
        above(signal.decoded(ffmpeg, path, split.RATE, 2), LOWEST_HZ)
    )
    levels = signal.decibels(power)
    sounds = levels > split.active_db(power) - SOUNDS_WITHIN_DB
    pitch = signal.Voice(signal.decoded(ffmpeg, path)[:, 0]).pitch
    cents, kept = (np.full(len(levels), np.nan), min(len(levels), len(pitch.hz)))
    sung = pitch.voiced[:kept] & sounds[:kept]
    cents[:kept][sung] = 1200 * np.log2(pitch.hz[:kept][sung] / 440)
    return Voice(levels, sounds, split.bridged(sounds, PAUSE_FRAMES), cents)


def span_frames(text: str) -> np.ndarray:
    start, end = (split.seconds_of(edge) for edge in text.split("-"))
    return np.arange(round(start * FRAMES), round(end * FRAMES))


def mean_level(voice: Voice, frames: np.ndarray) -> float:
    return (
        float(signal.decibels(np.mean(10 ** (voice.levels[frames] / 10))))
        if len(frames)
        else float("nan")
    )


def middle(cents: np.ndarray) -> float:
    known = cents[~np.isnan(cents)]
    return float(np.median(known)) if len(known) else float("nan")


def around(lead: Voice, frames: np.ndarray) -> np.ndarray:
    reach = AROUND_SECONDS * FRAMES
    before, after = (
        max(0, frames[0] - reach),
        min(len(lead.cents), frames[-1] + 1 + reach),
    )
    return np.concatenate(
        [lead.cents[before : frames[0]], lead.cents[frames[-1] + 1 : after]]
    )


def same_line(voice: Voice, line: Voice, frames: np.ndarray, late: int) -> float:
    apart = voice.cents[frames] - line.cents[frames + late]
    apart = apart[~np.isnan(apart)]
    return (
        float(np.mean(np.abs(apart) < SAME_NOTE_CENTS)) if len(apart) else float("nan")
    )


def table(rows: list[dict]) -> str:
    names = list(rows[0])
    lines = [
        names,
        ["---"] * len(names),
        *([str(row[name]) for name in names] for row in rows),
    ]
    return "\n".join(f"| {' | '.join(line)} |" for line in lines)


def level_rows(voices: dict[str, Voice], passages: list[str]) -> list[dict]:
    parts = [span_frames(text) for text in passages]
    heard = [
        frames[np.any([voice.sings[frames] for voice in voices.values()], axis=0)]
        for frames in parts
    ]
    whole, rows = (np.concatenate(heard), [])
    for name, voice in voices.items():
        share = float(voice.sings[whole].mean())
        rows.append(
            {
                "Voice": name,
                "Sings, share": f"{share:.2f}",
                "May lead": "yes" if share >= LEAST_SHARE else "no",
                "Level, dB": f"{mean_level(voice, whole):.1f}",
                **{
                    text: f"{mean_level(voice, frames):.1f}"
                    for text, frames in zip(passages, heard, strict=False)
                },
            }
        )
    return rows


def melody_rows(
    voices: dict[str, Voice],
    lead: Voice,
    passages: list[str],
    line: Voice | None,
    late: int,
) -> list[dict]:
    parts, rows = ([span_frames(text) for text in passages], [])
    for name, voice in voices.items():
        row = {"Voice": name}
        if line:
            row["On the lead's line, share"] = (
                f"{same_line(voice, line, np.concatenate(parts), late):.2f}"
            )
        for text, frames in zip(passages, parts, strict=False):
            own, near = (middle(voice.cents[frames]), middle(around(lead, frames)))
            row[f"{text}, semitones from A4"] = f"{own / 100:+.1f}"
            row[f"{text}, from the lead around"] = f"{(own - near) / 100:+.1f}"
        rows.append(row)
    return rows


def measure(args: argparse.Namespace) -> None:
    folder = args.round / "clips" / args.song
    lead = voice_of(args.ffmpeg, folder / f"{args.lead}.flac")
    voices = {
        name: voice_of(args.ffmpeg, folder / f"{name}.flac") for name in args.voices
    }
    line = (
        voice_of(args.ffmpeg, args.line) if args.line else lead if args.late else None
    )
    levels = level_rows(voices, args.passages)
    emit(
        table(levels),
        "\n",
        table(
            melody_rows(voices, lead, args.passages, line, round(args.late * FRAMES))
        ),
        sep="\n",
    )
    loudest = sorted(
        (float(row["Level, dB"]) for row in levels if row["May lead"] == "yes"),
        reverse=True,
    )
    if len(loudest) > 1:
        verdict = (
            "clearly louder"
            if loudest[0] - loudest[1] >= CLEARLY_DB
            else "not clearly louder"
        )
        emit(
            f"\nthe loudest is {loudest[0] - loudest[1]:.1f} dB over the next, {verdict}; a hint and no judge: the steadier line leads, and loudness decides only between lines that are equally steady"  # noqa: E501
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Measure what tells which voice leads where the main "
            "lead is silent, as a hint and no judge "
            "(rounds/split-result/README.md): how long and how loud "
            "every voice sounds in the passages, and how its line "
            "lies against the lead's. Plays nothing and writes "
            "nothing."
        )
    )
    parser.add_argument(
        "--round",
        type=Path,
        required=True,
        help="the round's data folder, with its clips",
    )
    parser.add_argument("--ffmpeg", required=True, help="ffmpeg executable")
    parser.add_argument("--song", required=True, metavar="ID")
    parser.add_argument("--lead", required=True, metavar="TRACK")
    parser.add_argument(
        "--voices",
        nargs="+",
        required=True,
        metavar="TRACK",
        help="tracks of the page, or paths of other files without .flac",
    )
    parser.add_argument(
        "--passages",
        nargs="+",
        required=True,
        metavar="M:SS-M:SS",
        help="measured together",
    )
    parser.add_argument(
        "--line",
        type=Path,
        help="a file that holds the lead's line on these words, at the song's time",
    )
    parser.add_argument(
        "--late",
        type=float,
        default=0.0,
        metavar="SECONDS",
        help=(
            "how much later the lead sings the same words "
            "elsewhere, in its own track or in --line"
        ),
    )
    return parser.parse_args()


if __name__ == "__main__":
    measure(parse_args())
