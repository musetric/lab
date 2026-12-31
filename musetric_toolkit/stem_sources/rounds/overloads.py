from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from musetric_toolkit.stem_sources.output import emit
from musetric_toolkit.stem_sources.rounds import role_stems

split = role_stems.split
RATE = role_stems.RATE
FRAME = role_stems.FRAME
BREATH_HZ = (20, 80)
BREATH_FRAMES = 5
WITHIN_DB = 27.0
TOGETHER_FRAMES = 30
CEILING_WITHIN_DB = 0.3
CEILING_LEAST = 5
PEAK_LEAST_SAMPLES = 8
PEAK_BLOCK = RATE // 50
PEAK_OF_NEIGHBOURS = 0.6
TOP, SHOULDER = (0.97, 0.75)
FLAT = 0.7


def band(mono: np.ndarray, hertz: tuple[int, int]) -> np.ndarray:
    spectrum = np.fft.rfft(mono)
    frequencies = np.fft.rfftfreq(len(mono), 1 / RATE)
    spectrum[(frequencies < hertz[0]) | (frequencies >= hertz[1])] = 0
    return np.fft.irfft(spectrum, len(mono))


def breath_levels(mono: np.ndarray) -> np.ndarray:
    power = split.frame_power(band(mono, BREATH_HZ)[:, None])
    return split.levels_db(
        np.convolve(power, np.ones(BREATH_FRAMES) / BREATH_FRAMES, "same") + 1e-14
    )


def bursts(mono: np.ndarray, active: float) -> list[dict]:
    levels = breath_levels(mono) - active
    runs = split.true_runs(split.bridged(levels >= -WITHIN_DB, TOGETHER_FRAMES))
    found = []
    for start, end in runs:
        loudest = start + int(np.argmax(levels[start:end]))
        found.append(
            {
                "from": split.clock(start * FRAME / RATE),
                "to": split.clock(end * FRAME / RATE),
                "loudest_at": split.clock(loudest * FRAME / RATE),
                "against_the_voice_db": round(float(levels[loudest]), 1),
            }
        )
    return found


def half_waves(mono: np.ndarray) -> list[tuple[int, int]]:
    turns = np.flatnonzero(np.diff(np.sign(mono))) + 1
    return [
        (start, end)
        for start, end in itertools.pairwise(turns)
        if end - start >= PEAK_LEAST_SAMPLES
    ]


def loudest_nearby(size: np.ndarray) -> np.ndarray:
    count = len(size) // PEAK_BLOCK
    peaks = size[: count * PEAK_BLOCK].reshape(count, PEAK_BLOCK).max(axis=1)
    padded = np.pad(peaks, 1)
    return np.maximum(np.maximum(padded[:-2], padded[1:-1]), padded[2:])


def flatness(wave: np.ndarray) -> float:
    top = np.flatnonzero(wave >= TOP * wave.max())
    shoulder = np.flatnonzero(wave >= SHOULDER * wave.max())
    return (top[-1] - top[0] + 1) / (shoulder[-1] - shoulder[0] + 1)


def flat_share(mono: np.ndarray) -> tuple[int, float]:
    size, floor = (np.abs(mono), 10 ** (-WITHIN_DB / 20) * np.max(np.abs(mono)))
    nearby, count, flat = (loudest_nearby(size), 0, 0)
    for start, end in half_waves(mono):
        wave = size[start:end]
        around = nearby[
            min((start + int(wave.argmax())) // PEAK_BLOCK, len(nearby) - 1)
        ]
        if wave.max() >= max(floor, PEAK_OF_NEIGHBOURS * around):
            count += 1
            flat += flatness(wave) >= FLAT
    return (count, flat / count)


def ceilings(audio: np.ndarray) -> dict:
    size = np.abs(audio).max(axis=1)
    count = len(size) // FRAME
    at_top = size[: count * FRAME].reshape(count, FRAME).max(
        axis=1
    ) >= size.max() * 10 ** (-CEILING_WITHIN_DB / 20)
    runs = [
        run
        for run in split.true_runs(split.bridged(at_top, TOGETHER_FRAMES))
        if np.count_nonzero(at_top[run[0] : run[1]]) >= CEILING_LEAST
    ]
    return {
        "peak_dbfs": role_stems.peak_db(audio),
        "held_at_the_peak": [
            [split.clock(start * FRAME / RATE), split.clock(end * FRAME / RATE)]
            for start, end in runs
        ],
    }


def track_report(data, clip: dict, name: str) -> dict:
    track = next(track for track in clip["tracks"] if track["name"] == name)
    audio = data.audio(clip, track, clip["samples"])
    mono = audio.mean(axis=1)
    active = split.active_db(split.frame_power(audio))
    peaks, share = flat_share(mono)
    gain = clip["gain"]["db"] + 20 * np.log10(track["sources"][0]["gain"])
    return {
        "track": f"{clip['id']}/{name}",
        "active_level_db": round(active, 1),
        "file_gain_db": round(float(gain), 2),
        **ceilings(audio),
        "peaks_looked_at": peaks,
        "flat_peaks_percent": round(100 * share, 2),
        "bursts": bursts(mono, active),
    }


def rows(report: dict) -> list[str]:
    return [
        "| From | To | Loudest at | Against the voice's level, dB |",
        "| --- | --- | --- | ---: |",
        *(
            f"| {burst['from']} | {burst['to']} | {burst['loudest_at']} | {burst['against_the_voice_db']:.1f} |"  # noqa: E501
            for burst in report["bursts"]
        ),
    ]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Find where a voice's microphone was blown at or "
            "overloaded: bursts between 20 and 80 Hz, below most "
            "sung notes, places held at the file's highest peak, "
            "and the share of flattened peaks. Nothing is changed. "
            "Give the leads of other songs too, to compare with."
        )
    )
    parser.add_argument(
        "--recipe", type=Path, required=True, help="the round's recipe.json"
    )
    parser.add_argument(
        "--round", type=Path, required=True, help="the round's data folder"
    )
    parser.add_argument(
        "--ffmpeg",
        required=True,
        help="ffmpeg executable; ffprobe is taken from the same folder",
    )
    parser.add_argument(
        "--tracks",
        nargs="+",
        required=True,
        metavar="ID/TRACK",
        help="such as a01/lead-vocal",
    )
    parser.add_argument(
        "--out", type=Path, required=True, help="the JSON file to write"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data, clips = role_stems.open_round(args)
    reports = []
    for wanted in args.tracks:
        identifier, name = wanted.split("/")
        reports.append(track_report(data, clips[identifier], name))
        emit(
            json.dumps({**reports[-1], "bursts": len(reports[-1]["bursts"])}),
            flush=True,
        )
    emit("\n".join(rows(reports[0])))
    role_stems.albumdb.write_text(args.out, json.dumps(reports, indent=1) + "\n")


if __name__ == "__main__":
    main()
