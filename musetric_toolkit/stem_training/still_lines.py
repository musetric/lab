# ruff: noqa: PLR2004
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from musetric_toolkit.stem_training.examples import as_stored, read_file, smooth_size
from musetric_toolkit.stem_training.manifest import say
from musetric_toolkit.stem_training.separate import DATA, SONGS
from musetric_toolkit.stem_training.song_unet import RATE
from musetric_toolkit.stem_training.voice_levels import run_idle

SLOW = 20
STEP = RATE // SLOW
KEEP_HZ = 2.0
SPAN_S = 4.0
STANDS_OUT = 2.0
LEAST_SHARE = 0.2
AROUND_HZ = 0.5
SEARCH = 41
USUAL = 0.3
SURELY = 2.0
STILL = RATE // 100
LAST_BITS = 3 / 32767
MUTED = 0.25
FROM_EDGES = int(0.4 * SLOW)


def at_zero(wave: np.ndarray, hertz: float) -> np.ndarray:
    length = len(wave)
    size = smooth_size(length + RATE)
    spectrum, middle = (np.fft.fft(wave, size), hertz * size / RATE)
    width = int(KEEP_HZ * size / RATE)
    first = round(middle) - width
    bins = np.arange(first, first + 2 * width + 1)
    kept = (
        spectrum[bins]
        * np.cos(np.pi / 2 * np.clip((bins - middle) / width, -1, 1)) ** 2
    )
    times = np.arange(length // STEP + 2) * STEP
    phase = np.exp(2j * np.pi * np.outer(times, bins - middle) / size)
    return phase @ kept / size


def smoothed(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    span = int(SPAN_S * SLOW)
    window = np.hanning(2 * span + 1)
    total = np.convolve(weights, window, "same")
    return (
        np.convolve(values * weights, window, "same") / np.maximum(total, 1e-09),
        total / window.sum(),
    )


def in_steps(wave: np.ndarray) -> np.ndarray:
    count = -(-len(wave) // STILL)
    return np.pad(wave, (0, count * STILL - len(wave))).reshape(count, STILL)


def alive(wave: np.ndarray, line: np.ndarray | None = None) -> np.ndarray:
    count = -(-len(wave) // STILL)
    sounds = np.abs(in_steps(wave)).max(1) > LAST_BITS
    if line is not None:
        whole, hum = (
            np.convolve(np.square(in_steps(one)).mean(1), np.ones(5) / 5, "same")
            for one in (wave, line)
        )
        sounds &= whole >= MUTED * hum
    inner = np.lib.stride_tricks.sliding_window_view(
        np.pad(sounds, 1, constant_values=True), 3
    ).all(1)
    return np.interp(
        np.arange(len(wave)), np.arange(count) * STILL + STILL / 2, inner.astype(float)
    )


def still_part(
    slow: np.ndarray, learned: np.ndarray, sounds: np.ndarray
) -> tuple[np.ndarray, float]:
    size = np.abs(slow)
    if not learned.any():
        return (np.zeros_like(slow), 0.0)
    usual = np.quantile(size[learned], USUAL)
    clear = learned & (size < STANDS_OUT * usual)
    first, _ = smoothed(slow, clear.astype(float))
    clear &= np.abs(slow - first) < usual
    line, known = smoothed(slow, clear.astype(float))
    beside, _ = smoothed(np.abs(slow - line) ** 2, clear.astype(float))
    by_chance = beside / np.maximum(known * SPAN_S * KEEP_HZ, 1e-09)
    sure = np.clip(1 - SURELY * by_chance / np.maximum(np.abs(line) ** 2, 1e-20), 0, 1)
    line = np.where(sounds, line, 0) * np.minimum(1, known / LEAST_SHARE) * sure
    return (line, float(clear.sum() / learned.sum()))


def tuned_to(wave: np.ndarray, hertz: float, sounds: np.ndarray) -> float:
    slow = at_zero(wave, hertz)
    size = np.abs(slow)
    clear = (
        sounds & (size < STANDS_OUT * np.quantile(size[sounds], USUAL))
        if sounds.any()
        else sounds
    )
    if clear.sum() < SLOW:
        return hertz
    offsets = np.linspace(-AROUND_HZ, AROUND_HZ, SEARCH)
    turns = np.exp(-2j * np.pi * np.outer(offsets, np.arange(len(slow)) / SLOW))
    held = [
        np.abs(smoothed(slow * turn, clear.astype(float))[0])[clear].mean()
        for turn in turns
    ]
    return hertz + float(offsets[int(np.argmax(held))])


def line_where(
    wave: np.ndarray, hertz: float, there: np.ndarray
) -> tuple[np.ndarray, float, float]:
    times, knots = (np.arange(len(wave)), np.arange(len(wave) // STEP + 2) * STEP)
    sounds = np.interp(knots, times, there) > 0.5
    inner = np.lib.stride_tricks.sliding_window_view(
        np.pad(sounds, FROM_EDGES, constant_values=True), 2 * FROM_EDGES + 1
    ).all(1)
    learned = inner if inner.sum() >= SPAN_S * SLOW else sounds
    exact = tuned_to(wave, hertz, learned)
    line, clear = still_part(at_zero(wave, exact), learned, sounds)
    whole = np.interp(times, knots, line.real) + 1j * np.interp(times, knots, line.imag)
    return (
        2 * (whole * np.exp(2j * np.pi * exact * times / RATE)).real * there,
        exact,
        clear,
    )


def line_at(wave: np.ndarray, hertz: float) -> tuple[np.ndarray, dict]:
    found, lines = (np.zeros_like(wave), [])
    for side, one in enumerate(wave):
        there = alive(one)
        for _ in range(2):
            found[side], exact, clear = line_where(one, hertz, there)
            there = np.minimum(there, alive(one, found[side]))
        found[side] *= there
        lines.append({"hz": round(exact, 2), "clear": round(clear, 2)})
    return (found.astype(np.float32), {"asked_hz": hertz, "sides": lines})


def without_lines(
    wave: np.ndarray, hertz: list[float]
) -> tuple[np.ndarray, list[dict]]:
    left, told = (wave.copy(), [])
    for one in hertz:
        line, about = line_at(left, one)
        left -= line
        told.append(about)
    return (wave - left, told)


def lines_of(finds: list[dict], song: str, stem: str) -> list[float]:
    return [
        hertz
        for row in finds
        if (row["song"], row["track"], row["kind"]) == (song, stem, "line")
        for hertz in (
            row["value"]["hz"],
            *(other["hz"] for other in row["value"]["others"]),
        )
    ]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Takes the lines that stand still for minutes, the "
            "hum of the mains or of a microphone, out of a voice, "
            "under the singing too, on the tracks and at the "
            "lines that still_lines_rule.py allows. Writes what "
            "it takes as pinned files that go to the band; the "
            "voice is the stem less the file, to the bit."
        )
    )
    parser.add_argument(
        "--rule", type=Path, required=True, help="what still_lines_rule.py wrote"
    )
    parser.add_argument("--only", type=lambda told: told.split(","))
    parser.add_argument(
        "--write", type=Path, required=True, help="folder under the data for the files"
    )
    parser.add_argument(
        "--pin",
        type=Path,
        required=True,
        help="where the list of these files goes, with their hashes",
    )
    args = parser.parse_args(argv)
    run_idle()
    args.write.mkdir(parents=True, exist_ok=True)
    songs, pins = (
        {song["song"]: song for song in json.loads(SONGS.read_text(encoding="utf-8"))},
        {},
    )
    for row in json.loads(args.rule.read_text(encoding="utf-8")):
        name, stem = (row["song"], row["stem"])
        if not row["passes"] or (args.only and name not in args.only):
            continue
        wave = (
            read_file(DATA, songs[name]["stems"][stem], songs[name].get("gain_db", 0.0))
            .numpy()
            .astype(np.float32)
            / 32767
        )
        line, _ = without_lines(wave, row["chosen"])
        path = args.write / f"{name}-{stem}.flac"
        sf.write(path, as_stored(line.T).numpy().T, RATE, subtype="PCM_16")
        pins.setdefault(name, {})[stem] = {
            "file": path.relative_to(DATA).as_posix(),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
        say(name, stem, row["chosen"], flush=True)
    args.pin.write_text(
        json.dumps(pins, indent=1) + "\n", encoding="utf-8", newline="\n"
    )


if __name__ == "__main__":
    main()
