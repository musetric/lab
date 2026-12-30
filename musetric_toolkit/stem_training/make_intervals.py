from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import soundfile as sf

from musetric_toolkit.stem_training.examples import RATE, held_by, smooth_size
from musetric_toolkit.stem_training.manifest import CATALOG, DATA, say

SONGS = CATALOG / "songs.json"
MADE = "first-training/made/intervals"
SHIFTS = (-12, -5, -4, -3, 3, 4, 7)
PIECE, REACH = (2048, 512)
FFT, HOP = (2048, 512)
ENVELOPE = 48
MOST_DB = 15.0


def stretched(voice: np.ndarray, times: float) -> np.ndarray:
    step, count = (PIECE // 2, int(len(voice) * times) // (PIECE // 2))
    held = np.pad(voice, (REACH, PIECE + 2 * REACH + step))
    made, fade = (
        np.zeros(count * step + PIECE, np.float32),
        np.hanning(PIECE + 1)[:-1].astype(np.float32),
    )
    at = 0
    for i in range(count):
        wanted = min(int(i * step / times), len(voice))
        if i:
            follows = held[REACH + at + step : REACH + at + step + step]
            near = held[wanted : wanted + step + 2 * REACH]
            alike = np.correlate(near, follows, "valid")
            power = np.convolve(near * near, np.ones(step, np.float32), "valid")
            wanted += int(np.argmax(alike / np.sqrt(power + 1e-06))) - REACH
        at = max(-REACH, wanted)
        made[i * step : i * step + PIECE] += (
            held[REACH + at : REACH + at + PIECE] * fade
        )
    return made


def resampled(voice: np.ndarray, before: int, after: int) -> np.ndarray:
    exact = np.fft.rfft(voice, before)
    exact = (
        exact[: after // 2 + 1]
        if after < before
        else np.pad(exact, (0, after // 2 - before // 2))
    )
    return (np.fft.irfft(exact, after) * after / before).astype(np.float32)


def frames(voice: np.ndarray) -> np.ndarray:
    window = np.hanning(FFT + 1)[:-1].astype(np.float32)
    padded = np.pad(voice, (FFT // 2, FFT))
    cut = np.lib.stride_tricks.sliding_window_view(padded, FFT)[::HOP]
    return np.fft.rfft(cut * window).astype(np.complex64)


def envelope(spectrum: np.ndarray) -> np.ndarray:
    logs = np.log(np.abs(spectrum) + 1e-05)
    cepstrum = np.fft.irfft(logs)
    cepstrum[:, ENVELOPE:-ENVELOPE] = 0
    return np.fft.rfft(cepstrum).real


def with_vowels_of(made: np.ndarray, voice: np.ndarray) -> np.ndarray:
    ours, true = (frames(made), frames(voice))
    most = MOST_DB / 20 * np.log(10)
    gain = np.exp(np.clip(envelope(true) - envelope(ours), -most, most))
    window = np.hanning(FFT + 1)[:-1].astype(np.float32)
    waves = np.fft.irfft(ours * gain).astype(np.float32) * window
    out, weight = (
        np.zeros(len(waves) * HOP + FFT, np.float32),
        np.zeros(len(waves) * HOP + FFT, np.float32),
    )
    for i, wave in enumerate(waves):
        out[i * HOP : i * HOP + FFT] += wave
        weight[i * HOP : i * HOP + FFT] += window * window
    return (out / np.maximum(weight, 0.001))[FFT // 2 : FFT // 2 + len(voice)]


def shifted(voice: np.ndarray, semitones: int) -> np.ndarray:
    times = 2 ** (semitones / 12)
    before = smooth_size(int(len(voice) * times) + RATE)
    after = smooth_size(int(before / times))
    made = resampled(stretched(voice, before / after), before, after)
    made = np.pad(made, (0, max(0, len(voice) - len(made))))[: len(voice)]
    made = with_vowels_of(made, voice)
    return made * np.sqrt(
        np.square(voice).mean() / max(float(np.square(made).mean()), 1e-12)
    )


def make(job: tuple[str, str, int]) -> tuple[str, int, str]:
    song, file, semitones = job
    audio, _ = sf.read(DATA / file, dtype="float32", always_2d=True)
    path = DATA / MADE / f"{song}_{semitones:+d}.flac"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        made = shifted(audio.mean(1), semitones)
        sf.write(path, np.clip(made, -1, 1), RATE, subtype="PCM_16")
    return (song, semitones, hashlib.sha256(path.read_bytes()).hexdigest())


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Shift the dry lead of every song that has only a "
            "lead by fixed intervals, in time with itself and "
            "with the vowels of the original, by code alone. The "
            "training lays such a voice beside its lead as a "
            "harmony. Writes the files outside git and their "
            "SHA-256 into intervals.json."
        )
    )
    parser.add_argument(
        "--songs", help="names, by commas; all songs with a dry lead alone if left out"
    )
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args(argv)
    songs = [
        song
        for song in json.loads(SONGS.read_text(encoding="utf-8"))
        if held_by(song) == "lead" and song.get("dry") and (not song.get("wet"))
    ]
    if args.songs:
        songs = [song for song in songs if song["song"] in args.songs.split(",")]
    jobs = [
        (song["song"], song["stems"]["dry_lead"]["file"], shift)
        for song in songs
        for shift in SHIFTS
    ]
    made: dict[str, dict] = {}
    with ProcessPoolExecutor(args.jobs) as pool:
        for name, shift, digest in pool.map(make, jobs):
            made.setdefault(name, {})[f"{shift:+d}"] = {
                "file": f"{MADE}/{name}_{shift:+d}.flac",
                "sha256": digest,
            }
    if not args.songs:
        rows = ",\n".join(
            (
                f"  {json.dumps(name)}: {json.dumps(files)}"
                for name, files in made.items()
            )
        )
        (CATALOG / "intervals.json").write_text(
            f"{{\n{rows}\n}}\n", encoding="utf-8", newline="\n"
        )
    say(f"{len(made)} songs, {len(jobs)} voices")


if __name__ == "__main__":
    main()
