# ruff: noqa: PLR2004
from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import musetric_toolkit.stem_sources.rounds.leak_filter as lf
from musetric_toolkit.denoise_audio import noise_floor
from musetric_toolkit.stem_sources.clean.take_noise import written
from musetric_toolkit.stem_sources.eyes.pauses import idle
from musetric_toolkit.stem_sources.locations import STEM_PROJECT
from musetric_toolkit.stem_sources.output import emit
from musetric_toolkit.stem_sources.rounds.explained_leak import BAND
from musetric_toolkit.stem_sources.rounds.leak_filter_song import same_recording
from musetric_toolkit.stem_sources.sources import headphones
from musetric_toolkit.stem_sources.sources.leaks import read

HERE = STEM_PROJECT / "tools" / "sources"
FULL_24 = 2**23


def pauses_of(path: Path) -> dict[tuple[str, str], list[tuple[float, float]]]:
    found = defaultdict(set)
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        found[row["song"], row["track"]].add(tuple(row["in"]))
    return {track: sorted(places) for track, places in found.items()}


def sources_beside(
    song: dict, voice: str, root: Path, own: np.ndarray
) -> dict[str, np.ndarray]:
    length, known = (len(own), lf.voice_of(own))
    waves = {
        headphones.BAND if name == BAND else name: lf.moved(
            read(root / stem["file"]).mean(0), 0, length
        )
        for name, stem in song["stems"].items()
        if name != voice
    }
    return {
        name: wave
        for name, wave in waves.items()
        if np.abs(wave).max() > lf.SOUNDS
        and (name == headphones.BAND or not same_recording(known, wave))
    }


@dataclass(frozen=True)
class Noise:
    taken: np.ndarray
    gains: np.ndarray
    state: str

    def step(self, voice: np.ndarray, channel: int) -> headphones.NoiseStep:
        def through(leak):
            return noise_floor.through(leak[:, None], self.gains)[:, 0].astype(
                np.float32
            )

        return headphones.NoiseStep(voice[channel] - self.taken[channel], through)


def gains_between(voice: np.ndarray, left: np.ndarray) -> np.ndarray:
    count = noise_floor.frames_of(voice.shape[1])
    gains = np.empty((count, noise_floor.BINS), np.uint16)
    for first in range(0, count, noise_floor.CHUNK):
        last = min(first + noise_floor.CHUNK, count)
        both, size = (0.0, 0.0)
        for before, after in zip(voice, left, strict=False):
            ours, theirs = (
                noise_floor.spectrum(wave.astype(np.float64), first, last)
                for wave in (before, after)
            )
            both, size = (both + (theirs * ours.conj()).real, size + np.abs(ours) ** 2)
        gains[first:last] = noise_floor.in_steps(
            np.where(
                size > noise_floor.TINY,
                np.clip(both / np.maximum(size, noise_floor.TINY), 0, 1),
                1,
            )
        )
    return gains


def noise_in(folder: Path, stem: dict, voice: np.ndarray, ending: str = "") -> Noise:
    file, beside = (folder / f"taken-noise{ending}.flac", folder / f"gains{ending}.npz")
    if (folder / "cut.json").exists():
        file = folder / "taken.flac"
        if not np.array_equal(read(folder / "as-it-was.flac"), voice):
            raise SystemExit(f"{folder}: the noise is of another recording than {stem}")
    else:
        of = json.loads((folder / "floor.json").read_text(encoding="utf-8"))["source"]
        if of != stem:
            raise SystemExit(f"{folder}: the noise is of {of}, not of {stem}")
    taken = read(file)
    if taken.shape != voice.shape:
        raise SystemExit(f"{file}: {taken.shape} of noise for {voice.shape} of voice")
    gains = (
        np.load(beside)["gains"]
        if beside.exists()
        else gains_between(voice, voice - taken)
    )
    if len(gains) != noise_floor.frames_of(voice.shape[1]):
        raise SystemExit(
            f"{beside}: {len(gains)} frames of gains for {voice.shape} of voice"
        )
    return Noise(taken, gains, hashlib.sha256(file.read_bytes()).hexdigest())


def taken_from(
    voice: np.ndarray,
    pauses: list[tuple[float, float]],
    waves: dict[str, np.ndarray],
    pool: ThreadPoolExecutor,
    noise: Noise | None = None,
) -> tuple[dict[str, np.ndarray], list[dict]]:
    same = len(voice) == 1 or np.abs(voice[0] - voice[1]).max() < 0.0001
    found = [
        headphones.headphones_of(
            voice[channel],
            pauses,
            waves,
            pool,
            noise.step(voice, channel) if noise else None,
        )
        for channel in range(1 if same else len(voice))
    ]
    both = found * len(voice) if same else found
    return (
        {
            "filter": np.stack([one.by_filter for one in both]),
            "mask": np.stack([one.by_mask for one in both]),
        },
        [one.told for one in found],
    )


def in_24_bits(wave: np.ndarray) -> np.ndarray:
    return np.round(wave.astype(np.float64) * FULL_24) / FULL_24


def left_of(voice: np.ndarray, *taken: np.ndarray) -> np.ndarray:
    left = voice.astype(np.float64) - sum(one.astype(np.float64) for one in taken)
    if not np.array_equal(left + sum(one.astype(np.float64) for one in taken), voice):
        raise SystemExit("the parts do not add up to the source")
    return left


def passages_of(folder: Path) -> dict[str, list[tuple[Path, int]]]:
    found = defaultdict(list)
    for file in sorted(folder.glob("*/place.json")):
        place = json.loads(file.read_text(encoding="utf-8"))
        if "plays" not in place:
            found[f"{place['song']}.{place['voice']}"].append(
                (file.parent, round(place["from_s"] * lf.RATE))
            )
    return dict(found)


def write_cuts(
    out: Path,
    passages: list[tuple[Path, int]],
    own: np.ndarray,
    parts: dict[str, np.ndarray],
) -> None:
    for folder, first in passages:
        heard = read(folder / "as-it-was.flac")
        cut = slice(first, first + heard.shape[1])
        if not np.array_equal(heard, own[:, cut]):
            raise SystemExit(
                f"{folder.name} is not the cut of its voice that place.json says"
            )
        for what, wave in parts.items():
            written(out / folder.name / f"trial-{what}.flac", wave[:, cut].T, lf.RATE)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Subtracts what came through the headphones, the band "
            "and the other voices, from voices all along the song, "
            "and writes what it took. With the noise step beside "
            "it, takes the leak out of what that step leaves, as "
            "loud as it still is there, and writes the voice "
            "without both. Changes no stem and silences nothing."
        )
    )
    parser.add_argument("--songs", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument(
        "--map",
        type=Path,
        required=True,
        help="map.jsonl of the pauses: where the filter and the mask learn",
    )
    which = parser.add_mutually_exclusive_group(required=True)
    which.add_argument(
        "--voices",
        nargs="+",
        help="song.voice, as track.double_harmony: writes them whole",
    )
    which.add_argument(
        "--passages",
        type=Path,
        help=(
            "folder of a round's passages: learns from their whole "
            "voices and writes only the cuts, as trial-*.flac under "
            "--out"
        ),
    )
    parser.add_argument(
        "--only", nargs="*", help="with --passages: only these voices, as song.voice"
    )
    parser.add_argument(
        "--noise",
        type=Path,
        help=(
            "folder of the noise step, song/voice/ in it: what "
            "musetric-denoise-list writes, or taken-noise.flac, "
            "floor.json and, where it has them, gains.npz"
        ),
    )
    parser.add_argument(
        "--noise-ending",
        default="",
        help=(
            "which way of the noise step: its files are named "
            "taken-noise<ending>.flac"
        ),
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    idle()
    if args.passages and args.out.resolve().is_relative_to(args.passages.resolve()):
        raise SystemExit(
            "the folders of the passages hold what is heard on the "
            "page: give another --out"
        )
    args.out.mkdir(parents=True, exist_ok=True)
    passages = passages_of(args.passages) if args.passages else {}
    songs, pauses = (
        {
            song["song"]: song
            for song in json.loads(args.songs.read_text(encoding="utf-8"))
        },
        pauses_of(args.map),
    )
    with ThreadPoolExecutor(lf.THREADS) as pool:
        for name in args.voices or [
            one for one in passages if not args.only or one in args.only
        ]:
            song, voice = name.split(".")
            begun, told_in = (
                time.monotonic(),
                args.out / f"{name}.taken-headphones.json",
            )
            if told_in.exists():
                continue
            stem = songs[song]["stems"][voice]
            own = read(args.root / stem["file"])
            noise = (
                noise_in(args.noise / song / voice, stem, own, args.noise_ending)
                if args.noise
                else None
            )
            parts, told = taken_from(
                own,
                pauses.get((song, voice), []),
                sources_beside(songs[song], voice, args.root, own.mean(0)),
                pool,
                noise,
            )
            taken = in_24_bits(sum(parts.values()))
            made = {
                "taken-headphones": taken,
                "by-mask": in_24_bits(parts["mask"]),
                "without-headphones": left_of(own, taken),
            }
            if noise:
                made["cleaned"] = left_of(own, taken, noise.taken)
            if passages:
                write_cuts(args.out, passages[name], own, made)
            else:
                for what, wave in made.items():
                    written(args.out / f"{name}.{what}.flac", wave.T, lf.RATE)
            row = {
                "song": song,
                "voice": voice,
                "noise": noise.state if noise else None,
                "channels": told,
                "took_s": round(time.monotonic() - begun),
            }
            told_in.write_text(
                json.dumps(row, indent=1) + "\n", encoding="utf-8", newline="\n"
            )
            emit(
                time.strftime("%H:%M:%S"),
                name,
                [one["way"] for one in told],
                [one.get("taps") for one in told],
                [name_ for name_, one in told[0]["sources"].items() if one["heard"]],
                row["took_s"],
                flush=True,
            )


if __name__ == "__main__":
    main()
