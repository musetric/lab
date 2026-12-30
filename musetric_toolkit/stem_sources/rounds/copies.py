from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from functools import cached_property
from itertools import combinations
from pathlib import Path

import numpy as np

from musetric_toolkit.stem_sources.output import emit
from musetric_toolkit.stem_sources.rounds import role_stems

split = role_stems.split
RATE = role_stems.RATE
BAND_HZ = (1000, 12000)
TOGETHER = 7
FLOOR_DBFS = -75
LIMIT = 12.0
STEADY = 3
LEAST = 3
GAP = 2
BLOCK = 128
AGREED = 0.3
AGREED_LEAST = 5
PLANTED_DB = (-10, -15, -20, -25, -30)
PLANTED_SECONDS = (1, 2, 5)
PLANTED_LATE = 441


@dataclass(frozen=True)
class Look:
    size: int
    window: int
    step: int
    reach: int

    @cached_property
    def chosen(self) -> np.ndarray:
        hertz = np.fft.rfftfreq(self.size, 1 / RATE)
        return (hertz >= BAND_HZ[0]) & (hertz < BAND_HZ[1])


LONG = Look(1 << 16, RATE // 2, RATE // 4, RATE // 2)
SHORT = Look(1 << 14, RATE * 3 // 20, RATE // 20, RATE * 3 // 50)


@dataclass(frozen=True)
class Flat:
    spectra: np.ndarray
    sounding: np.ndarray


def flattened(samples: np.ndarray, look: Look = LONG) -> Flat:
    count = max(0, (len(samples) - look.window) // look.step + 1)
    spectra, sounding = (
        np.zeros((count, int(look.chosen.sum())), np.complex64),
        np.zeros(count, bool),
    )
    for index in range(count):
        piece = samples[index * look.step : index * look.step + look.window]
        sounding[index] = np.mean(piece**2) > 10 ** (FLOOR_DBFS / 10)
        if sounding[index]:
            found = np.fft.rfft(piece * np.hanning(look.window), look.size)[look.chosen]
            power = np.abs(found)
            spectra[index] = found / (power + 0.001 * power.mean() + 1e-12)
    return Flat(spectra, sounding)


def summed(cross: np.ndarray) -> np.ndarray:
    total = np.cumsum(
        np.concatenate([np.zeros((1, cross.shape[1]), np.complex64), cross]), axis=0
    )
    count, half = (len(cross), TOGETHER // 2)
    places = np.arange(count)
    return (
        total[np.minimum(places + half + 1, count)]
        - total[np.maximum(places - half, 0)]
    )


def nearby(cross: np.ndarray, look: Look) -> np.ndarray:
    whole = np.zeros((len(cross), look.size // 2 + 1), np.complex64)
    whole[:, look.chosen] = cross
    found = np.abs(np.fft.irfft(whole, look.size, axis=1))
    return np.concatenate([found[:, -look.reach :], found[:, : look.reach + 1]], axis=1)


def strongest(cross: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    near = nearby(cross, LONG)
    best = near.argmax(1)
    noise = np.sqrt(np.mean(near**2, axis=1))
    return (near[np.arange(len(near)), best] / (noise + 1e-12), best - LONG.reach)


def agreements(one: Flat, other: Flat) -> tuple[np.ndarray, np.ndarray]:
    count = min(len(one.spectra), len(other.spectra))
    agreed, lags = (np.zeros(count), np.zeros(count, int))
    places = np.flatnonzero(one.sounding[:count] & other.sounding[:count])
    for start in range(0, len(places), 2 * BLOCK):
        chosen = places[start : start + 2 * BLOCK]
        near = nearby(one.spectra[chosen] * other.spectra[chosen].conj(), SHORT)
        best = near.argmax(1)
        agreed[chosen] = (
            near[np.arange(len(near)), best] * SHORT.size / (2 * SHORT.chosen.sum())
        )
        lags[chosen] = best - SHORT.reach
    return (agreed, lags)


def pieces(agreed: np.ndarray, lags: np.ndarray) -> list[dict]:
    groups: list[list[int]] = []
    for index in np.flatnonzero(agreed >= AGREED):
        if groups and index - groups[-1][-1] <= GAP:
            groups[-1].append(int(index))
        else:
            groups.append([int(index)])
    return [
        {
            "from": round(group[0] * SHORT.step / RATE, 2),
            "to": round((group[-1] * SHORT.step + SHORT.window) / RATE, 2),
            "late_samples": sorted({int(lag) for lag in lags[group]}),
            "agreed": round(float(agreed[group].max()), 2),
        }
        for group in groups
        if len(group) >= AGREED_LEAST
    ]


def matches(one: Flat, other: Flat) -> tuple[np.ndarray, np.ndarray]:
    count = min(len(one.spectra), len(other.spectra))
    both = one.sounding[:count] & other.sounding[:count]
    peaks, lags = (np.zeros(count), np.zeros(count, int))
    margin = TOGETHER
    for start in range(0, count, BLOCK):
        low, high = (max(0, start - margin), min(count, start + BLOCK + margin))
        if not both[start : start + BLOCK].any():
            continue
        cross = summed(
            one.spectra[low:high]
            * other.spectra[low:high].conj()
            * both[low:high, None]
        )
        places = start + np.flatnonzero(both[start : start + BLOCK])
        peaks[places], lags[places] = strongest(cross[places - low])
    return (peaks, lags)


def spans(peaks: np.ndarray, lags: np.ndarray) -> list[dict]:
    groups: list[list[int]] = []
    for index in np.flatnonzero(peaks >= LIMIT):
        if (
            groups
            and index - groups[-1][-1] <= GAP
            and (abs(lags[index] - lags[groups[-1][-1]]) <= STEADY)
        ):
            groups[-1].append(int(index))
        else:
            groups.append([int(index)])
    return [
        {
            "from": group[0] * LONG.step / RATE,
            "to": (group[-1] * LONG.step + LONG.window) / RATE,
            "late_samples": int(np.median(lags[group])),
            "peak": round(float(peaks[group].max()), 1),
        }
        for group in groups
        if len(group) >= LEAST
    ]


def channels(name: str, audio: np.ndarray) -> dict[str, np.ndarray]:
    if np.array_equal(audio[:, 0], audio[:, 1]):
        return {name: audio[:, 0]}
    return {f"{name} (left)": audio[:, 0], f"{name} (right)": audio[:, 1]}


def pairs_of(voices: dict[str, dict[str, Flat]]) -> list[dict]:
    found = []
    for one, other in combinations(voices, 2):
        for left, first in voices[one].items():
            for right, second in voices[other].items():
                shared = spans(*matches(second, first))
                if shared:
                    found.append({"files": [left, right], "spans": shared})
    return found


def pieces_of(audio: dict[str, np.ndarray]) -> list[dict]:
    voices, found = (
        {name: flattened(both.mean(1), SHORT) for name, both in audio.items()},
        [],
    )
    for one, other in combinations(voices, 2):
        shared = pieces(*agreements(voices[other], voices[one]))
        if shared:
            found.append({"files": [one, other], "spans": shared})
    return found


def instrument_sources(clip: dict) -> dict[str, dict]:
    tracks = [track for track in clip["tracks"] if track["role"] == "instrumental"]
    return {source["path"]: source for track in tracks for source in track["sources"]}


def in_instruments(data, clip: dict, voices: dict[str, Flat]) -> list[dict]:
    found = []
    for path, source in instrument_sources(clip).items():
        flat = flattened(data.source(clip, source).mean(1))
        for name, voice in voices.items():
            shared = spans(*matches(flat, voice))
            if shared:
                found.append({"files": [name, path], "spans": shared})
    return found


def song_report(data, clip: dict, instruments: bool) -> dict:
    audio = {
        track["name"]: data.audio(clip, track, clip["samples"])
        for track in clip["tracks"]
        if track["role"] != "instrumental"
    }
    voices = {
        name: {key: flattened(samples) for key, samples in channels(name, both).items()}
        for name, both in audio.items()
    }
    report = {
        "voices": len(audio),
        "between_voices": pairs_of(voices),
        "in_pieces": pieces_of(audio),
    }
    if instruments:
        mono = {name: flattened(both.mean(1)) for name, both in audio.items()}
        report["in_instruments"] = in_instruments(data, clip, mono)
    return report


def planted_report(data, clip: dict, one: str, other: str) -> dict:
    tracks = {track["name"]: track for track in clip["tracks"]}
    voice, file = (
        data.audio(clip, tracks[name], clip["samples"]).mean(1) for name in (one, other)
    )
    flat, short = (flattened(voice), flattened(voice, SHORT))
    power = 10 ** (
        split.active_db(split.frame_power(np.column_stack([file, file]))) / 20
    )
    loud, under = (
        np.convolve(samples**2, np.ones(RATE) / RATE)[RATE - 1 :]
        for samples in (voice, file)
    )
    loud = np.where(under > power**2 / 10, loud, 0)
    report = {}
    for seconds in PLANTED_SECONDS:
        places = loud_places(loud, seconds)
        for level in PLANTED_DB:
            mixed = file.copy()
            for place in places:
                piece = voice[place : place + seconds * RATE]
                mixed[place + PLANTED_LATE : place + PLANTED_LATE + len(piece)] += (
                    piece * power * 10 ** (level / 20) / np.sqrt(np.mean(piece**2))
                )
            seen = {
                "between_voices": spans(*matches(flattened(mixed), flat)),
                "in_pieces": pieces(*agreements(flattened(mixed, SHORT), short)),
            }
            report[f"{seconds} s at {level} dB"] = {"planted": len(places)} | {
                name: sum(is_found(found, place, seconds) for place in places)
                for name, found in seen.items()
            }
    return report


def loud_places(loud: np.ndarray, seconds: int) -> list[int]:
    places, step = ([], (seconds + 5) * RATE)
    for start in range(0, len(loud) - step, step):
        place = start + int(np.argmax(loud[start : start + 4 * RATE]))
        if loud[place] > loud.max() / 100:
            places.append(place)
    return places


def is_found(seen: list[dict], place: int, seconds: int) -> bool:
    start, end = (place / RATE, place / RATE + seconds)
    return any(
        np.min(np.abs(np.subtract(span["late_samples"], PLANTED_LATE))) <= STEADY
        and span["from"] < end
        and (span["to"] > start)
        for span in seen
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Look in the original files of a round's songs for one "
            "recording in two files: every channel of every vocal "
            "file against every other and, with --instruments, "
            "every voice against every instrument file, up to half "
            "a second apart. Two spectra are flattened so that only "
            "their phases count, and matched over 2 s: two takes of "
            "one line give a low, wide answer, one recording a "
            "sharp one at one delay. late_samples is how long the "
            "second file of a pair comes after the first, at 44.1 "
            "kHz. in_pieces looks at every 0.15 s of two voices by "
            "itself, for a recording cut or stretched in an editor. "
            "Plays nothing and changes no file of the round. What "
            "it found and what it misses is in docs/dataset.md."
        )
    )
    parser.add_argument(
        "--recipe", type=Path, required=True, help="the round's recipe.json"
    )
    parser.add_argument(
        "--round",
        type=Path,
        required=True,
        help="the round's data folder, with its files",
    )
    parser.add_argument(
        "--ffmpeg",
        required=True,
        help="ffmpeg executable; ffprobe is taken from the same folder",
    )
    parser.add_argument("--only", nargs="+", metavar="ID", help="only these songs")
    parser.add_argument(
        "--instruments",
        action="store_true",
        help=(
            "compare the voices with the instrument files too, up "
            "to two minutes a song"
        ),
    )
    parser.add_argument(
        "--plant",
        nargs=2,
        metavar=("VOICE", "FILE"),
        help=(
            "instead, put pieces of VOICE into FILE where it "
            "sounds, at known levels against its active level, and "
            "count those found"
        ),
    )
    parser.add_argument("--out", type=Path, required=True, help="the JSON to write")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data, clips = role_stems.open_round(args)
    report = {}
    for item, clip in clips.items():
        if clip["kind"] != "song" or (args.only and item not in args.only):
            continue
        report[item] = (
            planted_report(data, clip, *args.plant)
            if args.plant
            else song_report(data, clip, args.instruments)
        )
        emit(item, json.dumps(report[item]), flush=True)
        args.out.write_text(
            json.dumps(report, indent=1) + "\n", encoding="utf-8", newline="\n"
        )


if __name__ == "__main__":
    main()
