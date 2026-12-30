# ruff: noqa: PLR2004
from __future__ import annotations

import argparse
import itertools
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.ndimage import median_filter, uniform_filter1d
from scipy.signal import butter, sosfiltfilt

from musetric_toolkit.stem_sources.output import emit

RATE, WINDOW, HOP = (44100, 4096, 512)
FULL = 2**23
NOTES_HZ = (300.0, 8000.0)
REACH, SPARED = (20, 3)
MEDIAN_OF_NOISE = 0.75
CLEAR_DB, FAINT_DB = (8.0, 5.0)
SHORTEST, HOLE = (0.1, 2)
BEND, TURN = (0.012, 2)
SEGMENT, CORE = (30, 1)
TUNED, TUNED_BINS = ((-1.5, -0.5, 0.5, 1.5), 8)
CHANCE, BY_ITSELF, LEAST_DB, ON_OTHERS, ENOUGH = (95, 99.9, 2.0, 0.3, 100)
OCTAVE_BINS = (28, 56, 112, 223, 372, 744)
MORE_THAN_CHANCE, PIECE = (1.4, 20.0)
TOO_LOUD_DB, NEIGHBOURS, FEW = (15.0, 0.75, 5)
SKIRT = np.array([0.5, 1, 1, 1, 1, 1, 0.5])
NOTHING, SILENT = (1e-22, 1e-17)
GAP_FROM_HZ, GAP_SECONDS, GAP_DB, GAP_EDGE = (300.0, 0.12, 55.0, 0.01)
Stretch = tuple[float, float]
Late = tuple[float, float, float]


@dataclass
class Route:
    frames: np.ndarray
    bins: np.ndarray


def decibels(power: np.ndarray) -> np.ndarray:
    return 10 * np.log10(power + NOTHING)


def shown(sound: np.ndarray) -> np.ndarray:
    window = torch.hann_window(WINDOW, dtype=torch.float64)
    top = int(NOTES_HZ[1] * WINDOW / RATE) + REACH + 10
    heard = torch.stft(
        torch.as_tensor(sound.astype(np.float64)),
        WINDOW,
        HOP,
        window=window,
        return_complex=True,
    )
    return heard[:top].numpy().astype(np.complex64)


def eased(power: np.ndarray, frames: int) -> np.ndarray:
    return np.maximum(uniform_filter1d(power.astype(np.float64), frames, axis=1), 0)


def beside(power: np.ndarray, device: str) -> np.ndarray:
    if device == "cpu":
        foot = np.ones((2 * REACH + 1, 1), bool)
        foot[REACH - SPARED : REACH + SPARED + 1] = False
        return median_filter(power, footprint=foot, mode="nearest")
    away = [k for k in range(-REACH, REACH + 1) if abs(k) > SPARED]
    rows = torch.arange(len(power), device=device)[:, None] + torch.tensor(
        away, device=device
    )
    rows = rows.clamp(0, len(power) - 1)
    parts = [
        torch.as_tensor(power[:, at : at + 1500], device=device)[rows]
        .median(1)
        .values.cpu()
        for at in range(0, power.shape[1], 1500)
    ]
    return torch.cat(parts, 1).numpy()


def follow(over: np.ndarray, asked: np.ndarray) -> list[Route]:
    low, high = (int(hz * WINDOW / RATE) for hz in NOTES_HZ)
    middle = over[1:-1]
    marked = np.zeros_like(over, bool)
    marked[1:-1] = (middle >= over[:-2]) & (middle > over[2:]) & (middle > FAINT_DB)
    marked[:low] = marked[high:] = False
    marked[:, ~asked] = False
    alive: list[list[tuple[int, int]]] = []
    ended: list[list[tuple[int, int]]] = []
    for frame in np.flatnonzero(marked.any(0) | np.roll(marked.any(0), HOLE + 1)):
        free = set(np.flatnonzero(marked[:, frame]).tolist())
        going = []
        for line in sorted(
            alive, key=lambda q: -np.mean([over[b, f] for f, b in q[-6:]])
        ):
            last, at = line[-1]
            near = [b for b in free if abs(b - at) <= max(TURN, round(at * BEND))]
            if frame - last > HOLE + 1:
                ended.append(line)
            elif near:
                best = max(near, key=lambda b: over[b, frame] - 1.5 * abs(b - at))
                free.discard(best)
                line.append((int(frame), best))
                going.append(line)
            else:
                going.append(line)
        alive = going + [[(int(frame), b)] for b in free]
    found = []
    for line in ended + alive:
        frames, bins = (np.array(q) for q in zip(*line, strict=True))
        long = (frames[-1] - frames[0] + 1) * HOP / RATE >= SHORTEST
        if long and over[bins, frames].mean() >= CLEAR_DB:
            found += segments(frames, bins)
    return found


def segments(frames: np.ndarray, bins: np.ndarray) -> list[Route]:
    every = np.arange(frames[0], frames[-1] + 1)
    along = np.round(np.interp(every, frames, bins)).astype(int)
    parts = max(1, round(len(every) / SEGMENT))
    pieces = zip(
        np.array_split(every, parts), np.array_split(along, parts), strict=True
    )
    return [Route(f, b) for f, b in pieces]


def paths_of(
    band: np.ndarray, late: list[Late], asked: np.ndarray, device: str
) -> tuple[list[Route], np.ndarray]:
    played = np.abs(shown(np.atleast_2d(band).mean(0))) ** 2
    smooth = eased(played, 3)
    over = decibels(smooth) - decibels(np.maximum(beside(smooth, device), 1e-20))
    at = np.arange(len(asked)) * HOP / RATE
    paths, level = ([], [])
    for start, end, seconds in late:
        delay = round(seconds * RATE / HOP)
        frames = np.flatnonzero((at >= start) & (at < end) & asked) - delay
        own = np.zeros(over.shape[1], bool)
        own[frames[(frames >= 0) & (frames < len(own))]] = True
        for path in follow(over, own):
            paths.append(Route(path.frames + delay, path.bins))
            level.append(float(decibels(smooth[path.bins, path.frames].mean())))
    return (paths, np.array(level))


def tuned(path: Route, semitones: float) -> Route:
    away = np.maximum(
        path.bins * abs(2 ** (semitones / 12) - 1), TUNED_BINS * abs(semitones)
    )
    return Route(
        path.frames, path.bins + int(np.sign(semitones)) * np.round(away).astype(int)
    )


def along(
    paths: list[Route], power: np.ndarray, room: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    core = np.arange(-CORE, CORE + 1)[:, None]
    on = np.array([power[p.bins + core, p.frames].mean() for p in paths])
    off = np.array([room[p.bins, p.frames].mean() for p in paths])
    return (on, off)


def by_chance(
    paths: list[Route], power: np.ndarray, room: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    lines = np.zeros_like(power, bool)
    for p in paths:
        lines[p.bins + np.arange(-CORE, CORE + 1)[:, None], p.frames] = True
    above, pitch = ([np.zeros(0)], [np.zeros(0)])
    for semitones in TUNED:
        moved = [tuned(p, semitones) for p in paths]
        moved = [
            p
            for p in moved
            if p.bins.min() > CORE and p.bins.max() < len(power) - CORE - 1
        ]
        moved = [p for p in moved if lines[p.bins, p.frames].mean() < ON_OTHERS]
        if moved:
            on, off = along(moved, power, room)
            sounds = off > SILENT
            above.append((decibels(on) - decibels(off))[sounds])
            pitch.append(np.array([p.bins.mean() for p in moved])[sounds])
    return (np.concatenate(above), np.concatenate(pitch))


def bounds(
    pitch: np.ndarray, other: np.ndarray, others: np.ndarray, chance: float
) -> np.ndarray:
    if not len(other):
        return np.full(len(pitch), np.inf)
    least = np.full(len(pitch), max(LEAST_DB, float(np.percentile(other, chance))))
    for low, high in itertools.pairwise(OCTAVE_BINS):
        near = (others >= low) & (others < high)
        if near.sum() >= ENOUGH:
            bound = max(LEAST_DB, float(np.percentile(other[near], chance)))
            least[(pitch >= low) & (pitch < high)] = bound
    return least


def only_chance(kept: np.ndarray) -> bool:
    share = 1 - CHANCE / 100
    usual = share * len(kept)
    spread = np.sqrt(usual * (1 - share))
    return bool(kept.sum() < max(MORE_THAN_CHANCE * usual, usual + 2 * spread))


def seen(sound: np.ndarray, device: str) -> tuple[np.ndarray, np.ndarray]:
    power = np.mean(
        [np.abs(shown(channel)) ** 2 for channel in np.atleast_2d(sound)], axis=0
    )
    return (power, beside(eased(power, 3), device) / MEDIAN_OF_NOISE)


def band_lines(
    sound: np.ndarray,
    stretches: list[Stretch],
    band: np.ndarray,
    late: list[Late],
    device: str = "cpu",
) -> tuple[list[Route], dict]:
    power, room = seen(sound, device)
    at = np.arange(power.shape[1]) * HOP / RATE
    asked = np.zeros(len(at), bool)
    for start, end in stretches:
        asked |= (at >= start) & (at <= end)
    paths, level = paths_of(band, late, asked, device)
    good = [p.frames[0] >= 0 and p.frames[-1] < power.shape[1] for p in paths]
    good = [
        g and room[p.bins, p.frames].mean() > SILENT
        for p, g in zip(paths, good, strict=True)
    ]
    paths, level = ([p for p, g in zip(paths, good, strict=True) if g], level[good])
    told = dict(
        paths=len(paths), taken=0, share=0.0, sure=0, only_chance=[], seconds=0.0
    )
    if len(paths) < FEW:
        return ([], told)
    on, off = along(paths, power, room)
    above = decibels(on) - decibels(off)
    pitch = np.array([p.bins.mean() for p in paths])
    other, others = by_chance(paths, power, room)
    kept = above > bounds(pitch, other, others, CHANCE)
    sure = above > bounds(pitch, other, others, BY_ITSELF)
    own = decibels(on) - level
    for i in np.flatnonzero(kept):
        near = kept & (np.abs(np.log2(pitch / pitch[i])) < NEIGHBOURS)
        usual = np.median(own[near if near.sum() >= FEW else kept])
        kept[i] = own[i] - usual <= TOO_LOUD_DB
    told["share"] = round(float(kept.mean()), 3)
    pieces = np.array([at[p.frames[0]] // PIECE for p in paths])
    silent = [k for k in np.unique(pieces) if only_chance(kept[pieces == k])]
    kept &= sure | ~np.isin(pieces, silent)
    seconds = (
        sum((len(p.frames) for p, keep in zip(paths, kept, strict=True) if keep))
        * HOP
        / RATE
    )
    told |= dict(
        taken=int(kept.sum()), sure=int((kept & sure).sum()), seconds=round(seconds, 1)
    )
    told["only_chance"] = [float(k * PIECE) for k in silent]
    told["clear"] = [
        [
            round(float(at[p.frames[0]]), 2),
            round(float(p.bins.mean() * RATE / WINDOW)),
            round(o, 1),
        ]
        for p, o, clear in zip(paths, above.tolist(), kept & sure, strict=True)
        if clear
    ]
    return ([p for p, keep in zip(paths, kept, strict=True) if keep], told)


def out_of(sound: np.ndarray, lines: list[Route], device: str = "cpu") -> np.ndarray:
    sound = np.atleast_2d(sound)
    if not lines:
        return np.zeros_like(sound)
    power, room = seen(sound, device)
    share = np.zeros_like(power)
    for line, on, off in zip(lines, *along(lines, power, room), strict=True):
        cells = (line.bins + np.arange(-SPARED, SPARED + 1)[:, None], line.frames)
        down = 1 - np.sqrt(min(1.0, (off + NOTHING) / (on + NOTHING)))
        share[cells] = np.maximum(share[cells], down * SKIRT[:, None])
    share = uniform_filter1d(share, 5, axis=1)
    window = torch.hann_window(WINDOW, dtype=torch.float64)
    leak = []
    for channel in sound:
        spectrum = shown(channel)
        whole = torch.zeros(WINDOW // 2 + 1, spectrum.shape[1], dtype=torch.complex128)
        whole[: len(share)] = torch.as_tensor(spectrum * share)
        leak.append(
            torch.istft(whole, WINDOW, HOP, window=window, length=len(channel)).numpy()
        )
    return np.stack(leak)


def led_by_the_band(
    sound: np.ndarray,
    stretches: list[Stretch],
    band: np.ndarray,
    late: list[Late],
    device: str = "cpu",
) -> tuple[np.ndarray, dict]:
    lines, told = band_lines(sound, stretches, band, late, device)
    return (out_of(sound, lines, device), told)


def gaps(voice: np.ndarray) -> list[Stretch]:
    high = butter(4, GAP_FROM_HZ, "high", fs=RATE, output="sos")
    heard = sosfiltfilt(high, np.atleast_2d(voice).mean(0))
    block = RATE // 100
    power = (heard[: len(heard) // block * block].reshape(-1, block) ** 2).mean(1)
    if not (power > 1e-10).any():
        return []
    loud = np.percentile(power[power > 1e-10], 95)
    edges = np.flatnonzero(
        np.diff(np.r_[0, power < loud * 10 ** (-GAP_DB / 10), 0].astype(int))
    )
    found = [
        (start / 100, end / 100)
        for start, end in zip(edges[::2], edges[1::2], strict=True)
    ]
    return [(s + GAP_EDGE, e - GAP_EDGE) for s, e in found if e - s >= GAP_SECONDS]


def fetched(
    voice: np.ndarray,
    noise: np.ndarray,
    band: np.ndarray,
    late: list[Late],
    device: str = "cpu",
) -> tuple[np.ndarray, np.ndarray, dict]:
    whole = [(0.0, voice.shape[1] / RATE)]
    leak, from_noise = led_by_the_band(noise / FULL, whole, band, late, device)
    out_of_noise = np.round(leak * FULL).astype(np.int64)
    left = noise - out_of_noise
    lines, in_gaps = band_lines(
        (voice + left) / FULL, gaps(voice / FULL), band, late, device
    )
    out_of_voice = np.round(out_of(voice / FULL, lines, device) * FULL).astype(np.int64)
    out_of_noise += np.round(out_of(left / FULL, lines, device) * FULL).astype(np.int64)
    return (out_of_voice, out_of_noise, dict(noise=from_noise, gaps=in_gaps))


def layer(path: Path) -> np.ndarray:
    sound, rate = sf.read(path, always_2d=True, dtype="int32")
    if rate != RATE:
        raise ValueError(f"{path} is not at {RATE} Hz")
    return sound.T.astype(np.int64) >> 8


def by_takes(takes: list[dict]) -> list[Late]:
    takes = sorted(takes, key=lambda take: take["start"])
    borders = [(a["end"] + b["start"]) / 2 for a, b in itertools.pairwise(takes)]
    starts, ends = ([0.0, *borders], [*borders, 1000000000.0])
    return [
        (s, e, take["late"]) for s, e, take in zip(starts, ends, takes, strict=True)
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("layers", type=Path)
    parser.add_argument("band", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--late", type=float)
    parser.add_argument("--device", default="cpu")
    asked = parser.parse_args()
    names = ("as-it-was", "voice", "noise", "headphones")
    was, voice, noise, headphones = (
        layer(asked.layers / f"{name}.flac") for name in names
    )
    if not np.array_equal(was, voice + noise + headphones):
        raise ValueError(f"the layers of {asked.layers} do not add up")
    if asked.late is None:
        late = by_takes(
            json.loads((asked.layers / "told.json").read_text("utf-8"))[0]["takes"]
        )
    else:
        late = [(0.0, 1000000000.0, asked.late / 1000)]
    band = np.zeros_like(was, np.float32)
    played = layer(asked.band)[:, : was.shape[1]] / FULL
    band[:, : played.shape[1]] = played.mean(0)
    from_voice, from_noise, told = fetched(voice, noise, band, late, asked.device)
    sounds = (
        was,
        voice - from_voice,
        noise - from_noise,
        headphones + from_voice + from_noise,
    )
    asked.out.mkdir(parents=True, exist_ok=True)
    for name, sound in zip(names, sounds, strict=True):
        if np.abs(sound).max() >= FULL:
            raise ValueError(f"{name} does not fit into 24 bits")
        kept = (sound << 8).astype(np.int32).T
        sf.write(asked.out / f"{name}.flac", kept, RATE, subtype="PCM_24")
    (asked.out / "notes.json").write_text(json.dumps(told), encoding="utf-8")
    emit(json.dumps(told))


if __name__ == "__main__":
    main()
