# ruff: noqa: PLR2004
from __future__ import annotations

import hashlib
import io
import math
import os
import threading
import warnings
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import dataclass, field
from functools import partial
from typing import TYPE_CHECKING

import numpy as np
import soundfile as sf
import torch
from torch.nn import functional

from musetric_toolkit.stem_training.keys import best_of, pitch_classes
from musetric_toolkit.stem_training.manifest import checked_file, checked_pin
from musetric_toolkit.stem_training.noises import SOUNDS, repeated, thrown
from musetric_toolkit.stem_training.rests import parted, share
from musetric_toolkit.stem_training.song_unet import RATE, STEMS
from musetric_toolkit.stem_training.stem_loss import DEMANDS

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence
    from pathlib import Path

FULL = 32767
VOICES = STEMS[:-1]
OTHER_VOICES = ("double_harmony", "backing")
TAIL = int(3.5 * RATE)
MOMENT = RATE // 10
LONGEST = 7 * 60 * RATE
BLOCK_FADE = RATE // 20
LATE = RATE // 40
HELD_SECONDS = 4.0
LEAD_OVER_BAND_DB = -5.0
SOUNDS_DB = -45.0
LEAST_TAUGHT, MANY_TRIES, REST_FADE = (3 * RATE, 1000, round(0.02 * RATE))
TOPS_APART_HZ, TOP_SLOPE_HZ, TOP_STEP_HZ = (2000.0, 1000.0, 250.0)
TRIES = 100
LOUD = 0.001
HOLD = 3
TOGETHER = 0.0001
PLAYS = 0.001
HEADPHONES_LOW, HEADPHONES_HIGH_DB, HEADPHONES_LATE = (
    (200.0, 800.0),
    (-6.0, 10.0),
    (0.001, 0.05),
)
SLOWED, SPED, ROOM_TONE_DB = (1.5, 0.8, 3.0)
ROOM_LOW_DB, ROOM_HIGH_DB, ROOM_EVENED_DB = ((-8.0, 4.0), (-12.0, 2.0), 15.0)
OCTAVE_BANDS = (
    (60, 250),
    (250, 500),
    (500, 1000),
    (1000, 2000),
    (2000, 4000),
    (4000, 8000),
    (8000, 16000),
)
Rooms = list[tuple[str, list[tuple[float, torch.Tensor]]]]


@dataclass(frozen=True)
class Recipe:
    varispeed: float = 2.0
    voices_db: float = 4.0
    other_voices_db: tuple[float, float] = (-3.0, 1.5)
    louder: float = 0.0
    louder_db: tuple[float, float] = (-3.0, 6.0)
    tone_db: float = 4.0
    leave_out: float = 0.15
    alone: float = 0.05
    other_band: float = 0.4
    bands_by_maker: bool = False
    never_own_band: bool = False
    in_key: float = 0.0
    in_key_of: float = 0.12
    effect: float = 0.5
    reverbs: bool = True
    effect_db: tuple[float, float] = (-26.0, -4.0)
    room: float = 0.6
    room_db: float = 3.0
    effect_on_others: float = 0.5
    quiet_band: float = 0.0
    quiet_band_db: tuple[float, float] = (-60.0, -6.0)
    intervals: float = 0.0
    interval_db: tuple[float, float] = (-10.0, 0.0)
    quiet_voices: float = 0.0
    quiet_voices_db: tuple[float, float] = (-20.0, -6.0)
    placed: float = 0.0
    narrow_band: float = 0.0
    pairs: float = 0.0
    pairs_db: tuple[float, float] = (-6.0, 6.0)
    pairs_without: tuple[str, ...] = ()
    washed: float = 0.0
    washed_db: tuple[float, float] = (0.0, 10.0)
    unsung: float = 0.0
    unsung_voiced: float = 0.5
    laid: float = 0.0
    laid_voice: float = 0.5
    laid_beside: float = 0.5
    laid_db: tuple[float, float] = (-10.0, 3.0)
    laid_phrase: tuple[float, float] = (1.0, 8.0)
    laid_pause: tuple[float, float] = (0.2, 2.0)
    noise: float = 0.0
    noise_db: tuple[float, float] = (-60.0, -25.0)
    noise_events: float = 0.0
    noise_events_db: tuple[float, float] = (-40.0, -10.0)
    tuned: float = 0.0
    laid_moving: float = 0.5
    laid_through: float = 0.5
    moved_band: float = 0.0
    raised: float = 0.0
    raised_db: tuple[float, float] = (3.0, 10.0)
    raised_back: float = 0.33
    raised_edge: tuple[float, float] = (0.02, 0.5)
    near: dict[str, float] = field(
        default_factory=lambda: {"double_harmony": 0.25, "backing": 0.25}
    )
    guests: str = ""
    guest_bands: float = 0.5
    headphones: float = 0.0
    headphones_db: tuple[float, float] = (-60.0, -50.0)
    toned: float = 0.0
    toned_voices_db: tuple[float, float] = (-20.0, 10.0)
    toned_band_db: tuple[float, float] = (-10.0, 20.0)
    toned_over: tuple[float, float] = (4000.0, 10000.0)
    toned_slide: tuple[float, float] = (0.3, 1.5)
    unchanged: float = 0.0
    band_ways: dict[str, float] = field(
        default_factory=lambda: {"still": 1.0, "moving": 1.0, "wandering": 1.0}
    )
    shares: dict[str, float] = field(
        default_factory=lambda: {"both": 0.4, "one": 0.27, "lead": 0.25, "heap": 0.08}
    )
    one_file: float = 0.0
    one_file_most: float = 0.2
    soft_by_the_band: bool = True
    by_the_measured_level: bool = True
    one_top: bool = True


@dataclass
class Example:
    song: str
    stems: torch.Tensor
    weights: torch.Tensor
    notes: dict
    free: bool = False
    within: tuple[int, int] | None = None
    noise: torch.Tensor | None = None
    asks_noise: bool = True
    towards: list[tuple[int, int]] = field(default_factory=list)
    powers: dict[str, torch.Tensor] = field(default_factory=dict)
    skipped: list[tuple[int, int]] = field(default_factory=list)
    dropped: list[tuple[int, int]] = field(default_factory=list)
    held: Sequence[Sequence[int]] = ()
    held_share: float = 0.0
    loud: float | torch.Tensor = 1.0
    sung: float | None = None


def decibels(value: float) -> float:
    return 10 ** (value / 20)


def smooth_size(least: int) -> int:
    best = 2 ** math.ceil(math.log2(least))
    fives = 1
    while fives < best:
        odd = fives
        while odd < best:
            size = odd * 2 ** max(1, math.ceil(math.log2(least / odd)))
            best = min(best, size) if size >= least else best
            odd *= 3
        fives *= 5
    return best


def seconds(time: str) -> float:
    minutes, rest = time.split(":")
    return 60 * int(minutes) + float(rest)


def files_of(song: dict) -> dict[str, dict]:
    return {
        **song["stems"],
        **{f"room {i}": room for i, room in enumerate(song.get("rooms", ()))},
    }


def read_pinned(root: Path, pinned: dict) -> tuple[np.ndarray, str]:
    held = checked_file(root, pinned).read_bytes()
    audio, rate = sf.read(io.BytesIO(held), dtype="float32", always_2d=True)
    if rate != RATE or len(audio) > LONGEST:
        raise ValueError(
            f"{pinned['file']}: {rate} Hz, {len(audio) / rate:.0f} s; {RATE} Hz and at most {LONGEST // RATE} s are needed"  # noqa: E501
        )
    return (audio, hashlib.sha256(held).hexdigest())


def as_stored(audio: np.ndarray, gain_db: float = 0.0) -> torch.Tensor:
    return torch.from_numpy(
        np.clip(audio.T * decibels(gain_db) * FULL, -FULL, FULL)
        .round()
        .astype(np.int16)
    )


def read_file(
    root: Path, pinned: dict, gain_db: float = 0.0, decoded: Path | None = None
) -> torch.Tensor:
    checked_pin(pinned)
    kept = decoded and decoded / f"{pinned['sha256']}_{gain_db:g}.npy"
    if not kept or not kept.exists():
        audio, found = read_pinned(root, pinned)
        if found != pinned["sha256"]:
            raise ValueError(
                f"{pinned['file']} is not the file that was pinned; if "
                f"the change is wanted, pin the songs again"
            )
        stored = as_stored(audio, gain_db)
        if not kept:
            return stored
        draft = kept.with_suffix(f".{os.getpid()}-{threading.get_ident()}")
        with draft.open("wb") as file:
            np.save(file, stored.numpy())
        os.replace(draft, kept)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "The given NumPy array is not writable")
        return torch.from_numpy(np.load(kept, mmap_mode="r"))


def heard_band(wave: torch.Tensor, guest: dict) -> torch.Tensor:
    wave = wave[
        :,
        int(guest.get("from", 0) * RATE) : int(guest.get("to", LONGEST / RATE) * RATE),
    ]
    if "silent" not in guest:
        return wave
    return (
        (wave * (1 - share(guest["silent"], wave.shape[1], wave.device)))
        .round()
        .to(wave.dtype)
    )


def read_song(
    root: Path, song: dict, decoded: Path | None = None
) -> dict[str, torch.Tensor]:
    return {
        name: read_file(root, pinned, song.get("gain_db", 0.0), decoded)
        for name, pinned in files_of(song).items()
    }


def sounds_away(
    root: Path, song: dict, decoded: Path | None = None
) -> dict[str, torch.Tensor]:
    return {
        one["file"]: read_file(root, one, decoded=decoded)
        for stems in song.get("away", {}).values()
        for listed in stems.values()
        for one in listed
        if isinstance(one, dict)
    }


def tuned_copies(
    root: Path, song: dict, listed: dict[str, dict], decoded: Path | None = None
) -> dict[str, torch.Tensor]:
    copies = {stem: pinned for stem, pinned in listed.items() if "file" in pinned}
    for stem, pinned in copies.items():
        if pinned["of"] != song["stems"][stem]["sha256"]:
            raise ValueError(
                f"{pinned['file']} was made from another {stem} than the one in the list"  # noqa: E501
            )
    return read_song(
        root, {"stems": copies, "gain_db": song.get("gain_db", 0.0)}, decoded
    )


def own_noises(
    root: Path, song: dict, listed: dict[str, dict], decoded: Path | None = None
) -> dict[str, torch.Tensor]:
    for stem, pinned in listed.items():
        if pinned.get("of") != song["stems"][stem]["sha256"]:
            raise ValueError(
                f"{pinned['file']} was taken from another {stem} than the one in the list"  # noqa: E501
            )
    return read_song(
        root, {"stems": listed, "gain_db": song.get("gain_db", 0.0)}, decoded
    )


def beside_pinned(
    root: Path, song: dict, listed: dict[str, dict], decoded: Path | None = None
) -> dict[str, torch.Tensor]:
    for name, pinned in listed.items():
        if pinned["of"] != files_of(song)[name]["sha256"]:
            raise ValueError(
                f"{pinned['file']} was made from another {name} than the one in the list"  # noqa: E501
            )
    return {
        name: read_file(root, pinned, song.get("gain_db", 0.0), decoded)
        for name, pinned in listed.items()
    }


def moved_copies(
    root: Path,
    song: dict,
    listed: dict[str, dict],
    stem: str,
    decoded: Path | None = None,
) -> dict[str, torch.Tensor]:
    if listed and listed["of"] != song["stems"][stem]["sha256"]:
        raise ValueError(
            f"the moved copies of {song['song']} were made from another {stem} than the one in the list"  # noqa: E501
        )
    return {
        way: read_file(root, pinned, song.get("gain_db", 0.0), decoded)
        for way, pinned in listed.get("ways", {}).items()
    }


def passages_of(song: dict, listed: dict) -> dict[str, list[dict]]:
    for stem, pinned in listed.get("of", {}).items():
        if pinned != song["stems"][stem]["sha256"]:
            raise ValueError(
                f"the passages of {song['song']} were found in another {stem} than the one in the list"  # noqa: E501
            )
    return {
        name: chosen
        for name, rows in listed.get("passages", {}).items()
        if (chosen := [row for row in rows if row["other_notes"]])
    }


def held_by(song: dict) -> str:
    if "voices" in song["stems"]:
        return "heap"
    sung = [
        name
        for name in OTHER_VOICES
        if song["stems"].get(name, {}).get("sounds", 0) >= HELD_SECONDS
    ]
    return ("lead", "one", "both")[len(sung)]


def shares_by_count(songs: list[dict], recipe: Recipe) -> dict[str, float]:
    if not recipe.one_file:
        return recipe.shares
    heap = min(
        recipe.one_file * sum(held_by(song) == "heap" for song in songs),
        recipe.one_file_most,
    )
    others = sum((share for kind, share in recipe.shares.items() if kind != "heap"))
    return {
        kind: heap if kind == "heap" else share * (1 - heap) / others
        for kind, share in recipe.shares.items()
    }


def chances(songs: list[dict], shares: dict[str, float]) -> np.ndarray:
    kinds = [held_by(song) for song in songs]
    songs_of = Counter(
        ((kind, song["singer"]) for kind, song in zip(kinds, songs, strict=False))
    )
    wanted = np.array(
        [
            songs_of[kind, song["singer"]] ** (-0.5)
            for kind, song in zip(kinds, songs, strict=False)
        ]
    )
    whole = Counter()
    for kind, part in zip(kinds, wanted, strict=False):
        whole[kind] += part
    wanted = np.array(
        [
            shares[kind] * part / whole[kind]
            for kind, part in zip(kinds, wanted, strict=False)
        ]
    )
    return wanted / wanted.sum()


def chances_of_bands(songs: list[dict]) -> np.ndarray:
    makers = [song.get("band_by", song["song"]) for song in songs]
    wanted = np.array([makers.count(maker) ** (-0.5) for maker in makers])
    return wanted / max(wanted.sum(), 1e-09)


def tone(hertz: torch.Tensor, draw: np.random.Generator, depth: float) -> torch.Tensor:
    octaves = torch.log2(hertz.clamp(min=20) / 1000)
    curve = torch.zeros_like(octaves)
    for _ in range(3):
        height, centre, width = (
            draw.uniform(-depth, depth),
            draw.uniform(-4.5, 4.0),
            draw.uniform(0.8, 2.5),
        )
        curve += height * torch.exp(-(((octaves - centre) / width) ** 2))
    return 10 ** (curve.clamp(-depth, depth) / 20)


def shelf(
    hertz: torch.Tensor,
    draw: np.random.Generator,
    db: tuple[float, float],
    recipe: Recipe,
) -> tuple[torch.Tensor, list[float]]:
    height, over = (
        draw.uniform(*db),
        math.exp(draw.uniform(*map(math.log, recipe.toned_over))),
    )
    climbed = (
        torch.log2(hertz.clamp(min=20) / over) / draw.uniform(*recipe.toned_slide) + 0.5
    ).clamp(0, 1)
    return (10 ** (height * climbed / 20), [round(height, 1), round(over)])


def side_gains(
    hertz: torch.Tensor, draw: np.random.Generator
) -> tuple[torch.Tensor, str]:
    kind = ("turned", "aside", "coloured", "smeared", "late")[
        int(draw.choice(5, p=(0.4, 0.1, 0.2, 0.15, 0.15)))
    ]
    if kind in ("turned", "aside"):
        angle = (
            math.pi
            / 4
            * (
                1
                + (
                    draw.uniform(-0.8, 0.8)
                    if kind == "turned"
                    else draw.choice((-1, 1))
                )
            )
        )
        return (
            2**0.5
            * torch.tensor([[math.cos(angle)], [math.sin(angle)]], device=hertz.device),
            kind,
        )
    if kind == "late":
        turned = (
            math.pi
            * hertz
            * math.copysign(
                math.exp(draw.uniform(math.log(0.0003), math.log(0.02))),
                draw.uniform(-1, 1),
            )
        )
    else:
        octaves = torch.log2(hertz.clamp(min=20) / 1000)
        turned = draw.uniform(0.3, 1) * torch.sin(
            2 * math.pi * (octaves * draw.uniform(0.5, 3) + draw.random())
        )
    if kind == "coloured":
        return (torch.stack((1 + turned, 1 - turned)), kind)
    turned = turned * (math.pi / 2 if kind == "smeared" else 1)
    return (
        torch.polar(
            torch.ones(2, len(hertz), device=hertz.device),
            torch.stack((turned, -turned)),
        ),
        kind,
    )


def as_loud_as(wanted: torch.Tensor, wave: torch.Tensor) -> torch.Tensor:
    return (
        wave * (wanted.square().mean() / wave.square().mean().clamp(min=1e-09)).sqrt()
    )


def as_long_as(length: int, band: torch.Tensor) -> torch.Tensor:
    return band.repeat(1, -(-length // band.shape[1]))[:, :length]


def in_place_of(own: torch.Tensor, band: torch.Tensor) -> torch.Tensor:
    return as_loud_as(own, as_long_as(own.shape[1], band))


def turned(wave: torch.Tensor, semitones: int) -> torch.Tensor:
    if not semitones:
        return wave
    before = smooth_size(wave.shape[1])
    after = smooth_size(int(before / 2 ** (semitones / 12)))
    kept = min(before, after) // 2 + 1
    return torch.fft.irfft(
        torch.fft.rfft(wave, n=before)[:, :kept] * (after / before), n=after
    )[:, : int(wave.shape[1] * after / before)]


def sung_together(lead: torch.Tensor, voice: torch.Tensor) -> torch.Tensor:
    length = min(lead.shape[1], voice.shape[1])
    power = [
        wave[:, :length].square().mean(0).unfold(0, RATE, RATE).mean(1)
        for wave in (lead, voice)
    ]
    both = (power[0] > TOGETHER * power[0].max()) & (
        power[1] > TOGETHER * power[1].max()
    )
    return both.repeat_interleave(RATE)


def powers_of(stems: torch.Tensor, names: Sequence[str]) -> dict[str, torch.Tensor]:
    return {
        name: stems[STEMS.index(name)]
        .square()
        .mean(0)
        .unfold(0, MOMENT, MOMENT)
        .mean(1)
        for name in names
    }


def spans_at_rate(spans: Iterable[Sequence[float]]) -> list[tuple[int, int]]:
    return [(int(start * RATE), math.ceil(end * RATE)) for start, end in spans]


def silence(waves: Iterable[torch.Tensor], places: list[tuple[int, int]]) -> None:
    for wave in waves:
        for first, end in places:
            wave[..., first:end] = 0


def level_of(example: Example) -> torch.Tensor:
    mixture = example.stems.sum(0)
    if example.skipped:
        kept = torch.ones(mixture.shape[1], dtype=torch.bool, device=mixture.device)
        for first, end in example.skipped:
            kept[first:end] = False
        mixture = mixture[:, kept]
    return mixture.square().mean().sqrt() + 1e-06


def silence_rests(wave: torch.Tensor, rests: list[tuple[int, int]]) -> None:
    for first, end in rests:
        end = min(end, wave.shape[-1])  # noqa: PLW2901
        fade = min(REST_FADE, max(0, end - first) // 2)
        slope = torch.cos(
            torch.linspace(0, math.pi / 2, fade, device=wave.device)
        ).square()
        wave[..., first : first + fade] *= slope
        wave[..., first + fade : end - fade] = 0
        wave[..., end - fade : end] *= slope.flip(0)


def taught_in(
    dropped: list[tuple[int, int]], starts: np.ndarray, window: int
) -> np.ndarray:
    ends = np.array(starts)[:, None] + window
    edges = np.array(joined(dropped), dtype=np.int64).reshape(-1, 2)
    return window - (
        np.minimum(ends, edges[:, 1]) - np.maximum(ends - window, edges[:, 0])
    ).clip(0).sum(1)


def joined(spans: Iterable[Sequence[float]]) -> list[list[float]]:
    kept = []
    for start, end in sorted(spans):
        if kept and start <= kept[-1][1]:
            kept[-1][1] = max(kept[-1][1], end)
        else:
            kept.append([start, end])
    return kept


def one_top(tops: Iterable[float | None]) -> float | None:
    known = [top for top in tops if top]
    return min(known) if known and max(known) - min(known) >= TOPS_APART_HZ else None


def ended_at(wave: torch.Tensor, top_hz: float, whole: int) -> torch.Tensor:
    hertz = torch.fft.rfftfreq(whole, 1 / RATE, device=wave.device)
    slope = torch.cos(
        math.pi
        / 2
        * ((hertz - top_hz + TOP_STEP_HZ + TOP_SLOPE_HZ) / TOP_SLOPE_HZ).clamp(0, 1)
    ).square()
    return torch.fft.irfft(torch.fft.rfft(wave, n=whole) * slope, n=whole)[
        ..., : wave.shape[-1]
    ]


def starts_beside(skipped: list[tuple[int, int]], last: int, window: int) -> list[int]:
    return [
        start
        for start in range(0, last + 1, MOMENT)
        if all((start + window <= first or start >= end for first, end in skipped))
    ]


def level_beside(lead: torch.Tensor, voice: torch.Tensor) -> float | None:
    both = sung_together(lead, voice)
    if not both.any():
        return None
    power = [wave[:, : len(both)][:, both].square().sum() for wave in (voice, lead)]
    return float(10 * torch.log10(power[0] / power[1]))


def unit_energy(echo: torch.Tensor) -> torch.Tensor:
    return echo / echo.square().sum().sqrt()


def evened(
    spectrum: torch.Tensor, hertz: torch.Tensor, low_db: float, high_db: float
) -> torch.Tensor:
    power, at = (spectrum.abs().square().mean(0), torch.log2(hertz.clamp(min=1)))
    levels = torch.stack(
        [
            10
            * torch.log10(
                power[(hertz >= low) & (hertz < high)].mean().clamp(min=1e-20)
            )
            for low, high in OCTAVE_BANDS
        ]
    )
    wanted = torch.tensor(
        [low_db, low_db / 4, 0, 0, 0, high_db / 2, high_db], device=spectrum.device
    )
    change = (wanted - levels + levels[2:5].mean()).clamp(
        -ROOM_EVENED_DB, ROOM_EVENED_DB
    )
    centres = torch.tensor(
        [math.log2(low * high) / 2 for low, high in OCTAVE_BANDS],
        device=spectrum.device,
    )
    after = torch.searchsorted(centres, at).clamp(1, len(centres) - 1)
    part = ((at - centres[after - 1]) / (centres[after] - centres[after - 1])).clamp(
        0, 1
    )
    return spectrum * 10 ** (torch.lerp(change[after - 1], change[after], part) / 20)


def reverb(
    draw: np.random.Generator, rooms: Rooms, device: torch.device
) -> tuple[torch.Tensor, dict]:
    length, pause = (draw.uniform(0.3, 2.8), draw.uniform(0.005, 0.09))
    own, width = (
        np.random.default_rng(int(draw.integers(2**31))),
        draw.uniform(0.3, 1.0),
    )
    fitting = [
        (name, long)
        for name, places in rooms
        if (long := [place for place in places if place[0] * SLOWED >= length])
    ]
    name, places = fitting[int(own.integers(len(fitting)))]
    one, other = (
        places[int(at)] for at in own.choice(len(places), 2, replace=len(places) < 2)
    )
    sides = [(one[0], one[1][:1]), (other[0], other[1][-1:])]
    slower, sides = (
        own.uniform(SPED, 1 / SPED),
        sides if own.random() < 0.5 else sides[::-1],
    )
    tail = torch.zeros(2, TAIL, device=device)
    time, hertz = (
        torch.arange(TAIL, device=device) / RATE,
        torch.fft.rfftfreq(TAIL, 1 / RATE, device=device),
    )
    for side, (seconds, echo) in enumerate(sides):
        slowed = min(max(slower, length / seconds), SLOWED)
        wave = turned(echo.to(device), -12 * math.log2(slowed))[0, :TAIL]
        tail[side, : len(wave)] = wave / wave.square().sum().sqrt()
        tail[side] *= torch.exp(
            -math.log(1000) * time * max(0.0, 1 / length - 1 / (seconds * slowed))
        )
    spectrum = evened(
        torch.fft.rfft(tail),
        hertz,
        own.uniform(*ROOM_LOW_DB),
        own.uniform(*ROOM_HIGH_DB),
    )
    tail = torch.fft.irfft(spectrum * tone(hertz, own, ROOM_TONE_DB), n=TAIL)
    middle = tail.mean(0, keepdim=True)
    echo = functional.pad(middle + width * (tail - middle), (int(RATE * pause), 0))[
        :, :TAIL
    ]
    return (
        unit_energy(echo),
        {"seconds": round(length, 2), "pause": round(pause, 3), "room": name},
    )


def delay(draw: np.random.Generator, device: torch.device) -> tuple[torch.Tensor, dict]:
    pause, again, aside = (
        draw.uniform(0.09, 0.6),
        draw.uniform(0, 0.55),
        draw.uniform(0, 1),
    )
    dull = draw.uniform(2500, 9000)
    taps = torch.zeros(2, TAIL, device=device)
    level, count = (1.0, 1)
    while level > 0.03 and pause * count * RATE < TAIL - 1:
        side = aside if count % 2 else -aside
        at = int(RATE * pause * count)
        taps[0, at], taps[1, at] = (level * (1 + side) / 2, level * (1 - side) / 2)
        level, count = (level * again, count + 1)
    hertz = torch.fft.rfftfreq(TAIL, 1 / RATE, device=device)
    taps = torch.fft.irfft(
        torch.fft.rfft(taps) / (1 + (hertz / dull) ** 2).sqrt(), n=TAIL
    )
    return (
        unit_energy(taps),
        {"pause": round(pause, 3), "again": round(again, 2), "dull": round(dull)},
    )


def effect(
    draw: np.random.Generator, rooms: Rooms, device: torch.device, reverbs: bool = True
) -> tuple[torch.Tensor, dict]:
    kind = draw.choice(
        ["reverb", "delay", "both"], p=[0.5, 0.25, 0.25] if reverbs else [0, 1, 0]
    )
    if kind != "both":
        echo, notes = (
            reverb(draw, rooms, device) if kind == "reverb" else delay(draw, device)
        )
        return (echo, {str(kind): notes})
    room, room_notes = reverb(draw, rooms, device)
    taps, taps_notes = delay(draw, device)
    return (unit_energy(room + taps), {"reverb": room_notes, "delay": taps_notes})


def moments_of(wave: torch.Tensor) -> torch.Tensor:
    return wave.square().mean(0).unfold(0, MOMENT, MOMENT).mean(1).sqrt()


def through_headphones(
    voice: torch.Tensor,
    band: torch.Tensor,
    draw: np.random.Generator,
    db: tuple[float, float],
) -> torch.Tensor:
    length, size = (
        voice.shape[1],
        smooth_size(
            max(voice.shape[1], band.shape[1]) + int(HEADPHONES_LATE[1] * RATE)
        ),
    )
    hertz = torch.fft.rfftfreq(size, 1 / RATE, device=voice.device)
    low, high_db, late, under = (
        draw.uniform(*between)
        for between in (HEADPHONES_LOW, HEADPHONES_HIGH_DB, HEADPHONES_LATE, db)
    )
    over_a_thousand = (hertz / 1000).square()
    curve = (
        (hertz / low).square()
        / (1 + (hertz / low).square())
        * decibels(high_db) ** (over_a_thousand / (1 + over_a_thousand))
    )
    copy = torch.fft.irfft(
        torch.fft.rfft(band.mean(0), n=size)
        * torch.polar(curve, -2 * math.pi * hertz * late),
        n=size,
    )[None, :length]
    sung, heard = (moments_of(voice), moments_of(copy))
    sung, heard = (
        sung[sung > PLAYS],
        heard[
            moments_of(
                functional.pad(band, (0, max(0, length - band.shape[1])))[:, :length]
            )
            > PLAYS
        ],
    )
    if not len(sung) or not len(heard):
        return voice
    return voice + copy * sung.quantile(0.9) * decibels(
        under
    ) / heard.square().mean().sqrt().clamp(min=1e-09)


def in_blocks(
    length: int, draw: np.random.Generator, device: torch.device
) -> torch.Tensor:
    marks, at, on = ([], 0, bool(draw.random() < 0.5))
    while at < length:
        end = at + int(draw.uniform(6, 25) * RATE)
        marks.append((at, min(end, length), on))
        at, on = (end, not on)
    shown = torch.zeros(length, device=device)
    for start, end, sounds in marks:
        shown[start:end] = float(sounds)
    return functional.avg_pool1d(shown[None, None], 2 * BLOCK_FADE + 1, 1, BLOCK_FADE)[
        0, 0
    ]


def over_passages(
    length: int,
    changes: list[tuple[float, float, float]],
    edge: float,
    device: torch.device,
) -> torch.Tensor:
    time, level = (
        torch.arange(length, device=device) / RATE,
        torch.zeros(length, device=device),
    )
    for begin, end, change in changes:
        level += change * (torch.minimum(time - begin, end - time) / edge + 0.5).clamp(
            0, 1
        )
    return 10 ** (level / 20)


def where_it_sounds(wave: torch.Tensor) -> torch.Tensor:
    power = functional.avg_pool1d(
        wave.square().mean(0)[None, None], MOMENT, MOMENT, ceil_mode=True
    )
    shown = functional.max_pool1d(
        (power > power.max() * LOUD).float(), 2 * HOLD + 1, 1, HOLD
    )
    shown = -functional.max_pool1d(-shown, 2 * HOLD + 1, 1, HOLD)
    shown = functional.interpolate(
        shown, scale_factor=MOMENT, mode="linear", align_corners=False
    )
    return shown[0, 0, : wave.shape[1]]


def sounding_moments(wave: torch.Tensor) -> torch.Tensor:
    power = wave.square().mean(0).unfold(0, MOMENT, MOMENT).mean(1)
    return torch.nonzero((power > power.max() * LOUD) & (power > 0)).flatten() * MOMENT


def in_phrases(
    wave: torch.Tensor,
    length: int,
    phrase: tuple[float, float],
    pause: tuple[float, float],
    draw: np.random.Generator,
) -> torch.Tensor:
    begins = sounding_moments(wave).tolist()
    laid, at = (
        torch.zeros(1, length, device=wave.device),
        int(draw.uniform(0, pause[1]) * RATE),
    )
    if not begins:
        return laid
    rise = torch.linspace(0, 1, BLOCK_FADE, device=wave.device)
    while at < length:
        start = max(
            0,
            begins[int(draw.integers(len(begins)))]
            - int(draw.uniform(0, phrase[0]) * RATE),
        )
        size = min(
            int(draw.uniform(*phrase) * RATE), length - at, wave.shape[1] - start
        )
        if size > 2 * BLOCK_FADE:
            piece = wave[:, start : start + size].mean(0, keepdim=True)
            piece[:, :BLOCK_FADE] *= rise
            piece[:, -BLOCK_FADE:] *= rise.flip(0)
            laid[:, at : at + size] = piece
        at += max(size, 0) + int(draw.uniform(*pause) * RATE)
    return laid


def chances_among(guests: list[dict]) -> np.ndarray | None:
    if not any("chance" in guest for guest in guests):
        return None
    return np.array([guest["chance"] for guest in guests]) / sum(
        guest["chance"] for guest in guests
    )


class Examples:
    guest_chances: np.ndarray | None = None
    heavy_chances: np.ndarray | None = None

    def __init__(  # noqa: C901, PLR0913
        self,
        songs: list[dict],
        root: Path,
        recipe: Recipe,
        device: torch.device,
        jobs: int = 8,
        intervals: dict[str, dict] | None = None,
        unsung: list[dict] | None = None,
        solos: list[dict] | None = None,
        noises: dict[str, dict] | None = None,
        tuned: dict[str, dict] | None = None,
        moved: dict | None = None,
        passages: dict[str, dict] | None = None,
        decoded: Path | None = None,
        guests: list[dict] | None = None,
        noisy: dict[str, dict[str, list[str]]] | None = None,
        recorded: dict[str, list[tuple[str, torch.Tensor]]] | None = None,
        rooms: Rooms | None = None,
        heavy: list[dict] | None = None,
        still: dict[str, dict] | None = None,
        tracks: dict[str, list[dict]] | None = None,
    ) -> None:
        self.songs, self.unsung = (songs, unsung or [])
        if any("away" in song for song in songs) and any(
            (
                recipe.pairs,
                recipe.laid,
                recipe.unsung,
                recipe.intervals,
                recipe.tuned,
                recipe.raised,
            )
        ):
            raise ValueError(
                "what left a voice does not go with a second voice, a "
                "laid part, a place, or another tuning or level"
            )
        if noises and any((recipe.tuned, recipe.intervals, recipe.laid)):
            raise ValueError(
                "the copies of the voices were made with their noise in them"
            )
        if noisy is not None and any(
            (recipe.pairs, recipe.laid, recipe.unsung, recipe.intervals, recipe.raised)
        ):
            raise ValueError(
                "whose voices hold a noise is known for the songs' own voices alone"
            )
        if noises and still:
            raise ValueError(
                "the still copies of the voices were made with their noise in them"
            )
        self.noisy = [
            (
                {
                    stem
                    for stem in song["stems"]
                    if stem != "instrumental"
                    and noisy.get(song["song"], {}).get(stem, True)
                }
                if noisy is not None
                else set()
            )
            for song in songs
        ]
        self.recorded, self.rooms = (recorded, rooms)
        self.passages = [
            passages_of(song, (passages or {}).get(song["song"], {})) for song in songs
        ]
        self.recipe = recipe
        self.device = device
        with ThreadPoolExecutor(jobs) as pool:
            self.audio = list(
                pool.map(lambda song: read_song(root, song, decoded), songs)
            )
            held = {
                song["song"]: (intervals or {}).get(song["song"], {}) for song in songs
            }
            self.places = list(
                pool.map(
                    lambda place: read_file(root, place, decoded=decoded), self.unsung
                )
            )
            self.played, through, bands = (
                {},
                *((moved or {}).get(what, {}) for what in ("voices", "bands")),
            )
            for solo, wave in zip(
                solos or [],
                pool.map(
                    lambda solo: read_file(root, solo, decoded=decoded), solos or []
                ),
                strict=False,
            ):
                self.played.setdefault(solo["player"], []).append(
                    (solo["song"], solo["name"], wave)
                )
            for solo, ways in zip(
                (moved or {}).get("solos", []),
                pool.map(
                    lambda solo: {
                        way: [read_file(root, copy, decoded=decoded) for copy in copies]
                        for way, copies in solo["ways"].items()
                    },
                    (moved or {}).get("solos", []),
                ),
                strict=False,
            ):
                self.played.setdefault(solo["player"], []).append(
                    (solo["song"], solo["name"], ways)
                )
            self.through = {
                (i, stem): moved_copies(root, song, listed, stem, decoded)["still"]
                for i, song in enumerate(songs)
                for stem, listed in through.get(song["song"], {}).items()
            }
            self.moved = list(
                pool.map(
                    lambda song: moved_copies(
                        root, song, bands.get(song["song"], {}), "instrumental", decoded
                    ),
                    songs if recipe.moved_band else [],
                )
            )
            loaded = list(
                pool.map(
                    lambda files: list(
                        read_song(root, {"stems": files}, decoded).values()
                    ),
                    held.values(),
                )
            )
            self.tuned = list(
                pool.map(
                    lambda song: tuned_copies(
                        root, song, (tuned or {}).get(song["song"], {}), decoded
                    ),
                    songs,
                )
            )
            self.still = list(
                pool.map(
                    lambda song: {
                        stem: beside_pinned(root, song, row["files"], decoded)
                        for stem, row in (still or {}).get(song["song"], {}).items()
                        if "files" in row
                    },
                    songs,
                )
            )
            self.tracks = {
                song: [(row, read_file(root, row, gain, decoded)) for row in rows]
                for song, rows, gain in (
                    (
                        song["song"],
                        (tracks or {}).get(song["song"], []),
                        song.get("gain_db", 0.0),
                    )
                    for song in songs
                )
                if rows
            }
            self.guest_tops = {
                guest["name"]: guest.get("top_hz")
                for guest in [*(guests or []), *(heavy or [])]
            }
            self.guests, self.heavy = (
                list(
                    zip(
                        [guest["name"] for guest in listed],
                        pool.map(
                            lambda guest: heard_band(
                                read_file(root, guest, decoded=decoded), guest
                            ),
                            listed,
                        ),
                        strict=False,
                    )
                )
                for listed in (guests or [], heavy or [])
            )
        self.guest_chances, self.heavy_chances = (
            chances_among(guests or []),
            chances_among(heavy or []),
        )
        self.intervals = loaded
        self.own = {
            i: own_noises(root, song, noises[song["song"]], decoded)
            for i, song in enumerate(songs)
            if (noises or {}).get(song["song"])
        }
        self.away = [sounds_away(root, song, decoded) for song in songs]
        self.chances = chances(songs, shares_by_count(songs, recipe))
        self.lenders = [
            i for i, song in enumerate(songs) if "instrumental" in song["stems"]
        ]
        self.lent = chances_of_bands([songs[i] for i in self.lenders])
        if any("band_was" in song for song in songs) and (not guests):
            raise ValueError(
                "a song whose own band is not clean needs bands without a singer"
            )
        if recipe.never_own_band and len(self.lenders) < 2:
            raise ValueError("no other song has a band to lend")
        self.near_in_key = self.bands_in_key() if recipe.in_key else {}
        self.sung = {}
        for i, song in enumerate(songs):
            for name in ("dry_lead", *OTHER_VOICES):
                if song["stems"].get(name, {}).get("sounds", 0) >= HELD_SECONDS:
                    self.sung.setdefault(song["singer"], []).append((i, name))
        self.solos = [
            i
            for i, song in enumerate(songs)
            if song.get("dry")
            and held_by(song) == "lead"
            and (not set(OTHER_VOICES) & song["stems"].keys())
            and (song["song"] not in recipe.pairs_without)
        ]

    def louder_levels(
        self, index: int, audio: dict, draw: np.random.Generator
    ) -> dict[str, float]:
        if (
            not self.recipe.louder
            or "dry_lead" not in audio
            or draw.random() >= self.recipe.louder
        ):
            return {}
        names = [name for name in self.passages[index] if name in audio]
        return {
            name: draw.uniform(*self.recipe.louder_db)
            - float(np.mean([row["over_db"] for row in self.passages[index][name]]))
            for name in names
        }

    def stem(self, index: int, name: str) -> torch.Tensor:
        wave = self.audio[index][name].to(self.device, non_blocking=True).float()
        if name in self.own.get(index, ()):
            wave = (
                wave - self.own[index][name].to(self.device, non_blocking=True).float()
            )
        return wave / FULL

    def own_noise(
        self,
        index: int,
        moved: Callable[[str, torch.Tensor], torch.Tensor] = lambda name, wave: wave,
    ) -> torch.Tensor:
        waves = [
            moved(name, wave.to(self.device, non_blocking=True).float())
            for name, wave in self.own[index].items()
        ]
        length = max(wave.shape[1] for wave in waves)
        return (
            sum(functional.pad(wave, (0, length - wave.shape[1])) for wave in waves)
            / FULL
        )

    def stems(self, index: int, room: int | None = None) -> dict[str, torch.Tensor]:
        audio = {name: self.stem(index, name) for name in self.songs[index]["stems"]}
        if room is not None:
            audio["fx"] = self.stem(index, f"room {room}")
        if index in self.own:
            audio["noise"] = self.own_noise(index)
        for name in (
            ("dry_lead", *OTHER_VOICES, "voices")
            if self.recipe.headphones and "instrumental" in audio
            else ()
        ):
            draw = np.random.default_rng(
                list(
                    hashlib.sha256(
                        f"{self.songs[index]['song']} {name}".encode()
                    ).digest()
                )
            )
            if name in audio and draw.random() < self.recipe.headphones:
                audio[name] = through_headphones(
                    audio[name], audio["instrumental"], draw, self.recipe.headphones_db
                )
        return audio

    def leaving(
        self, index: int, name: str
    ) -> dict[str, tuple[list, torch.Tensor | None]]:
        leaves = {}
        for to, listed in self.songs[index].get("away", {}).get(name, {}).items():
            sounds = [
                self.away[index][one["file"]].to(self.device, non_blocking=True).float()
                / FULL
                for one in listed
                if isinstance(one, dict)
            ]
            leaves[to] = (
                [one for one in listed if isinstance(one, list)],
                sum(sounds) if sounds else None,
            )
        return leaves

    def lender(self, draw: np.random.Generator, index: int) -> int:
        while True:
            at = (
                draw.choice(len(self.lenders), p=self.lent)
                if self.recipe.bands_by_maker
                else draw.integers(len(self.lenders))
            )
            if not self.recipe.never_own_band or self.lenders[int(at)] != index:
                return self.lenders[int(at)]

    def bands_in_key(self) -> dict[str, list[list[tuple[int, int, float]]]]:

        def notes(wave: torch.Tensor) -> torch.Tensor:
            return pitch_classes(wave.to(self.device).float() / FULL, RATE)

        lent = {
            "songs": (
                torch.stack(
                    [notes(self.audio[i]["instrumental"]) for i in self.lenders]
                )
                if self.lenders
                else None
            ),
            "guests": (
                torch.stack([notes(guest) for _, guest in self.guests])
                if self.guests
                else None
            ),
        }
        own = [
            notes(
                audio["instrumental"]
                if "instrumental" in audio
                else audio.get("dry_lead", audio.get("voices"))
            )
            for audio in self.audio
        ]
        most = {
            name: max(3, round(self.recipe.in_key_of * len(bands)))
            for name, bands in lent.items()
            if bands is not None
        }
        return {
            name: [
                best_of(
                    mine,
                    lent[name],
                    [
                        at
                        for at in range(len(lent[name]))
                        if name == "guests" or self.lenders[at] != index
                    ],
                    most[name],
                )
                for index, mine in enumerate(own)
            ]
            for name in most
        }

    def in_key(
        self, among: str, index: int, draw: np.random.Generator
    ) -> tuple[int, int, float]:
        near = self.near_in_key[among][index]
        return near[int(draw.integers(len(near)))]

    def plain(  # noqa: C901, PLR0912, PLR0913, PLR0915
        self,
        index: int,
        places: np.random.Generator | None = None,
        placed: float = 0.0,
        narrow_band: float = 0.0,
        visits: np.random.Generator | None = None,
        strange_bands: float = 0.0,
        strange_softer: float = 0.0,
        heavy_bands: float = 0.0,
        heavy_softer: float = 0.0,
        echoing: np.random.Generator | None = None,
        effects: float = 0.0,
        softening: np.random.Generator | None = None,
        softer_voices: float = 0.0,
        softer_by: float = 0.0,
        stilling: np.random.Generator | None = None,
        still_voices: float = 0.0,
        noising: np.random.Generator | None = None,
    ) -> Example:
        room = 0 if self.songs[index].get("rooms") else None
        audio, away, notes, gains = (
            self.stems(index, room),
            [],
            {} if room is None else {"room": room},
            {},
        )
        for name, copies in self.still[index].items() if still_voices else ():
            if stilling.random() < still_voices:
                audio |= {
                    name if part == name else "fx": wave.to(
                        self.device, non_blocking=True
                    ).float()
                    / FULL
                    for part, wave in copies.items()
                    if part in (name, f"room {room}")
                }
                notes.setdefault("still", []).append(name)
        skipped = spans_at_rate(self.songs[index].get("skipped", ()))
        silence(audio.values(), skipped)
        lost = self.songs[index].get("band_was")
        if lost:
            audio["instrumental"] = torch.zeros(2, lost["samples"], device=self.device)
        whole = smooth_size(max(wave.shape[1] for wave in audio.values()) + TAIL)
        if (
            heavy_bands or strange_bands or (lost and visits)
        ) and "instrumental" in audio:
            drawn = visits.random()
            if lost or (
                drawn < heavy_bands + strange_bands
                and (not self.songs[index].get("only_own_band"))
            ):
                bands, among, softer = (
                    (self.heavy, self.heavy_chances, heavy_softer)
                    if drawn < heavy_bands
                    else (self.guests, self.guest_chances, strange_softer)
                )
                chosen = (
                    visits.integers(len(bands))
                    if among is None
                    else visits.choice(len(bands), p=among)
                )
                notes["band"], guest = bands[int(chosen)]
                guest = guest.to(self.device, non_blocking=True).float() / FULL
                if lost:
                    band = as_long_as(lost["samples"], guest)
                    audio["instrumental"] = band * (
                        lost["rms"]
                        * decibels(self.songs[index].get("gain_db", 0.0))
                        / band.square().mean().sqrt().clamp(min=1e-09)
                    )
                else:
                    audio["instrumental"] = in_place_of(audio["instrumental"], guest)
                if softer:
                    notes["softer_db"] = round(visits.uniform(0, softer), 2)
        top = (
            one_top(self.tops_of(index, audio, notes.get("band")))
            if self.recipe.one_top
            else None
        )
        if top:
            audio, notes["top_hz"] = (
                {
                    name: ended_at(wave, top, smooth_size(wave.shape[1] + TAIL))
                    for name, wave in audio.items()
                },
                top,
            )
        for name, rests in self.songs[index].get("silent", {}).items():
            if name in audio:
                silence_rests(audio[name], spans_at_rate(rests))
        if (
            softer_voices
            and "instrumental" in audio
            and (softening.random() < softer_voices)
        ):
            notes["softer_db"] = round(softening.uniform(0, softer_by), 2)

        def moved(name: str, parts: torch.Tensor) -> torch.Tensor:
            return (
                torch.fft.irfft(torch.fft.rfft(parts, n=whole) * gains[name], n=whole)[
                    ..., : parts.shape[-1]
                ]
                if name in gains
                else parts
            )

        if placed:
            hertz = torch.fft.rfftfreq(whole, 1 / RATE, device=self.device)
            for name in (*VOICES, "voices"):
                if name in audio and name != "fx" and (places.random() < placed):
                    gains[name], place = side_gains(hertz, places)
                    notes.setdefault("placed", {})[name] = place
            if "dry_lead" in gains:
                gains["fx"] = gains["dry_lead"]
            if index in self.own:
                audio["noise"] = self.own_noise(index, moved)
        if narrow_band and "instrumental" in audio and (places.random() < narrow_band):
            notes["band_width"] = round(places.random(), 2)
            audio["instrumental"] = torch.lerp(
                audio["instrumental"].mean(0, keepdim=True).expand(2, -1),
                audio["instrumental"],
                notes["band_width"],
            )
        if "softer_db" in notes:
            audio = {
                name: (
                    wave
                    if name == "instrumental"
                    else wave * decibels(-notes["softer_db"])
                )
                for name, wave in audio.items()
            }
        for name in self.songs[index].get("away", {}):
            leaves = self.leaving(index, name)
            audio[name], *rests = moved(name, parted(audio[name], leaves))
            away.extend(zip(leaves, rests, strict=False))
        for name in (
            gains.keys() & audio.keys() - self.songs[index].get("away", {}).keys()
        ):
            audio[name] = moved(name, audio[name])
        for to, rest in away:
            there = audio.get(to, torch.zeros_like(rest))
            length = max(there.shape[1], rest.shape[1])
            audio[to] = sum(
                functional.pad(wave, (0, length - wave.shape[1]))
                for wave in (there, rest)
            )
        wet = (
            bool(effects)
            and self.may_be_wet(index, audio)
            and (echoing.random() < effects)
        )
        if wet:
            audio |= self.echoes(audio, whole, echoing, notes)
        noise = audio.pop("noise", None)
        if noise is not None:
            length = max(wave.shape[1] for wave in (noise, *audio.values()))
            noise = functional.pad(noise, (0, length - noise.shape[1]))
            there = audio.get("instrumental", noise[:, :0])
            audio["instrumental"] = noise + functional.pad(
                there, (0, length - there.shape[1])
            )
        asks_noise = not (self.recipe.noise and noising) or not self.noisy[index] & set(
            audio
        )
        if self.recipe.noise and noising:
            audio, noise = self.with_noise(audio, noise, asks_noise, noising, notes)
        example = self.example(
            index,
            audio,
            wet,
            notes,
            noise=noise if self.recipe.noise else None,
            asks_noise=asks_noise,
        )
        example.skipped = skipped
        example.dropped = self.dropped_of(index)
        silence(
            (example.stems, *([] if example.noise is None else [example.noise])),
            skipped,
        )
        return example

    def dropped_of(self, index: int) -> list[tuple[int, int]]:
        song = self.songs[index]
        return spans_at_rate(
            [
                *song.get("dropped", ()),
                *(() if self.recipe.soft_by_the_band else song.get("soft", ())),
                *(
                    ()
                    if self.recipe.by_the_measured_level
                    else song.get("measured", ())
                ),
            ]
        )

    def without_a_window(self, window: int) -> list[str]:
        told = []
        for index, song in enumerate(self.songs):
            if dropped := self.dropped_of(index):
                last = (
                    max(wave.shape[1] for wave in self.audio[index].values()) - window
                )
                starts = np.array(
                    starts_beside(spans_at_rate(song.get("skipped", ())), last, window),
                    dtype=np.int64,
                )
                told += (
                    []
                    if (taught_in(dropped, starts, window) >= LEAST_TAUGHT).any()
                    else [song["song"]]
                )
        return told

    def tops_of(
        self, index: int, audio: dict[str, torch.Tensor], band: str | None
    ) -> list[float | None]:
        tops = self.songs[index].get("tops", {})
        return (
            [
                (
                    tops.get(name)
                    if name != "instrumental" or band is None
                    else self.guest_tops.get(band)
                )
                for name in audio
            ]
            if tops
            else []
        )

    def tracks_near(
        self, example: Example, start: int, window: int, least: float
    ) -> list[tuple[dict, torch.Tensor]]:
        first, end = (start / RATE, (start + window) / RATE)
        return [
            (row, wave)
            for row, wave in self.tracks.get(example.song, [])
            if sum(
                (
                    max(0.0, min(end, last) - max(first, begin))
                    for begin, last in row["near"]
                )
            )
            >= least
        ]

    def track_in(
        self, example: Example, wave: torch.Tensor, start: int, window: int
    ) -> torch.Tensor:
        there = (
            wave[:, start : start + window].to(self.device, non_blocking=True).float()
            / FULL
        )
        return self.as_in_band(
            example, functional.pad(there, (0, window - there.shape[1]))
        )

    def as_in_band(self, example: Example, there: torch.Tensor) -> torch.Tensor:
        if "band_width" in example.notes:
            there = torch.lerp(
                there.mean(0, keepdim=True).expand(2, -1),
                there,
                example.notes["band_width"],
            )
        return there / example.loud

    def may_be_wet(self, index: int, audio: dict[str, torch.Tensor]) -> bool:
        return (
            "dry_lead" in audio
            and "fx" not in audio
            and (not self.songs[index].get("wet", False))
        )

    def echoes(
        self,
        audio: dict[str, torch.Tensor],
        whole: int,
        draw: np.random.Generator,
        notes: dict,
    ) -> dict[str, torch.Tensor]:
        if self.recipe.reverbs and (not self.rooms):
            raise ValueError("a reverb needs recorded rooms")
        echo, notes["effect"] = effect(
            draw, self.rooms, self.device, self.recipe.reverbs
        )
        wet_db, length = (
            draw.uniform(*self.recipe.effect_db),
            max(wave.shape[1] for wave in audio.values()),
        )
        notes["effect_db"], echo = (
            round(wet_db, 1),
            torch.fft.rfft(echo, n=whole) * decibels(wet_db),
        )
        made = {
            "fx": torch.fft.irfft(
                torch.fft.rfft(audio["dry_lead"], n=whole) * echo, n=whole
            )[:, :length]
        }
        for name in OTHER_VOICES:
            if name in audio and draw.random() < self.recipe.effect_on_others:
                made[name] = torch.fft.irfft(
                    torch.fft.rfft(audio[name], n=whole) * (1 + echo), n=whole
                )[:, :length]
                notes.setdefault("effect_on", []).append(name)
        return made

    def draw(  # noqa: C901, PLR0912, PLR0915
        self, draw: np.random.Generator
    ) -> Example:
        if ((self.recipe.effect and self.recipe.reverbs) or self.recipe.washed) and (
            not self.rooms
        ):
            raise ValueError("a reverb needs recorded rooms")
        if self.recipe.noise and (not self.recorded):
            raise ValueError("noise needs recorded noise")
        recipe, index = (self.recipe, int(draw.choice(len(self.songs), p=self.chances)))
        if (
            recipe.unchanged
            and "instrumental" in self.songs[index]["stems"]
            and (deepcopy(draw).spawn(200)[-1].random() < recipe.unchanged)
        ):
            example = self.plain(index)
            example.notes["unchanged"] = True
            return example
        rooms, notes = (len(self.songs[index].get("rooms", ())), {})
        if rooms and draw.random() < recipe.room:
            notes["room"] = int(draw.integers(rooms))
        audio = self.stems(index, notes.get("room"))
        if draw.random() < recipe.other_band or "instrumental" not in audio:
            lender, turn, keying = (
                self.lender(draw, index),
                0,
                deepcopy(draw).spawn(100)[-1],
            )
            by_key = keying.random() < recipe.in_key
            if by_key:
                at, turn, fit = self.in_key("songs", index, keying)
                lender, notes["in_key"] = (self.lenders[at], [fit, turn])
            own = audio.get("instrumental")
            if own is None:
                own = audio.get("dry_lead", audio.get("voices")) * decibels(
                    -LEAD_OVER_BAND_DB
                )
            fitted = partial(in_place_of, own)
            audio["instrumental"] = fitted(
                turned(self.stem(lender, "instrumental"), turn)
            )
            notes["band"] = self.songs[lender]["song"]
        else:
            lender, fitted = (index, lambda band: band)
        left_out = {name for name in OTHER_VOICES if draw.random() < recipe.leave_out}
        if draw.random() < recipe.alone:
            left_out = set(VOICES) | {"voices"}
        audio = {name: wave for name, wave in audio.items() if name not in left_out}
        beside = np.random.default_rng(int(draw.integers(2**31)))
        if (
            self.intervals[index]
            and "dry_lead" in audio
            and (beside.random() < recipe.intervals)
        ):
            audio["double_harmony"], made_notes = self.harmony_of_intervals(
                index, audio["dry_lead"], beside
            )
            notes.update(made_notes)
        pairing = draw.spawn(1)[0]
        placing, within = (draw.spawn(1)[0], None)
        if self.unsung and placing.random() < recipe.unsung:
            audio, within, place = self.over_a_place(
                index, audio, notes.get("room"), placing
            )
            notes.update(place)
        free = (
            within is None
            and index in self.solos
            and (len(self.solos) > 1)
            and ("dry_lead" in audio)
            and (pairing.random() < recipe.pairs)
        )
        if free:
            audio["double_harmony"], paired = self.partner_of(
                index, audio["dry_lead"], pairing
            )
            notes.update(paired)
        washing = draw.spawn(1)[0]
        washed = {
            name: washing.uniform(*recipe.washed_db)
            for name in OTHER_VOICES
            if washing.random() < recipe.washed and name in audio
        }
        laying, laid_voice = (draw.spawn(1)[0], False)
        if (
            recipe.laid
            and within is None
            and (not free)
            and (laying.random() < recipe.laid)
        ):
            audio, laid_voice, laid_notes = self.with_laid(
                index, audio, notes.get("band", self.songs[index]["song"]), laying
            )
            notes["laid"] = laid_notes
        noising = draw.spawn(1)[0]
        tuning = draw.spawn(1)[0]
        for name, copy in self.tuned[index].items() if recipe.tuned else ():
            if (
                tuning.random() < recipe.tuned
                and name in audio
                and (not (name == "dry_lead" and "fx" in audio))
                and (within is None)
                and (not free)
            ):
                audio = {
                    **audio,
                    name: copy.to(self.device, non_blocking=True).float() / FULL,
                }
                notes.setdefault("tuned", []).append(name)
        moving = draw.spawn(1)[0]
        if (
            recipe.moved_band
            and within is None
            and self.moved[lender]
            and (moving.random() < recipe.moved_band)
        ):
            ways = sorted(self.moved[lender])
            weights = np.array([recipe.band_ways[way] for way in ways])
            notes["moved_band"] = str(moving.choice(ways, p=weights / weights.sum()))
            audio = {
                **audio,
                "instrumental": fitted(
                    self.moved[lender][notes["moved_band"]]
                    .to(self.device, non_blocking=True)
                    .float()
                    / FULL
                ),
            }
        raising = draw.spawn(1)[0]
        if (
            recipe.raised
            and within is None
            and (not free)
            and (not laid_voice)
            and ("dry_lead" in audio)
            and (raising.random() < recipe.raised)
        ):
            audio, raised = self.with_raised(index, audio, raising)
            notes.update(raised)
        visiting = draw.spawn(1)[0]
        if (
            recipe.guests
            and "band" in notes
            and ("instrumental" in audio)
            and (within is None)
            and (visiting.random() < recipe.guest_bands)
        ):
            chosen = int(visiting.integers(len(self.guests)))
            if by_key:
                chosen, turn, fit = self.in_key("guests", index, keying)
                notes["in_key"] = [fit, turn]
            notes["band"], guest = self.guests[chosen]
            audio = {
                **audio,
                "instrumental": fitted(
                    turned(
                        guest.to(self.device, non_blocking=True).float() / FULL, turn
                    )
                ),
            }
        length = max(wave.shape[1] for wave in audio.values())
        semitones = draw.uniform(-recipe.varispeed, recipe.varispeed)
        before = smooth_size(length + TAIL)
        after = smooth_size(int(before / 2 ** (semitones / 12)))
        speed = before / after
        kept = min(before, after) // 2 + 1
        hertz = torch.fft.rfftfreq(before, 1 / RATE, device=self.device)
        toning, toned = (draw.spawn(1)[0], {})
        louder = {} if free else self.louder_levels(index, audio, draw.spawn(1)[0])
        if louder:
            notes["louder"] = {name: round(level, 1) for name, level in louder.items()}
        if toning.random() < recipe.toned:
            sides = {
                "band": {"instrumental", "noise"} | (set() if laid_voice else {"laid"})
            }
            sides["voices"] = set(audio) - sides["band"]
            for side, db in (
                ("voices", recipe.toned_voices_db),
                ("band", recipe.toned_band_db),
            ):
                curve, about = shelf(hertz, toning, db, recipe)
                if own := sorted(sides[side] & set(audio)):
                    whole = (
                        torch.fft.rfft(
                            sum(
                                functional.pad(
                                    audio[name], (0, length - audio[name].shape[1])
                                )
                                for name in own
                            ),
                            n=before,
                        )
                        .abs()
                        .square()
                        .sum(0)
                    )
                    curve = (
                        curve
                        * (
                            whole.sum()
                            / (whole * curve.square()).sum().clamp(min=1e-09)
                        ).sqrt()
                        if whole.sum() > 0
                        else curve
                    )
                    toned.update(dict.fromkeys(own, curve))
                    notes.setdefault("toned", {})[side] = about

        def back(spectrum: torch.Tensor) -> torch.Tensor:
            return torch.fft.irfft(spectrum[..., :kept] * (after / before), n=after)

        wet = self.may_be_wet(index, audio) and draw.random() < recipe.effect
        if wet:
            echo, notes["effect"] = effect(
                draw, self.rooms, self.device, recipe.reverbs
            )
            echo, wet_db = (
                torch.fft.rfft(echo, n=before),
                draw.uniform(*recipe.effect_db),
            )
            notes["effect_db"] = round(wet_db, 1)
        if washed:
            room, notes["washed_in"] = reverb(washing, self.rooms, self.device)
            room, notes["washed"] = (
                torch.fft.rfft(room * len(room) ** 0.5, n=before),
                {name: round(db, 1) for name, db in washed.items()},
            )
        voices_db = draw.uniform(-recipe.voices_db, recipe.voices_db)
        aside, band_db = (np.random.default_rng(int(draw.integers(2**31))), 0.0)
        if aside.random() < recipe.quiet_band and "dry_lead" in audio:
            band_db = notes["band_db"] = round(aside.uniform(*recipe.quiet_band_db), 1)
        lowered = self.lowered(audio, aside.spawn(1)[0])
        if lowered:
            notes["quiet"] = {name: round(gain, 1) for name, gain in lowered.items()}
        made, away = ({}, {})
        for name, wave in audio.items():
            leaves = self.leaving(index, name)
            parts = parted(wave, leaves) if leaves else wave[None]
            is_partner = free and name == "double_harmony"
            dice, places = (
                (pairing, pairing)
                if is_partner
                else (
                    (laying, laying)
                    if name == "laid"
                    else (noising, noising) if name == "noise" else (draw, aside)
                )
            )
            gain = (
                band_db
                if name == "instrumental"
                else 0.0 if name == "laid" else voices_db
            )
            if name in OTHER_VOICES:
                gain += (
                    0.0
                    if is_partner
                    else louder.get(name, dice.uniform(*recipe.other_voices_db))
                ) + lowered.get(name, 0.0)
            if name == "fx":
                gain += draw.uniform(-recipe.room_db, recipe.room_db)
            spectrum = (
                torch.fft.rfft(parts, n=before)
                * tone(hertz, dice, recipe.tone_db)
                * decibels(gain)
                * toned.get(name, 1.0)
            )
            if (
                name not in ("instrumental", "fx", "noise")
                and places.random() < recipe.placed
            ):
                gains, place = side_gains(hertz, places)
                spectrum = spectrum * gains
                notes.setdefault("placed", {})[name] = place
            if name == "instrumental" and aside.random() < recipe.narrow_band:
                notes["band_width"] = round(aside.random(), 2)
                spectrum = torch.lerp(
                    spectrum.mean(-2, keepdim=True).expand(-1, 2, -1),
                    spectrum,
                    notes["band_width"],
                )
            if wet and name == "dry_lead":
                made["fx"], *echoes = back(spectrum * echo) * decibels(wet_db)
                away.update(
                    {
                        (name, to, "fx"): rest
                        for to, rest in zip(leaves, echoes, strict=False)
                    }
                )
            if (
                wet
                and name in OTHER_VOICES
                and (dice.random() < recipe.effect_on_others)
            ):
                spectrum = spectrum * (1 + echo * decibels(wet_db))
            if name == "laid" and laying.random() < recipe.effect:
                own, notes["laid"]["effect"] = effect(
                    laying, self.rooms, self.device, recipe.reverbs
                )
                spectrum = spectrum * (
                    1
                    + torch.fft.rfft(own, n=before)
                    * decibels(laying.uniform(*recipe.effect_db))
                )
            if name in washed:
                over = decibels(washed[name])
                spectrum = spectrum * (1 + room * over) / (1 + over**2) ** 0.5
            made[name], *rests = back(spectrum)
            away.update(
                {(name, to): rest for to, rest in zip(leaves, rests, strict=False)}
            )
        for (_, to, *_), rest in away.items():
            made[to] = made.get(to, torch.zeros_like(rest)) + rest
        noise = made.pop(
            "noise", torch.zeros_like(made["instrumental"]) if recipe.noise else None
        )
        if "laid" in made and laid_voice:
            made = {
                "voices": sum(
                    (wave for name, wave in made.items() if name != "instrumental")
                ),
                "instrumental": made["instrumental"],
            }
        elif "laid" in made:
            made["instrumental"] = made["instrumental"] + made.pop("laid")
        asks_noise = not recipe.noise or not self.noisy[index] & set(made)
        if recipe.noise and asks_noise and (noising.random() < recipe.noise):
            added, notes["noise"] = self.noise_over(made, noising)
            noise = noise + added
        if noise is not None:
            made["instrumental"] = made["instrumental"] + noise
        noise = noise if recipe.noise else None
        swap = draw.random() < 0.5
        made = {name: wave.flip(0) if swap else wave for name, wave in made.items()}
        notes.update(
            speed=round(speed, 4),
            voices_db=round(voices_db, 1),
            left_out=sorted(left_out),
        )
        return self.example(
            index,
            made,
            wet,
            notes,
            speed,
            free,
            within,
            noise if noise is None or not swap else noise.flip(0),
            asks_noise,
        )

    def with_noise(
        self,
        audio: dict[str, torch.Tensor],
        own: torch.Tensor | None,
        asks: bool,
        draw: np.random.Generator,
        notes: dict,
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        length = max(wave.shape[1] for wave in audio.values())
        audio = {
            name: functional.pad(wave, (0, length - wave.shape[1]))
            for name, wave in (
                {"instrumental": torch.zeros(2, 0, device=self.device)} | audio
            ).items()
        }
        noise = torch.zeros(2, length, device=self.device) if own is None else own
        if asks and draw.random() < self.recipe.noise:
            added, notes["noise"] = self.noise_over(audio, draw)
            audio["instrumental"], noise = (
                audio["instrumental"] + added,
                noise + added,
            )
        return (audio, noise)

    def noise_over(
        self, made: dict[str, torch.Tensor], draw: np.random.Generator
    ) -> tuple[torch.Tensor, dict]:
        voices = [
            wave
            for name, wave in made.items()
            if name != "instrumental" and wave.abs().max() > 0
        ]
        where = ("all", "voice", "band")[int(draw.integers(3))] if voices else "all"
        single = draw.random() < self.recipe.noise_events
        length = made["instrumental"].shape[1]
        noise, kind = self.recorded_over(single, length, draw)
        level = draw.uniform(
            *(self.recipe.noise_events_db if single else self.recipe.noise_db)
        )
        whole = sum(made.values()).square().mean().sqrt()
        if where != "all":
            noise = noise * where_it_sounds(
                sum(voices) if where == "voice" else made["instrumental"]
            )
        return (
            noise * whole * decibels(level),
            {"kind": kind, "where": where, "db": round(level, 1)},
        )

    def recorded_over(
        self, single: bool, length: int, draw: np.random.Generator
    ) -> tuple[torch.Tensor, str]:
        known = self.recorded["single" if single else "steady"]
        chosen = [
            known[int(at)]
            for at in draw.integers(
                len(known), size=int(draw.integers(1, SOUNDS + 1)) if single else 1
            )
        ]
        waves = [wave.to(self.device, non_blocking=True) for _, wave in chosen]
        return (
            (
                thrown(waves, length, draw, self.device)
                if single
                else repeated(waves[0], length, draw)
            ),
            chosen[0][0],
        )

    def with_raised(
        self, index: int, audio: dict[str, torch.Tensor], draw: np.random.Generator
    ) -> tuple[dict[str, torch.Tensor], dict]:
        names = [name for name in self.passages[index] if name in audio]
        if not names:
            return (audio, {})
        name = names[int(draw.integers(len(names)))]
        rows = self.passages[index][name]
        chosen = draw.random(len(rows)) < 0.5
        chosen[int(draw.integers(len(rows)))] = True
        second, back = (
            bool(draw.random() < 0.5),
            bool(draw.random() < self.recipe.raised_back),
        )
        over = draw.uniform(*self.recipe.raised_db)
        changes = [
            (
                *row["at"],
                max(0.0, over - row["over_db"]) * (1 if second != back else -1),
            )
            for row, taken in zip(rows, chosen, strict=False)
            if taken
        ]
        edge = float(np.exp(draw.uniform(*np.log(self.recipe.raised_edge))))
        moved = (name,) if second else ("dry_lead", "fx")
        length = max(wave.shape[1] for wave in audio.values())
        gains = over_passages(length, changes, edge, self.device)
        audio = {
            who: wave * gains[: wave.shape[1]] if who in moved else wave
            for who, wave in audio.items()
        }
        return (
            audio,
            {
                "raised": {
                    "what": name if second else "dry_lead",
                    "beside": name,
                    "back": back,
                    "db": round(over, 1),
                    "edge": round(edge, 3),
                    "at": [change[:2] for change in changes],
                }
            },
        )

    def with_laid(
        self,
        index: int,
        audio: dict[str, torch.Tensor],
        band: str,
        draw: np.random.Generator,
    ) -> tuple[dict[str, torch.Tensor], bool, dict]:
        voice, beside = (
            bool(draw.random() < self.recipe.laid_voice),
            bool(draw.random() < self.recipe.laid_beside),
        )
        if voice:
            singers = sorted(self.sung.keys() - {self.songs[index]["singer"]})
            of = self.sung[singers[int(draw.integers(len(singers)))]]
            song, name = of[int(draw.integers(len(of)))]
            wave, told = (self.stem(song, name), f"{self.songs[song]['song']} {name}")
            if (
                song,
                name,
            ) in self.through and draw.random() < self.recipe.laid_through:
                wave, told = (
                    self.through[song, name].to(self.device, non_blocking=True).float()
                    / FULL,
                    f"{told} still",
                )
            for start, end in self.skipped(song, None):
                wave[:, int(start * RATE) : int(end * RATE)] = 0
        else:
            others = {
                player: left
                for player, files in self.played.items()
                if (left := [file for file in files if file[0] != band])
            }
            of = others[sorted(others)[int(draw.integers(len(others)))]]
            _, told, stored = of[int(draw.integers(len(of)))]
            if isinstance(stored, dict):
                moving = sorted(stored.keys() - {"still"})
                way = (
                    moving[int(draw.integers(len(moving)))]
                    if draw.random() < self.recipe.laid_moving
                    else "still"
                )
                stored, told = (
                    stored[way][int(draw.integers(len(stored[way])))],
                    f"{told} {way}",
                )
            wave = stored.to(self.device, non_blocking=True).float() / FULL
        under = audio["instrumental"]
        laid = in_phrases(
            wave, under.shape[1], self.recipe.laid_phrase, self.recipe.laid_pause, draw
        )
        level, sounds = (draw.uniform(*self.recipe.laid_db), laid.abs() > 0)
        size = (
            (
                under.square().mean() / laid[sounds].square().mean().clamp(min=1e-09)
            ).sqrt()
            if sounds.any()
            else 0.0
        )
        kept = audio if beside else {"instrumental": under}
        return (
            {**kept, "laid": (laid * size * decibels(level)).expand(2, -1)},
            voice,
            {"of": told, "voice": voice, "beside": beside, "db": round(level, 1)},
        )

    def over_a_place(
        self,
        index: int,
        audio: dict[str, torch.Tensor],
        room: int | None,
        draw: np.random.Generator,
    ) -> tuple[dict, tuple[int, int], dict]:
        at = int(draw.integers(len(self.unsung)))
        place, whole = (
            self.unsung[at],
            self.places[at].to(self.device, non_blocking=True).float() / FULL,
        )
        start, end = (round(place[edge] * RATE) for edge in ("start", "end"))
        voices = {name: wave for name, wave in audio.items() if name != "instrumental"}
        voiced = bool(voices) and draw.random() < self.recipe.unsung_voiced
        notes = {"unsung": place["place"], "voiced": voiced, "band": place["place"]}
        if not voiced:
            return ({"instrumental": whole}, (start, end), notes)
        long = max(wave.shape[1] for wave in voices.values())
        voices = {
            name: functional.pad(wave, (0, long - wave.shape[1]))
            for name, wave in voices.items()
        }
        for first, last in self.skipped(index, room):
            for wave in voices.values():
                wave[:, int(first * RATE) : int(last * RATE)] = 0
        power = sum(voices.values()).square().mean(0).unfold(0, MOMENT, MOMENT).mean(1)
        sounds = torch.nonzero(
            (power > power.max() * 10 ** (SOUNDS_DB / 10)) & (power > 0)
        ).flatten()
        moment = (
            int(sounds[int(draw.integers(len(sounds)))]) * MOMENT if len(sounds) else 0
        )
        shift = start + int(draw.uniform(0.25, 0.75) * (end - start)) - moment
        length = whole.shape[1]
        laid = {
            name: wave.roll(shift % long, 1).repeat(1, -(-length // long))[:, :length]
            for name, wave in voices.items()
        }
        own = audio.get(
            "instrumental",
            voices.get("dry_lead", sum(voices.values())) * decibels(-LEAD_OVER_BAND_DB),
        )
        return ({**laid, "instrumental": as_loud_as(own, whole)}, (start, end), notes)

    def skipped(self, index: int, room: int | None) -> list[tuple[float, float]]:
        song = self.songs[index]
        parts = (
            *song.get("skip", ()),
            *(song["rooms"][room].get("skip", ()) if room is not None else ()),
        )
        return [(seconds(start), seconds(end)) for start, end in parts]

    def partner_of(
        self, index: int, lead: torch.Tensor, draw: np.random.Generator
    ) -> tuple[torch.Tensor, dict]:
        partner = int(draw.choice([i for i in self.solos if i != index]))
        voice = self.stem(partner, "dry_lead")
        for start, end in self.songs[partner].get("skip", ()):
            voice[:, int(seconds(start) * RATE) : int(seconds(end) * RATE)] = 0
        voice = voice.repeat(1, -(-lead.shape[1] // voice.shape[1]))
        voice = voice.roll(int(draw.integers(voice.shape[1])), 1)[:, : lead.shape[1]]
        level, wanted = (level_beside(lead, voice), draw.uniform(*self.recipe.pairs_db))
        return (
            voice * decibels(wanted - (level or 0.0)),
            {"pair": self.songs[partner]["song"], "pair_db": round(wanted, 1)},
        )

    def lowered(
        self, audio: dict[str, torch.Tensor], draw: np.random.Generator
    ) -> dict[str, float]:
        gains = {}
        for name in OTHER_VOICES:
            chosen, wanted = (
                draw.random() < self.recipe.quiet_voices,
                draw.uniform(*self.recipe.quiet_voices_db),
            )
            if chosen and name in audio and ("dry_lead" in audio):
                level = level_beside(audio["dry_lead"], audio[name])
                if level is not None and level > wanted:
                    gains[name] = wanted - level
        return gains

    def harmony_of_intervals(
        self, index: int, lead: torch.Tensor, draw: np.random.Generator
    ) -> tuple[torch.Tensor, dict]:
        voices = self.intervals[index]
        count = int(draw.integers(1, 3))
        made, wide = (torch.zeros_like(lead), draw.uniform(0, 1))
        for voice, side in zip(
            draw.permutation(len(voices))[:count],
            (wide, -wide) if draw.random() < 0.5 else (-wide, wide),
            strict=False,
        ):
            wave = (
                voices[voice].to(self.device, non_blocking=True).float().mean(0) / FULL
            )
            late = int(draw.integers(-LATE, LATE))
            wave = functional.pad(wave, (late, -late))[: lead.shape[1]]
            made += torch.stack((wave * (1 + side) ** 0.5, wave * (1 - side) ** 0.5))
        made = made * in_blocks(made.shape[1], draw, self.device)
        level = draw.uniform(*self.recipe.interval_db)
        sounds = made.square().mean(0) > 0
        size = (
            (
                lead[:, sounds].square().mean()
                / made[:, sounds].square().mean().clamp(min=1e-09)
            ).sqrt()
            if sounds.any()
            else 0.0
        )
        return (
            made * size * decibels(level),
            {"intervals": count, "interval_db": round(level, 1)},
        )

    def example(  # noqa: PLR0913
        self,
        index: int,
        audio: dict,
        wet: bool,
        notes: dict,
        speed: float = 1.0,
        free: bool = False,
        within: tuple[int, int] | None = None,
        noise: torch.Tensor | None = None,
        asks_noise: bool = True,
    ) -> Example:
        song = self.songs[index]
        length = max(wave.shape[1] for wave in audio.values())
        waves = {
            name: functional.pad(wave, (0, length - wave.shape[1]))
            for name, wave in audio.items()
        }
        if "voices" in waves:
            waves = {"dry_lead": waves["voices"], "instrumental": waves["instrumental"]}
        silent = torch.zeros(2, length, device=self.device)
        stems = torch.stack([waves.get(name, silent) for name in STEMS])
        for start, end in (
            self.skipped(index, notes.get("room")) if within is None else ()
        ):
            for part in (stems, noise):
                if part is not None:
                    part[..., int(start / speed * RATE) : int(end / speed * RATE)] = 0
        apart = wet or (
            not song.get("wet")
            and ("fx" in waves or "dry_lead" not in waves or song.get("dry", False))
        )
        asked = {"instrumental": 1.0}
        if free:
            asked.update({"lead+fx": 1.0, "harmony+backing": 1.0})
        elif "voices" not in audio:
            asked.update({"harmony": 1.0, "backing": 1.0, "harmony+backing": 0.5})
            asked.update({"lead": 1.0, "fx": 1.0} if apart else {"lead+fx": 1.0})
        weights = torch.tensor(
            [asked.get(name, 0.0) for name in DEMANDS], device=self.device
        )
        towards = [
            (int(begin / speed * RATE), int(end / speed * RATE))
            for begin, end in notes.get("raised", {}).get("at", ())
        ]
        return Example(
            song["song"],
            stems,
            weights,
            notes,
            free,
            within and (math.ceil(within[0] / speed), int(within[1] / speed)),
            noise,
            asks_noise,
            towards,
        )

    def window_start(
        self, example: Example, window: int, draw: np.random.Generator
    ) -> int:
        if example.dropped:
            return self.taught_start(example, window, draw)
        start = self.any_start(example, window, draw)
        for _ in range(TRIES if example.skipped else 0):
            if all(
                (
                    start + window <= first or start >= end
                    for first, end in example.skipped
                )
            ):
                return start
            start = self.any_start(example, window, draw)
        if example.skipped:
            starts = starts_beside(
                example.skipped, example.stems.shape[2] - window, window
            )
            if not starts:
                raise ValueError(
                    f"no window of {example.song} is free of its skipped places"
                )
            return starts[int(draw.integers(len(starts)))]
        return start

    def taught_start(
        self, example: Example, window: int, draw: np.random.Generator
    ) -> int:
        def free(start):
            return all(
                (
                    start + window <= first or start >= end
                    for first, end in example.skipped
                )
            )

        for _ in range(MANY_TRIES):
            start, moments = self.aimed_start(example, window, draw)
            taught = int(taught_in(example.dropped, [start], window)[0])
            if (
                draw.random() * window < taught
                and taught >= LEAST_TAUGHT
                and free(start)
                and self.sings_in(example, start, window, moments)
            ):
                return start
        starts = np.arange(0, example.stems.shape[2] - window + 1, MOMENT)
        taught = taught_in(example.dropped, starts, window) * np.array(
            [free(start) for start in starts], dtype=bool
        )
        taught = np.where(taught >= LEAST_TAUGHT, taught, 0)
        if not taught.any():
            raise ValueError(
                f"no window of {example.song} has {LEAST_TAUGHT / RATE:g} s that count"
            )
        return int(draw.choice(starts, p=taught / taught.sum()))

    def sings_in(
        self, example: Example, start: int, window: int, moments: torch.Tensor | None
    ) -> bool:
        if moments is None:
            return True
        places = moments.cpu().numpy() * MOMENT
        places = places[(places >= start) & (places + MOMENT <= start + window)]
        return (
            int((taught_in(example.dropped, places, MOMENT) == MOMENT).sum()) * MOMENT
            >= LEAST_TAUGHT
        )

    def any_start(
        self, example: Example, window: int, draw: np.random.Generator
    ) -> int:
        return self.aimed_start(example, window, draw)[0]

    def aimed_start(
        self, example: Example, window: int, draw: np.random.Generator
    ) -> tuple[int, torch.Tensor | None]:
        if example.within:
            first, end = example.within
            return (int(draw.integers(first, end - window + 1)), None)
        last = example.stems.shape[2] - window
        if example.towards:
            first, end = example.towards[int(draw.integers(len(example.towards)))]
            return (
                int(
                    np.clip(draw.integers(first, end) - draw.integers(window), 0, last)
                ),
                None,
            )
        pick, reached, wanted = (draw.random(), 0.0, [])
        for name, chance in self.recipe.near.items():
            if reached <= pick < reached + chance:
                wanted = [name]
            reached += chance
        if example.free:
            wanted = ["dry_lead", "double_harmony"]
        if wanted:
            powers = [
                (example.powers or powers_of(example.stems, wanted))[name]
                for name in wanted
            ]
            sounds = [
                (power > power.max() * 10 ** (SOUNDS_DB / 10)) & (power > 0)
                for power in powers
            ]
            moments = torch.nonzero(torch.stack(sounds).all(0)).flatten()
            if len(moments):
                moment = int(moments[int(draw.integers(len(moments)))]) * MOMENT
                return (int(np.clip(moment - draw.integers(window), 0, last)), moments)
        start = int(draw.integers(last + 1))
        if pick >= 1 - example.held_share and (
            kinds := [kind for kind in example.held if kind]
        ):
            aside = draw.spawn(1)[0]
            moments = kinds[int(aside.integers(len(kinds)))]
            return (
                int(
                    np.clip(
                        moments[int(aside.integers(len(moments)))] * MOMENT
                        - aside.integers(window),
                        0,
                        last,
                    )
                ),
                None,
            )
        return (start, None)
