# ruff: noqa: PLR2004
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import torch
from torch.nn import functional

import musetric_toolkit.denoise_audio.noise_floor as nf
from musetric_toolkit.stem_sources.clean.sounds import end_to_end
from musetric_toolkit.stem_sources.clean.stems_apart import (
    EDGE,
    chosen,
    loud_power,
    one_of,
    power_of_moments,
)
from musetric_toolkit.stem_sources.locations import (
    STEM_ASSETS,
    STEM_AUDIO,
    STEM_PROJECT,
)
from musetric_toolkit.stem_training.examples import (
    FULL,
    decibels,
    in_blocks,
    read_file,
    side_gains,
    smooth_size,
    through_headphones,
    tone,
    turned,
)
from musetric_toolkit.stem_training.never_noise import refuse_never
from musetric_toolkit.stem_training.song_unet import BINS, RATE

if TYPE_CHECKING:
    from pathlib import Path

ROOT = STEM_PROJECT
DATA = STEM_AUDIO
ASSETS = STEM_ASSETS
LISTS = DATA / "round-36" / "noises"
HUM, ONE_LINE = ("hum", "hum, one line of ")
VOICE, BAND, SOLO, MIX, BREATH, LOW_END = (
    "voice",
    "band",
    "solo",
    "mix",
    "breath",
    "low end",
)
COUNTED_FROM_HZ, MOST_WHOLE_DB = (150.0, -8.0)
CLEAN_OWN_DB, MOST_OF_ONE_SONG = (-65.0, 0.25)
COLLECTIONS, LOOKED_AT = (
    DATA / "first-training" / "cleaner" / "bank",
    ROOT / "tools" / "clean" / "collections_looked_at.json",
)
EVENED_FROM_HZ, EVENED_DB = (200.0, 6.0)
MOST_LAID, LEAST_WHOLE = (8.0, 0.4)
FFT, HOP = (4096, 1024)
FLOOR_BANDS = 24
AS_LOUD_AS_A_SONG = 0.1
GATE_STEP = 441
LOW_CORNER_HZ, LOWS_RISE_DB = ((60.0, 140.0), (0.0, 22.0))
NO_LOW_END_DB, WHOLE_LOW_END_DB = (-18.0, -12.0)
DUCKS_OVER_DB, DUCKS_WIDE_DB, DUCKS_BACK_S = ((-35.0, -12.0), (4.0, 15.0), (0.1, 1.0))
PRESS_STEP, PRESS_TAKES_S, PRESS_BACK_S, PRESS_RATIO = (
    16,
    (0.0005, 0.01),
    (0.02, 0.2),
    (3.0, 10.0),
)
LINES_FROM_HZ, LINE_HALF_HZ, LINE_PARTIALS, SLOWED_AT_MOST, PASSING_FADE_S = (
    140.0,
    6.0,
    (1, 3, 5),
    4.0,
    (0.01, 0.4),
)
HELD_FFT, HELD_STEP, HELD_HZ, HELD_S = (8192, 2048, (60.0, 2000.0), 0.7)
HELD_BINS, HELD_SHARE, HELD_UNDER_DB, HELD_LOUD, HELD_SLOWED = (
    1,
    0.02,
    20.0,
    0.0001,
    8.0,
)
STROKE_STEP, STROKE_RISES, STROKE_S, STROKE_LOW_HZ = (
    220,
    4.0,
    (0.03, 0.25),
    (150.0, 900.0),
)
BEATS_A_MINUTE, IN_A_BAR, SOFTER_DB, STROKE_WANDERS_DB = (
    (55.0, 220.0),
    (1, 2, 3, 4),
    (0.0, 8.0),
    1.0,
)
FOLLOWS_SLOPE, FOLLOWS_DEPTH_DB, FOLLOWS_S = ((0.2, 0.9), (4.0, 20.0), (0.03, 0.4))


@dataclass(frozen=True)
class NoiseRecipe:
    seconds: tuple[float, float] = (12.0, 60.0)
    under: dict[str, float] = field(
        default_factory=lambda: {VOICE: 1.0, BAND: 1.0, MIX: 1.0}
    )
    solo: float = 0.5
    held: float = 0.5
    one_song: float = 0.15
    band_db: tuple[float, float] = (-12.0, 8.0)
    second: float = 0.3
    second_db: tuple[float, float] = (-25.0, 0.0)
    rested: float = 0.4
    quiet: float = 0.5
    quiet_db: tuple[float, float] = (-60.0, -20.0)
    behind: float = 0.25
    behind_db: tuple[float, float] = (-60.0, -25.0)
    beaten: float = 0.0
    beaten_db: tuple[float, float] = (-62.0, -34.0)
    varispeed: float = 3.0
    noise: float = 0.92
    noise_db: tuple[float, float] = (-60.0, -20.0)
    hum_db: tuple[float, float] | None = None
    noise_varispeed: float = 6.0
    noise_tone_db: float = 9.0
    two: float = 0.35
    apart: float = 0.4
    moving: float = 0.3
    broken: float = 0.12
    passing: float = 0.0
    passing_s: tuple[float, float] = (1.0, 10.0)
    one_line: float = 0.0
    one_line_hz: tuple[float, float] = (45.0, 500.0)
    lines_in_voices_only: bool = False
    held_notes: float = 0.0
    held_long: float = 0.0
    held_long_s: tuple[float, float] = (3.0, 8.0)
    held_long_hz: tuple[float, float] = (45.0, 200.0)
    held_long_db: tuple[float, float] = (-45.0, -8.0)
    gated: float = 0.0
    gate_rests: tuple[float, float] = (0.25, 1.5)
    floor: dict[str, float] = field(
        default_factory=lambda: {VOICE: 0.6, BAND: 0.4, MIX: 0.15}
    )
    floor_off_db: float = 1.2
    measured: float = 0.0
    breathed: float = 0.0
    breath_db: tuple[float, float] = (-45.0, -15.0)
    long_breaths: float = 0.0
    long_breath_db: tuple[float, float] = (-55.0, -45.0)
    long_breath_s: tuple[float, float] = (1.0, 3.0)
    under_breath_db: tuple[float, float] = (3.0, 20.0)
    roomed: float = 0.0
    echo_db: tuple[float, float] = (-24.0, 3.0)
    low_end: float = 0.0
    low_end_db: tuple[float, float] = (-50.0, -20.0)
    ducked: float = 0.0
    duck_db: tuple[float, float] = (3.0, 20.0)
    follows: float = 0.0
    compressed: float = 0.0
    work_db: tuple[float, float] = (3.0, 15.0)
    together: float = 0.8
    lows: float = 0.0
    pressed: float = 0.15
    toned: float = 0.3
    dull: float = 0.25
    mono: float = 0.35
    level_db: float = 6.0


@dataclass
class Laid:
    clean: torch.Tensor
    noise: torch.Tensor
    floor: torch.Tensor | None
    known: torch.Tensor
    notes: dict


def listed(path: Path, half: str) -> list[dict]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    rows = (
        rows
        if isinstance(rows, list)
        else next(value for value in rows.values() if isinstance(value, list))
    )
    return [row for row in rows if row["half"] == half]


def collected(
    half: str, looked_at: Path = LOOKED_AT, folder: Path = COLLECTIONS
) -> list[dict]:
    return [
        {
            "kind": VOICE,
            "song": row["singer"],
            "track": row["name"],
            "file": str(folder / f"{row['name']}.npy"),
            "half": half,
            "own_db": row["own_db"],
            "why": row["why"],
        }
        for row in json.loads(looked_at.read_text(encoding="utf-8"))
        if row["half"] == half and row["clean"]
    ]


def surely_clean(rows: list[dict]) -> list[dict]:
    for row in rows:
        named = f"{row.get('song')} {row.get('track')}"
        if not row.get("why"):
            raise SystemExit(
                f"{named} may not be learned from: nobody says why it is clean"
            )
        if not row.get("seen_under"):
            raise SystemExit(
                f"{named} may not be learned from: nobody looked at what lies under it while it sounds"  # noqa: E501
            )
        own = row.get("own_db")
        if own is not None and own > CLEAN_OWN_DB:
            raise SystemExit(
                f"{named} may not be learned from: its own noise lies at {own} dB, asked are {CLEAN_OWN_DB}"  # noqa: E501
            )
    return rows


def capped(shares: dict[str, float], song_of: dict[str, str]) -> dict[str, float]:
    total, by_song = (sum(shares.values()), {})
    for name, share in shares.items():
        by_song[song_of[name]] = by_song.get(song_of[name], 0.0) + share
    most = MOST_OF_ONE_SONG / (1 - MOST_OF_ONE_SONG)
    return (
        {
            name: share
            * min(1.0, most * (total - by_song[song_of[name]]) / by_song[song_of[name]])
            for name, share in shares.items()
        }
        if len(by_song) > 1 / MOST_OF_ONE_SONG
        else shares
    )


def stored(row: dict, decoded: Path, root: Path) -> torch.Tensor:
    if row["file"].endswith(".npy"):
        return torch.from_numpy(np.load(row["file"]))
    name = row["file"]
    home = ASSETS if name.startswith("assets/") else root
    name = name.removeprefix("assets/")
    digest = row.get("sha256") or hashlib.sha256((home / name).read_bytes()).hexdigest()
    return read_file(home, {"file": name, "sha256": digest}, 0.0, decoded)


def measured_floor(mixed: np.ndarray, sings: bool) -> tuple[np.ndarray, np.ndarray]:
    floor, known = nf.floor_of(
        mixed.astype(np.float64) * AS_LOUD_AS_A_SONG, RATE, sings
    )
    return (floor * (nf.SIZE / 2 / AS_LOUD_AS_A_SONG**2), known.astype(np.float32))


def from_hertz(wave: torch.Tensor, lowest: float) -> torch.Tensor:
    size = smooth_size(wave.shape[1])
    hertz = torch.fft.rfftfreq(size, 1 / RATE, device=wave.device)
    return torch.fft.irfft(
        torch.fft.rfft(wave, n=size)
        * ((hertz - 0.8 * lowest) / (0.2 * lowest)).clamp(0, 1),
        n=size,
    )[:, : wave.shape[1]]


class CleanSounds:

    def __init__(self, rows: list[dict], decoded: Path, root: Path = DATA) -> None:
        rows = surely_clean(rows)
        self.waves, self.by_kind, self.songs = (
            {},
            {VOICE: {}, BAND: {}, SOLO: {}, MIX: {}, BREATH: {}, LOW_END: {}},
            {},
        )
        for row in rows:
            self.waves[row["file"]] = stored(row, decoded, root)
            self.by_kind[row["kind"]].setdefault(row["song"], []).append(row)
            if row["kind"] in (VOICE, BAND):
                self.songs.setdefault(row["song"], {}).setdefault(
                    row["kind"], []
                ).append(row)
        self.whole = sorted(
            (song for song, kinds in self.songs.items() if len(kinds) == 2)
        )

    def cut(
        self, row: dict, start: int, length: int, device: torch.device
    ) -> torch.Tensor:
        whole = self.waves[row["file"]]
        wave = whole[:, max(0, start) : start + length].to(device).float() / FULL
        wave = functional.pad(
            wave, (max(0, -start), length - wave.shape[1] - max(0, -start))
        )
        for index, (first, last) in enumerate(row.get("sounds") or ()):
            if index == 0:
                kept = torch.zeros(length, device=device)
            kept[
                max(0, int(first * RATE) - start) : max(0, int(last * RATE) - start)
            ] = 1
            if index == len(row["sounds"]) - 1:
                wave = (
                    wave
                    * functional.avg_pool1d(
                        kept[None, None], 2 * EDGE + 1, 1, EDGE, count_include_pad=False
                    )[0]
                )
        return wave.expand(2, -1)

    def length(self, row: dict) -> int:
        return self.waves[row["file"]].shape[1]


class PureNoises:

    def __init__(self, rows: list[dict], decoded: Path, root: Path = DATA) -> None:
        refuse_never(rows)
        self.tracks: dict[str, list[torch.Tensor]] = {}
        for row in rows:
            piece = (
                stored(row, decoded, root)[
                    :, round(row["from"] * RATE) : round(row["to"] * RATE)
                ].float()
                / FULL
            )
            if piece.shape[1] >= 0.1 * RATE:
                self.tracks.setdefault(f"{row['song']} {row['track']}", []).append(
                    piece
                )
        for name, pieces in self.tracks.items():
            sides = max(len(piece) for piece in pieces)
            levels = torch.stack(
                [
                    from_hertz(piece, EVENED_FROM_HZ)
                    .square()
                    .mean()
                    .sqrt()
                    .clamp(min=1e-09)
                    for piece in pieces
                ]
            )
            even = (levels.median() / levels).clamp(
                10 ** (-EVENED_DB / 20), 10 ** (EVENED_DB / 20)
            )
            self.tracks[name] = [
                piece.expand(sides, -1) * gain
                for piece, gain in zip(pieces, even, strict=False)
            ]
        self.seconds = {
            name: sum(piece.shape[1] for piece in pieces) / RATE
            for name, pieces in self.tracks.items()
        }
        self.tracks = {
            name: pieces
            for name, pieces in self.tracks.items()
            if self.seconds[name] >= LEAST_WHOLE
        }
        self.share = capped(
            {name: self.seconds[name] ** 0.5 for name in self.tracks},
            {name: name.split(" ")[0] for name in self.tracks},
        )


class NoiseLaid:

    def __init__(
        self,
        clean: CleanSounds,
        noises: PureNoises,
        recipe: NoiseRecipe,
        device: torch.device,
        rooms: list[torch.Tensor] | None = None,
    ) -> None:
        self.clean, self.noises, self.recipe, self.device, self.rooms = (
            clean,
            noises,
            recipe,
            device,
            rooms or [],
        )
        self.breaths = [
            row for rows in clean.by_kind.get(BREATH, {}).values() for row in rows
        ]
        self.low_ends = [
            row for rows in clean.by_kind.get(LOW_END, {}).values() for row in rows
        ]
        solos = (
            [row for rows in clean.by_kind.get(SOLO, {}).values() for row in rows]
            if recipe.held_notes
            else []
        )
        self.steady = [(row, notes) for row in solos if (notes := self.held_in(row))]
        self.slowed = [
            (row, notes) for row, held in self.steady if (notes := self.long_in(held))
        ]
        self.played = [
            row
            for kind in (SOLO, BAND)
            for rows in clean.by_kind.get(kind, {}).values()
            for row in rows
        ]
        self.quiet = [
            row
            for kind in (SOLO, BAND, BREATH)
            for rows in clean.by_kind.get(kind, {}).values()
            for row in rows
        ]

    def stroke(self, draw: np.random.Generator) -> torch.Tensor | None:
        row = one_of(draw, self.played)
        size = min(4 * RATE, self.clean.length(row))
        sound = self.clean.cut(row, self.start(row, size, draw), size, self.device)
        power = sound.square().mean(0).unfold(0, STROKE_STEP, STROKE_STEP).mean(1)
        before = functional.avg_pool1d(
            functional.pad(power, (6, 0))[None, None, :-1], 6, 1
        )[0, 0]
        rises = (
            power / (before + 0.001 * power.max() + 1e-12) * (power > 0.1 * power.max())
        )
        rises[:6] = 0
        if not float(rises.max()) > STROKE_RISES:
            return None
        first = max(0, (int(rises.argmax()) - 1) * STROKE_STEP)
        piece = from_hertz(
            sound[
                :, first : first + int(np.exp(draw.uniform(*np.log(STROKE_S))) * RATE)
            ],
            draw.uniform(*STROKE_LOW_HZ),
        )
        rise, fall = (min(88, piece.shape[1]), piece.shape[1] // 2)
        piece[:, :rise] *= torch.linspace(0, 1, rise, device=self.device)
        piece[:, piece.shape[1] - fall :] *= torch.linspace(
            1, 0, fall, device=self.device
        )
        loudest = (
            piece.square()
            .mean(0)
            .unfold(0, STROKE_STEP, STROKE_STEP)
            .mean(1)
            .max()
            .sqrt()
        )
        return piece / loudest if float(loudest) > 1e-06 else None

    def beat(self, length: int, draw: np.random.Generator) -> torch.Tensor:
        out, period = (
            torch.zeros(2, length, device=self.device),
            60 / draw.uniform(*BEATS_A_MINUTE),
        )
        strokes = [
            stroke for _ in range(8) if (stroke := self.stroke(draw)) is not None
        ][:2]
        if not strokes:
            return out
        at = (
            (draw.uniform(0, period) + period * np.arange(length / RATE / period + 1))
            * RATE
        ).astype(np.int64)
        bar, softer = (one_of(draw, IN_A_BAR), draw.uniform(*SOFTER_DB))
        for turn, stroke in enumerate((strokes[0], strokes[-1])):
            chosen_ones = (np.arange(len(at)) % bar == 0) == (turn == 0)
            starts = at[chosen_ones & (at + stroke.shape[1] <= length)]
            levels = decibels(
                torch.from_numpy(draw.normal(0, STROKE_WANDERS_DB, len(starts)))
                - turn * softer
            ).to(self.device, torch.float32)
            places = torch.from_numpy(starts).to(self.device)[:, None] + torch.arange(
                stroke.shape[1], device=self.device
            )
            out.index_add_(
                1,
                places.reshape(-1),
                (stroke[:, None] * levels[:, None]).reshape(2, -1),
            )
        return out * decibels(draw.uniform(*self.recipe.beaten_db))

    def row_of(self, kind: str, draw: np.random.Generator) -> dict:
        songs = self.clean.by_kind[kind]
        if kind == SOLO and draw.random() < self.recipe.held:
            songs = {
                song: held
                for song, rows in songs.items()
                if (held := [row for row in rows if row.get("held")])
            } or songs
        return one_of(
            draw,
            songs[
                chosen(
                    draw,
                    {
                        song: sum(map(self.clean.length, songs[song])) ** 0.5
                        for song in sorted(songs)
                    },
                )
            ],
        )

    def start(self, row: dict, length: int, draw: np.random.Generator) -> int:
        whole, best = (self.clean.length(row), (-1.0, 0))
        for _ in range(5):
            start = int(draw.integers(max(1, whole - length + 1)))
            wave = self.clean.cut(row, start, min(length, whole), torch.device("cpu"))
            level = float(wave.square().mean())
            if level > 1e-06:
                return start
            best = max(best, (level, start))
        return best[1]

    def sound(
        self, kind: str, length: int, draw: np.random.Generator
    ) -> tuple[torch.Tensor, dict]:
        semitones = (
            float(draw.uniform(-self.recipe.varispeed, self.recipe.varispeed))
            if draw.random() < 0.5
            else 0.0
        )
        before = math.ceil(length * 2 ** (semitones / 12)) + 2
        if kind == MIX and self.clean.by_kind[MIX] and (draw.random() < 0.3):
            rows = [self.row_of(MIX, draw)]
            wave = self.clean.cut(
                rows[0], self.start(rows[0], before, draw), before, self.device
            )
        elif (
            kind == MIX and self.clean.whole and (draw.random() < self.recipe.one_song)
        ):
            song = self.clean.songs[one_of(draw, self.clean.whole)]
            start, rows = (
                self.start(song[VOICE][0], before, draw),
                [row for some in song.values() for row in some],
            )
            wave = sum(self.clean.cut(row, start, before, self.device) for row in rows)
        elif kind == MIX:
            rows = [self.row_of(VOICE, draw), self.row_of(BAND, draw)]
            voice, band = (
                self.clean.cut(row, self.start(row, before, draw), before, self.device)
                for row in rows
            )
            voice = self.as_a_singer(voice, draw)
            if (
                self.recipe.compressed
                and draw.random() < self.recipe.compressed
                and (float(voice.abs().max()) > 1e-05)
            ):
                voice = voice * self.compressor(voice, draw)
            level = (
                loud_power(voice) / loud_power(band).clamp(min=1e-09)
            ).sqrt().clamp(max=30) * decibels(draw.uniform(*self.recipe.band_db))
            wave = voice + band * level
        else:
            rows = [self.row_of(kind, draw)]
            wave = self.clean.cut(
                rows[0], self.start(rows[0], before, draw), before, self.device
            )
            wave = (
                self.as_a_singer(wave, draw)
                if kind == VOICE
                else self.in_a_room(wave, draw)
            )
        wave = turned(wave, semitones) if semitones else wave
        wave = functional.pad(wave, (0, max(0, length - wave.shape[1])))[:, :length]
        return (wave, {"of": " + ".join(dict.fromkeys(row["song"] for row in rows))})

    def breathing(self, voice: torch.Tensor, draw: np.random.Generator) -> torch.Tensor:
        if (
            not self.breaths
            or not self.recipe.breathed
            or draw.random() >= self.recipe.breathed
        ):
            return voice
        loud, length, step = (loud_power(voice), voice.shape[1], RATE // 50)
        level = (
            (
                10
                * torch.log10(
                    functional.pad(voice.square().mean(0), (0, -length % step))
                    .view(-1, step)
                    .mean(1)
                    / loud.clamp(min=1e-12)
                    + 1e-09
                )
            )
            .cpu()
            .numpy()
        )
        row, usual, begun, out = (
            one_of(draw, self.breaths),
            draw.uniform(*self.recipe.breath_db),
            0,
            voice.clone(),
        )
        for at in np.flatnonzero(level > -30):
            rest, begun = (at - begun, at + 1)
            if rest < 15 or draw.random() > 0.8:
                continue
            size = int(min(draw.uniform(0.25, 1.3), rest / 50) * RATE)
            piece = turned(
                self.clean.cut(row, self.start(row, size, draw), size, self.device),
                float(draw.uniform(-3, 3)),
            )[:, :size]
            whole = smooth_size(piece.shape[1])
            piece = torch.fft.irfft(
                torch.fft.rfft(piece, n=whole)
                * tone(
                    torch.fft.rfftfreq(whole, 1 / RATE, device=self.device), draw, 6.0
                ),
                n=whole,
            )[:, : piece.shape[1]]
            rise, fall = (
                max(2, int(piece.shape[1] * draw.uniform(0.08, 0.45))) for _ in range(2)
            )
            shape = torch.ones(piece.shape[1], device=self.device)
            shape[:rise] = torch.linspace(0, 1, rise, device=self.device)
            shape[-fall:] *= torch.linspace(1, 0, fall, device=self.device)
            top = (
                power_of_moments(
                    functional.pad(piece, (0, max(0, RATE // 50 - piece.shape[1])))
                )
                .max()
                .sqrt()
            )
            end = max(piece.shape[1], at * step - int(draw.uniform(0, 0.15) * RATE))
            if end <= length and float(top) > 1e-05:
                out[:, end - piece.shape[1] : end] += (
                    piece
                    * shape
                    / top
                    * decibels(usual + draw.normal(0, 4))
                    * loud.sqrt()
                )
        return out

    def breath_of(self, size: int, draw: np.random.Generator) -> torch.Tensor:
        row, slowed = (one_of(draw, self.breaths), float(draw.uniform(-5, 0)))
        before = math.ceil(size * 2 ** (slowed / 12)) + 2
        pieces = []
        for _ in range(2):
            part = min(before, int(draw.uniform(0.8, 1.6) * RATE))
            pieces.append(
                self.clean.cut(row, self.start(row, part, draw), part, self.device)
            )
        joined = turned(end_to_end(pieces, before, draw), slowed)
        return functional.pad(joined, (0, max(0, size - joined.shape[1])))[:, :size]

    def long_breaths(
        self, voice: torch.Tensor, loud: torch.Tensor, draw: np.random.Generator
    ) -> tuple[torch.Tensor, float | None]:
        length, step = (voice.shape[1], RATE // 50)
        level = (
            (
                10
                * torch.log10(
                    functional.pad(voice.square().mean(0), (0, -length % step))
                    .view(-1, step)
                    .mean(1)
                    / loud
                    + 1e-09
                )
            )
            .cpu()
            .numpy()
        )
        at, begun, out = (
            float(draw.uniform(*self.recipe.long_breath_db)),
            0,
            torch.zeros_like(voice),
        )
        laid = False
        for phrase in np.flatnonzero(level > -30):
            rest, begun = ((phrase - begun) * step, phrase + 1)
            if (
                rest < (self.recipe.long_breath_s[0] + 0.1) * RATE
                or draw.random() > 0.8
            ):
                continue
            size = int(min(draw.uniform(*self.recipe.long_breath_s) * RATE, rest))
            end = phrase * step - int(min(draw.uniform(0, 1.0) * RATE, rest - size))
            piece = self.breath_of(size, draw)
            fades = [int(draw.uniform(0.03, 0.3) * RATE) for _ in range(2)]
            piece[:, : fades[0]] *= torch.linspace(0, 1, fades[0], device=self.device)
            piece[:, size - fades[1] :] *= torch.linspace(
                1, 0, fades[1], device=self.device
            )
            power = from_hertz(piece, EVENED_FROM_HZ).square().mean().sqrt()
            if float(power) > 1e-06:
                out[:, end - size : end] += (
                    piece / power * decibels(at + draw.normal(0, 2))
                )
                laid = True
        return (voice + out * loud.sqrt(), at if laid else None)

    def in_a_room(self, wave: torch.Tensor, draw: np.random.Generator) -> torch.Tensor:
        if (
            not self.rooms
            or not self.recipe.roomed
            or draw.random() >= self.recipe.roomed
        ):
            return wave
        echo, length = (
            turned(
                one_of(draw, self.rooms).to(self.device), float(draw.uniform(-3, 3))
            ),
            wave.shape[1],
        )
        size = smooth_size(length + echo.shape[1])
        heard = torch.fft.irfft(
            torch.fft.rfft(wave, n=size) * torch.fft.rfft(echo, n=size), n=size
        )[:, :length]
        level = (
            wave.square().mean() / heard.square().mean().clamp(min=1e-12)
        ).sqrt() * decibels(draw.uniform(*self.recipe.echo_db))
        return wave + heard * level

    def loudness(self, wave: torch.Tensor) -> torch.Tensor:
        length = wave.shape[1]
        steps = (
            functional.pad(wave.square().mean(0), (0, -length % GATE_STEP))
            .view(-1, GATE_STEP)
            .mean(1)
        )
        even = functional.avg_pool1d(
            steps[None, None], 5, 1, 2, count_include_pad=False
        )
        return functional.interpolate(
            even, size=length, mode="linear", align_corners=False
        )[0, 0].sqrt()

    def as_a_singer(
        self, sung: torch.Tensor, draw: np.random.Generator
    ) -> torch.Tensor:
        return self.in_a_room(self.breathing(sung, draw), draw) + self.low_end(
            sung, draw
        )

    def low_end(self, sung: torch.Tensor, draw: np.random.Generator) -> torch.Tensor:
        if (
            not self.low_ends
            or not self.recipe.low_end
            or draw.random() >= self.recipe.low_end
        ):
            return torch.zeros_like(sung)
        length, row = (sung.shape[1], one_of(draw, self.low_ends))
        whole, level = (self.clean.length(row), self.loudness(sung))
        low = torch.cat(
            [self.clean.cut(row, 0, whole, self.device)] * (length // whole + 2), 1
        )
        start = int(draw.integers(whole))
        low = low[:, start : start + length]
        under_loud = 20 * torch.log10(
            level / loud_power(sung).sqrt().clamp(min=1e-09) + 1e-09
        )
        loud = (
            (under_loud - NO_LOW_END_DB) / (WHOLE_LOW_END_DB - NO_LOW_END_DB)
        ).clamp(0, 1)
        return (
            low
            / low.square().mean().sqrt().clamp(min=1e-09)
            * level
            * loud
            * decibels(draw.uniform(*self.recipe.low_end_db))
        )

    def rests(self, length: int, draw: np.random.Generator) -> torch.Tensor:
        shown, at = (
            torch.ones(length, device=self.device),
            int(draw.uniform(0, 6) * RATE),
        )
        while at < length:
            end = at + int(np.exp(draw.uniform(np.log(0.4), np.log(6.0))) * RATE)
            shown[at:end] = 0
            at = end + int(draw.uniform(1, 9) * RATE)
        return functional.avg_pool1d(
            shown[None, None], 2 * EDGE + 1, 1, EDGE, count_include_pad=False
        )[0, 0]

    def gate(
        self, clean: torch.Tensor, loud: torch.Tensor, draw: np.random.Generator
    ) -> torch.Tensor:
        length = clean.shape[1]
        steps = (
            functional.pad(clean.square().mean(0), (0, -length % GATE_STEP))
            .view(-1, GATE_STEP)
            .mean(1)
        )
        heard = (10 * torch.log10(steps / loud + 1e-12)).cpu().numpy() > draw.uniform(
            -50, -30
        )
        moment = RATE / GATE_STEP
        early, late = (
            int(draw.uniform(0.02, 0.4) * moment),
            int(np.exp(draw.uniform(np.log(0.05), np.log(1.0))) * moment),
        )
        shortest = draw.uniform(*self.recipe.gate_rests) * moment
        opened, last = (np.zeros(len(heard), bool), None)
        for at in np.flatnonzero(heard):
            first = max(0, at - early)
            opened[
                first if last is None or first - last > shortest else last : at
                + late
                + 1
            ] = True
            last = at + late + 1
        rise, fall = (
            max(1.0, np.exp(draw.uniform(np.log(low), np.log(high))) * moment)
            for low, high in ((0.01, 0.1), (0.02, 0.6))
        )
        depth = 100.0 if draw.random() < 0.7 else float(draw.uniform(10, 40))
        levels, now = (np.empty(len(opened)), 0.0 if opened[0] else -depth)
        for at, open_now in enumerate(opened):
            now = (
                min(0.0, now + depth / rise)
                if open_now
                else max(-depth, now - depth / fall)
            )
            levels[at] = now
        gains = 10 ** (levels / 20) * (levels > -99.9)
        return functional.interpolate(
            torch.from_numpy(gains)[None, None].to(self.device, torch.float32),
            size=length,
            mode="linear",
            align_corners=False,
        )[0, 0]

    def quiet_things(self, length: int, draw: np.random.Generator) -> torch.Tensor:
        out = torch.zeros(2, length, device=self.device)
        for _ in range(1 + int(draw.poisson(0.12 * length / RATE))):
            size = int(np.exp(draw.uniform(np.log(0.08), np.log(4.0))) * RATE)
            row = one_of(draw, self.quiet)
            piece = turned(
                self.clean.cut(row, self.start(row, size, draw), size, self.device),
                float(draw.uniform(-3, 3)),
            )
            top = (
                power_of_moments(
                    functional.pad(piece, (0, max(0, RATE // 50 - piece.shape[1])))
                )
                .max()
                .sqrt()
            )
            if not float(top) > 1e-05:
                continue
            edge = min(piece.shape[1] // 3, EDGE)
            rise = torch.linspace(0, 1, edge, device=self.device)
            piece = piece.clone()
            piece[:, :edge] *= rise
            piece[:, -edge:] *= rise.flip(0)
            at = int(draw.integers(length))
            piece = (
                piece[:, : length - at]
                / top
                * decibels(draw.uniform(*self.recipe.quiet_db))
            )
            out[:, at : at + piece.shape[1]] += piece
        return out

    def one_noise(
        self, length: int, draw: np.random.Generator, lines: bool = True
    ) -> tuple[torch.Tensor, str]:
        recipe, name = (self.recipe, chosen(draw, self.noises.share))
        if (
            name.startswith(HUM)
            and lines
            and recipe.one_line
            and (draw.random() < recipe.one_line)
        ):
            return (
                self.in_passing(self.one_line(name, length, draw), draw),
                ONE_LINE + name,
            )
        semitones = (
            float(draw.uniform(-recipe.noise_varispeed, recipe.noise_varispeed))
            if draw.random() < 0.7
            else 0.0
        )
        before = math.ceil(length * 2 ** (semitones / 12)) + 2
        pieces = self.noises.tracks[name]
        most = int(max(MOST_LAID * self.noises.seconds[name], 6.0) * RATE)

        def laid():
            return end_to_end(pieces, min(most, before), draw)

        wave = laid()
        if draw.random() < recipe.apart:
            other, turn = (laid(), draw.uniform(0.2, 1.0))
            wave = torch.stack(
                (wave[0], math.sqrt(1 - turn**2) * wave[0] + turn * other[-1])
            )
        wave = wave.to(self.device).expand(2, -1)
        if wave.shape[1] < before:
            size, at = (wave.shape[1], int(draw.integers(before - wave.shape[1])))
            rise = torch.linspace(0, 1, 4 * EDGE, device=self.device)
            shape = torch.ones(size, device=self.device)
            shape[: 4 * EDGE], shape[-4 * EDGE :] = (rise, rise.flip(0))
            wave = functional.pad(wave * shape, (at, before - size - at))
        wave = turned(wave, semitones) if semitones else wave
        wave = functional.pad(wave, (0, max(0, length - wave.shape[1])))[:, :length]
        size = smooth_size(length)
        if draw.random() < 0.7:
            hertz = torch.fft.rfftfreq(size, 1 / RATE, device=self.device)
            wave = torch.fft.irfft(
                torch.fft.rfft(wave, n=size) * tone(hertz, draw, recipe.noise_tone_db),
                n=size,
            )[:, :length]
        if draw.random() < recipe.lows:
            hertz, corner = (
                torch.fft.rfftfreq(size, 1 / RATE, device=self.device),
                draw.uniform(*LOW_CORNER_HZ),
            )
            rise = 1 + (decibels(draw.uniform(*LOWS_RISE_DB)) - 1) / (
                1 + (hertz / corner) ** 6
            )
            wave = torch.fft.irfft(torch.fft.rfft(wave, n=size) * rise, n=size)[
                :, :length
            ]
        wave = wave / from_hertz(wave, COUNTED_FROM_HZ).square().mean().sqrt().clamp(
            min=1e-09
        )
        return (self.in_passing(wave, draw), name)

    def one_line(
        self, name: str, length: int, draw: np.random.Generator
    ) -> torch.Tensor:
        pieces = self.noises.tracks[name]
        wave = (
            end_to_end(pieces, int(MOST_LAID * self.noises.seconds[name] * RATE), draw)
            if draw.random() < 0.5
            else one_of(draw, pieces)
        )
        wave, size = (wave.to(self.device).expand(2, -1), smooth_size(wave.shape[1]))
        spectrum, hertz = (
            torch.fft.rfft(wave, n=size),
            torch.fft.rfftfreq(size, 1 / RATE, device=self.device),
        )
        wanted = float(np.exp(draw.uniform(*np.log(self.recipe.one_line_hz))))
        within = (hertz >= max(LINES_FROM_HZ, wanted)) & (
            hertz <= SLOWED_AT_MOST * wanted
        )
        line = float(hertz[(spectrum.abs().mean(0) * within).argmax()])
        kept = torch.zeros_like(hertz)
        for partial in LINE_PARTIALS[: 1 + int(draw.integers(len(LINE_PARTIALS)))]:
            kept += decibels(-float(draw.uniform(0, 12)) * (partial > 1)) / (
                1 + ((hertz - partial * line) / LINE_HALF_HZ) ** 4
            )
        wave = turned(
            torch.fft.irfft(spectrum * kept, n=size)[:, : wave.shape[1]],
            12 * math.log2(wanted / line),
        )
        wave = wave / wave.square().mean().sqrt().clamp(min=1e-09)
        size, out = (
            min(length, wave.shape[1]),
            torch.zeros(2, length, device=self.device),
        )
        fade, at = (min(size // 3, 4 * EDGE), int(draw.integers(length - size + 1)))
        shape, rise = (
            torch.ones(size, device=self.device),
            torch.linspace(0, 1, fade, device=self.device),
        )
        shape[:fade], shape[size - fade :] = (rise, rise.flip(0))
        out[:, at : at + size] = wave[:, :size] * shape
        return out

    def held_in(self, row: dict) -> list[tuple[int, int, float]]:
        wave = self.clean.cut(row, 0, self.clean.length(row), torch.device("cpu")).mean(
            0
        )
        if len(wave) < HELD_FFT:
            return []
        low, high = (round(hertz * HELD_FFT / RATE) for hertz in HELD_HZ)
        power = (
            torch.stft(
                wave,
                HELD_FFT,
                HELD_STEP,
                window=torch.hann_window(HELD_FFT),
                center=False,
                return_complex=True,
            )[low:high]
            .abs()
            .square()
        )
        loud, at = (found.numpy() for found in power.max(0))
        notes, first, under = ([], 0, 10 ** (-HELD_UNDER_DB / 10))
        while first < len(at):
            last = first
            while last + 1 < len(at):
                pitch, level = (at[first : last + 2] + low, loud[first : last + 2])
                if (
                    np.ptp(pitch) > max(HELD_BINS, HELD_SHARE * pitch[0])
                    or level.min() < level.max() * under
                ):
                    break
                last += 1
            if (last + 1 - first) * HELD_STEP >= HELD_S * RATE and loud[
                first : last + 1
            ].max() > HELD_LOUD * loud.max():
                notes.append(
                    (
                        first * HELD_STEP,
                        (last - first) * HELD_STEP + HELD_FFT,
                        float(np.median(at[first : last + 1] + low)) * RATE / HELD_FFT,
                    )
                )
            first = last + 1
        return notes

    def long_in(
        self, notes: list[tuple[int, int, float]]
    ) -> list[tuple[int, int, float, float]]:
        (short, long), (low, high) = (self.recipe.held_long_s, self.recipe.held_long_hz)
        found = [
            (
                start,
                size,
                max(1.0, short * RATE / size, hertz / high),
                min(HELD_SLOWED, long * RATE / size, hertz / low),
            )
            for start, size, hertz in notes
        ]
        return [note for note in found if note[2] <= note[3]]

    def long_note(self, draw: np.random.Generator) -> torch.Tensor:
        row, notes = one_of(draw, self.slowed)
        start, size, least, most = one_of(draw, notes)
        note = turned(
            self.clean.cut(row, start, size, self.device),
            -12 * math.log2(draw.uniform(least, most)),
        )
        return self.faded(note / note.square().mean().sqrt().clamp(min=1e-09), draw)

    def held_note(self, draw: np.random.Generator) -> torch.Tensor:
        row, notes = one_of(draw, self.steady)
        start, size, _ = one_of(draw, notes)
        note = self.clean.cut(row, start, size, self.device)
        note = note / note.square().mean().sqrt().clamp(min=1e-09)
        seconds = float(np.exp(draw.uniform(*np.log(self.recipe.passing_s))))
        if draw.random() < 0.5 and seconds * RATE > size:
            note = end_to_end([note], int(seconds * RATE), draw)
        semitones = float(
            draw.uniform(-self.recipe.noise_varispeed, self.recipe.noise_varispeed)
        )
        return self.faded(turned(note, semitones), draw)

    def faded(self, note: torch.Tensor, draw: np.random.Generator) -> torch.Tensor:
        note = note.expand(2, -1).clone()
        fade = min(
            note.shape[1] // 4,
            int(np.exp(draw.uniform(*np.log(PASSING_FADE_S))) * RATE),
        )
        rise = torch.linspace(0, 1, fade, device=self.device)
        note[:, :fade] *= rise
        note[:, note.shape[1] - fade :] *= rise.flip(0)
        return note

    def held_notes(self, length: int, draw: np.random.Generator) -> torch.Tensor:
        out = torch.zeros(2, length, device=self.device)
        for _ in range(int(draw.integers(1, 4))):
            long = bool(
                self.slowed
                and self.recipe.held_long
                and (draw.random() < self.recipe.held_long)
            )
            note, at = (
                self.long_note(draw) if long else self.held_note(draw),
                int(draw.integers(length)),
            )
            note = note[:, : length - at]
            out[:, at : at + note.shape[1]] += note * decibels(
                draw.uniform(
                    *(
                        self.recipe.held_long_db
                        if long
                        else self.recipe.hum_db or self.recipe.quiet_db
                    )
                )
            )
        return out

    def in_passing(self, wave: torch.Tensor, draw: np.random.Generator) -> torch.Tensor:
        if not self.recipe.passing or draw.random() >= self.recipe.passing:
            return wave
        length, sounds = (wave.shape[1], torch.nonzero(wave.abs().amax(0) > 0))
        if not len(sounds):
            return wave
        first, last = (int(sounds[0]), int(sounds[-1]) + 1)
        size = min(
            last - first,
            int(np.exp(draw.uniform(*np.log(self.recipe.passing_s))) * RATE),
        )
        at, fade = (
            first + int(draw.integers(last - first - size + 1)),
            min(size // 3, int(np.exp(draw.uniform(*np.log(PASSING_FADE_S))) * RATE)),
        )
        shape = torch.zeros(length, device=self.device)
        shape[at : at + size] = 1
        rise = torch.linspace(0, 1, fade, device=self.device)
        shape[at : at + fade], shape[at + size - fade : at + size] = (
            rise,
            rise.flip(0),
        )
        return wave * shape

    def noise(
        self,
        length: int,
        loud: torch.Tensor,
        draw: np.random.Generator,
        under: float | None = None,
        lines: bool = True,
    ) -> tuple[torch.Tensor, dict]:
        recipe, total, told = (
            self.recipe,
            torch.zeros(2, length, device=self.device),
            {},
        )
        if draw.random() >= recipe.noise:
            return (total, told)
        level = float(draw.uniform(*recipe.noise_db)) if under is None else under
        told["noise"] = []
        for index in range(1 + int(draw.random() < recipe.two)):
            wave, name = self.one_noise(length, draw, lines)
            at = (
                float(draw.uniform(*recipe.hum_db))
                if recipe.hum_db and name.startswith(HUM)
                else level - (float(draw.uniform(0, 15)) if index else 0.0)
            )
            wave = wave * decibels(at)
            whole = 10 * math.log10(float(wave.square().mean()) + 1e-20)
            total += wave * decibels(min(0.0, MOST_WHOLE_DB - whole))
            told["noise"].append([name, round(at, 1)])
        if draw.random() < recipe.moving:
            marks = torch.from_numpy(
                draw.uniform(-5, 5, max(4, length // (3 * RATE)))
            ).to(self.device, torch.float32)
            total = total * 10 ** (
                functional.interpolate(
                    marks[None, None], size=length, mode="linear", align_corners=True
                )[0]
                / 20
            )
        elif draw.random() < recipe.broken:
            total = total * in_blocks(length, draw, self.device)
        return (total * loud.sqrt(), told)

    def duck(
        self, clean: torch.Tensor, loud: torch.Tensor, draw: np.random.Generator
    ) -> torch.Tensor:
        length, moment = (clean.shape[1], RATE / GATE_STEP)
        steps = (
            functional.pad(clean.square().mean(0), (0, -length % GATE_STEP))
            .view(-1, GATE_STEP)
            .mean(1)
        )
        level = (10 * torch.log10(steps / loud + 1e-09)).cpu().numpy()
        wanted = draw.uniform(*self.recipe.duck_db) * np.clip(
            (level - draw.uniform(*DUCKS_OVER_DB)) / draw.uniform(*DUCKS_WIDE_DB), 0, 1
        )
        falls = math.exp(-1 / (draw.uniform(0.005, 0.05) * moment))
        comes = math.exp(-1 / (np.exp(draw.uniform(*np.log(DUCKS_BACK_S))) * moment))
        now, held = (0.0, np.empty(len(wanted), np.float32))
        for at, want in enumerate(wanted):
            share = falls if want > now else comes
            now = share * now + (1 - share) * want
            held[at] = now
        gains = functional.interpolate(
            torch.from_numpy(held)[None, None].to(self.device),
            size=length,
            mode="linear",
            align_corners=False,
        )[0, 0]
        return 10 ** (-gains / 20)

    def compressor(
        self, voice: torch.Tensor, draw: np.random.Generator
    ) -> torch.Tensor:
        length, step_s = (voice.shape[1], PRESS_STEP / RATE)
        peaks = (
            functional.pad(voice.abs().amax(0), (0, -length % PRESS_STEP))
            .view(-1, PRESS_STEP)
            .amax(1)
        )
        usual = torch.quantile(
            peaks[peaks > peaks.max() * 0.01][:: max(1, len(peaks) // 100000)], 0.9
        )
        ratio, work = (draw.uniform(*PRESS_RATIO), draw.uniform(*self.recipe.work_db))
        slope = 1 - 1 / ratio
        wanted = (
            (20 * torch.log10(peaks / usual + 1e-06) + work / slope).clamp(min=0)
            * slope
        ).tolist()
        takes, back = (
            math.exp(-step_s / math.exp(draw.uniform(*np.log(times))))
            for times in (PRESS_TAKES_S, PRESS_BACK_S)
        )
        now, held = (0.0, [])
        for want in wanted:
            now = want + (now - want) * (takes if want > now else back)
            held.append(now)
        gains = functional.interpolate(
            torch.tensor(held, device=self.device)[None, None],
            size=length,
            mode="linear",
            align_corners=False,
        )[0, 0]
        return 10 ** (-gains / 20)

    def follow(
        self, clean: torch.Tensor, loud: torch.Tensor, draw: np.random.Generator
    ) -> torch.Tensor:
        length = clean.shape[1]
        steps = (
            functional.pad(clean.square().mean(0), (0, -length % GATE_STEP))
            .view(-1, GATE_STEP)
            .mean(1)
        )
        wide = (
            2
            * round(
                float(np.exp(draw.uniform(*np.log(FOLLOWS_S)))) * RATE / GATE_STEP / 2
            )
            + 1
        )
        level = 10 * torch.log10(
            functional.avg_pool1d(
                steps[None, None], wide, 1, wide // 2, count_include_pad=False
            )[0, 0]
            / loud
            + 1e-09
        )
        gains = (level * draw.uniform(*FOLLOWS_SLOPE)).clamp(
            -float(draw.uniform(*FOLLOWS_DEPTH_DB)), 0
        )
        return 10 ** (
            functional.interpolate(
                gains[None, None].float(),
                size=length,
                mode="linear",
                align_corners=False,
            )[0, 0]
            / 20
        )

    def floors(
        self, noise: torch.Tensor, kind: str, draw: np.random.Generator
    ) -> tuple[torch.Tensor, torch.Tensor]:
        window = torch.hann_window(FFT, device=self.device)
        power = (
            torch.stft(noise, FFT, HOP, window=window, return_complex=True)
            .abs()
            .square()
            .mean(0)
            / window.square().sum()
        )
        wide = 2 * round(2.5 * RATE / HOP) + 1
        even = functional.avg_pool1d(
            power[None], wide, 1, wide // 2, count_include_pad=False
        )[0]
        seconds = noise.shape[1] // RATE + 1
        at = (
            (torch.arange(seconds, device=self.device) * RATE / HOP)
            .round()
            .long()
            .clamp(max=even.shape[1] - 1)
        )
        marks = torch.from_numpy(
            draw.normal(0, self.recipe.floor_off_db, (1, 1, FLOOR_BANDS))
        ).to(self.device, torch.float32)
        off = functional.interpolate(
            marks, size=BINS + 1, mode="linear", align_corners=True
        )[0, 0] + draw.normal(0, 0.5)
        known = torch.full(
            (seconds,),
            float(draw.random() < self.recipe.floor[kind]),
            device=self.device,
        )
        return (even[:, at].T * 10 ** (off / 10), known)

    def draw(self, draw: np.random.Generator) -> Laid:
        while (made := self.tried(draw)) is None:
            pass
        return made

    def tried(  # noqa: C901, PLR0912, PLR0915
        self, draw: np.random.Generator
    ) -> Laid | None:
        recipe, kind = (self.recipe, chosen(draw, self.recipe.under))
        length, size = (
            (whole := int(draw.uniform(*recipe.seconds) * RATE)),
            smooth_size(whole),
        )
        hertz = torch.fft.rfftfreq(size, 1 / RATE, device=self.device)
        asked = (
            SOLO
            if kind == BAND
            and self.clean.by_kind[SOLO]
            and (draw.random() < recipe.solo)
            else kind
        )
        clean, told = self.sound(asked, length, draw)
        if kind != MIX and draw.random() < recipe.second:
            other, of = self.sound(asked, length, draw)
            level = float(draw.uniform(*recipe.second_db))
            other = (
                other
                * (loud_power(clean) / loud_power(other).clamp(min=1e-09))
                .sqrt()
                .clamp(max=30)
                * decibels(level)
            )
            clean, told["second"] = (
                clean
                + torch.fft.irfft(
                    torch.fft.rfft(other, n=size) * side_gains(hertz, draw)[0], n=size
                )[:, :length],
                of["of"],
            )
        loud = loud_power(clean)
        if not float(loud) > 1e-08:
            return None
        if draw.random() < recipe.rested:
            clean, told["rested"] = (clean * self.rests(length, draw), True)
        if (
            kind == VOICE
            and self.clean.by_kind[BAND]
            and (draw.random() < recipe.behind)
        ):
            band, of = self.sound(BAND, length, draw)
            level = float(draw.uniform(*recipe.behind_db))
            clean, told["behind"] = (
                through_headphones(clean, band, draw, (level, level)),
                [of["of"], round(level, 1)],
            )
        if self.quiet and draw.random() < recipe.quiet:
            clean, told["quiet"] = (
                clean + self.quiet_things(length, draw) * loud.sqrt(),
                True,
            )
        if (
            kind == VOICE
            and self.played
            and recipe.beaten
            and (draw.random() < recipe.beaten)
        ):
            clean, told["beaten"] = (
                clean + self.beat(length, draw) * loud.sqrt(),
                True,
            )
        if self.steady and recipe.held_notes and (draw.random() < recipe.held_notes):
            clean, told["held notes"] = (
                clean + self.held_notes(length, draw) * loud.sqrt(),
                True,
            )
        under = None
        if (
            kind == VOICE
            and self.breaths
            and recipe.long_breaths
            and (draw.random() < recipe.long_breaths)
        ):
            clean, breath_at = self.long_breaths(clean, loud, draw)
            if breath_at is not None:
                told["long breaths"], under = (
                    round(breath_at, 1),
                    breath_at - float(draw.uniform(*recipe.under_breath_db)),
                )
        noise, laid = self.noise(
            length, loud, draw, under, kind == VOICE or not recipe.lines_in_voices_only
        )
        steady, through = (noise, False)
        if kind == VOICE and recipe.compressed and (draw.random() < recipe.compressed):
            gain = self.compressor(clean, draw)
            clean, before = (clean * gain, loud)
            loud = loud_power(clean)
            steady = noise = noise * (loud / before).sqrt()
            told["compressed"] = round(float(10 * torch.log10(before / loud)), 1)
            if laid and draw.random() < recipe.together:
                noise, through, told["noise too"] = (noise * gain, True, True)
        if through:
            pass
        elif recipe.ducked and laid and (draw.random() < recipe.ducked):
            gain = self.duck(clean, loud, draw)
            noise, told["ducked"] = (
                noise * gain,
                round(float(20 * torch.log10(gain.min())), 1),
            )
        elif recipe.follows and laid and (draw.random() < recipe.follows):
            gain = self.follow(clean, loud, draw)
            clean, noise, told["follows"] = (
                clean * gain,
                noise * gain,
                round(float(10 * torch.log10(gain.square().mean())), 1),
            )
        if recipe.gated and laid and (draw.random() < recipe.gated):
            gain = self.gate(clean, loud, draw)
            clean, noise, told["gated"] = (
                clean * gain,
                noise * gain,
                round(float((gain < 0.5).float().mean()), 2),
            )
        if draw.random() < recipe.pressed:
            level = 10 * torch.log10(
                functional.avg_pool1d(
                    (clean + noise).square().mean(0)[None, None], 2205, 1, 1102
                )[0, 0]
                / loud
                + 1e-09
            )
            over, ratio = (draw.uniform(-30, -6), draw.uniform(1.5, 6))
            gain = 10 ** (-(level - over).clamp(min=0) * (1 - 1 / ratio) / 20)
            clean, noise, steady, told["pressed"] = (
                clean * gain,
                noise * gain,
                steady * gain,
                True,
            )
        parts = torch.stack((clean, noise, steady))
        toned, dull = (draw.random() < recipe.toned, draw.random() < recipe.dull)
        if toned or dull:
            curve = tone(hertz, draw, 6.0) if toned else torch.ones_like(hertz)
            curve = (
                curve / (1 + (hertz / draw.uniform(9000, 19500)) ** 40).sqrt()
                if dull
                else curve
            )
            parts = torch.fft.irfft(torch.fft.rfft(parts, n=size) * curve, n=size)[
                ..., :length
            ]
        if draw.random() < recipe.mono:
            parts = parts.mean(1, keepdim=True).expand(-1, 2, -1)
        level = parts[:2].sum(0).square().mean().sqrt()
        if not float(level) > 1e-06:
            return None
        clean, noise, steady = (
            parts / level * decibels(draw.uniform(-recipe.level_db, recipe.level_db))
        )
        floor, known = (
            (
                None,
                torch.tensor(
                    [float(draw.random() < recipe.measured)], device=self.device
                ),
            )
            if recipe.measured
            else self.floors(steady, kind, draw)
        )
        return Laid(
            clean,
            noise,
            floor,
            known,
            {
                "kind": asked,
                **told,
                **laid,
                "floor": bool(known[0]),
                "seconds": round(length / RATE),
            },
        )
