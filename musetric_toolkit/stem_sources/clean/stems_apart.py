# ruff: noqa: PLR0913, PLR2004
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import torch
from torch.nn import functional

from musetric_toolkit.stem_sources.clean.networks import under_the_voice
from musetric_toolkit.stem_sources.clean.sounds import end_to_end
from musetric_toolkit.stem_training.examples import (
    FULL,
    TAIL,
    decibels,
    delay,
    in_blocks,
    side_gains,
    smooth_size,
    through_headphones,
    tone,
    turned,
    unit_energy,
)
from musetric_toolkit.stem_training.song_unet import RATE

if TYPE_CHECKING:
    from pathlib import Path

MOMENT = RATE // 50
LOUD_WITHIN_DB = 30.0
EDGE = RATE // 40
QUIET_ENOUGH_DB, NOISE_KNOWN_DB = (-62.0, -61.9)
OVER_OWN_DB = 10.0
MOST_LAID, LEAST_TO_LAST = (6.0, 2.0)
MOST_EVENED_DB, EVENED = (6.0, 0.8)
FROM_OUTSIDE = ("testing",)


@dataclass(frozen=True)
class CleanRecipe:
    seconds: tuple[float, float] = (12.0, 80.0)
    voices: dict[str, float] = field(
        default_factory=lambda: {
            "dry leads": 0.18,
            "quiet leads": 0.13,
            "opera": 0.15,
            "vocalset": 0.24,
            "clear metal": 0.1,
            "screamed metal": 0.13,
            "whisper": 0.07,
        }
    )
    bands: float = 0.0
    together: float = 0.15
    second: float = 0.25
    second_db: tuple[float, float] = (-35.0, -12.0)
    same_singer: float = 0.5
    varispeed: float = 3.0
    placed: float = 0.25
    distorted: float = 0.15
    tone_db: float = 6.0
    behind: float = 0.35
    behind_db: tuple[float, float] = (-60.0, -25.0)
    own_band: float = 0.5
    reverb: float = 0.5
    rooms: dict[str, float] = field(
        default_factory=lambda: {
            "delay": 0.25,
            "true effect": 0.3,
            "recorded room": 0.45,
        }
    )
    delay_too: float = 0.2
    room_varispeed: float = 4.0
    wet_db: tuple[float, float] = (-30.0, -2.0)
    noise: float = 0.8
    steady: float = 0.85
    in_place: float = 0.25
    noise_varispeed: float = 5.0
    noise_db: tuple[float, float] = (-65.0, -20.0)
    events: float = 0.3
    events_db: tuple[float, float] = (-45.0, -6.0)
    askable: float = 0.8
    moving_noise: float = 0.3
    broken_noise: float = 0.1
    noise_in_the_room: float = 0.1
    pressed: float = 0.25
    gated: float = 0.1
    toned: float = 0.3
    dull: float = 0.25
    mono: float = 0.35
    level_db: float = 6.0


@dataclass
class Apart:
    stems: torch.Tensor
    reverb: bool
    noise: bool
    notes: dict
    where: torch.Tensor | None = None


def power_of_moments(wave: torch.Tensor) -> torch.Tensor:
    return wave.square().mean(0).unfold(0, MOMENT, MOMENT).mean(1)


def loud_power(wave: torch.Tensor) -> torch.Tensor:
    power = power_of_moments(wave)
    return power[power >= power.max() * 10 ** (-LOUD_WITHIN_DB / 10)].mean()


def under_the_lowest_note(wave: torch.Tensor) -> torch.Tensor:
    size = smooth_size(wave.shape[1])
    return torch.fft.irfft(
        torch.fft.rfft(wave, n=size) * under_the_voice(wave, size // 2 + 1), n=size
    )[:, : wave.shape[1]]


def chosen(draw: np.random.Generator, shares: dict[str, float]) -> str:
    names, weights = (list(shares), np.array(list(shares.values())))
    return names[int(draw.choice(len(names), p=weights / weights.sum()))]


def one_of(draw: np.random.Generator, rows: list):
    return rows[int(draw.integers(len(rows)))]


def kind_of_voice(row: dict) -> str:
    if row["source"] == "our leads":
        return "dry leads" if row["dry"] else "quiet leads"
    return (
        {"clear": "clear metal", "scream": "screamed metal"}[row["manner"]]
        if row["source"] == "metal"
        else row["source"]
    )


class Bank:

    def __init__(  # noqa: C901
        self,
        listed: dict,
        folder: Path,
        half: str,
        device: torch.device,
        bands: list[tuple[str, torch.Tensor]],
        places: dict[str, dict] | None = None,
    ) -> None:
        self.folder, self.device, self.bands, self.places, self.kept = (
            folder,
            device,
            dict(bands),
            places or {},
            {},
        )
        self.voices, self.noises, self.events, self.rooms = (
            {},
            {"real": {}, "recorded": {}},
            {},
            {"true effect": [], "recorded room": []},
        )
        for row in listed["voices"]:
            if row["half"] == half and "left_out" not in row:
                self.voices.setdefault(kind_of_voice(row), {}).setdefault(
                    row["singer"], []
                ).append(
                    {
                        **row,
                        "own_db": (
                            max(row["own_by_the_map"], NOISE_KNOWN_DB)
                            if "own_by_the_map" in row
                            else row["own_db"]
                        ),
                    }
                )
        for row in listed["noises"]:
            if row["half"] == half:
                if row.get("steady", True):
                    self.noises["real"].setdefault(row["song"], {}).setdefault(
                        f"{row['song']} {row['stem']}", []
                    ).append(row)
                else:
                    self.events.setdefault("our own", {}).setdefault(
                        row["song"], []
                    ).append({**row, "group": row["song"]})
        for row in listed.get("recorded noises", ()):
            if row["half"] == half and half in FROM_OUTSIDE:
                groups = (
                    self.events.setdefault(row.get("set", ""), {})
                    if row["kind"] == "event"
                    else self.noises["recorded"]
                )
                groups.setdefault(row["group"], []).append(row)
        for row in listed["rooms"]:
            if row["half"] == half and "seconds" in row:
                self.rooms["true effect"].append(row)
        for row in listed.get("recorded rooms", ()):
            if row["half"] == half:
                self.rooms["recorded room"].append(row)

    def room(self, kind: str, draw: np.random.Generator) -> dict:
        places = {}
        for row in self.rooms[kind]:
            places.setdefault(row.get("place") or row["song"], []).append(row)
        return one_of(draw, places[one_of(draw, sorted(places))])

    def held(self, name: str) -> np.ndarray:
        if name not in self.kept:
            self.kept[name] = np.load(self.folder / f"{name}.npy", mmap_mode="r")
        return self.kept[name]

    def cut(self, name: str, start: int, size: int) -> torch.Tensor:
        return (
            torch.from_numpy(np.array(self.held(name)[:, start : start + size]))
            .to(self.device)
            .float()
            / FULL
        )

    def pieces(self, rows: list[dict]) -> list[torch.Tensor]:
        sides = max(self.held(row["name"]).shape[0] for row in rows)
        middle, found = (
            float(np.median([row.get("under_voice_db", 0.0) for row in rows])),
            [],
        )
        for row in rows:
            even = EVENED * float(
                np.clip(
                    middle - row.get("under_voice_db", middle),
                    -MOST_EVENED_DB,
                    MOST_EVENED_DB,
                )
            )
            wave = torch.from_numpy(np.array(self.held(row["name"]))).float() / FULL
            found.append(
                wave.expand(sides, -1)
                * decibels(row["file_loud_db"] - row["loud_db"] + even)
            )
        return found

    def echo(self, name: str) -> torch.Tensor:
        echo = (
            torch.from_numpy(np.array(self.held(name)[:, :TAIL]))
            .to(self.device)
            .float()
        )
        echo = echo.expand(2, -1) if len(echo) == 1 else echo
        return unit_energy(functional.pad(echo, (0, TAIL - echo.shape[1])))


class StemsApart:

    def __init__(self, bank: Bank, recipe: CleanRecipe) -> None:
        self.bank, self.recipe, self.device = (bank, recipe, bank.device)
        self.rooms = {
            kind: share
            for kind, share in recipe.rooms.items()
            if kind == "delay" or bank.rooms[kind]
        }
        self.laid = {
            track: rows
            for tracks in bank.noises["real"].values()
            for track, rows in sorted(tracks.items())
        }

    def contiguous(
        self, row: dict, length: int, draw: np.random.Generator
    ) -> tuple[torch.Tensor, int]:
        whole = self.bank.held(row["name"]).shape[1]
        wave = None
        for _ in range(6):
            start = int(draw.integers(max(1, whole - length + 1)))
            wave = self.bank.cut(row["name"], start, length)
            power = power_of_moments(wave)
            if float((power > 10 ** ((row["loud_db"] - 25) / 10)).float().mean()) > 0.2:
                break
        return (functional.pad(wave, (0, length - wave.shape[1])), start)

    def joined(
        self, rows: list[dict], length: int, draw: np.random.Generator
    ) -> tuple[torch.Tensor, float]:
        own = -110.0
        out, at = (
            torch.zeros(1, length, device=self.device),
            int(draw.uniform(0, 2) * RATE),
        )
        rise = torch.linspace(0, 1, EDGE, device=self.device)
        while at < length:
            row = one_of(draw, rows)
            whole = self.bank.held(row["name"]).shape[1]
            size = min(whole, int(draw.uniform(3, 25) * RATE), length - at)
            if size > 4 * EDGE:
                piece = self.bank.cut(
                    row["name"], int(draw.integers(whole - size + 1)), size
                ).mean(0, keepdim=True)
                level = draw.uniform(-4, 4)
                piece, own = (
                    piece * decibels(-20.0 - row["loud_db"] + level),
                    max(own, row["own_db"] + level),
                )
                piece[:, :EDGE] *= rise
                piece[:, -EDGE:] *= rise.flip(0)
                out[:, at : at + size] = piece
            at += size + int(np.exp(draw.uniform(np.log(0.05), np.log(4.0))) * RATE)
        return (out, own)

    def voice(
        self,
        length: int,
        draw: np.random.Generator,
        dry: bool | None = None,
        like: dict | None = None,
    ) -> tuple[torch.Tensor, dict]:
        kinds = {
            kind: share
            for kind, share in self.recipe.voices.items()
            if kind in self.bank.voices
            and (dry is None or dry == (kind != "quiet leads"))
        }
        kind = like["kind"] if like else chosen(draw, kinds)
        singer = like["of"] if like else one_of(draw, sorted(self.bank.voices[kind]))
        rows, semitones = (
            self.bank.voices[kind][singer],
            draw.uniform(-self.recipe.varispeed, self.recipe.varispeed),
        )
        before = math.ceil(length * 2 ** (semitones / 12)) + 2
        if "leads" in kind:
            row = one_of(draw, rows)
            (wave, start), own = (self.contiguous(row, before, draw), row["own_db"])
            place = {
                "place": [
                    row["name"].removeprefix("lead-").split("-")[0],
                    start,
                    before,
                    semitones,
                ]
            }
        else:
            (wave, own), place = (self.joined(rows, before, draw), {})
        wave = turned(wave, semitones)
        wave = functional.pad(wave, (0, max(0, length - wave.shape[1])))[:, :length]
        return (
            wave.expand(2, -1),
            {
                "of": singer,
                "kind": kind,
                "own": own,
                "dry": kind != "quiet leads",
                **place,
            },
        )

    def voices(
        self, length: int, draw: np.random.Generator
    ) -> tuple[torch.Tensor, dict]:
        recipe, size = (self.recipe, smooth_size(length + RATE // 10))
        hertz = torch.fft.rfftfreq(size, 1 / RATE, device=self.device)
        wave, told = self.voice(length, draw)
        parts = [(wave, 0.0)]
        if draw.random() < recipe.together:
            for _ in range(int(draw.integers(1, 4))):
                other, of = self.voice(length, draw, told["dry"])
                level = draw.uniform(-12, 0)
                parts.append((other, level))
                told["own"] = float(
                    10
                    * np.log10(
                        10 ** (told["own"] / 10) + 10 ** ((of["own"] + level) / 10)
                    )
                )
        if draw.random() < recipe.second:
            other, of = self.voice(
                length,
                draw,
                told["dry"],
                told if draw.random() < recipe.same_singer else None,
            )
            level = draw.uniform(*recipe.second_db)
            parts.append((other, level))
            told["own"] = float(
                10
                * np.log10(10 ** (told["own"] / 10) + 10 ** ((of["own"] + level) / 10))
            )
            told["second"] = [of["of"], round(level, 1)]
        total = torch.zeros(2, size // 2 + 1, dtype=torch.complex64, device=self.device)
        for part, level in parts:
            spectrum = (
                torch.fft.rfft(part, n=size)
                * tone(hertz, draw, recipe.tone_db)
                * decibels(level)
            )
            if len(parts) > 1 or draw.random() < recipe.placed:
                spectrum = spectrum * side_gains(hertz, draw)[0]
            total += spectrum
        wave = torch.fft.irfft(total, n=size)[:, :length]
        if draw.random() < recipe.distorted:
            drive = (
                decibels(draw.uniform(0, 18))
                / loud_power(wave).sqrt().clamp(min=1e-06)
                * 0.5
            )
            wave, told["own"], told["distorted"] = (
                torch.tanh(wave * drive),
                told["own"] + 6,
                True,
            )
        return (wave, {**told, "together": len(parts)})

    def band_at(self, name: str, start: int, length: int) -> torch.Tensor:
        wave = (
            torch.as_tensor(self.bank.bands[name][:, start : start + length])
            .to(self.device)
            .float()
            / FULL
        )
        return functional.pad(wave, (0, length - wave.shape[1]))

    def band_behind(
        self, clean: torch.Tensor, place: list | None, draw: np.random.Generator
    ) -> tuple[torch.Tensor, list]:
        length, level = (clean.shape[1], draw.uniform(*self.recipe.behind_db))
        if (
            place
            and place[0] in self.bank.bands
            and (draw.random() < self.recipe.own_band)
        ):
            name, start, before, semitones = place
            band = turned(self.band_at(name, start, before), semitones)
            band = functional.pad(band, (0, max(0, length - band.shape[1])))[:, :length]
        else:
            band, of = self.band(length, draw)
            name = of["of"]
        return (
            through_headphones(clean, band, draw, (level, level)) - clean,
            [name, round(level, 1)],
        )

    def band(self, length: int, draw: np.random.Generator) -> tuple[torch.Tensor, dict]:
        name = one_of(draw, sorted(self.bank.bands))
        start = int(draw.integers(max(1, self.bank.bands[name].shape[1] - length + 1)))
        return (
            self.band_at(name, start, length),
            {"of": name, "kind": "band", "own": -55.0, "dry": False, "together": 1},
        )

    def echo(self, draw: np.random.Generator) -> tuple[torch.Tensor, dict]:
        kind = chosen(draw, self.rooms)
        if kind == "delay":
            echo, told = delay(draw, self.device)
        else:
            row = self.bank.room(kind, draw)
            echo, told = (
                turned(
                    self.bank.echo(row["name"]),
                    draw.uniform(
                        -self.recipe.room_varispeed, self.recipe.room_varispeed
                    ),
                )[:, :TAIL],
                {"of": row["name"]},
            )
            echo = unit_energy(functional.pad(echo, (0, TAIL - echo.shape[1])))
            if draw.random() < self.recipe.delay_too:
                again, told["delay"] = delay(draw, self.device)
                echo = unit_energy(echo + again * decibels(draw.uniform(-10, 3)))
        if draw.random() < 0.3:
            echo = unit_energy(echo.mean(0, keepdim=True).expand(2, -1))
        return (echo, {"room": kind, **told})

    def in_spans(
        self, pieces: list[torch.Tensor], length: int, draw: np.random.Generator
    ) -> torch.Tensor:
        whole = sum(piece.shape[1] for piece in pieces)
        most = int(MOST_LAID * whole) if whole >= LEAST_TO_LAST * RATE else whole
        if most >= length:
            return end_to_end(pieces, length, draw)
        out, at = (torch.zeros(pieces[0].shape[0], length), -int(draw.integers(most)))
        while at < length:
            size = max(4 * EDGE, int(most * draw.uniform(0.5, 1.0)))
            span = end_to_end(pieces, size, draw)
            rise = torch.linspace(0, 1, EDGE)
            span[:, :EDGE] *= rise
            span[:, -EDGE:] *= rise.flip(0)
            first, last = (max(0, at), min(length, at + size))
            if last > first:
                out[:, first:last] = span[:, first - at : last - at]
            at += (
                size
                + int(size * draw.uniform(0, 1))
                + (
                    0
                    if whole >= LEAST_TO_LAST * RATE
                    else int(draw.uniform(0.5, 3) * RATE)
                )
            )
        return out

    def steady_noise(
        self, length: int, draw: np.random.Generator
    ) -> tuple[torch.Tensor, str]:
        track = chosen(
            draw,
            {
                track: sum(row["seconds"] for row in rows) ** 0.5
                for track, rows in self.laid.items()
            },
        )
        semitones = (
            draw.uniform(-self.recipe.noise_varispeed, self.recipe.noise_varispeed)
            if draw.random() < 0.5
            else 0.0
        )
        before = math.ceil(length * 2 ** (semitones / 12)) + 2 if semitones else length
        wave = (
            self.in_spans(self.bank.pieces(self.laid[track]), before, draw)
            .to(self.device)
            .expand(2, -1)
        )
        wave = turned(wave, semitones) if semitones else wave
        wave = functional.pad(wave, (0, max(0, length - wave.shape[1])))[:, :length]
        if draw.random() < 0.5:
            size = smooth_size(length)
            hertz = torch.fft.rfftfreq(size, 1 / RATE, device=self.device)
            wave = torch.fft.irfft(
                torch.fft.rfft(wave, n=size) * tone(hertz, draw, 6.0), n=size
            )[:, :length]
        if draw.random() < self.recipe.moving_noise:
            marks = torch.from_numpy(
                draw.uniform(-6, 6, max(4, length // (2 * RATE)))
            ).to(self.device, torch.float32)
            wave = wave * 10 ** (
                functional.interpolate(
                    marks[None, None], size=length, mode="linear", align_corners=True
                )[0]
                / 20
            )
        elif draw.random() < self.recipe.broken_noise:
            wave = wave * in_blocks(length, draw, self.device)
        return (wave / wave.square().mean().sqrt().clamp(min=1e-09), track)

    def events(
        self, length: int, draw: np.random.Generator
    ) -> tuple[torch.Tensor, list]:
        out = torch.zeros(2, length, device=self.device)
        count = 1 + int(draw.poisson(draw.uniform(0.02, 0.5) * length / RATE))
        rows = one_of(
            draw,
            [
                rows
                for _, rows in sorted(
                    one_of(
                        draw, [groups for _, groups in sorted(self.bank.events.items())]
                    ).items()
                )
            ],
        )
        loudest = draw.uniform(*self.recipe.events_db)
        for _ in range(count):
            row = one_of(draw, rows)
            whole = self.bank.held(row["name"]).shape[1]
            size = min(whole, int(draw.uniform(0.3, 4.0) * RATE))
            event = self.bank.cut(
                row["name"], int(draw.integers(whole - size + 1)), size
            )
            edge = min(size // 4, EDGE)
            event[:, :edge] *= torch.linspace(0, 1, edge, device=self.device)
            event[:, -edge:] *= torch.linspace(1, 0, edge, device=self.device)
            event = turned(
                functional.pad(
                    event.expand(2, -1), (0, max(0, MOMENT - event.shape[1]))
                ),
                draw.uniform(-self.recipe.noise_varispeed, self.recipe.noise_varispeed),
            )
            event = (
                event
                / power_of_moments(event).max().sqrt().clamp(min=1e-09)
                * decibels(loudest + draw.uniform(-8, 0))
            )
            at = int(draw.integers(length))
            out[:, at : at + event.shape[1]] += event[:, : length - at]
        return (out, [rows[0]["group"], count, round(loudest, 1)])

    def in_its_place(self, length: int, draw: np.random.Generator) -> Apart | None:
        tracks = self.bank.places[one_of(draw, sorted(self.bank.places))]
        track = one_of(draw, sorted(tracks))
        stored, marks = tracks[track]
        first, last = one_of(draw, marks)
        whole = stored.shape[1]
        length = min(length, whole)
        start = int(
            np.clip(
                int(draw.uniform(first, last) * RATE) - int(draw.uniform(0, length)),
                0,
                whole - length,
            )
        )
        wave = (
            stored[:, start : start + length].to(self.device).float().expand(2, -1)
            / FULL
        )
        where = torch.zeros(length, device=self.device)
        for begin, end in marks:
            where[
                max(0, int(begin * RATE) - start) : max(0, int(end * RATE) - start)
            ] = 1
        level = wave.square().mean().sqrt()
        if not float(level) > 1e-06 or not where.any():
            return None
        if draw.random() < 0.5:
            wave = wave.flip(0)
        size = smooth_size(length)
        if draw.random() < self.recipe.toned:
            wave = torch.fft.irfft(
                torch.fft.rfft(wave, n=size)
                * tone(
                    torch.fft.rfftfreq(size, 1 / RATE, device=self.device), draw, 6.0
                ),
                n=size,
            )[:, :length]
        wave = (
            wave
            / wave.square().mean().sqrt()
            * decibels(draw.uniform(-self.recipe.level_db, self.recipe.level_db))
        )
        told = {
            "of": track,
            "kind": "in its place",
            "marked_seconds": round(float(where.sum()) / RATE, 1),
            "seconds": round(length / RATE),
        }
        return Apart(
            torch.stack((torch.zeros_like(wave), wave, torch.zeros_like(wave))),
            True,
            True,
            told,
            where,
        )

    def noises(
        self,
        length: int,
        own: float,
        loud: torch.Tensor,
        behind: float | None,
        draw: np.random.Generator,
    ) -> tuple[torch.Tensor, bool, dict]:
        recipe, total, notes = (
            self.recipe,
            torch.zeros(2, length, device=self.device),
            {},
        )
        quiet = own <= QUIET_ENOUGH_DB or (
            behind is not None and behind >= own + OVER_OWN_DB
        )
        if draw.random() >= recipe.noise:
            return (total, quiet, notes)
        lowest, highest = recipe.noise_db
        events = draw.random() < recipe.events and bool(self.bank.events)
        steady = draw.random() < recipe.steady or not events
        level = None
        if steady:
            askable = max(lowest, own + OVER_OWN_DB)
            level = (
                draw.uniform(askable, highest)
                if askable < highest and draw.random() < recipe.askable
                else draw.uniform(lowest, highest)
            )
            notes["steady"] = []
            for index in range(
                1 + int(draw.random() < 0.35) + int(draw.random() < 0.1)
            ):
                wave, told = self.steady_noise(length, draw)
                at = level - (draw.uniform(0, 15) if index else 0.0)
                total += wave * decibels(at)
                notes["steady"].append([told, round(at, 1)])
        if events:
            wave, notes["events"] = self.events(length, draw)
            total += wave
        known = (
            quiet
            if level is None
            else (quiet and behind is not None) or level >= own + OVER_OWN_DB
        )
        return (total * loud.sqrt(), known, notes)

    def gains(
        self, whole: torch.Tensor, draw: np.random.Generator
    ) -> tuple[torch.Tensor | None, dict]:
        recipe, notes = (self.recipe, {})
        around = (
            int(np.exp(draw.uniform(np.log(0.01), np.log(0.12))) * RATE) // 2 * 2 + 1
        )
        power = functional.avg_pool1d(
            whole.square().mean(0)[None, None], around, 1, around // 2
        )[0, 0]
        level, gain = (10 * torch.log10(power / loud_power(whole) + 1e-09), None)
        if draw.random() < recipe.pressed:
            over, ratio = (draw.uniform(-30, -6), draw.uniform(1.5, 8))
            gain = -(level - over).clamp(min=0) * (1 - 1 / ratio)
            notes["pressed"] = [round(over, 1), round(ratio, 1)]
        if draw.random() < recipe.gated:
            under, deep = (draw.uniform(-50, -25), draw.uniform(8, 60))
            shut = ((under - level) / 6).clamp(0, 1) * -deep
            gain = shut if gain is None else gain + shut
            notes["gated"] = [round(under, 1), round(deep, 1)]
        return (
            (
                None
                if gain is None
                else 10
                ** (
                    functional.avg_pool1d(
                        gain[None, None], 883, 1, 441, count_include_pad=False
                    )[0]
                    / 20
                )
            ),
            notes,
        )

    def draw(self, draw: np.random.Generator) -> Apart:
        while True:
            made = self.tried(draw)
            if made:
                return made

    def tried(self, draw: np.random.Generator) -> Apart | None:  # noqa: C901
        recipe = self.recipe
        length = int(draw.uniform(*recipe.seconds) * RATE)
        if self.bank.places and draw.random() < recipe.in_place:
            return self.in_its_place(length, draw)
        of_band = bool(self.bank.bands) and draw.random() < recipe.bands
        clean, told = (self.band if of_band else self.voices)(length, draw)
        loud = loud_power(clean)
        if not float(loud) > 1e-09:
            return None
        deep = torch.zeros_like(clean) if of_band else under_the_lowest_note(clean)
        clean = clean - deep
        behind = torch.zeros_like(clean)
        if not of_band and self.bank.bands and (draw.random() < recipe.behind):
            behind, told["behind"] = self.band_behind(clean, told.get("place"), draw)
        reverb, room = (torch.zeros_like(clean), None)
        size = smooth_size(length + TAIL)
        if not of_band and draw.random() < recipe.reverb:
            echo, told["reverb"] = self.echo(draw)
            hertz = torch.fft.rfftfreq(size, 1 / RATE, device=self.device)
            told["wet_db"] = round(draw.uniform(*recipe.wet_db), 1)
            room = (
                torch.fft.rfft(echo, n=size)
                * tone(hertz, draw, 6.0)
                * decibels(told["wet_db"])
            )
            reverb = torch.fft.irfft(torch.fft.rfft(clean, n=size) * room, n=size)[
                :, :length
            ]
        noise, known, notes = self.noises(
            length,
            told["own"],
            loud,
            told["behind"][1] if "behind" in told else None,
            draw,
        )
        if not told["dry"] and (not known):
            return None
        noise = noise + deep + behind
        if room is not None and draw.random() < recipe.noise_in_the_room:
            noise = (
                noise
                + torch.fft.irfft(torch.fft.rfft(noise, n=size) * room, n=size)[
                    :, :length
                ]
            )
        stems = torch.stack((reverb, noise, clean))
        gain, pressed = self.gains(stems.sum(0), draw)
        if gain is not None:
            stems = stems * gain
        if (toned := (draw.random() < recipe.toned)) | (
            dull := (draw.random() < recipe.dull)
        ):
            whole = smooth_size(length)
            hertz = torch.fft.rfftfreq(whole, 1 / RATE, device=self.device)
            curve = tone(hertz, draw, 6.0) if toned else torch.ones_like(hertz)
            if dull:
                curve = curve / (1 + (hertz / draw.uniform(9000, 19500)) ** 40).sqrt()
            stems = torch.fft.irfft(torch.fft.rfft(stems, n=whole) * curve, n=whole)[
                ..., :length
            ]
        if draw.random() < recipe.mono:
            stems = stems.mean(1, keepdim=True).expand(-1, 2, -1)
        elif draw.random() < 0.5:
            stems = stems.flip(1)
        level = stems.sum(0).square().mean().sqrt()
        if not float(level) > 1e-06:
            return None
        return Apart(
            stems / level * decibels(draw.uniform(-recipe.level_db, recipe.level_db)),
            told["dry"],
            known,
            {**told, **notes, **pressed, "seconds": round(length / RATE)},
        )
