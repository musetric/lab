# ruff: noqa: PLR2004
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch
from torch.nn import functional

from musetric_toolkit.stem_sources.clean.guaranteed import HEARD_DB
from musetric_toolkit.stem_sources.clean.stems_apart import loud_power
from musetric_toolkit.stem_training.song_unet import RATE
from musetric_toolkit.stem_training.two_loudnesses import (
    OCTAVES_HZ,
    octave_of,
    quietest,
)

if TYPE_CHECKING:
    from pathlib import Path

FFT, OCTAVES = (4096, len(OCTAVES_HZ) + 1)
OVER_OWN_DB, OVER_LEFT_DB, MOMENT_S, LOWEST_MOMENTS = (10.0, 15.0, 0.5, 0.2)
STEP, STEPS_READ, STEPS_APART = (RATE // 100, 10, 4)
CELL = STEP * STEPS_APART
READ_BEFORE = (STEP * (STEPS_READ - 1) + FFT - 1) // CELL
BESIDE_CELLS, ECHO_CELLS = (2, 12)
DEAD_MOMENT = 1e-16
RULED = slice(4, 8)
QUANTILE, SILENT_DB, SOUNDS_WITHIN_DB, RESTS_OFF_DB, LEAST_READ = (
    0.05,
    -115.0,
    20.0,
    3.0,
    20,
)
ROUNDED_DB, CUT_OCTAVES = (-93.0, slice(2, 7))
OCTAVE_HZ = np.diff([0.0, *OCTAVES_HZ, RATE / 2])
OPEN_REST_DB, REST_MOMENTS, PLAYS_WITHIN_DB = (-110.0, 10, 30.0)
BETWEEN_FRAMES, BETWEEN_SHARE, FEW_BINS = (21, 0.2, 16)
BY_RESTS, UNDER_THE_PLAYING, BY_MOMENT = (
    "its open rests",
    "under the playing",
    "between the partials, moment by moment",
)
BY_THE_RULE, IN_RESTS = (
    (
        "none, by the reviewer's rule on synthesisers; what "
        "its file holds in the rests stands for it"
    ),
    0.9,
)
FADES_BACK, FADES_BY_DB = (round(1.0 * RATE / CELL), 3.0)
MOST_ROUNDING_DB, UNDER_THE_PARTIALS, FLOOR_SEEN = (-95.0, slice(5, 7), slice(7, 9))
BY_THE_CUT, ROOM_AROUND, REST_UNDER_DB = (
    "what the cut leaves of the room, moment by moment",
    round(1.0 * RATE / CELL),
    20.0,
)
TRULY_TAKEN_DB = (
    (0.0, 8.4),
    (10.0, 5.6),
    (20.0, 3.4),
    (30.0, 3.2),
    (40.0, 1.5),
    (50.0, 0.7),
    (60.0, 0.0),
)
APART_DB, SURELY_LOW_DB, FLOOR_QUANTILE, FLOOR_WITHIN_DB = (3.0, -60.0, 0.005, 3.0)


def octave_powers(wave: torch.Tensor, hop: int = FFT // 2) -> torch.Tensor:
    window = torch.hann_window(FFT, device=wave.device)
    power = (
        torch.stft(wave, FFT, hop, window=window, center=False, return_complex=True)
        .abs()
        .square()
        .mean(0)
        * 2
        / (FFT * window.square().sum())
    )
    octave = octave_of(torch.arange(len(power), device=wave.device) * RATE / FFT)
    return power.new_zeros(OCTAVES, power.shape[1]).index_add_(0, octave, power)


def in_decibels(power: torch.Tensor) -> torch.Tensor:
    return 10 * torch.log10(power + 1e-20)


def noise_in_rests(wave: torch.Tensor, loud: float) -> list[float]:
    powers = octave_powers(wave, STEP)
    level, every = (in_decibels(powers.sum(0) / loud)[None], STEPS_READ // 2)
    rests = (functional.max_pool1d(level, STEPS_READ, every)[0] < HEARD_DB) & (
        -functional.max_pool1d(-level, STEPS_READ, every)[0] > OPEN_REST_DB
    )
    if int(rests.sum()) < REST_MOMENTS:
        raise ValueError("no open rest")
    own = (
        functional.avg_pool1d(powers[None], STEPS_READ, every)[0][:, rests]
        .median(1)
        .values
        / loud
    )
    return (10 * torch.log10(own + 1e-16)).tolist()


def fades_into(level: torch.Tensor, cut: torch.Tensor) -> torch.Tensor:
    levels, silent = (level.tolist(), cut.tolist())
    fades = torch.zeros_like(cut)
    for end in (
        at for at in range(1, len(silent)) if silent[at] and (not silent[at - 1])
    ):
        first, loudest = (end - 1, levels[end - 1])
        while (before := range(max(0, first - FADES_BACK), first)) and levels[
            (higher := max(before, key=levels.__getitem__))
        ] >= loudest + FADES_BY_DB:
            first, loudest = (higher, levels[higher])
        fades[first:end] = first < end - 1
    return fades


def by_moments(wave: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    powers = functional.avg_pool1d(
        octave_powers(wave, STEP)[None], STEPS_READ, STEPS_APART
    )[0]
    level = in_decibels(powers.sum(0))
    rounded = torch.from_numpy(10 ** (ROUNDED_DB / 10) * OCTAVE_HZ / (RATE / 2)).to(
        powers
    )[:, None]
    return (
        powers,
        level,
        (level <= SILENT_DB) | (powers < rounded)[CUT_OCTAVES].all(0),
    )


def under_the_playing(wave: torch.Tensor) -> torch.Tensor:
    window = torch.hann_window(FFT, device=wave.device)
    power = (
        torch.stft(
            wave, FFT, CELL // 2, window=window, center=False, return_complex=True
        )
        .abs()
        .square()
        .mean(0)
        / window.square().sum()
    )
    plays = functional.max_pool1d(power.sum(0)[None], 5, 1, 2)[
        0
    ] * 2 / FFT > loud_power(wave) * 10 ** (-PLAYS_WITHIN_DB / 10)
    _, level, cut = by_moments(wave)
    stays = (
        plays
        & ~fades_into(level, cut)[
            (torch.arange(len(plays), device=wave.device) // 2).clamp(
                max=len(level) - 1
            )
        ]
    )
    cells = quietest(power[:, plays])
    if int(stays.sum()) >= LEAST_READ:
        cells = torch.maximum(cells, quietest(power[:, stays]))
    return (
        cells.new_zeros(OCTAVES).index_add_(
            0,
            octave_of(torch.arange(len(cells), device=wave.device) * RATE / FFT),
            cells,
        )
        * 2
        / FFT
        * 10 ** (RESTS_OFF_DB / 10)
    )


def between_the_partials(wave: torch.Tensor) -> torch.Tensor:
    cells, window = (
        cells_of(wave.shape[1]),
        torch.hann_window(FFT, device=wave.device),
    )
    power = (
        torch.stft(wave, FFT, CELL // 2, window=window, return_complex=True)
        .abs()
        .square()
        .mean(0)
        / window.square().sum()
    )
    around = BETWEEN_FRAMES // 2
    even = functional.avg_pool1d(
        functional.pad(power[None], (around - 1, around + 2), mode="replicate"),
        BETWEEN_FRAMES,
        2,
    )[0][:, :cells]
    octave = octave_of(torch.arange(len(even), device=wave.device) * RATE / FFT)
    each = [even[octave == one] for one in range(OCTAVES)]
    lowest = [
        (
            bins.quantile(BETWEEN_SHARE, 0) * 10 ** (RESTS_OFF_DB / 10)
            if len(bins) > FEW_BINS
            else bins.mean(0)
        )
        for bins in each
    ]
    return torch.stack(
        [level * len(bins) * 2 / FFT for level, bins in zip(lowest, each, strict=False)]
    )


def open_rests(level: torch.Tensor, loud: torch.Tensor) -> torch.Tensor:
    lowest, low = torch.quantile(
        level[:: len(level) // 100000 + 1], level.new_tensor([FLOOR_QUANTILE, QUANTILE])
    ).tolist()
    openly = (
        low < float(in_decibels(loud)) - SOUNDS_WITHIN_DB
        and low - lowest < FLOOR_WITHIN_DB
    )
    return (level < low + FLOOR_WITHIN_DB) & openly


def cells_of(samples: int) -> int:
    return -(-samples // CELL)


@dataclass(frozen=True)
class Own:
    power: np.ndarray
    known: np.ndarray

    @classmethod
    def even(cls, power: np.ndarray, known: np.ndarray, cells: int) -> Own:
        return cls(
            np.repeat(power[:, None], cells, 1), np.repeat(known[:, None], cells, 1)
        )

    @classmethod
    def nothing(cls, cells: int) -> Own:
        return cls.even(np.zeros(OCTAVES), np.ones(OCTAVES, bool), cells)

    @classmethod
    def read(cls, path: Path) -> Own:
        with np.load(path) as held:
            return cls(10 ** (held["own_db"].astype(np.float64) / 10), held["known"])

    def write(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            own_db=(10 * np.log10(self.power + 1e-20)).astype(np.float32),
            known=self.known,
        )

    @property
    def cells(self) -> int:
        return self.power.shape[1]

    def heard_at(self, samples: np.ndarray, faster: float = 1.0) -> Own:
        first, last = (
            np.floor(samples / CELL).astype(int),
            np.floor((samples + faster * CELL - 1) / CELL).astype(int),
        )
        inside = (last >= 0) & (first < self.cells)
        at = np.stack(
            [
                np.clip(np.minimum(first + step, last), 0, self.cells - 1)
                for step in range(3)
            ]
        )
        return Own(
            np.where(inside, self.power[:, at].max(1), 0.0),
            np.where(inside, self.known[:, at].all(1), True),
        )

    def beside(self, other: Own, first: int = 0) -> Own:
        power, known = (self.power.copy(), self.known.copy())
        where = slice(first, first + other.cells)
        power[:, where], known[:, where] = (
            np.maximum(power[:, where], other.power),
            known[:, where] & other.known,
        )
        return Own(power, known)

    def together(self, other: Own, louder: float = 1.0) -> Own:
        return Own(self.power + other.power * louder, self.known & other.known)

    def louder(self, by: np.ndarray | float) -> Own:
        return Own(
            self.power * (by[:, None] if isinstance(by, np.ndarray) else by), self.known
        )

    def higher(self, semitones: float) -> Own:
        at = np.clip(np.arange(OCTAVES) - semitones / 12, 0, OCTAVES - 1)
        low = np.floor(at + 0.001).astype(int)
        high, share = (
            np.minimum(low + 1, OCTAVES - 1),
            np.clip(at - low, 0, 1)[:, None],
        )
        logs = np.log(self.power + 1e-30)
        return Own(
            np.exp(logs[low] * (1 - share) + logs[high] * share),
            self.known[low] & (self.known[high] | (share < 0.001)),
        )

    def echoed(self) -> Own:
        def before(values, step):
            return values[:, np.maximum(np.arange(self.cells) - step, 0)]

        return Own(
            np.max([before(self.power, step) for step in range(ECHO_CELLS + 1)], 0),
            np.all([before(self.known, step) for step in range(ECHO_CELLS + 1)], 0),
        )


@dataclass(frozen=True)
class OwnNoise:
    db: list[float]
    by_moment: Own
    doubts: list[tuple[int, float, float]]


def own_noise(  # noqa: C901
    wave: torch.Tensor,
    proof: str = BY_MOMENT,
    loud: float | None = None,
    at_its_rounding: bool = False,
) -> OwnNoise:
    def told(power):
        return [round(value, 1) for value in (10 * torch.log10(power + 1e-16)).tolist()]

    powers, level, cut = by_moments(wave)
    if cut.all():
        raise ValueError("nothing but silence")
    reach = (
        READ_BEFORE + BESIDE_CELLS,
        cells_of(wave.shape[1]) - len(cut) + BESIDE_CELLS,
    )

    def most_around(values):
        return functional.max_pool1d(
            functional.pad(values, reach), READ_BEFORE + 2 * BESIDE_CELLS + 1, 1
        )

    sounds = most_around((~cut).float()[None])[0] > 0
    in_the_cut = most_around(powers * cut) * ~sounds
    surely_low = (float(loud_power(wave)) if loud is None else loud) * 10 ** (
        SURELY_LOW_DB / 10
    )
    if proof == BY_MOMENT:
        own = between_the_partials(wave)
        middle = own[:, sounds].median(1).values
        return OwnNoise(
            told(middle),
            Own(
                *(
                    value.cpu().numpy()
                    for value in (
                        own * sounds + in_the_cut,
                        ~sounds | (own <= surely_low),
                    )
                )
            ),
            [],
        )
    if proof == BY_THE_RULE:
        if not cut.any():
            raise ValueError(
                "a synthesiser without a silent rest does not tell what its file holds"
            )
        own = powers[:, cut].quantile(IN_RESTS, dim=1)
        return OwnNoise(
            told(own),
            Own(
                own[:, None].expand(-1, cells_of(wave.shape[1])).cpu().numpy(),
                np.ones((OCTAVES, cells_of(wave.shape[1])), bool),
            ),
            [],
        )
    own, doubts = (under_the_playing(wave), [])
    if at_its_rounding:
        rounding = torch.from_numpy(
            10 ** (MOST_ROUNDING_DB / 10) * OCTAVE_HZ / (RATE / 2)
        ).to(own)
        if (own > rounding)[FLOOR_SEEN].any():
            raise ValueError(
                "over 4 kHz, where its floor is seen, it lies over "
                "the rounding of the file"
            )
        own[UNDER_THE_PARTIALS] = torch.minimum(own, rounding)[UNDER_THE_PARTIALS]
    known = own <= surely_low
    alive = (
        functional.max_pool1d(cut.float()[None], 2 * READ_BEFORE + 1, 1, READ_BEFORE)[0]
        == 0
    ) & ~fades_into(level, cut)
    if proof == BY_RESTS and int(alive.sum()) >= LEAST_READ:
        own = torch.minimum(
            own,
            powers[:, alive].kthvalue(int(QUANTILE * int(alive.sum())) + 1, 1).values,
        )
        known, at_rest = (own <= surely_low, open_rests(level[alive], loud_power(wave)))
        if at_rest.any():
            beside = powers[:, alive][:, at_rest].median(1).values
            apart = in_decibels(beside) - in_decibels(own) > APART_DB
            doubts = [
                (octave, told(beside)[octave], told(own)[octave])
                for octave in apart.nonzero()[:, 0].tolist()
            ]
            own, known = (torch.where(apart, beside, own), torch.ones_like(known))
    return OwnNoise(
        told(own),
        Own(
            *(
                value.cpu().numpy()
                for value in (
                    own[:, None] * sounds + in_the_cut,
                    known[:, None] | ~sounds,
                )
            )
        ),
        doubts,
    )


def room_beside(taken: torch.Tensor, rests: torch.Tensor) -> torch.Tensor:
    size = 2 * ROOM_AROUND + 1
    around = functional.avg_pool1d(
        taken[None], size, 1, ROOM_AROUND, count_include_pad=False
    )[0]
    at = rests.nonzero()[:, 0]
    if len(at) < LEAST_READ:
        return around
    share = functional.avg_pool1d(rests[None, None].to(taken), size, 1, ROOM_AROUND)[0]
    resting = functional.avg_pool1d((taken * rests)[None], size, 1, ROOM_AROUND)[
        0
    ] / share.clamp(min=1e-09)
    moments = torch.arange(taken.shape[1], device=taken.device)
    later = torch.searchsorted(at, moments).clamp(max=len(at) - 1)
    before = (later - 1).clamp(min=0)
    nearest = torch.where(
        (moments - at[before]).abs() <= (at[later] - moments).abs(),
        at[before],
        at[later],
    )
    return torch.maximum(around, resting[:, nearest])


def left_by_the_cut(
    recording: torch.Tensor, cleaned: torch.Tensor, room: list[float] | None = None
) -> Own:
    voice, taken = (
        by_moments(wave)[0].double() for wave in (cleaned, recording - cleaned)
    )
    rests = (in_decibels(voice.sum(0)) < in_decibels(taken.sum(0)) - REST_UNDER_DB) & (
        taken.sum(0) > DEAD_MOMENT
    )
    there = room_beside(taken, rests)
    if room:
        there = torch.maximum(there, 10 ** (voice.new_tensor(room) / 10)[:, None])
    over = 10 * torch.log10((voice / there.clamp(min=1e-20)).clamp(min=1e-20))
    gone = torch.from_numpy(
        np.interp(over.cpu().numpy(), *zip(*TRULY_TAKEN_DB, strict=False))
    )
    left = torch.minimum(there * 10 ** (-gone.to(there) / 10), voice)
    reach = (
        READ_BEFORE + BESIDE_CELLS,
        cells_of(cleaned.shape[1]) - left.shape[1] + BESIDE_CELLS,
    )
    power = (
        functional.max_pool1d(
            functional.pad(left, reach)[None], READ_BEFORE + 2 * BESIDE_CELLS + 1, 1
        )[0]
        .cpu()
        .numpy()
    )
    return Own(power, np.ones_like(power, bool))


def lowest_moments(noise: torch.Tensor) -> np.ndarray | None:
    powers, moment = (octave_powers(noise), max(1, round(MOMENT_S * RATE / (FFT // 2))))
    even = functional.avg_pool1d(
        powers[None], moment, moment, ceil_mode=True, count_include_pad=False
    )[0]
    sounds = even[:, even.sum(0) > 0]
    return (
        torch.quantile(sounds, LOWEST_MOMENTS, dim=1).cpu().numpy()
        if sounds.shape[1]
        else None
    )


def counted_octaves(noise: torch.Tensor, own: np.ndarray) -> np.ndarray:
    lowest = lowest_moments(noise)
    return (
        np.zeros(own.shape, bool)
        if lowest is None
        else (lowest >= own.T * 10 ** (OVER_OWN_DB / 10)).T
    )
