# ruff: noqa: PLR2004
from __future__ import annotations

import argparse
import copy
import itertools
import json
from collections import Counter
from functools import cache
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional

from musetric_toolkit.stem_sources.clean.beside import give_way
from musetric_toolkit.stem_sources.clean.stems_apart import loud_power
from musetric_toolkit.stem_training.asked import TOLD, share_at
from musetric_toolkit.stem_training.manifest import say, setting
from musetric_toolkit.stem_training.noise_hand import (
    evened,
    over_the_noise,
    taken_by_hand,
)
from musetric_toolkit.stem_training.noise_lesson import (
    BAND,
    BREATH,
    COUNTED_FROM_HZ,
    SOLO,
    TESTING,
    VOICE,
    LessonRecipe,
    NoiseLesson,
    Recordings,
    SteadyNoises,
    by_people,
    from_hertz,
    heard,
    listed,
    longest_s,
    noise_alone,
    not_heard,
    played_along,
)
from musetric_toolkit.stem_training.noise_taker import BLOCK_SECONDS
from musetric_toolkit.stem_training.own_noise import (
    CELL,
    OCTAVES,
    Own,
    cells_of,
    counted_octaves,
)
from musetric_toolkit.stem_training.review import WAITS
from musetric_toolkit.stem_training.song_unet import RATE
from musetric_toolkit.stem_training.two_loudnesses import (
    DEAD,
    NOISE,
    SOUND,
    TwoLoudnesses,
    TwoLoudnessesConfig,
    octave_of,
    quietest,
)

if __name__ == "__main__":
    give_way()
FFT, HOP = (4096, 882)
LEVELS_DB = (-32.0, -42.0, -52.0)
CUT_AT_DB = LEVELS_DB[1]
NOTHING = 1e-20
SECONDS, MOMENT, EDGE_FRAMES = (40.0, 5, 6)
EDGES_HZ = (60.0, 125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0, 8000.0, 12000.0)
REST, LOUD_SINGING, PLAYING, BREATHING, WHISPERING = (
    "rest",
    "loud singing",
    "playing",
    "breath",
    "whisper",
)
REST_DB, LOUD_DB, BREATH_DB, BREATHS_APART_S = (-60.0, -10.0, -28.0, 1.0)
PARTIAL_DB, BESIDE_BINS, PARTIALS_HZ = (25.0, (5, 10), (150.0, 5000.0))
FOLLOWS_OVER_DB, FOLLOWS_MOMENTS, LEAST_HALVES = (0.0, 20, 8)
WITHIN_DB, SECOND = (3.0, 50)
AS_IT_IS, NO_RESTS, MOVING, GATED, PRESSED = (
    "as it is",
    "without rests",
    "the noise moves",
    "behind a gate",
    "through a compressor",
)
WAYS_DB = {
    AS_IT_IS: LEVELS_DB,
    **dict.fromkeys((NO_RESTS, MOVING, GATED, PRESSED), LEVELS_DB[:2]),
}
HELD, HELD_S, SHUT_S, ALONE = ("behind a gate that holds", 0.5, 0.3, "the noise alone")
SILENT, HAZE = ("decides_nothing", "its_own_noise_under_its_singing_db")
TOP_HZ, BLOCK_HZ, BLOCK_MOMENTS = ((12000.0, 20000.0), 1000.0, 2 * MOMENT)
TOP_MIDDLE_DB, HOLE_DB, MOST_HOLES, DEEP_DB, QUARTER = (
    (-1.0, 3.0),
    -3.0,
    0.01,
    22.0,
    0.2877,
)
DEEP_HZ, LONG_HELD = (
    {"1 to 2 kHz": (1000.0, 2000.0), "2 to 4 kHz": (2000.0, 4000.0)},
    ("clarinet", "oboe", "horn", "trumpet", "baritone"),
)
SEAMS_HZ, BY_THE_SEAM_HZ, MOST_AT_A_SEAM_DB = (
    tuple(band * RATE / 8 for band in (1, 2, 3)),
    (40.0, 700.0),
    3.0,
)
HARD = (LOUD_SINGING, NO_RESTS, MOVING, GATED, PRESSED)
LEAST_OCTAVES, LEAST_PEOPLE, NEARER_WITH = (50, 3, 2 / 3)
MIDDLE = [octave for octave, low in enumerate(EDGES_HZ[:-1]) if 1000 <= low < 4000]
MOVES_DB, MOVES_S, MOVED_DB = (8.0, 1.7, 1.5)
GATE_OPENS_DB, GATE_DEPTH_DB, GATE_HOLDS_S, GATE_RISES_S, GATE_FALLS_S = (
    -40.0,
    (45.0, 70.0),
    0.03,
    (0.12, 0.2),
    (0.7, 1.2),
)
PRESSED_RATIO, PRESSED_OVER_DB, PRESSED_TAKES_S, PRESSED_BACK_S = (
    2.0,
    24.0,
    0.03,
    (0.35, 0.6),
)
STEP = RATE // 100
EDGE_FFT, SINGS_DB, OPEN_UNDER_DB, EVEN_FRAMES = (1024, -30.0, 10.0, 51)
EDGE_MOMENTS, APART_MOMENTS, STEP_MOMENTS, STEP_WITHIN = (15, 20, 2, 40)


def in_octaves(power: torch.Tensor) -> torch.Tensor:
    hertz = torch.arange(power.shape[-2], device=power.device) * RATE / FFT
    return torch.stack(
        [
            power[..., (hertz >= low) & (hertz < high), :].sum(-2)
            for low, high in itertools.pairwise(EDGES_HZ)
        ],
        -2,
    )


def power_of(wave: torch.Tensor) -> torch.Tensor:
    window = torch.hann_window(FFT, device=wave.device)
    return (
        torch.stft(wave, FFT, HOP, window=window, return_complex=True)
        .abs()
        .square()
        .mean(0)
        / window.square().sum()
    )


def db(power: torch.Tensor) -> torch.Tensor:
    return 10 * torch.log10(power + 1e-20)


@torch.no_grad()
def told_by(model: TwoLoudnesses, wave: torch.Tensor, batch: int = 4) -> torch.Tensor:
    level, frames, length = (
        wave.square().mean().sqrt(),
        model.config.frames,
        wave.shape[1],
    )
    wave, step = (
        functional.pad(wave / level, (0, model.config.window)),
        (frames - 2 * EDGE_FRAMES) // 2,
    )
    total, weight = (
        wave.new_zeros(2, FFT // 2 + 1, wave.shape[1] // HOP + 1 + frames),
        wave.new_zeros(wave.shape[1] // HOP + 1 + frames),
    )
    rise = torch.minimum(
        torch.arange(frames, device=wave.device),
        torch.arange(frames - 1, -1, -1, device=wave.device),
    ).float()
    fade, long = ((rise - EDGE_FRAMES + 1).clamp(min=0.001), BLOCK_SECONDS * RATE)
    ahead = functional.pad(wave, (EDGE_FRAMES * HOP, model.config.window))
    for firsts in torch.arange(0, length // HOP + EDGE_FRAMES + 1, step).split(batch):
        starts = [int(first) * HOP for first in firsts]
        begins = [
            max(0, min(start + model.config.window // 2 - long // 2, length - long))
            for start in starts
        ]
        blocks = [wave[:, begin : min(length, begin + long)] for begin in begins]
        levels, quiet = (
            torch.stack(parts)
            for parts in (
                [model.song_levels(block) for block in blocks],
                [quietest(model.power_of(block)) for block in blocks],
            )
        )
        within = torch.tensor(
            [
                start - EDGE_FRAMES * HOP - begin
                for start, begin in zip(starts, begins, strict=False)
            ],
            device=wave.device,
            dtype=torch.float32,
        )
        told = model.told(
            torch.stack(
                [ahead[:, start : start + model.config.window] for start in starts]
            ),
            levels,
            within,
            quiet,
        )
        for first, part in zip(firsts.tolist(), told, strict=False):
            total[..., first : first + frames] += (part + 1e-20).log() * fade
            weight[first : first + frames] += fade
    whole = slice(EDGE_FRAMES, EDGE_FRAMES + length // HOP + 1)
    return (total[..., whole] / weight[whole]).exp() * level**2


def regions(clean: torch.Tensor, kind: str) -> dict[str, torch.Tensor]:
    power = power_of(clean)
    level = db(
        functional.avg_pool1d(
            power.sum(0)[None, None], MOMENT, 1, MOMENT // 2, count_include_pad=False
        )[0, 0]
        * 2
        / FFT
        / loud_power(clean)
    )
    sounds = {
        VOICE: (LOUD_SINGING, LOUD_DB),
        SOLO: (PLAYING, -30.0),
        BAND: (PLAYING, -30.0),
    }
    name, least = sounds.get(kind, (kind, -30.0))
    return {REST: level < REST_DB, name: level > least}


def at_partials(
    told: torch.Tensor, true: torch.Tensor, clean: torch.Tensor
) -> float | None:
    power = power_of(clean)
    near, far = BESIDE_BINS
    low, high = (round(hertz * FFT / RATE) for hertz in PARTIALS_HZ)

    def beside(values):
        return torch.stack(
            [
                values.roll(shift, 0)
                for shift in (*range(-far, -near + 1), *range(near, far + 1))
            ]
        ).mean(0)

    middle = (
        functional.max_pool2d(power[None, None], (2 * near + 1, 1), 1, (near, 0))[0, 0]
        == power
    )
    stands = (
        middle
        & (power > beside(power) * 10 ** (PARTIAL_DB / 10))
        & (power > power.max() * 1e-05)
    )
    stands[:low], stands[high:] = (False, False)
    if int(stands.sum()) < 50:
        return None

    def ratio(values):
        return float(db(values[stands].mean()) - db(beside(values)[stands].mean()))

    return ratio(told) - ratio(true)


def wholly(counted: torch.Tensor, frames: int) -> torch.Tensor:
    return functional.avg_pool1d(counted.float()[None], frames, frames)[0] > 0.999


def follows(
    told: torch.Tensor, true: torch.Tensor, clean: torch.Tensor, counted: torch.Tensor
) -> list[float]:
    def moments(power):
        return functional.avg_pool1d(in_octaves(power)[None], MOMENT, MOMENT)[0]

    said, laid, sound = (moments(power) for power in (told, true, power_of(clean)))
    slopes, there = ([], wholly(counted, MOMENT))
    for octave in there.any(1).nonzero()[:, 0].tolist():
        heard_over = db(sound[octave]) - db(laid[octave, there[octave]].mean())
        where = there[octave] & (heard_over > FOLLOWS_OVER_DB)
        if int(where.sum()) < FOLLOWS_MOMENTS or float(heard_over[where].std()) < 3:
            continue
        x, y = (heard_over[where], (db(said[octave]) - db(laid[octave]))[where])
        slopes.append(
            float(
                ((x - x.mean()) * (y - y.mean())).sum() / (x - x.mean()).square().sum()
            )
        )
    return slopes


def moves_along(
    told: torch.Tensor, true: torch.Tensor, counted: torch.Tensor
) -> list[float]:
    said, laid = (
        db(functional.avg_pool1d(in_octaves(power)[None], SECOND // 2, SECOND // 2)[0])
        for power in (told, true)
    )
    shares, there = ([], wholly(counted, SECOND // 2))
    for octave in (there.sum(1) >= LEAST_HALVES).nonzero()[:, 0].tolist():
        x, y = (
            part[octave, there[octave]] - part[octave, there[octave]].mean()
            for part in (laid, said)
        )
        if float(x.std()) >= MOVED_DB:
            shares.append(float((x * y).sum() / x.square().sum()))
    return shares


def even_level(wave: torch.Tensor, steps: int) -> np.ndarray:
    level = functional.avg_pool1d(
        wave.square().mean(0)[None, None, : wave.shape[1] // STEP * STEP], STEP, STEP
    )
    return (
        (
            10
            * torch.log10(
                functional.avg_pool1d(
                    level, 2 * steps + 1, 1, steps, count_include_pad=False
                )[0, 0]
                / loud_power(wave)
                + 1e-12
            )
        )
        .cpu()
        .numpy()
    )


def gain_of(levels_db: np.ndarray, like: torch.Tensor) -> torch.Tensor:
    return 10 ** (
        functional.interpolate(
            torch.from_numpy(levels_db)[None, None].to(like.device, torch.float32),
            size=like.shape[1],
            mode="linear",
            align_corners=False,
        )[0, 0]
        / 20
    )


def slow_gate(
    clean: torch.Tensor, draw: np.random.Generator, holds_s: float = GATE_HOLDS_S
) -> torch.Tensor:
    depth, rise, fall = (
        draw.uniform(*GATE_DEPTH_DB),
        draw.uniform(*GATE_RISES_S) * 100,
        draw.uniform(*GATE_FALLS_S) * 100,
    )
    level, now, held, gains = (even_level(clean, 2), 0.0, 0, [])
    for loud in level > GATE_OPENS_DB:
        held = round(holds_s * 100) if loud else held - 1
        now = (
            min(0.0, now + depth / rise)
            if held >= 0
            else max(-depth, now - depth / fall)
        )
        gains.append(now)
    return gain_of(np.array(gains), clean)


def even_compressor(clean: torch.Tensor, draw: np.random.Generator) -> torch.Tensor:
    back, now, gains = (draw.uniform(*PRESSED_BACK_S), 0.0, [])
    for want in np.maximum(even_level(clean, 3) + PRESSED_OVER_DB, 0) * (
        1 - 1 / PRESSED_RATIO
    ):
        now = want + (now - want) * np.exp(
            -0.01 / (PRESSED_TAKES_S if want > now else back)
        )
        gains.append(-now)
    return gain_of(np.array(gains), clean)


def restless(noise: torch.Tensor, draw: np.random.Generator) -> torch.Tensor:
    marks = draw.uniform(
        -MOVES_DB, MOVES_DB, max(4, round(noise.shape[1] / RATE / MOVES_S))
    )
    at = np.linspace(0, len(marks) - 1, noise.shape[1] // STEP)
    before = np.minimum(at.astype(int), len(marks) - 2)
    turned = (1 - np.cos(np.pi * (at - before))) / 2
    return gain_of(marks[before] * (1 - turned) + marks[before + 1] * turned, noise)


def counts(noise: torch.Tensor, own: Own, top_hz: float) -> torch.Tensor:
    octaves = octave_of(
        torch.tensor(
            [(low * high) ** 0.5 for low, high in itertools.pairwise(EDGES_HZ)]
        )
    ).numpy()
    ours = (
        counted_octaves(noise, own.power)[octaves]
        & (np.array(EDGES_HZ[1:]) <= top_hz)[:, None]
    )
    frames = np.arange(1 + noise.shape[1] // HOP) * HOP // CELL
    return torch.from_numpy(ours[:, np.minimum(frames, own.cells - 1)]).to(noise.device)


def counts_at_the_top(noise: torch.Tensor, own: Own, top_hz: float) -> torch.Tensor:
    ours = counted_octaves(noise, own.power)[
        int(octave_of(torch.tensor(TOP_HZ[0]))) :
    ].all(0) & (top_hz >= TOP_HZ[1])
    frames = np.arange(1 + noise.shape[1] // HOP) * HOP // CELL
    return torch.from_numpy(ours[np.minimum(frames, own.cells - 1)]).to(noise.device)


def in_blocks(  # noqa: PLR0913
    told: torch.Tensor,
    true: torch.Tensor,
    clean: torch.Tensor,
    where: torch.Tensor,
    hertz: tuple[float, float],
    wide_hz: float,
) -> tuple[torch.Tensor, ...]:
    low, high, wide = (round(value * FFT / RATE) for value in (*hertz, wide_hz))
    said, laid, sound = (
        power[low:high]
        .unfold(0, wide, wide)
        .unfold(1, BLOCK_MOMENTS, BLOCK_MOMENTS)
        .flatten(2)
        for power in (told, true, clean)
    )
    return (
        db(said.mean(2)) - db(laid.mean(2)),
        wholly(where[None], BLOCK_MOMENTS).expand(said.shape[:2]),
        db(sound.quantile(0.25, 2) / QUARTER) - db(laid.mean(2)) > DEEP_DB,
    )


def times_of(off: torch.Tensor) -> dict[float, int]:
    return dict(
        sorted(Counter(round(value, 1) + 0.0 for value in off.tolist()).items())
    )


def at_the_top(
    told: torch.Tensor, true: torch.Tensor, clean: torch.Tensor, where: torch.Tensor
) -> dict[str, dict]:
    off, there, deep = in_blocks(told, true, clean, where, TOP_HZ, BLOCK_HZ)
    holes = there & ~deep & (off < HOLE_DB)
    return {
        "top": times_of(off[there & ~deep]),
        "top_touching": int((holes[:, 1:] & holes[:, :-1]).sum()),
        "top_deep": times_of(off[there & deep]),
    }


def deep_under_the_haze(
    told: torch.Tensor,
    true: torch.Tensor,
    clean: torch.Tensor,
    counted: torch.Tensor,
    where: torch.Tensor,
) -> dict[str, dict]:
    found = {}
    for name, (low, high) in DEEP_HZ.items():
        off, there, deep = in_blocks(
            told,
            true,
            clean,
            where & counted[EDGES_HZ.index(low)],
            (low, high),
            high - low,
        )
        found[name] = times_of(off[there & deep])
    return found


def at_the_seams(
    told: torch.Tensor,
    true: torch.Tensor,
    counted: torch.Tensor,
    top: torch.Tensor,
    where: torch.Tensor,
) -> list[float | None]:
    near, far = (round(hertz * FFT / RATE) for hertz in BY_THE_SEAM_HZ)

    def falls(power, at):
        return float(
            db(power[at - far : at - near].mean(0).median())
            - db(power[at + near : at + far].mean(0).median())
        )

    seams = []
    for hertz in SEAMS_HZ:
        octave, at = (
            next(
                (octave for octave, high in enumerate(EDGES_HZ[1:]) if hertz < high),
                None,
            ),
            round(hertz * FFT / RATE),
        )
        here = where & (top if octave is None else counted[octave])
        seams.append(
            round(falls(told[:, here], at) - falls(true[:, here], at), 1)
            if int(here.sum()) >= FOLLOWS_MOMENTS
            else None
        )
    return seams


def read_place(  # noqa: PLR0913
    told: torch.Tensor,
    noise: torch.Tensor,
    clean: torch.Tensor,
    kind: str,
    counted: torch.Tensor,
    alone: torch.Tensor | None = None,
    top: torch.Tensor | None = None,
) -> dict:
    true, alive = (power_of(noise), power_of(clean + noise).mean(0) > DEAD)
    off, said, laid = ({}, in_octaves(told), in_octaves(true))
    by_name = regions(clean, kind)
    if alone is not None:
        alone = alone[
            torch.arange(true.shape[1], device=alone.device)
            .mul(HOP // STEP)
            .clamp(max=len(alone) - 1)
        ]
        by_name = {
            **{name: where & ~alone for name, where in by_name.items()},
            ALONE: alone,
        }
    for name, where in by_name.items():
        where = where & alive  # noqa: PLW2901
        if int(where.sum()) >= FOLLOWS_MOMENTS:
            there = [where & here for here in counted]
            off[name] = [
                (
                    round(
                        float(
                            db(said[octave, here].mean())
                            - db(laid[octave, here].mean())
                        ),
                        1,
                    )
                    if int(here.sum()) >= FOLLOWS_MOMENTS
                    else None
                )
                for octave, here in enumerate(there)
            ]

    def seconds(power):
        return functional.avg_pool1d(in_octaves(power * alive)[None], SECOND, SECOND)[0]

    said, laid = (seconds(told), seconds(true))
    there = (laid > laid.amax(1, keepdim=True) * 0.001) & wholly(counted, SECOND)
    by_second = [
        (
            round(
                float(
                    (db(said[octave]) - db(laid[octave]))[there[octave]].abs().median()
                ),
                1,
            )
            if there[octave].any()
            else None
        )
        for octave in range(len(there))
    ]
    partials = at_partials(told, true, clean) if kind in (VOICE, SOLO) else None
    sounds = (
        torch.stack(
            [where for name, where in by_name.items() if name not in (REST, ALONE)]
        ).any(0)
        & alive
    )
    top = torch.zeros_like(alive) if top is None else top
    return {
        "off_db": off,
        "by_second_db": by_second,
        "at_partials_db": None if partials is None else round(partials, 1),
        "follows": [round(slope, 2) for slope in follows(told, true, clean, counted)],
        "moves": [round(share, 2) for share in moves_along(told, true, counted)],
        **at_the_top(told, true, power_of(clean), sounds & top),
        "deep": deep_under_the_haze(told, true, power_of(clean), counted, sounds),
        "seams_db": at_the_seams(told, true, counted, top, sounds),
    }


def taken_by_the_cut(wave: torch.Tensor, kind: str) -> torch.Tensor:
    from musetric_toolkit.denoise_audio.inference import denoise  # noqa: PLC0415

    sings = kind not in (SOLO, BAND)
    return torch.from_numpy(
        denoise(
            wave.T.cpu().numpy(), RATE, parameters={"vocal": sings}
        ).estimate.T.astype(np.float32)
    ).to(wave.device)


def at_the_edges(
    taken: torch.Tensor, noise: torch.Tensor, clean: torch.Tensor
) -> dict[str, list[float]]:
    window = torch.hann_window(EDGE_FFT, device=clean.device)
    left, laid, voice = (
        torch.stft(wave, EDGE_FFT, HOP, window=window, return_complex=True)
        .abs()
        .square()
        .mean(0)
        / window.square().sum()
        for wave in (noise - taken, noise, clean)
    )
    sings = (db(voice.sum(0) * 2 / EDGE_FFT / loud_power(clean)) > SINGS_DB).tolist()
    noise_there = voice * 10 ** (OPEN_UNDER_DB / 10) < evened(laid, 1, EVEN_FRAMES)
    stays, was = (
        np.asarray((power * noise_there).sum(0).cpu(), dtype=np.float64)
        for power in (left, laid)
    )

    def under(some, all_of):
        return 10 * np.log10((some + 1e-20) / (all_of + 1e-20))

    found = {"before_db": [], "behind_db": [], "step_db": []}
    for at in range(len(sings)):
        if not sings[at]:
            continue
        before, behind = (
            slice(at - EDGE_MOMENTS, at),
            slice(at + 1, at + 1 + EDGE_MOMENTS),
        )
        if (
            at >= APART_MOMENTS
            and (not any(sings[at - APART_MOMENTS : at]))
            and was[before].any()
        ):
            found["before_db"].append(
                round(float(under(stays[before].sum(), was[before].sum())), 1)
            )
        if (
            at + STEP_WITHIN < len(sings)
            and (not any(sings[at + 1 : at + 1 + APART_MOMENTS]))
            and was[behind].any()
        ):
            found["behind_db"].append(
                round(float(under(stays[behind].sum(), was[behind].sum())), 1)
            )
            falls = under(
                *(
                    np.convolve(
                        values[at + 1 : at + 1 + STEP_WITHIN],
                        np.ones(STEP_MOMENTS),
                        "valid",
                    )
                    for values in (stays, was)
                )
            )
            found["step_db"].append(
                round(float((falls[:-STEP_MOMENTS] - falls[STEP_MOMENTS:]).max()), 1)
            )
    return found


def after_the_cut(
    taken: torch.Tensor, noise: torch.Tensor, clean: torch.Tensor, counted: torch.Tensor
) -> dict[str, list[float | None]]:
    window = torch.hann_window(FFT, device=clean.device)
    wrong, true = (
        torch.stft(wave, FFT, HOP, window=window, return_complex=True)
        for wave in (noise - taken, clean)
    )
    sound = in_octaves(true.abs().square().mean(0))
    alive = counted & (sound > sound.amax(1, keepdim=True) * 10 ** (REST_DB / 10))

    def over(cells):
        return (in_octaves(cells) * alive).sum(1)

    under = db(over(wrong.abs().square().mean(0)) / over(true.abs().square().mean(0)))
    stays = db(
        (
            1
            + over((wrong * true.conj()).real.mean(0))
            / over(true.abs().square().mean(0))
        ).clamp(min=0.001)
    )

    def pick(values):
        return [
            round(float(value), 2) if int(here.sum()) >= FOLLOWS_MOMENTS else None
            for value, here in zip(values, alive, strict=False)
        ]

    return {"after_db": pick(under), "stays_db": pick(stays)}


def middle(values: list[float]) -> str:
    if not values:
        return "nothing read"
    sizes = np.abs(values)
    return f"middle {np.median(sizes):.1f}, nine of ten within {np.quantile(sizes, 0.9):.1f}, within {WITHIN_DB:.0f} in {np.mean(sizes <= WITHIN_DB):.0%}, on the whole {np.median(values):+.1f} dB, {len(values)} octaves"  # noqa: E501


def distances(
    rows: list[dict], names: tuple[str, ...] | None = None
) -> list[tuple[tuple, str, float]]:
    return [
        (
            (row["sound"], row["noise"], row["under_db"], row["way"], name, octave),
            row["person"],
            abs(value),
        )
        for row in rows
        for name, values in row.get("off_db", {}).items()
        if names is None or name in names
        for octave, value in enumerate(values)
        if value is not None
    ]


def of_a_way(rows: list[dict], way: str) -> list[tuple[tuple, str, float]]:
    if way == LOUD_SINGING:
        return distances(
            [
                row
                for row in rows
                if row["under_db"] is not None
                and row["way"] == AS_IT_IS
                and (row["under_db"] > LEVELS_DB[-1])
            ],
            (LOUD_SINGING,),
        )
    return distances(
        [row for row in rows if row["under_db"] is not None and row["way"] == way]
    )


def after(
    rows: list[dict], way: str, kinds: tuple[str, ...], key: str = "after_db"
) -> list[tuple[tuple, str, float]]:
    return [
        (
            (row["sound"], row["noise"], row["under_db"], octave),
            row["person"],
            value if key == "after_db" else abs(value),
        )
        for row in rows
        if row["way"] == way and row["kind"] in kinds
        for octave, value in enumerate(row.get(key, ()))
        if value is not None
    ]


def nearer(
    ours: list[tuple[tuple, str, float]], theirs: list[tuple[tuple, str, float]]
) -> dict | None:
    known = {place: value for place, _, value in theirs}
    both = [
        (person, value, known[place]) for place, person, value in ours if place in known
    ]
    if not both:
        return None
    values = np.array([pair[1:] for pair in both])
    people = {
        name: np.median(np.array([pair[1:] for pair in both if pair[0] == name]), 0)
        for name in dict.fromkeys(pair[0] for pair in both)
    }
    ahead = sum((own < other for own, other in people.values()))
    return {
        "ours": float(np.median(values[:, 0])),
        "theirs": float(np.median(values[:, 1])),
        "ours_90": float(np.quantile(values[:, 0], 0.9)),
        "theirs_90": float(np.quantile(values[:, 1], 0.9)),
        "octaves": len(both),
        "people": len(people),
        "ahead": ahead,
        "decides": len(both) >= LEAST_OCTAVES and len(people) >= LEAST_PEOPLE,
        "with_most": ahead >= NEARER_WITH * len(people),
    }


def under_singing(
    rows: list[dict], others: list[dict] = (), counted: dict | None = None
) -> list[str]:
    lines = []
    for way in (AS_IT_IS, NO_RESTS):
        for level in LEVELS_DB:
            ours, theirs = (
                distances(
                    [
                        row
                        for row in some
                        if (row["kind"], row["way"], row["under_db"])
                        == (VOICE, way, level)
                    ],
                    (LOUD_SINGING,),
                )
                for some in (rows, others)
            )
            if not ours:
                continue
            found = nearer(ours, theirs)
            read = (
                f"middle {found['ours']:.1f} for {found['theirs']:.1f}, {found['octaves']} octaves of {found['people']} people"  # noqa: E501
                if found
                else f"middle {np.median([value for *_, value in ours]):.1f}, {len(ours)} octaves of {len({person for _, person, _ in ours})} people"  # noqa: E501
            )
            shares = (
                [
                    f"{says} {('never' if share is None else f'{share:.0%}')}"
                    for kind, says in (
                        (VOICE, "a voice alone"),
                        ("mix", "a voice with instruments"),
                    )
                    for share in [share_at(counted, kind, level)]
                ]
                if counted
                else []
            )
            lines.append(
                f"""  {way}, noise at {level:.0f} dB: {read}{(f"; the lesson asked for it under {', '.join(shares)} of the time" if shares else '')}"""  # noqa: E501
            )
    return (
        ["under loud singing, by the loudness of the noise:", *lines] if lines else []
    )


def edges_told(rows: list[dict]) -> list[str]:
    lines = []
    for way in WAYS_DB:
        here = [
            row
            for row in rows
            if row["way"] == way
            and row["kind"] == VOICE
            and (row.get("behind_db") is not None)
        ]
        said = []
        for key, name in (
            ("before_db", "before"),
            ("behind_db", "behind"),
            ("step_db", "the step behind"),
        ):
            if values := [value for row in here for value in row[key]]:
                said.append(
                    f"{name}: middle {np.median(values):+.1f}, worst twentieth {np.quantile(values, 0.95):+.1f} dB, {len(values)} edges"  # noqa: E501
                )
        if said:
            people = len(
                {row["person"] for row in here if row["behind_db"] or row["before_db"]}
            )
            lines.append(
                f"9. the edges of phrases, {way}, what stays against the "
                f"noise that was there: {'; '.join(said)}; {people} people"
            )
    return lines


def own_haze(rows: list[dict]) -> list[str]:
    found = sorted({(row[HAZE], row["sound"]) for row in rows if HAZE in row})
    return (
        [
            f"what the cut left of the voices' own noise, dB under their "
            f"singing in the worst octave from 1 to 8 kHz; a network that takes it is right and scores badly for it: {', '.join((f'{sound} {under:.0f}' for under, sound in found))}"  # noqa: E501
        ]
        if found
        else []
    )


def by_recording(rows: list[dict], others: list[dict]) -> list[str]:
    lines, laid = (
        [],
        [
            row
            for row in rows
            if row["under_db"] is not None and row["kind"] in (SOLO, BAND)
        ],
    )

    def opera(row):
        return row["person"].startswith(of_the_opera())

    parts = [
        (
            f"{sound}, {('of the opera' if opera(row) else 'outside the opera')}",
            [one for one in laid if one["sound"] == sound],
        )
        for sound, row in {row["sound"]: row for row in laid}.items()
    ]
    parts += [
        (f"all {says} the opera", [row for row in laid if opera(row) == inside])
        for says, inside in (("of", True), ("outside", False))
    ]
    for name, here in parts:
        by_way = [
            (
                way,
                nearer(
                    distances([row for row in here if row["way"] == way]),
                    distances(others),
                ),
            )
            for way in WAYS_DB
        ]
        if said := [
            f"{way} {found['ours']:.1f} for {found['theirs']:.1f} ({found['octaves']})"
            for way, found in by_way
            if found
        ]:
            lines.append(f"  {name}: {'; '.join(said)}")
    return (
        [
            (
                "instruments one by one, middle distance and in "
                "brackets the octaves behind it:"
            ),
            *lines,
        ]
        if lines
        else []
    )


def all_blocks(found: list[dict | None]) -> np.ndarray:
    return np.array(
        [
            float(off)
            for times in found
            for off, often in (times or {}).items()
            for _ in range(often)
        ]
    )


@cache
def of_the_opera() -> tuple[str, ...]:
    return tuple(
        setting(
            "check_loudness",
            "of the opera",
            "how the names of those begin whom the table counts to the opera",
        )
    )


@cache
def long_held() -> tuple[str, ...]:
    return (
        *LONG_HELD,
        *setting(
            "check_loudness",
            "long held",
            "the places with long held notes beside those named after an instrument",
        ),
    )


def deep_told(rows: list[dict], others: list[dict]) -> list[str]:
    lines = []
    for way in (AS_IT_IS, NO_RESTS):
        ours, theirs = (
            [
                row
                for row in some
                if row["way"] == way
                and row.get("deep")
                and any(name in row["sound"] for name in long_held())
            ]
            for some in (rows, others)
        )
        said = []
        for name in DEEP_HZ:
            blocks, before = (
                all_blocks([row["deep"][name] for row in some])
                for some in (ours, theirs)
            )
            if len(blocks):
                sounds = {
                    row["sound"]: all_blocks(
                        [
                            other["deep"][name]
                            for other in ours
                            if other["sound"] == row["sound"]
                        ]
                    )
                    for row in ours
                    if row["deep"][name]
                }
                said.append(
                    f"{name} {np.median(blocks):+.1f}{(f' for {np.median(before):+.1f}' if len(before) else '')} dB, {len(blocks)} blocks ({', '.join((f'{sound} {np.median(its):+.1f}' for sound, its in sounds.items()))})"  # noqa: E501
                )
        if said:
            lines.append(
                f"12. more than {DEEP_DB:.0f} dB under the haze of held "
                f"sounds, {way}, the middle of the error: {'; '.join(said)}"
            )
    return lines


def top_told(rows: list[dict]) -> str:
    counted, deep = (
        all_blocks([row.get(key) for row in rows]) for key in ("top", "top_deep")
    )
    touching = sum(row.get("top_touching", 0) for row in rows)
    if not len(counted):
        return ""
    middle, holes = (float(np.median(counted)), float((counted < HOLE_DB).mean()))
    met = (
        TOP_MIDDLE_DB[0] <= middle <= TOP_MIDDLE_DB[1]
        and holes <= MOST_HOLES
        and (not touching)
    )
    by_itself = (
        f", and {len(deep)} blocks more than {DEEP_DB:.0f} dB under the haze by {np.median(deep):+.1f} dB"  # noqa: E501
        if len(deep)
        else ""
    )
    return f"middle {middle:+.1f} dB, {100 * holes:.1f}% of {len(counted)} blocks more than {-HOLE_DB:.0f} dB too soft, {touching} times two that touch, {('met' if met else 'not met')}{by_itself}"  # noqa: E501


def top_and_seams(rows: list[dict], others: list[dict] = ()) -> list[str]:
    both, lines = ([some for some in (rows, others) if some], [])

    def pick(some, get):
        return [
            value
            for row in some
            if row.get("under_db") is not None
            and row.get("seams_db")
            and ((value := get(row)) is not None)
        ]

    def by_sound(some, get):
        return {
            name: float(np.median(values))
            for name in dict.fromkeys(row["sound"] for row in some)
            if (values := pick([row for row in some if row["sound"] == name], get))
        }

    def told(get):
        return " for ".join(
            f"{np.median(np.abs(values)):.1f}"
            for some in both
            if (values := pick(some, get))
        )

    lines += (
        [
            f"10. from 12 to 20 kHz: {' for '.join(line for some in both if (line := top_told(some)))}"  # noqa: E501
        ]
        if top_told(rows)
        else []
    )
    for at, hertz in enumerate(SEAMS_HZ):
        middles = [
            by_sound(some, lambda row, at=at: row["seams_db"][at]) for some in both
        ]
        if middles and middles[0]:
            over = [
                name for name, fall in middles[0].items() if fall > MOST_AT_A_SEAM_DB
            ]
            each = ", ".join(
                f"{name} {' for '.join(f'{found[name]:+.1f}' for found in middles if name in found)}"  # noqa: E501
                for name in sorted(middles[0], key=lambda name: -middles[0][name])
            )
            lines.append(
                f"11. at {hertz:,.0f} Hz, a seam of the network, the "
                f"told noise falls by more than the laid one: {each} dB; {(f'over {MOST_AT_A_SEAM_DB:.0f} in ' + ', '.join(over) if over else f'nowhere over {MOST_AT_A_SEAM_DB:.0f}')}"  # noqa: E501
            )
    return lines + deep_told(rows, others)


def told_apart(
    rows: list[dict], others: list[dict]
) -> tuple[list[dict], list[dict], list[str]]:
    silent = {row["sound"]: row[SILENT] for row in (*rows, *others) if SILENT in row}

    def off(some, sound, way):
        return [
            value
            for row in some
            if (row["sound"], row["way"]) == (sound, way)
            and row["under_db"] is not None
            for values in row["off_db"].values()
            for value in values
            if value is not None
        ]

    lines = []
    for sound, why in silent.items():
        read = [
            f"{way} {np.median(np.abs(ours)):.1f}{(f' for {np.median(np.abs(theirs)):.1f}' if (theirs := off(others, sound, way)) else '')}"  # noqa: E501
            for way in dict.fromkeys(row["way"] for row in rows)
            if (ours := off(rows, sound, way))
        ]
        lines.append(
            f"{sound} decides nothing and stands in no middle, "
            f"{why}. In the middle {'; '.join(read) or 'nothing read'}"
        )
    return (
        *(
            [row for row in some if row["sound"] not in silent]
            for some in (rows, others)
        ),
        lines,
    )


def held_told(rows: list[dict], others: list[dict]) -> list[str]:
    said = []
    for says, names in (
        (ALONE, (ALONE,)),
        ("while it sounds", (PLAYING, LOUD_SINGING)),
    ):
        if found := nearer(
            *(
                distances([row for row in some if row["way"] == HELD], names)
                for some in (rows, others)
            )
        ):
            said.append(
                f"{says}: middle {found['ours']:.1f} for {found['theirs']:.1f}, {found['octaves']} octaves of {found['people']} people"  # noqa: E501
            )
    return [f"{HELD}, told only: {'; '.join(said)}"] if said else []


def against(rows: list[dict], others: list[dict]) -> list[str]:  # noqa: C901
    rows, others, apart = told_apart(rows, others)
    lines = held_told(rows, others)
    rows, others = (
        [row for row in some if row["way"] != HELD] for some in (rows, others)
    )
    parts = [
        (way, of_a_way(rows, way), of_a_way(others, way)) for way in (*HARD, AS_IT_IS)
    ]

    def kinds(some, kind):
        return of_a_way([row for row in some if row["kind"] == kind], NO_RESTS)

    parts[2:2] = [
        (f"{NO_RESTS}, {kind}", kinds(rows, kind), kinds(others, kind))
        for kind in (BAND, VOICE, SOLO)
    ]
    for name, ours, theirs in parts:
        found = nearer(ours, theirs)
        if found is None:
            lines.append(f"{name}: nothing read")
            continue
        middle_of = nearer([row for row in ours if row[0][-1] in MIDDLE], theirs) or {
            "decides": False,
            "octaves": 0,
            "people": 0,
        }
        between = (
            f"from 1 to 4 kHz {middle_of['theirs'] - middle_of['ours']:+.1f} dB nearer"
            if middle_of["decides"]
            else f"not known from 1 to 4 kHz, {middle_of['octaves']} octaves of {middle_of['people']} people"  # noqa: E501
        )
        lines.append(
            f"{name}: middle {found['ours']:.1f} for {found['theirs']:.1f}, {found['theirs'] - found['ours']:+.1f} dB nearer, with {found['ahead']} of {found['people']} people; nine of ten within {found['ours_90']:.1f} for {found['theirs_90']:.1f}; {found['octaves']} octaves, {('decides' if found['decides'] else 'told only')}; {between}"  # noqa: E501
        )
    for name, key in (
        ("3. movement told", "moves"),
        ("4. the error follows the sound", "follows"),
    ):
        ours, theirs = (
            [
                value
                for row in some
                if row["under_db"] is not None
                and (key == "follows" or row["way"] == MOVING)
                for value in row[key]
            ]
            for some in (rows, others)
        )
        if ours and theirs:
            lines.append(
                f"{name}: {np.median(ours):.2f} for {np.median(theirs):.2f} dB per dB"
            )
    lines += by_recording(rows, others) + top_and_seams(rows, others)
    known = {
        (row["sound"], row["noise"], row["under_db"], row["way"]): row["at_partials_db"]
        for row in others
        if row.get("at_partials_db") is not None
    }
    tones = [
        row["at_partials_db"] - known[place]
        for row in rows
        if row.get("at_partials_db") is not None
        and (place := (row["sound"], row["noise"], row["under_db"], row["way"]))
        in known
    ]
    if tones:
        lines.append(
            f"5. at the partials, over what stands there in the other: "
            f"middle {np.median(tones):+.1f}, nine of ten under {np.quantile(tones, 0.9):+.1f} dB"  # noqa: E501
        )
    for way in WAYS_DB:
        for kinds in ((VOICE,), (SOLO,), (BAND,), (BREATHING, WHISPERING)):
            for key, says in (
                ("after_db", "the error under the true sound"),
                ("stays_db", "of the sound itself is changed"),
            ):
                if found := nearer(
                    after(rows, way, kinds, key), after(others, way, kinds, key)
                ):
                    lines.append(
                        f"7. after the cut, {way}, {kinds[0]}, {says}: middle {found['ours']:.1f} for {found['theirs']:.1f}, {found['theirs'] - found['ours']:+.1f} dB better, with {found['ahead']} of {found['people']} people, {found['octaves']} octaves{('' if found['decides'] else ', told only')}"  # noqa: E501
                    )
    quiet = {
        row["sound"]: row["told_under_db"] for row in others if row["under_db"] is None
    }
    if quiet:
        lines.append(
            "6. nothing laid, told under the sound: "
            + ", ".join(
                f"{row['sound']} {row['told_under_db']:.0f} for {quiet[row['sound']]:.0f}"  # noqa: E501
                for row in rows
                if row["under_db"] is None and row["sound"] in quiet
            )
        )
    return lines + apart


def summary(rows: list[dict]) -> list[str]:
    rows, _, apart = told_apart(rows, [])
    lines, laid = ([], [row for row in rows if row["under_db"] is not None])

    def told(rows, name=None):
        return [
            value
            for row in rows
            for part, values in row["off_db"].items()
            if name in (None, part)
            for value in values
            if value is not None
        ]

    for way in dict.fromkeys(row["way"] for row in laid):
        here = [row for row in laid if row["way"] == way]
        lines.append(f"{way}: {middle(told(here))}")
        lines += [
            f"  {kind}: {middle(told([row for row in here if row['kind'] == kind]))}"
            for kind in dict.fromkeys(row["kind"] for row in here)
        ]
        lines.append(
            f"  second by second: {middle([value for row in here for value in row['by_second_db'] if value is not None])}"  # noqa: E501
        )
        for name in dict.fromkeys(name for row in here for name in row["off_db"]):
            for level in WAYS_DB.get(way, WAYS_DB[GATED]):
                lines.append(
                    f"  1. {name}, noise at {level:.0f} dB: {middle(told([row for row in here if row['under_db'] == level], name))}"  # noqa: E501
                )
        found = [
            (row["at_partials_db"], row["sound"])
            for row in here
            if row["at_partials_db"] is not None
        ]
        if found:
            lines.append(
                f"  5. at the partials over the cells beside: middle "
                f"{np.median([value for value, _ in found]):+.1f}, most {max(found)[0]:+.1f} dB, {max(found)[1]}"  # noqa: E501
            )
        if shares := (
            [share for row in here for share in row["moves"]] if way == MOVING else []
        ):
            lines.append(
                f"  3. movement told: middle {np.median(shares):.2f} dB per dB, {len(shares)} octaves"  # noqa: E501
            )
        slopes = [slope for row in here for slope in row["follows"]]
        if slopes:
            lines.append(
                f"  4. the error follows the sound: middle "
                f"{np.median(slopes):+.2f}, nine of ten under {np.quantile(slopes, 0.9):+.2f} dB per dB, {len(slopes)} octaves"  # noqa: E501
            )
    lines += edges_told(rows) + top_and_seams(rows)
    if quiet := [row for row in rows if row["under_db"] is None]:
        lines.append(
            "6. nothing laid, told under the sound (its own noise): "
            + ", ".join(
                f"{row['sound']} {row['told_under_db']:.0f} ({row['own_under_db']:.0f})"
                for row in quiet
            )
        )
    return lines + apart


class Places:

    def __init__(  # noqa: PLR0913
        self,
        clean: list[dict],
        noises: list[dict],
        breaths: list[dict],
        device: torch.device,
        noises_each: int,
        seed: int,
        trying: bool = False,
    ) -> None:
        self.device, self.each, self.seed = (device, noises_each, seed)
        self.noises = SteadyNoises(noises, TESTING)
        self.silent, self.haze = ({}, {})
        self.sounds, clean = (
            [],
            [
                row
                for row in by_people(clean, TESTING, noises)
                if row["kind"] in (VOICE, SOLO, BAND)
            ],
        )
        recordings = Recordings(clean, trying, self.told_and_read)
        self.lesson = NoiseLesson(recordings, self.noises, LessonRecipe(), device)
        for row in clean:
            wave = recordings.waves[row["file"]].to(device).expand(2, -1)
            part, start = self.loudest_part(wave)
            if "left_under_db" in row:
                self.haze[self.named(row)] = row["left_under_db"]
            self.sounds.append(
                (
                    f"{row['song']}, {row['track']}",
                    row["kind"],
                    part,
                    recordings.own[row["file"]].heard_at(
                        start + np.arange(cells_of(part.shape[1])) * CELL
                    ),
                    recordings.top_hz[row["file"]],
                    row["person"],
                )
            )
        for row in breaths:
            self.told_and_read(row)
            wave = heard(row).to(device).expand(2, -1)[:, : int(SECONDS * RATE)]
            gain = 10 ** (BREATH_DB / 10) / loud_power(wave)
            own = (
                Own.even(
                    10 ** (np.array(row["own_noise_db"]) / 10),
                    np.ones(OCTAVES, bool),
                    cells_of(wave.shape[1]),
                ).louder(float(gain))
                if row.get("own_noise_db")
                else Own.nothing(cells_of(wave.shape[1]))
            )
            self.sounds.append(
                (
                    f"{row['song']} {row['track']}",
                    BREATHING if row["kind"] == BREATH else WHISPERING,
                    wave * gain.sqrt(),
                    own,
                    float(row.get("top_hz") or RATE),
                    row.get("person") or row["track"],
                )
            )

    def told_and_read(self, row: dict) -> str:
        if fault := not_heard(row):
            self.silent[self.named(row)] = f"{WAITS}: {fault}"
        elif along := (row.get("headphones") and played_along(row)):
            self.silent[self.named(row)] = along
        return ""

    def named(self, row: dict) -> str:
        return (
            f"{row['song']} {row['track']}"
            if row["kind"] not in (VOICE, SOLO, BAND)
            else f"{row['song']}, {row['track']}"
        )

    def loudest_part(self, wave: torch.Tensor) -> tuple[torch.Tensor, int]:
        size = min(wave.shape[1], int(SECONDS * RATE))
        starts = range(0, wave.shape[1] - size + 1, RATE)
        best = max(
            starts,
            key=lambda start: float(wave[:, start : start + size].square().mean()),
        )
        return (wave[:, best : best + size], best)

    def laid(self, name: str, length: int, draw: np.random.Generator) -> torch.Tensor:
        wave = self.noises.long(name, length, draw).to(self.device)
        return wave / from_hertz(wave, COUNTED_FROM_HZ).square().mean().sqrt()

    def in_this_way(
        self,
        way: str,
        clean: torch.Tensor,
        own: Own,
        noise: torch.Tensor,
        draw: np.random.Generator,
    ) -> tuple[torch.Tensor, Own, torch.Tensor]:
        if way == NO_RESTS:
            return (*self.lesson.closed_up(clean, own, draw), noise)
        if way == MOVING:
            return (clean, own, noise * restless(noise, draw))
        if way in (GATED, PRESSED):
            gain = (
                slow_gate(clean, draw) if way == GATED else even_compressor(clean, draw)
            )
            return (clean * gain, own, noise * gain)
        return (clean, own, noise)

    def drawn(self):
        names = sorted(self.noises.tracks)
        for index, (sound, kind, clean, own, ends, person) in enumerate(self.sounds):
            draw, soft = (
                np.random.default_rng([self.seed, index]),
                kind in (BREATHING, WHISPERING),
            )
            loud = 1.0 if soft else float(loud_power(clean))
            whose = (
                {"sound": sound, "kind": kind, "person": person}
                | ({SILENT: self.silent[sound]} if sound in self.silent else {})
                | ({HAZE: self.haze[sound]} if sound in self.haze else {})
            )
            yield (
                {**whose, "noise": "", "under_db": None, "way": AS_IT_IS},
                clean,
                torch.zeros_like(clean),
                own,
                loud,
                None,
                None,
                None,
            )
            for name in [
                names[int(at)] for at in draw.permutation(len(names))[: self.each]
            ]:
                noise = self.laid(name, clean.shape[1], draw)
                for way, levels in WAYS_DB.items():
                    if way != AS_IT_IS and (soft or (way == PRESSED and kind != VOICE)):
                        continue
                    for level in levels:
                        laid = noise * (loud * 10 ** (level / 10)) ** 0.5
                        as_it_was = copy.deepcopy(draw)
                        sung, its_own, under = self.in_this_way(
                            way, clean, own, laid, draw
                        )
                        lies, up_to = (
                            laid if way in (GATED, PRESSED) else under,
                            min(ends, self.noises.top_hz[name]),
                        )
                        counted, top = (
                            counts(lies, its_own, up_to),
                            counts_at_the_top(lies, its_own, up_to),
                        )
                        yield (
                            {**whose, "noise": name, "under_db": level, "way": way},
                            sung,
                            under,
                            its_own,
                            loud,
                            counted,
                            None,
                            top,
                        )
                        if (
                            way == GATED
                            and longest_s(
                                (gain := slow_gate(clean, as_it_was, HELD_S))[::STEP]
                                < 0.5
                            )
                            >= SHUT_S
                        ):
                            yield (
                                {
                                    **whose,
                                    "noise": name,
                                    "under_db": level,
                                    "way": HELD,
                                },
                                clean * gain,
                                laid * gain,
                                its_own,
                                loud,
                                counted,
                                noise_alone(clean, laid, gain),
                                top,
                            )


def read_all(places: Places, told_of, cut: bool = False) -> list[dict]:
    rows = []
    for named, clean, noise, own, loud, counted, alone, top in places.drawn():
        told = told_of(clean + noise, named["kind"], noise, clean)
        noise_told, sound_told, taken = told
        if named["under_db"] is None:
            rows.append(
                {
                    **named,
                    "told_under_db": round(
                        float(
                            db(in_octaves(noise_told).sum(0).mean() * 2 / FFT / loud)
                        ),
                        1,
                    ),
                    "own_under_db": round(
                        float(10 * np.log10(own.power.mean(1).sum() / loud + 1e-20)), 1
                    ),
                }
            )
        else:
            rows.append(
                {
                    **named,
                    **read_place(
                        noise_told, noise, clean, named["kind"], counted, alone, top
                    ),
                }
            )
            if (
                cut
                and named["way"] != HELD
                and (named["under_db"] == CUT_AT_DB)
                and bool(counted.any())
            ):
                taken = (
                    taken_by_hand(clean + noise, noise_told, sound_told)
                    if taken is None
                    else taken
                )
                rows[-1] |= after_the_cut(taken, noise, clean, counted) | at_the_edges(
                    taken, noise, clean
                )
        say(json.dumps(rows[-1]), flush=True)
    return rows


def true_loudness(
    _: torch.Tensor, __: str, noise: torch.Tensor, clean: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, None]:
    return (
        evened(power_of(noise), 1, 2 * EVEN_FRAMES - 1),
        evened(power_of(clean), 3, 5),
        None,
    )


def network(path: Path, device: torch.device):
    state = torch.load(path, map_location=device, weights_only=True)
    model = TwoLoudnesses(TwoLoudnessesConfig(**state["config"])).to(device).eval()
    model.load_state_dict(state["weights"])
    return lambda wave, *_: (*told_by(model, wave)[[NOISE, SOUND]], None)


def steady(
    wave: torch.Tensor, kind: str, *_: torch.Tensor
) -> tuple[torch.Tensor, None, torch.Tensor]:
    taken = taken_by_the_cut(wave, kind)
    return (power_of(taken), None, taken)


def at_step_0(device: torch.device):
    torch.manual_seed(1)
    model = (
        TwoLoudnesses(
            TwoLoudnessesConfig(
                width=8, heads=2, depth=1, song_width=16, song_heads=2, song_depth=1
            )
        )
        .to(device)
        .eval()
    )
    return lambda wave, *_: (*told_by(model, wave)[[NOISE, SOUND]], None)


def rests(
    wave: torch.Tensor, *_: str | torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, None]:
    power = power_of(wave)
    noise = quietest(power)[:, None].expand_as(power)
    return (noise, over_the_noise(power, noise), None)


def nothing(
    wave: torch.Tensor, *_: str | torch.Tensor
) -> tuple[torch.Tensor, None, torch.Tensor]:
    return (torch.full_like(power_of(wave), NOTHING), None, torch.zeros_like(wave))


def rows_of(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def exact_mask(
    wave: torch.Tensor, _: str, noise: torch.Tensor, clean: torch.Tensor
) -> tuple[torch.Tensor, None, torch.Tensor]:
    window = torch.hann_window(FFT, device=wave.device)
    whole, sound, other = (
        torch.stft(part, FFT, FFT // 4, window=window, return_complex=True)
        for part in (wave, clean, noise)
    )
    share = other.abs().square() / (other.abs().square() + sound.abs().square()).clamp(
        min=NOTHING
    )
    return (
        power_of(noise),
        None,
        torch.istft(share * whole, FFT, FFT // 4, window=window, length=wave.shape[1]),
    )


def had_of_the_ceiling(
    rows: list[dict], nothing_taken: list[dict], ceiling: list[dict]
) -> list[str]:
    def key(row):
        return (row["sound"], row["noise"], row["under_db"], row["way"])

    none, most = (
        {key(row): row["after_db"] for row in other if row.get("after_db")}
        for other in (nothing_taken, ceiling)
    )
    found = {}
    for row in rows:
        if not row.get("after_db"):
            continue
        for ours, left, best in zip(
            row["after_db"], none[key(row)], most[key(row)], strict=False
        ):
            if None not in (ours, left, best):
                for name in (row["kind"], f"{row['kind']}, {row['sound']}"):
                    for way in (row["way"], "all ways"):
                        found.setdefault((name, way), []).append(
                            (left - ours, left - best)
                        )
    lines = []
    for (name, way), pairs in sorted(found.items()):
        gain, could = np.median(np.array(pairs), 0)
        lines.append(
            f"{name}, {way}: gains {gain:.1f} of {could:.1f} dB that an exact mask can, {(100 * gain / could if could > 0.1 else 0):.0f}%, {len(pairs)} octaves"  # noqa: E501
        )
    return lines


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Hold a network that tells how loud the noise of a "
            "recording is against its bars: "
            "real noises it never met under singers and players "
            "it never met, with the truth known."
        )
    )
    parser.add_argument(
        "weights",
        help=(
            "weights of a run, or 'steady cut', or 'quietest "
            "cells' for the curve that the network is shown, or "
            "'step 0' for a network that has learned nothing: "
            "against the curve it has to be 0.0 in rows 1 to 6, "
            "or 'true loudness' for the hand alone, told the "
            "truth, or 'nothing taken' for silence, or 'exact "
            "mask' for a mask that knows both; only rows 7 and 9 "
            "can be read against these two"
        ),
    )
    parser.add_argument("--clean", type=Path, required=True)
    parser.add_argument("--noises", type=Path, required=True)
    parser.add_argument(
        "--breaths",
        type=Path,
        help=(
            "a list of breaths and whispers, each a row with "
            "kind, song, track and file"
        ),
    )
    parser.add_argument(
        "--out", type=Path, required=True, help="a new file for the rows"
    )
    parser.add_argument(
        "--against",
        type=Path,
        nargs="*",
        default=[],
        help=(
            "rows of earlier readings of the same places, the "
            "curve and the steady cut"
        ),
    )
    parser.add_argument(
        "--between",
        type=Path,
        nargs=2,
        help=(
            "rows of 'nothing taken' and of 'exact mask': how "
            "much the cut gains of what a mask can"
        ),
    )
    parser.add_argument(
        "--asked",
        type=Path,
        help=(
            "folder of the run: beside the rows for noise under "
            "singing stands how often its lesson asked for a "
            "noise as loud, as asked.py counted it"
        ),
    )
    parser.add_argument(
        "--trying",
        action="store_true",
        help="read a list with recordings that nobody has accepted, for a dry run",
    )
    parser.add_argument(
        "--cut",
        action="store_true",
        help=f"rows 7 and 9: also take the told noise out of the "
        f"recording, where it lies at {CUT_AT_DB:.0f} dB",
    )
    parser.add_argument("--noises-each", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)
    if args.out.exists():
        raise SystemExit(f"{args.out} exists")
    long_held()
    of_the_opera()
    device = torch.device(args.device)
    breaths = (
        [
            row
            for row in listed(args.breaths)
            if row["half"] == TESTING and row["kind"] in (BREATH, WHISPERING)
        ]
        if args.breaths
        else []
    )
    places = Places(
        listed(args.clean),
        listed(args.noises),
        breaths,
        device,
        args.noises_each,
        args.seed,
        args.trying,
    )
    rows = read_all(
        places,
        {
            "steady cut": steady,
            "quietest cells": rests,
            "step 0": at_step_0(device),
            "true loudness": true_loudness,
            "nothing taken": nothing,
            "exact mask": exact_mask,
        }.get(args.weights)
        or network(Path(args.weights), device),
        args.cut,
    )
    args.out.write_text(
        "\n".join(map(json.dumps, rows)) + "\n", encoding="utf-8", newline="\n"
    )
    counted = (
        json.loads((args.asked / TOLD).read_text(encoding="utf-8"))
        if args.asked
        else None
    )
    say(
        "\n".join(
            [*summary(rows), *under_singing(rows, counted=counted), *own_haze(rows)]
        )
    )
    for path in args.against:
        others = rows_of(path)
        say(f"\nagainst {path.stem}")
        say("\n".join([*against(rows, others), *under_singing(rows, others, counted)]))
    if args.between:
        say("\nwhat a mask can and what was had, noise left and sound lost together")
        say("\n".join(had_of_the_ceiling(rows, *map(rows_of, args.between))))


if __name__ == "__main__":
    main()
