# ruff: noqa: PLR2004
from __future__ import annotations

from collections import deque
from typing import TYPE_CHECKING

import numpy as np
import torch

from musetric_toolkit.denoise_audio.tensors import (
    along,
    array,
    frames_at,
    interp,
    median,
    on_card,
    padded,
    quantile,
)

if TYPE_CHECKING:
    from collections.abc import Iterator

SIZE, HOP, PITCHES, STEPS = 4096, 512, 80 * 2 ** (np.arange(158) / 48), 12
JUMP_COST, FARTHEST = 0.315, 40
LOUD_QUANTILE, HEARD_DB, SURE, LEAST_FRAMES, WITHIN_OCTAVES, REGISTER_S = (
    0.95,
    -22.0,
    1.6,
    13,
    0.65,
    5.0,
)
TAPS, KAISER, CHUNK, FRAMES_AT_ONCE = 16, 9.0, 1 << 18, 4096
SHAPE_STEPS = 65536
SHAPE = np.i0(KAISER * np.sqrt(1 - np.linspace(0, 1, SHAPE_STEPS + 1))) / np.i0(KAISER)
FINE_TO_HZ, FINE_STEPS, FINE_REACH, FINE_CLEAR_DB, FINE_ROUNDS = (
    5000.0,
    24,
    0.02,
    12.0,
    2,
)
SMOOTH, STEPS_TO_HZ, SOUNDS_KEPT = np.array([-3, 12, 17, 12, -3]) / 35, 3000, 3
KEPT: deque = deque(maxlen=SOUNDS_KEPT)


def levels(wave: torch.Tensor, rate: int) -> torch.Tensor:
    count, shape = len(wave) // HOP + 1, torch.as_tensor(
        np.hanning(SIZE + 1)[:-1], device=wave.device
    )
    rows = []
    for first in range(0, count, FRAMES_AT_ONCE):
        found = torch.fft.rfft(
            frames_at(
                wave[:, None].to(torch.float64),
                first,
                min(first + FRAMES_AT_ONCE, count),
                SIZE,
                HOP,
            )[:, 0]
            * shape
        )
        rows.append((found.real.square() + found.imag.square()).to(torch.float32))
    return torch.cat(rows)


def scores(power: torch.Tensor, rate: int) -> torch.Tensor:
    log = torch.log(power + 1e-12)
    best = torch.maximum(torch.maximum(log[:, :-2], log[:, 2:]), log[:, 1:-1])
    steps = np.arange(1, STEPS + 1)

    def places(harmonics):
        return torch.as_tensor(
            np.rint(harmonics * PITCHES[:, None] * SIZE / rate).astype(np.int64) - 1,
            device=power.device,
        ).clamp(max=best.shape[1] - 1)

    weight = torch.as_tensor(
        (steps <= np.minimum(STEPS, STEPS_TO_HZ / PITCHES).astype(int)[:, None])
        / np.sqrt(steps),
        device=power.device,
    )
    on, beside = places(steps), places(steps - 0.5)
    return torch.cat(
        [
            ((some[:, on] - some[:, beside]).clamp(-3, 5) * weight).sum(2)
            / weight.sum(1)
            for some in best.split(FRAMES_AT_ONCE)
        ]
    )


def path_of(points: np.ndarray) -> np.ndarray:
    count, states = points.shape
    cost, every = JUMP_COST * np.minimum(
        np.abs(np.arange(states)[:, None] - np.arange(states)), FARTHEST
    ), np.arange(states)
    best, came = points[0].copy(), np.zeros((count, states), np.int16)
    for frame in range(1, count):
        tried = best - cost
        came[frame] = tried.argmax(1)
        best = tried[every, came[frame]] + points[frame]
    path = [int(best.argmax())]
    for frame in range(count - 1, 0, -1):
        path.append(int(came[frame, path[-1]]))
    return np.array(path[::-1])


def runs_at_least(marks: np.ndarray, least: int) -> np.ndarray:
    edges, kept = np.flatnonzero(
        np.diff(np.r_[0, marks.astype(np.int8), 0])
    ), np.zeros_like(marks)
    for first, last in zip(edges[::2], edges[1::2], strict=False):
        kept[first:last] = last - first >= least
    return kept


def logs_about(
    power: torch.Tensor, peak: torch.Tensor, places: tuple[int, ...]
) -> list[np.ndarray]:
    return [
        np.log(
            power.gather(1, (peak + by).clamp(0, power.shape[1] - 1)).cpu().numpy()
            + 1e-24
        )
        for by in places
    ]


def bent(left: np.ndarray, top: np.ndarray, right: np.ndarray) -> np.ndarray:
    bend = left - 2 * top + right
    return np.where(
        bend < 0,
        np.clip(0.5 * (left - right) / np.where(bend < 0, bend, -1), -0.5, 0.5),
        0,
    ).astype(np.float32)


def by_count(here: np.ndarray, *cells: np.ndarray) -> Iterator[tuple[np.ndarray, ...]]:
    counts = here.sum(1)
    for count in np.unique(counts[counts > 1]):
        rows = np.flatnonzero(counts == count)
        yield rows, *(one[rows][here[rows]].reshape(len(rows), count) for one in cells)


def highest_about(
    log: torch.Tensor, first: torch.Tensor, counts: torch.Tensor
) -> torch.Tensor:
    at = first[..., None] + torch.arange(int(counts.max()), device=log.device)
    near = log.gather(1, at.clamp(0, log.shape[1] - 1).flatten(1)).reshape(at.shape)
    return first + torch.where(
        at < (first + counts)[..., None], near, -torch.inf
    ).argmax(2)


def pitch_by_partials(
    power: torch.Tensor, pitch: torch.Tensor, rate: int
) -> torch.Tensor:
    steps = along(STEPS) + 1
    middle = torch.round(steps * pitch[:, None] * SIZE / rate)
    reach = (0.018 * middle).long().clamp(min=2)
    middle = middle.long()
    peak = highest_about(torch.log(power + 1e-24), middle - reach, 2 * reach + 1)
    here = array(
        (steps * pitch[:, None] <= STEPS_TO_HZ)
        & (middle - reach < peak)
        & (peak < middle + reach)
    )
    left, top, right = (0.5 * log for log in logs_about(power, peak, (-1, 0, 1)))
    single, found = np.arange(1, STEPS + 1, dtype=np.float32), array(pitch)
    values = (
        (array(peak).astype(np.float32) + bent(left, top, right)) * rate / SIZE / single
    )
    for rows, some, weights in by_count(here, values, np.exp(top / 2) * single):
        found[rows] = (some * weights).sum(1) / weights.sum(1)
    return torch.as_tensor(found, device=pitch.device)


def in_its_register(pitch: np.ndarray, sure: np.ndarray, rate: int) -> np.ndarray:
    step, places = rate / HOP, np.flatnonzero(sure)
    height, near = np.log2(pitch[places]), np.zeros(len(pitch), bool)
    for first in range(0, len(pitch), round(step / 2)):
        here = places.searchsorted([first, first + round(step / 2)])
        around = places.searchsorted(
            [first - REGISTER_S * step, first + REGISTER_S * step]
        )
        if here[1] > here[0]:
            near[places[slice(*here)]] = (
                np.abs(height[slice(*here)] - np.median(height[slice(*around)]))
                < WITHIN_OCTAVES
            )
    return near


def follow(
    wave: torch.Tensor, rate: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    power = levels(wave, rate)
    hertz = np.arange(power.shape[1]) * rate / SIZE
    voice = power[
        :, torch.as_tensor((hertz > 150) & (hertz < 8000), device=power.device)
    ].sum(1, dtype=torch.float64)
    total = padded(voice, 1, 1, 0, "zero").unfold(0, 3, 1).mean(1)
    loud = 10 * torch.log10(
        total / quantile(total, LOUD_QUANTILE).clamp(min=1e-20) + 1e-20
    )
    points = scores(power, rate) * ((loud + 45) / 25).clamp(0, 1)[:, None]
    path = torch.as_tensor(path_of(points.cpu().numpy()), device=power.device)
    pitch, told = (
        torch.as_tensor(PITCHES, device=power.device)[path],
        points.gather(1, path[:, None])[:, 0],
    )
    sure = (loud > HEARD_DB) & (told > SURE)
    if sure.any():
        pitch[sure] = pitch_by_partials(power[sure], pitch[sure], rate)
    sure = padded(sure.long(), 1, 1, 0, "zero").unfold(0, 3, 1).sum(1) >= 2
    if sure.any():
        near = (
            (sure & (torch.log2(pitch / median(pitch[sure])).abs() < WITHIN_OCTAVES))
            .cpu()
            .numpy()
        )
        own = near | in_its_register(pitch.cpu().numpy(), sure.cpu().numpy(), rate)
        sure, sung = (
            torch.as_tensor(runs_at_least(one, LEAST_FRAMES), device=power.device)
            for one in (near, own)
        )
        return pitch, sure, sung
    return pitch, sure, sure


@on_card
def told_of(
    wave: torch.Tensor, rate: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    for known, its_rate, found in KEPT:
        if (
            its_rate == rate
            and known.shape == wave.shape
            and known.dtype == wave.dtype
            and torch.equal(known, wave)
        ):
            return tuple(one.clone() for one in found)
    found = follow(wave, rate)
    KEPT.append((wave.clone(), rate, found))
    return tuple(one.clone() for one in found)


@on_card
def followed(wave: torch.Tensor, rate: int) -> tuple[torch.Tensor, torch.Tensor]:
    return told_of(wave, rate)[:2]


@on_card
def sung(wave: torch.Tensor, rate: int) -> tuple[torch.Tensor, torch.Tensor]:
    return told_of(wave, rate)[::2]


def smoothed(line: torch.Tensor) -> torch.Tensor:
    return padded(line, 2, 2, 0, "edge").unfold(0, 5, 1) @ torch.as_tensor(
        SMOOTH, device=line.device
    )


def summed_up(speed: torch.Tensor) -> torch.Tensor:
    return padded(((speed[1:] + speed[:-1]) / 2).cumsum(0), 1, 0, 0, "zero")


@on_card
def way_of(pitch: torch.Tensor, sure: torch.Tensor, length: int) -> torch.Tensor | None:
    if not sure.any():
        return None
    target = torch.exp(median(torch.log(pitch[sure])))
    line = smoothed(
        interp(along(len(pitch)), torch.nonzero(sure)[:, 0], torch.log(pitch[sure]))
    )
    return summed_up(
        torch.exp(interp(along(length), along(len(pitch), HOP), line)) / target
    )


@on_card
def read_at(wave: torch.Tensor, places: torch.Tensor) -> torch.Tensor:
    taps = padded(wave.to(torch.float64), TAPS, TAPS + 1, 0, "zero").unfold(
        0, 2 * TAPS, 1
    )
    out, reach = torch.empty(
        (len(places), wave.shape[1]), dtype=wave.dtype, device=wave.device
    ), torch.arange(1 - TAPS, TAPS + 1, device=wave.device)
    table, turns = (
        torch.as_tensor(SHAPE, device=wave.device),
        torch.where(reach % 2 == 0, -1, 1) / np.pi,
    )
    for first in range(0, len(places), CHUNK):
        place = places[first : first + CHUNK].clamp(0, len(wave) - 1)
        whole = torch.floor(place)
        part = (place - whole)[:, None]
        away = reach - part
        at = (away / TAPS).square() * SHAPE_STEPS
        before = at.long().clamp(max=SHAPE_STEPS - 1)
        shape = table[before] + (at - before) * (table[before + 1] - table[before])
        shape = shape * torch.where(
            away == 0, 1, torch.sin(np.pi * part) * turns / away
        )
        out[first : first + CHUNK] = torch.einsum(
            "nt,nct->nc", shape, taps[whole.long() + 1]
        ).to(wave.dtype)
    return out


@on_card
def straightened(audio: torch.Tensor, way: torch.Tensor) -> torch.Tensor:
    return read_at(audio, interp(along(int(way[-1]) + 1), way, along(len(way))))


@on_card
def as_sung(audio: torch.Tensor, way: torch.Tensor) -> torch.Tensor:
    return read_at(audio, way)


@on_card
def rest_of_the_way(
    even: torch.Tensor, target: float, sure: torch.Tensor, rate: int
) -> torch.Tensor:
    power = levels(even.mean(1), rate)
    ratio, frames, bins, half = (
        np.ones(len(power)),
        torch.nonzero(sure[: len(power)])[:, 0],
        power.shape[1],
        int(target * SIZE / rate / 2),
    )
    if not len(frames):
        return smoothed(torch.as_tensor(ratio, device=power.device))
    power, middles = power[frames], [
        step * target * SIZE / rate
        for step in range(1, min(FINE_STEPS, int(FINE_TO_HZ / target)) + 1)
    ]
    log, reaches = torch.log(power + 1e-24), [
        max(2, int(np.ceil(FINE_REACH * middle))) for middle in middles
    ]
    firsts = [
        round(middle) - reach for middle, reach in zip(middles, reaches, strict=False)
    ]
    peak = torch.stack(
        [
            first + log[:, first : first + 2 * reach + 1].argmax(1)
            for first, reach in zip(firsts, reaches, strict=False)
        ],
        1,
    )
    left, top, right, *beside = logs_about(
        power, peak, (-1, 0, 1, -half, -half + 1, half - 1, half)
    )
    clear, peak = top - np.maximum(
        (beside[0] + beside[1]) / 2, (beside[2] + beside[3]) / 2
    ), array(peak)
    here = (
        (peak != firsts)
        & (peak != np.add(firsts, np.multiply(reaches, 2)))
        & (peak + half + 2 < bins)
        & (clear * 10 / np.log(10) >= FINE_CLEAR_DB)
    )
    values, weights = (peak.astype(np.float32) + bent(left, top, right)) / np.array(
        middles
    ), np.arange(1, len(middles) + 1) * np.minimum(clear, 8).astype(np.float64)
    frames = array(frames)
    for rows, some, weight in by_count(here, values, weights):
        order, every = np.argsort(some, axis=1), np.arange(len(rows))
        at = (
            np.cumsum(np.take_along_axis(weight, order, 1), 1)
            < weight.sum(1, keepdims=True) / 2
        ).sum(1)
        ratio[frames[rows]] = some[every, order[every, at]]
    return smoothed(torch.as_tensor(ratio, device=power.device))


@on_card
def evened(
    audio: torch.Tensor, rate: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    pitch, sure = followed(audio.mean(1), rate)
    way = way_of(pitch, sure, len(audio))
    if way is None:
        return None
    target, even = float(torch.exp(median(torch.log(pitch[sure])))), straightened(
        audio, way
    )
    for _ in range(FINE_ROUNDS):
        at = interp(along(len(even) // HOP + 1, HOP), way, along(len(way))) / HOP
        still = interp(at, along(len(sure)), sure.to(torch.float64)) > 0.5
        speed = interp(
            along(len(even)),
            along(len(still), HOP),
            rest_of_the_way(even, target, still, rate),
        )
        more = summed_up(speed)
        way = interp(way, along(len(more)), more)
        even = straightened(audio, way)
    return even, way, sure
