# ruff: noqa: PLR2004
from __future__ import annotations

import numpy as np
import torch

from musetric_toolkit.denoise_audio.editions.card_d8325a import (
    along,
    array,
    frames_at,
    interp,
    median,
    on_card,
    padded,
    quantile,
)
from musetric_toolkit.denoise_audio.straight import (
    CHUNK,
    FINE_CLEAR_DB,
    FINE_REACH,
    FINE_ROUNDS,
    FINE_STEPS,
    FINE_TO_HZ,
    FRAMES_AT_ONCE,
    HEARD_DB,
    HOP,
    KEPT,
    LEAST_FRAMES,
    LOUD_QUANTILE,
    PITCHES,
    SHAPE,
    SHAPE_STEPS,
    SIZE,
    SMOOTH,
    STEPS,
    STEPS_TO_HZ,
    SURE,
    TAPS,
    WITHIN_OCTAVES,
    bent,
    by_count,
    highest_about,
    in_its_register,
    logs_about,
    path_of,
    runs_at_least,
    scores,
)


def levels(wave: torch.Tensor, rate: int) -> torch.Tensor:
    count, shape = (
        len(wave) // HOP + 1,
        torch.as_tensor(np.hanning(SIZE + 1)[:-1], device=wave.device),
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
    single, found = (np.arange(1, STEPS + 1, dtype=np.float32), array(pitch))
    values = (
        (array(peak).astype(np.float32) + bent(left, top, right)) * rate / SIZE / single
    )
    for rows, some, weights in by_count(here, values, np.exp(top / 2) * single):
        found[rows] = (some * weights).sum(1) / weights.sum(1)
    return torch.as_tensor(found, device=pitch.device)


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
        return (pitch, sure, sung)
    return (pitch, sure, sure)


@on_card
def told_of(
    wave: torch.Tensor, rate: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    for known, its_rate, found in KEPT:
        if (
            its_rate == rate
            and known.shape == wave.shape
            and (known.dtype == wave.dtype)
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
    out, reach = (
        torch.empty((len(places), wave.shape[1]), dtype=wave.dtype, device=wave.device),
        torch.arange(1 - TAPS, TAPS + 1, device=wave.device),
    )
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
    power, middles = (
        power[frames],
        [
            step * target * SIZE / rate
            for step in range(1, min(FINE_STEPS, int(FINE_TO_HZ / target)) + 1)
        ],
    )
    log, reaches = (
        torch.log(power + 1e-24),
        [max(2, int(np.ceil(FINE_REACH * middle))) for middle in middles],
    )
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
    clear, peak = (
        top - np.maximum((beside[0] + beside[1]) / 2, (beside[2] + beside[3]) / 2),
        array(peak),
    )
    here = (
        (peak != firsts)
        & (peak != np.add(firsts, np.multiply(reaches, 2)))
        & (peak + half + 2 < bins)
        & (clear * 10 / np.log(10) >= FINE_CLEAR_DB)
    )
    values, weights = (
        (peak.astype(np.float32) + bent(left, top, right)) / np.array(middles),
        np.arange(1, len(middles) + 1) * np.minimum(clear, 8).astype(np.float64),
    )
    frames = array(frames)
    for rows, some, weight in by_count(here, values, weights):
        order, every = (np.argsort(some, axis=1), np.arange(len(rows)))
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
    target, even = (
        float(torch.exp(median(torch.log(pitch[sure])))),
        straightened(audio, way),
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
    return (even, way, sure)
