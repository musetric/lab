# ruff: noqa: PLR0913, PLR2004
from __future__ import annotations

import numpy as np
import torch

from musetric_toolkit.denoise_audio import standing_lines
from musetric_toolkit.denoise_audio.fixed_lines import (
    KEEP_HZ,
    NEAR_HZ,
    SIDES_HZ,
    SPAN_S,
)
from musetric_toolkit.denoise_audio.tensors import (
    along,
    array,
    median,
    quantile,
    tensor,
)

CLEAR_DB, LIKE_DB, ALONE_DB, LEAST_S, LEAST_SHARE = (9.0, 4.0, (12.0, 20.0), 3.0, 0.03)

PARTS, PARTS_CLEAR, PART_CLEAR_S = (10, 3, 0.5)

FILTER_S, INSIDE_LEAST = (2.0, 0.4)

NEAR_S, NEAR_KNOWN, SMOOTH_S, BRIDGE_S, ENDS_ALIKE = (2.0, 0.1, 0.5, 30.0, 0.8)

SLOWLY_S, SLOWLY_KNOWN, SOFT_TIMES, LOUDER_TIMES, PROVEN_TIMES, SEEN_TIMES = (
    12.0,
    0.25,
    16.0,
    4.0,
    12.0,
    0.1,
)


def inside_the_sound(heard: torch.Tensor) -> torch.Tensor:
    away, hertz = (
        np.arange(-round(FILTER_S / SPAN_S), round(FILTER_S / SPAN_S) + 1) * SPAN_S,
        np.linspace(-KEEP_HZ, KEEP_HZ, 301),
    )
    shape = (
        np.cos(np.pi / 2 * hertz / KEEP_HZ) ** 2
        * np.cos(2 * np.pi * np.outer(away, hertz))
    ).sum(1)
    shape = tensor(shape / shape.sum()).to(torch.float64)
    return torch.nn.functional.conv1d(
        heard.to(torch.float64)[None, None], shape[None, None], padding=len(shape) // 2
    )[0, 0].clamp(min=INSIDE_LEAST)


def beside(
    whole: torch.Tensor, size: int, hertz: float, times: torch.Tensor, rate: int
) -> torch.Tensor:
    return torch.stack(
        [
            standing_lines.energy(
                standing_lines.at_zero(
                    whole, size, hertz + side * off, times, rate, KEEP_HZ
                )
            )
            for off in SIDES_HZ
            for side in (-1, 1)
        ]
    ).amax(0)


def clear_at(
    whole: torch.Tensor,
    size: int,
    hertz: float,
    times: torch.Tensor,
    rate: int,
    heard: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    slow = (
        standing_lines.at_zero(whole, size, hertz, times, rate, KEEP_HZ)
        / inside_the_sound(heard)[:, None]
    )
    here = standing_lines.energy(slow)
    level = 10 * torch.log10(here.clamp(min=1e-24))
    over = torch.where(
        heard,
        level
        - 10 * torch.log10(beside(whole, size, hertz, times, rate).clamp(min=1e-24)),
        0.0,
    )
    clear = over > CLEAR_DB
    if not clear.any():
        return (slow, clear, torch.zeros_like(over))
    lowest = quantile(level[clear], 0.3)
    alone = ((over - ALONE_DB[0]) / (ALONE_DB[1] - ALONE_DB[0])).clamp(0, 1) * (
        lowest + LIKE_DB + 1 - level
    ).clamp(0, 1)
    return (slow, clear & ((level - lowest).abs() < LIKE_DB), alone)


def all_along(clear: torch.Tensor, heard: torch.Tensor) -> bool:
    inside = torch.nonzero(heard)[:, 0]
    seen = [
        float(clear[part].sum()) * SPAN_S >= PART_CLEAR_S
        for part in inside.tensor_split(PARTS)
    ]
    return (
        sum(seen) >= PARTS_CLEAR and any(seen[: PARTS // 2]) and any(seen[PARTS // 2 :])
    )


def mean_near(
    values: torch.Tensor, weights: torch.Tensor, span_s: float
) -> tuple[torch.Tensor, torch.Tensor]:
    shape = torch.hann_window(
        2 * round(span_s / SPAN_S / 2) + 3,
        periodic=False,
        dtype=torch.float64,
        device=values.device,
    )
    laid = torch.stack(
        [
            weights,
            *(
                side
                for one in values.T
                for side in (one.real * weights, one.imag * weights)
            ),
        ]
    )
    summed = torch.nn.functional.conv1d(
        laid[:, None], shape[None, None], padding=len(shape) // 2
    )[:, 0]
    mean = torch.complex(summed[1::2], summed[2::2]) / summed[0].clamp(min=1e-09)
    return (mean.T, summed[0] / shape.sum())


def bridged(
    near: torch.Tensor, clear: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    at = along(len(clear))
    before = torch.where(clear, at, -1.0).cummax(0).values
    after = torch.where(clear, at, float(len(clear))).flip(0).cummin(0).values.flip(0)
    whole = (
        (before >= 0) & (after < len(clear)) & ((after - before) * SPAN_S < BRIDGE_S)
    )
    first, last = (
        near[before.long().clamp(min=0)],
        near[after.long().clamp(max=len(clear) - 1)],
    )
    loud = (
        torch.stack([standing_lines.energy(first), standing_lines.energy(last)])
        .sqrt()
        .clamp(min=1e-12)
    )
    same = (first * last.conj()).sum(1).real / loud.prod(0)
    agree = (
        whole
        & (same > ENDS_ALIKE)
        & (loud.amax(0) < 10 ** (LIKE_DB / 20) * loud.amin(0))
    )
    part = ((at - before) / (after - before).clamp(min=1))[:, None]
    return (first * (1 - part) + last * part, agree)


def wave_of(
    slow: torch.Tensor, heard: torch.Tensor, clear: torch.Tensor, turn: float
) -> tuple[torch.Tensor, torch.Tensor]:
    straight = torch.polar(
        torch.ones(len(slow), dtype=torch.float64, device=slow.device),
        turn * along(len(slow)),
    )[:, None]
    laid, here, usual = (
        slow / straight,
        standing_lines.energy(slow),
        median(standing_lines.energy(slow)[clear]),
    )
    near, near_known = mean_near(laid, clear.to(torch.float64), NEAR_S)
    soft = (heard & (here < SOFT_TIMES * usual)).to(torch.float64)
    slowly, known = mean_near(laid, soft, SLOWLY_S)
    away = (
        mean_near((here * soft)[:, None].to(torch.complex128), soft, SLOWLY_S)[0][
            :, 0
        ].real
        - standing_lines.energy(slowly)
    ).clamp(min=1e-24)
    apart = away / (known * SLOWLY_S / 2 * KEEP_HZ).clamp(min=0.001)
    proven = (
        (standing_lines.energy(slowly) > PROVEN_TIMES * apart)
        & (standing_lines.energy(slowly) < LOUDER_TIMES * usual)
        & (known > SLOWLY_KNOWN)
    )
    seen = (apart < SEEN_TIMES * usual) & (known > SLOWLY_KNOWN)
    bridge, agree = bridged(near, clear)
    made = torch.where(
        proven[:, None],
        slowly,
        torch.where((agree & ~seen)[:, None], bridge, torch.zeros_like(laid)),
    )
    share = (near_known / NEAR_KNOWN).clamp(0, 1)[:, None]
    made, _ = mean_near(
        made * (1 - share) + near * share, torch.ones_like(here), SMOOTH_S
    )
    return (made * straight, standing_lines.energy(made).sqrt() > 0.5 * usual.sqrt())


def fixed_lines(
    audio: torch.Tensor, rate: int, wanted_hz: tuple[float, ...]
) -> tuple[torch.Tensor, list[dict]]:
    out, told, found = (torch.zeros_like(audio, dtype=torch.float64), [], [])
    size, step = (2 ** int(np.ceil(np.log2(len(audio) + rate))), round(SPAN_S * rate))
    whole, times, sounds = (
        standing_lines.spectrum_of(audio, size),
        along(len(audio) // step + 2, step),
        standing_lines.sounds_at(audio),
    )
    heard = sounds[times.long().clamp(max=len(audio) - 1)] > 0.5
    least = max(LEAST_S, LEAST_SHARE * float(heard.sum()) * SPAN_S)
    for wanted in wanted_hz:
        tried = [
            (float(clear.sum()), float(wanted + off))
            for off in np.arange(-NEAR_HZ, NEAR_HZ + 0.01, 0.25)
            for _, clear, _ in [clear_at(whole, size, wanted + off, times, rate, heard)]
        ]
        hertz = max(tried)[1]
        slow, clear, alone = clear_at(whole, size, hertz, times, rate, heard)
        if clear.any():
            hertz += standing_lines.turn_of(slow, clear) / (2 * np.pi * SPAN_S)
            slow, clear, alone = clear_at(whole, size, hertz, times, rate, heard)
        clear &= all_along(clear, heard)
        found.append((wanted, hertz, slow, clear, alone, float(clear.sum()) * SPAN_S))
    clocks = [
        (hertz + standing_lines.turn_of(slow, clear) / (2 * np.pi * SPAN_S)) / wanted
        for wanted, hertz, slow, clear, _, known_s in found
        if known_s >= least
    ]
    for wanted, hertz, slow, clear, alone, known_s in found:
        row = {"wanted_hz": wanted, "clear_s": round(known_s, 1), "taken": False}
        if known_s < LEAST_S or not clocks:
            told.append(row)
            continue
        ways = [
            wanted * clock
            for clock in clocks
            if abs(wanted * clock - hertz) < KEEP_HZ / 4
        ] or [hertz]
        made = [
            (*wave_of(slow, heard, clear, 2 * np.pi * SPAN_S * (exact - hertz)), exact)
            for exact in ways
        ]
        wave, taken, exact = max(made, key=lambda one: float((one[1] & heard).sum()))
        out += standing_lines.as_sound(
            wave + alone[:, None] * (slow - wave), step, hertz, len(audio), rate
        )
        level = 10 * torch.log10(
            2 * median(standing_lines.energy(slow)[clear]) / audio.shape[1]
        )
        told.append(
            row
            | {
                "taken": True,
                "hertz": round(exact, 4),
                "level_db": round(float(level), 1),
                "taken_s": round(float((taken & heard).sum()) * SPAN_S, 1),
                "heard_s": round(float(heard.sum()) * SPAN_S, 1),
            }
        )
    return ((out * sounds[:, None]).to(audio.dtype), told)


def cut(
    audio: np.ndarray, rate: int, wanted_hz: tuple[float, ...]
) -> tuple[np.ndarray, list[dict]]:
    with torch.inference_mode():
        wave, told = fixed_lines(tensor(np.asarray(audio, np.float64)), rate, wanted_hz)
    return (array(wave), told)
