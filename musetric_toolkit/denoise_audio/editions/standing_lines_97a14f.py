# ruff: noqa: PLR0913, PLR2004
from __future__ import annotations

import numpy as np
import torch

from musetric_toolkit.denoise_audio.standing_lines import (
    IS_A_LINE,
    KEEP_HZ,
    LEVEL_SPANS_S,
    MOST_LINES,
    NEXT_KEEP_HZ,
    NEXT_TO_HZ,
    STEP_S,
    Line,
    as_sound,
    at_zero,
    energy,
    heard_in_rests,
    heard_there,
    held,
    line_of,
    mean_of,
    one_wave,
    over_beside,
    rests_heard,
    sounds_at,
    spectrum_of,
    straight_wave,
    where_it_stands,
)
from musetric_toolkit.denoise_audio.tensors import (
    along,
    interp,
    median,
    on_card,
    padded,
)

UNDER_VOICE, UNDER_KEEP_HZ, UNDER_TIMES, UNDER_FRAMES, UNDER_OVER_USUAL = (
    0.75,
    8.0,
    5.0,
    9,
    1.3,
)


@on_card
def under_the_voice(
    slow: torch.Tensor, beside: torch.Tensor, quiet: torch.Tensor
) -> torch.Tensor:
    level = energy(slow).sqrt()
    steps = torch.log(
        level.clamp(min=1e-12) / beside.clamp(min=1e-12) / IS_A_LINE[0]
    ) / np.log(IS_A_LINE[1] / IS_A_LINE[0])
    clear = mean_of(steps.clamp(0, 1), UNDER_FRAMES)
    lasts = (
        padded(level, UNDER_FRAMES // 2, UNDER_FRAMES // 2, 0, "edge")
        .unfold(0, UNDER_FRAMES, 1)
        .median(1)
        .values
    )
    usual = held(level[:, None], quiet, LEVEL_SPANS_S)[:, 0].clamp(
        min=float(median(level[quiet]))
    )
    most = torch.minimum(UNDER_OVER_USUAL * lasts, UNDER_TIMES**clear * usual)
    return slow * (most / level.clamp(min=1e-12)).clamp(max=1)[:, None]


@on_card
def standing_lines(
    audio: torch.Tensor,
    rest: torch.Tensor,
    hop: int,
    rate: int,
    lowest_hz: float = 0.0,
    stays_hz: tuple[tuple[float, float], ...] = (),
) -> tuple[torch.Tensor, list[Line]]:
    out, lines = (torch.zeros_like(audio), [])
    heard_at, starts = rests_heard(len(audio), rest.cpu().numpy(), hop, rate)
    if not len(starts):
        return (out, lines)
    hertz, over, stands = over_beside(audio, out, starts, heard_at, rate)
    found = np.flatnonzero(
        stands
        & ~np.any(
            [(hertz > low) & (hertz < high) for low, high in stays_hz]
            or [np.zeros(len(hertz), bool)],
            axis=0,
        )
    )
    if not len(found):
        return (out, lines)
    size, step, sounds = (
        2 ** int(np.ceil(np.log2(len(audio) + rate))),
        round(STEP_S * rate),
        sounds_at(audio),
    )
    in_rest = (interp(along(len(audio)), along(len(rest), hop), rest) > 0.9) & (
        sounds > 0.5
    )
    reach = rate / heard_at + 2 * KEEP_HZ
    in_rests = spectrum_of(torch.where(in_rest[:, None], audio, 0), size)
    rests = {
        one: (
            begins,
            in_rests[begins : int((hertz[one] + reach) * size / rate)].clone(),
        )
        for one in found
        for begins in [max(0, int((hertz[one] - reach) * size / rate))]
    }
    del in_rests
    whole, times = (spectrum_of(audio, size), along(len(audio) // step + 2, step))
    quiet = in_rest[times.long().clamp(max=len(audio) - 1)]
    order = found[np.argsort(-over[found])][:MOST_LINES]
    under = hertz[order] < UNDER_VOICE * lowest_hz
    for one, alone in zip(
        np.r_[order[under], order[~under]], np.sort(under)[::-1], strict=False
    ):
        if lines:
            near_hertz, _, still = over_beside(
                audio, out, starts, heard_at, rate, hertz[one]
            )
            if not (
                still & (np.abs(near_hertz - hertz[one]) < 1.5 * rate / heard_at)
            ).any():
                continue
        first, last = (
            max(1, int((hertz[one] - rate / heard_at) * size / rate)),
            int((hertz[one] + rate / heard_at) * size / rate) + 2,
        )
        begins, by_itself = rests[one]
        exact = float(
            (first + int(energy(by_itself[first - begins : last - begins]).argmax()))
            * rate
            / size
        )
        if alone:
            sides = (
                sum(
                    energy(at_zero(whole, size, exact + off, times, rate, NEXT_KEEP_HZ))
                    for off in (-NEXT_TO_HZ, NEXT_TO_HZ)
                )
                / 2
            )
            part = under_the_voice(
                at_zero(whole, size, exact, times, rate, UNDER_KEEP_HZ),
                (sides * UNDER_KEEP_HZ / NEXT_KEEP_HZ).sqrt(),
                quiet,
            )
        else:
            slow = at_zero(whole, size, exact, times, rate)
            part = line_of(slow, quiet)
            by_rests = heard_in_rests(
                by_itself, begins, size, exact, times, quiet, rate
            )
            even, (straight, sure) = (
                one_wave(*by_rests, part),
                straight_wave(*by_rests),
            )
            seen = part * where_it_stands(slow, part)[:, None]
            laid = seen if even is None else even
            laid = laid + sure * (straight - laid)
            part = seen + heard_there(slow, laid)[:, None] * (laid - seen)
        out += as_sound(part, step, exact, len(audio), rate)
        if alone:
            whole = spectrum_of(audio - out, size)
        level = 2 * energy(part) / part.shape[1]
        lines.append(
            Line(
                round(exact, 2),
                round(float(over[one]), 1),
                bool(alone),
                float(median(level[quiet])) if quiet.any() else 0.0,
            )
        )
    return (out * sounds[:, None], lines)
