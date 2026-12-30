# ruff: noqa: PLR2004
from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np

from musetric_toolkit.denoise_audio.editions.moved_lines_764d5a import Moved
from musetric_toolkit.denoise_audio.moved_lines import (
    CLEAR,
    CLEAR_FRAMES,
    FEWEST,
    HOP,
    MOVED_BY,
    MOVED_EVIDENCE,
    MOVED_LEAST_S,
    REACH,
    STEP,
    SURE_WITHIN,
    count_of,
    evidence_of,
    followed,
    shown_by,
    standing_with,
    summed_near,
    taken_of,
)
from musetric_toolkit.denoise_audio.tensors import array

if TYPE_CHECKING:
    import torch


def moved_lines(
    audio: torch.Tensor, rest: torch.Tensor, hop: int, rate: int, lowest_hz: float = 0.0
) -> Moved | None:
    family = (
        shown_by(audio, rest, hop, rate) if count_of(audio) > CLEAR_FRAMES else None
    )
    if family is None:
        return None
    factors = np.exp(np.arange(-round(REACH / STEP), round(REACH / STEP) + 1) * STEP)
    for once_more in (True, False):
        told = array(evidence_of(audio, family, rate, factors)).astype(np.float64)
        factor, within = followed(told, factors)
        near = summed_near(told)
        clear = (near.max(1) > CLEAR) & (within < SURE_WITHIN)
        at = np.abs(factors[None] - factor[:, None]).argmin(1)
        away = clear & (np.abs(factor - 1) > MOVED_BY)
        gained = float(
            (told[np.arange(len(at)), at] - told[:, len(factors) // 2])[clear].sum()
        )
        if away.sum() * HOP / rate < MOVED_LEAST_S or gained < MOVED_EVIDENCE:
            return None
        if once_more:
            family = standing_with(audio, family, factor, clear, rate)
    under = family.hertz * (1 + REACH) < lowest_hz
    out, lines = taken_of(
        audio, replace(family, hertz=family.hertz[~under]), factor, within, rate
    )
    if len(lines) + under.sum() < FEWEST:
        return None
    return Moved(
        out,
        lines,
        {
            "lines_hz": [line.hertz for line in lines],
            "followed_hz": [round(float(one), 2) for one in family.hertz[under]],
            "clear_s": round(float(clear.sum()) * HOP / rate, 1),
            "moved_s": round(float(away.sum()) * HOP / rate, 1),
            "known_s": round(float((within < 0.005).sum()) * HOP / rate, 1),
            "gained": round(gained),
            "factor": [
                round(float(one), 4)
                for one in np.quantile(factor[clear], (0.05, 0.5, 0.95))
            ],
        },
    )
