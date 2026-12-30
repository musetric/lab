# ruff: noqa: PLR0913
from __future__ import annotations

import itertools

import numpy as np
import torch

from musetric_toolkit.denoise_audio.editions.steady_cut_333c28 import cut_whole


def steady_cut(
    audio: np.ndarray,
    rate: int,
    sings: bool = True,
    stays_hz: tuple[tuple[float, float], ...] = (),
    named_hz: tuple[float, ...] = (),
    rests_beside: np.ndarray | None = None,
    borders_s: tuple[float, ...] = (),
    rests_s: tuple[tuple[float, ...], ...] = (),
    lines_alone_s: tuple[float, ...] = (),
) -> tuple[np.ndarray, dict]:
    places = [0, *(round(border * rate) for border in sorted(borders_s)), len(audio)]
    with torch.inference_mode():
        parts = []
        for first, last in itertools.pairwise(places):
            own = [
                audio[round(begins * rate) : round(ends * rate)]
                * 10 ** (sum(gain_db) / 20)
                for begins, ends, place, *gain_db in (
                    (*rest, rest[0])[:3] + tuple(rest[3:]) for rest in rests_s
                )
                if first <= place * rate < last
            ]
            beside = own or (None if rests_beside is None else [rests_beside])
            parts.append(
                cut_whole(
                    audio[first:last],
                    rate,
                    sings,
                    stays_hz,
                    named_hz,
                    beside,
                    any(first <= place * rate < last for place in lines_alone_s),
                )
            )
    if len(parts) == 1:
        return parts[0]
    told = {
        "seconds": round(len(audio) / rate, 1),
        "floor_known_s": sum((told["floor_known_s"] for _, told in parts)),
        "borders_s": list(borders_s),
        "parts": [told for _, told in parts],
    }
    return (np.concatenate([noise for noise, _ in parts]), told)
