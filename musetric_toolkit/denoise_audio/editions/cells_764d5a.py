from __future__ import annotations

from functools import lru_cache

import numpy as np
import torch

from musetric_toolkit.denoise_audio.cells import EVEN_HZ
from musetric_toolkit.denoise_audio.tensors import padded, tensor


@lru_cache(None)
def spans_of(
    begins: float, step: float, count: int, octave: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    hertz = begins + np.arange(count) * step
    half = np.maximum(hertz * (2 ** (octave / 2) - 1), max(EVEN_HZ, step))
    first = np.clip(
        np.floor(np.round((hertz - half - begins) / step, 9)).astype(int), 0, None
    )
    last = np.clip(
        np.ceil(np.round((hertz + half - begins) / step, 9)).astype(int) + 1,
        None,
        count,
    )
    return (tensor(first), tensor(last), tensor((last - first).astype(np.float64)))


def even(values: torch.Tensor, hertz: np.ndarray, octave: float) -> torch.Tensor:
    first, last, count = spans_of(
        float(hertz[0]), float(hertz[1] - hertz[0]), len(hertz), octave
    )
    summed = padded(values.to(torch.float64).cumsum(1), 1, 0, 1, "zero")
    return ((summed[:, last] - summed[:, first]) / count).to(torch.float32)
