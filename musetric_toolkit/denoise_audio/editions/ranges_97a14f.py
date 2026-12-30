# ruff: noqa: PLR0913
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch

from musetric_toolkit.denoise_audio import tensors
from musetric_toolkit.denoise_audio.editions.cells_764d5a import even
from musetric_toolkit.denoise_audio.tensors import boxed, fade, tensor

if TYPE_CHECKING:
    from collections.abc import Callable

SHORT, LONG, USUAL_RATE, FULLEST = (1024, 4096, 48000, 1e20)

OVER_TIMES, CELLS, LONGEST_S, HALVINGS = (
    {1.0: (1.25, 1.7), 1 / 3: (1.6, 2.4)},
    50.0,
    0.28,
    4,
)

TONE_TIMES, TONE_FRAMES, TONE_OCTAVE = ((6.0, 10.0), 5, 1 / 3)

WIDTH = {
    octave: 2 ** (octave / 2) - 2 ** (-octave / 2) for octave in (1.0, TONE_OCTAVE)
}


def size_for(rate: int, size: int) -> int:
    return size * max(1, round(rate / USUAL_RATE))


def hertz_of(size: int, rate: int) -> np.ndarray:
    return np.arange(size // 2 + 1) * rate / size


def spectra(wave: torch.Tensor, size: int) -> torch.Tensor:
    return torch.stft(
        wave.T, size, size // 4, window=tensors.root_hann(size), return_complex=True
    ).transpose(1, 2)


def beside_floor(
    heard: torch.Tensor, rows: torch.Tensor, size: int, rate: int, unit: int
) -> tuple[torch.Tensor, torch.Tensor]:
    scale = 2 / (unit * float(tensors.root_hann(size).square().sum()) * len(heard))
    second = tensor(
        np.minimum(np.arange(heard.shape[1]) * (size // 4) // rate, len(rows) - 1)
    )
    return ((heard.real.square() + heard.imag.square()).sum(0) * scale, rows[second])


def ratio_of(power: torch.Tensor, floor: torch.Tensor, frames: int) -> torch.Tensor:
    return (boxed(power, frames, 0) / boxed(floor, frames, 0)).clamp(max=FULLEST)


def sounding(
    power: torch.Tensor, floor: torch.Tensor, hertz: np.ndarray, hop_s: float
) -> torch.Tensor:
    frames = np.array(
        [max(1, round(LONGEST_S / 2**step / hop_s)) | 1 for step in range(HALVINGS)]
    )
    wanted = CELLS / (WIDTH[1.0] * np.maximum(hertz, 1) * hop_s)
    chosen = tensor(
        np.abs(np.log2(np.maximum(wanted, 1))[:, None] - np.log2(frames)).argmin(1)
    )
    made = torch.zeros_like(power)
    for octave, times in OVER_TIMES.items():
        above, below = (even(power, hertz, octave), even(floor, hertz, octave))
        for order, count in enumerate(frames):
            made = torch.where(
                chosen == order,
                torch.maximum(made, fade(ratio_of(above, below, int(count)), *times)),
                made,
            )
    return made


def with_a_tone(
    power: torch.Tensor, floor: torch.Tensor, hertz: np.ndarray
) -> torch.Tensor:
    stands = fade(ratio_of(power, floor, TONE_FRAMES), *TONE_TIMES)
    return (
        even(stands, hertz, TONE_OCTAVE)
        * tensor((WIDTH[TONE_OCTAVE] * hertz / hertz[1]).astype(np.float32))
    ).clamp(0, 1)


def on_other_grid(
    values: torch.Tensor, frames: int, bins: int, times: float
) -> torch.Tensor:
    at = (torch.arange(frames, device=values.device) * times).clamp(max=len(values) - 1)
    before = at.long()
    part = (at - before)[:, None]
    slow = (
        values[before] * (1 - part)
        + values[(before + 1).clamp(max=len(values) - 1)] * part
    )
    return slow[
        :, tensor(np.round(np.linspace(0, values.shape[1] - 1, bins)).astype(np.int64))
    ]


def quiet_ranges_shut(
    taken: torch.Tensor,
    audio: torch.Tensor,
    floors: torch.Tensor,
    rows_of: Callable[[torch.Tensor, np.ndarray, int], torch.Tensor],
    rate: int,
    unit: int,
) -> torch.Tensor:
    short, long = (size_for(rate, SHORT), size_for(rate, LONG))
    opened = []
    for size in (short, long):
        hertz = hertz_of(size, rate)
        power, floor = beside_floor(
            spectra(audio, size), rows_of(floors, hertz, rate), size, rate, unit
        )
        opened.append(
            sounding(power, floor, hertz, size // 4 / rate)
            if size == short
            else with_a_tone(power, floor, hertz)
        )
    opened = torch.maximum(
        opened[0], on_other_grid(opened[1], *opened[0].shape, short / long)
    )
    left = spectra(audio - taken, short) * (1 - opened)
    return (
        taken
        + torch.istft(
            left.transpose(1, 2),
            short,
            short // 4,
            window=tensors.root_hann(short),
            length=len(audio),
        ).T
    )
