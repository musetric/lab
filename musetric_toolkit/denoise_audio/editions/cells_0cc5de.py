from __future__ import annotations

import torch

from musetric_toolkit.denoise_audio import noise_floor, tensors
from musetric_toolkit.denoise_audio.cells import SHORT, SOUNDING_DB
from musetric_toolkit.denoise_audio.tensors import boxed, fade, padded


@tensors.carries("taken", "audio")
def sounding(taken: torch.Tensor, audio: torch.Tensor, rate: int) -> torch.Tensor:
    block = SHORT // 2 * max(1, round(rate / 48000))

    def power(wave):
        return (
            padded(wave, 0, -len(wave) % block, 0, "zero")
            .square()
            .sum(1)
            .reshape(-1, block)
            .sum(1)
        )

    share = fade(
        10
        * (
            power(audio - taken).clamp(min=noise_floor.TINY * 1e-06)
            / power(audio).clamp(min=noise_floor.TINY)
        ).log10(),
        *SOUNDING_DB,
    )
    return tensors.interp(
        tensors.along(len(audio)),
        (tensors.along(len(share)) + 0.5) * block,
        boxed(share[:, None], 3, 0)[:, 0],
    ).to(torch.float32)
