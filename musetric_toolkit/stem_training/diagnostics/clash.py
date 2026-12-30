from __future__ import annotations

import torch

from musetric_toolkit.stem_training.examples import as_loud_as, turned
from musetric_toolkit.stem_training.keys import HOP, pitch_classes
from musetric_toolkit.stem_training.song_unet import RATE


@torch.no_grad()
def a_semitone_off(
    voices: torch.Tensor, band: torch.Tensor
) -> tuple[torch.Tensor, int, float]:
    if voices.shape != band.shape or band.shape[:-1] != (2,) or band.shape[-1] <= HOP:
        raise ValueError("Expected aligned stereo tensors longer than one pitch hop")
    own, notes = (pitch_classes(voices, RATE), pitch_classes(band, RATE))
    fit, turn = min((float(notes.roll(step) @ own), step) for step in (-1, 1))
    moved = turned(band, turn)
    return (
        as_loud_as(
            band,
            moved.repeat(1, -(-band.shape[1] // moved.shape[1]))[:, : band.shape[1]],
        ),
        turn,
        fit,
    )
