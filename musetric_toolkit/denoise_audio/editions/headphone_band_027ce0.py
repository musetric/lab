# ruff: noqa: PLR2004
from __future__ import annotations

import copy

import numpy as np
import torch

from musetric_toolkit.denoise_audio import headphone_band
from musetric_toolkit.denoise_audio.headphone_band import (
    EDGES,
    FEWEST_MOMENTS,
    FOUND_AT_LEAST,
    HANDS,
    RATE,
    SIDES_FROM,
    WINDOW,
    Stretch,
    in_pieces,
)


class HeadphoneBand(headphone_band.HeadphoneBand):
    def helps(
        self, better: torch.Tensor, cells: torch.Tensor, steps: slice, edges: np.ndarray
    ) -> torch.Tensor:
        del better, cells, edges
        return torch.ones_like(self.keep[steps])

    def prove(self) -> None:
        pieces, half = in_pieces(self.rests), WINDOW / RATE / 2 * 0.6
        held = [part for part in (pieces[hand::HANDS] for hand in range(HANDS)) if part]
        others, sums = [], []
        for part in held:
            near = self.moments([(start - 0.1, end + 0.1) for start, end in part], 0.0)
            other = copy.copy(self)
            other.delay = torch.zeros_like(self.delay)
            other.follow(self.in_rest & ~near)
            others.append(other)
            at = self.moments(part, half) & self.sounds
            sums.append(self.alike(other.told_by_others(), at))
        sums = np.stack(sums)
        self.shares = self.shares_by(sums.sum(0))
        for hand, (part, other) in enumerate(zip(held, others, strict=True)):
            shares = self.shares_by(np.delete(sums, hand, axis=0).sum(0))
            band = other.told_by_others() * self.share(self.hertz, shares)[:, None]
            self.ask(part, band, half)
        self.pieces.sort(key=lambda piece: piece.start)
        found, foretold = (
            np.sum([getattr(piece, name) for piece in self.pieces] or [[0.0]], axis=0)
            for name in ("found", "foretold")
        )
        self.ranges = np.broadcast_to(
            found > FOUND_AT_LEAST * foretold, len(EDGES) - 1
        ).copy()
        self.keep *= torch.as_tensor(self.ranges, device=self.device).float()[None]


def band_in_the_voice(
    voice: np.ndarray, band: np.ndarray, rests: list[Stretch], device: str = "cpu"
) -> tuple[np.ndarray, list[HeadphoneBand]]:
    voice, band = np.atleast_2d(voice), np.atleast_2d(band)
    if len(voice) > 2:
        raise ValueError("a voice of one or two channels is asked for")
    parts = [voice.mean(0)]
    if len(voice) == 2 and np.abs(voice[0] - voice[1]).max() > SIDES_FROM:
        parts.append((voice[0] - voice[1]) / 2)
    steps: list[HeadphoneBand] = []
    leaks = np.zeros((2, voice.shape[-1]), np.float32)
    for part, leak in zip(parts, leaks, strict=False):
        step = HeadphoneBand(part, band, rests, device, steps[0] if steps else None)
        if step.in_rest.sum() < FEWEST_MOMENTS:
            if steps:
                continue
            raise ValueError("too few rests to learn from")
        step.follow(step.in_rest)
        step.prove()
        step.under_the_singing()
        leak[: step.length] = step.leak()
        steps.append(step)
    middle, sides = leaks
    return np.stack([middle + sides, middle - sides])[: len(voice)], steps
