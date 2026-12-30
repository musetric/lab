from __future__ import annotations

import unittest

import torch

from musetric_toolkit.stem_training.recorded_room import (
    LEAST_DB,
    fitted,
    foretold,
    tail_of,
)
from musetric_toolkit.stem_training.song_unet import RATE


def echoed(wave: torch.Tensor, response: torch.Tensor) -> torch.Tensor:
    size = 2 * RATE * 2
    return torch.fft.irfft(
        torch.fft.rfft(wave, size) * torch.fft.rfft(response, size), size
    )[..., : 2 * RATE]


class RoomTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls) -> None:
        draw, at = (torch.Generator().manual_seed(0), torch.arange(RATE) / RATE)
        cls.hits = [
            loud
            * torch.randn(RATE // 2, generator=draw, dtype=torch.float64)
            * torch.exp(-at[: RATE // 2] / 0.02)
            for loud in (0.1, 0.3, 1)
        ]
        cls.room = (
            0.05
            * torch.randn(2, RATE, generator=draw, dtype=torch.float64)
            * torch.exp(-at / 0.06)
        )
        cls.room[:, : RATE // 100] = 0
        cls.room[:, RATE // 100] = 1
        cls.pairs = [(wave, echoed(wave, cls.room)) for wave in cls.hits]
        cls.hiss = [
            (wave, torch.randn(2, 2 * RATE, generator=draw, dtype=torch.float64))
            for wave in cls.hits
        ]

    def test_the_room_is_worked_out_of_the_hits(self) -> None:
        response = fitted(self.pairs)
        echo, told = tail_of(response)
        self.assertAlmostEqual(told["direct_ms"], 10, delta=0.1)
        self.assertGreater(told["tail_over_noise_db"], LEAST_DB)
        true = torch.nn.functional.pad(self.room, (0, echo.shape[1] - RATE))
        self.assertGreater(
            float((echo * true).sum() / (echo.norm() * true.norm())), 0.95
        )
        self.assertGreater(foretold(response, *self.pairs[0]), 0.9)

    def test_noise_that_has_nothing_of_the_hits_is_no_room(self) -> None:
        self.assertLess(tail_of(fitted(self.hiss))[1]["tail_over_noise_db"], 6)


if __name__ == "__main__":
    unittest.main()
