# ruff: noqa: PLR2004
import math
import unittest

import torch

from musetric_toolkit.stem_sources.clean.room_echoes import (
    RATE,
    range_and_end,
    without_its_floor,
)


def measured(
    falls_60_db_in: float, floor_db: float, seconds: float = 2.0
) -> torch.Tensor:
    draw = torch.Generator().manual_seed(3)
    times = torch.arange(round(seconds * RATE)) / RATE
    echo = (
        0.05
        * torch.randn(1, len(times), generator=draw)
        * 10 ** (-3 * times / falls_60_db_in)
    )
    echo[:, 0] = 1.0
    floor = (
        torch.randn(1, len(times), generator=draw)
        * math.sqrt(float(echo[:, : RATE // 100].square().mean()))
        * 10 ** (floor_db / 20)
    )
    return torch.cat((torch.zeros(1, 1000), echo), 1) + torch.nn.functional.pad(
        floor, (1000, 0)
    )


class RoomEchoes(unittest.TestCase):
    def test_a_room_ends_where_it_reaches_its_own_floor(self):
        wave = measured(0.5, -65)
        stands_over, end = range_and_end(wave[:, 1000:])
        self.assertAlmostEqual(stands_over, 65, delta=2)
        self.assertTrue(0.3 < end / RATE < 0.65, end / RATE)
        echo = without_its_floor(wave)
        self.assertLess(echo.shape[1] / RATE, 0.7)
        self.assertLess(float(echo[:, -RATE // 100 :].abs().max()), 1e-5)

    def test_the_first_sound_is_not_in_the_echo(self):
        echo = without_its_floor(measured(0.5, -65))
        self.assertEqual(float(echo[:, : RATE // 1000].abs().max()), 0.0)
        self.assertGreater(float(echo.abs().max()), 0.01)

    def test_a_room_measured_in_noise_is_left_out(self):
        self.assertIsNone(without_its_floor(measured(0.5, -35)))


if __name__ == "__main__":
    unittest.main()
