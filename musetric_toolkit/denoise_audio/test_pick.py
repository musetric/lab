# ruff: noqa: PLR2004
import unittest

import numpy as np
import torch

from musetric_toolkit.denoise_audio import pick

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SHAPES = (
    ((300, 700), 13, 3, 1),
    ((90, 300), 7, 3, 1),
    ((200, 900), 49, 12, 1),
    ((200, 900), 25, 6, 1),
    ((150, 900), 67, 26, 1),
    ((400, 500), 11, 5, 1),
    ((900, 60), 121, 24, 0),
    ((900, 60), 27, 8, 0),
    ((200, 40), 9, 4, 0),
    ((3, 90, 200), 17, 16, 2),
    ((3, 90, 200), 17, 0, 1),
    ((2, 64), 1, 0, 1),
    ((5, 67), 67, 26, 1),
    ((700,), 31, 15, 0),
)


def by_numpy(values: np.ndarray, width: int, at: int, axis: int) -> np.ndarray:
    return np.partition(
        np.lib.stride_tricks.sliding_window_view(values, width, axis=axis), at, axis=-1
    )[..., at]


class Pick(unittest.TestCase):
    def holds(self, values: np.ndarray, width: int, at: int, axis: int) -> None:
        made = pick.nth_lowest(torch.as_tensor(values, device=DEVICE), width, at, axis)
        self.assertEqual((made.dtype, made.device.type), (torch.float32, DEVICE))
        np.testing.assert_array_equal(
            made.cpu().numpy(),
            by_numpy(values, width, at, axis),
            f"{values.shape} {width} {at} {axis}",
        )

    def test_it_is_the_partition_of_numpy_to_the_last_bit(self) -> None:
        drawn = np.random.default_rng(1)
        for shape, width, at, axis in SHAPES:
            self.holds(
                drawn.exponential(size=shape).astype(np.float32), width, at, axis
            )

    def test_equal_values_zeros_and_infinities_are_picked_too(self) -> None:
        drawn = np.random.default_rng(2)
        for shape, width, at, axis in SHAPES:
            values = np.round(drawn.normal(size=shape) * 2).astype(np.float32)
            values[drawn.random(shape) < 0.1] = np.inf
            self.holds(values, width, at, axis)

    def test_every_place_in_every_window_up_to_20_and_the_widths_of_the_cut(
        self,
    ) -> None:
        drawn = np.random.default_rng(4)
        for width in range(1, 21):
            values = np.round(drawn.normal(size=(64, 7)) * 9).astype(np.float32)
            for at in range(width):
                self.holds(values, width, at, 0)
        for width in (25, 27, 35, 37, 45, 49, 61, 67, 69, 70, 87):
            for at in (width // 4, round(0.4 * width), width // 2):
                self.holds(
                    drawn.exponential(size=(3, 400)).astype(np.float32), width, at, 1
                )

    def test_an_array_goes_in_and_an_array_comes_out(self) -> None:
        values = np.random.default_rng(5).normal(size=(20, 100)).astype(np.float32)
        made = pick.nth_lowest(values, 13, 3, 1)
        self.assertIsInstance(made, np.ndarray)
        np.testing.assert_array_equal(made, by_numpy(values, 13, 3, 1))

    def test_work_cut_into_pieces_is_the_same_work(self) -> None:
        values, whole = (
            np.random.default_rng(3).normal(size=(40, 500)).astype(np.float32),
            pick.VALUES_AT_ONCE,
        )
        for pick.VALUES_AT_ONCE in (50, 1000, 100000):
            self.holds(values, 13, 3, 1)
            self.holds(values, 13, 3, 0)
        pick.VALUES_AT_ONCE = whole

    def test_a_place_outside_the_window_is_refused(self) -> None:
        for width, at in ((13, 13), (13, -1), (600, 3)):
            with self.assertRaises(ValueError):
                pick.nth_lowest(torch.zeros(4, 500), width, at)


if __name__ == "__main__":
    unittest.main()
