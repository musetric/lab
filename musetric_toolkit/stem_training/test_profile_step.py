from __future__ import annotations

import unittest

from musetric_toolkit.stem_training.profile_step import covered, kind_of_work


class ProfileStep(unittest.TestCase):

    def test_work_at_the_same_time_counts_once(self):
        self.assertEqual(covered([(0, 4), (2, 6), (8, 9)]), 7)
        self.assertEqual(covered([(8, 9), (0, 10)]), 10)

    def test_every_operation_has_a_kind(self):
        self.assertEqual(kind_of_work("aten::convolution_backward"), "convolutions")
        self.assertEqual(
            kind_of_work("aten::_scaled_dot_product_efficient_attention"), "attention"
        )
        self.assertEqual(kind_of_work("aten::_fft_r2c"), "Fourier transforms")
        self.assertEqual(kind_of_work("aten::baddbmm"), "matrix products")
        self.assertEqual(kind_of_work("aten::copy_"), "copies and new shapes")
        self.assertEqual(
            kind_of_work("aten::addcmul"), "sums, products and the rest, value by value"
        )


if __name__ == "__main__":
    unittest.main()
