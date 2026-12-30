from __future__ import annotations

import unittest

import torch

from musetric_toolkit.stem_training.loss import separation_loss
from musetric_toolkit.stem_training.manifest import say
from musetric_toolkit.stem_training.model import OUTPUT_STEMS, Separator

SAMPLE_RATE = 44100


class SeparatorTests(unittest.TestCase):

    def setUp(self) -> None:
        torch.manual_seed(0)
        self.model = Separator()

    def test_output_shape_matches_six_stereo_stems(self) -> None:
        length = SAMPLE_RATE * 2 + 123
        mixture = torch.randn(2, 2, length)
        stems = self.model(mixture)
        self.assertEqual(tuple(stems.shape), (2, len(OUTPUT_STEMS), 2, length))

    def test_six_outputs_sum_to_mixture(self) -> None:
        mixture = torch.randn(1, 2, SAMPLE_RATE)
        with torch.no_grad():
            stems = self.model(mixture)
        error = (stems.sum(dim=1) - mixture).abs().max().item()
        self.assertLess(error, 0.0001, f"sum of stems differs from mixture by {error}")

    def test_random_init_outputs_are_not_silent(self) -> None:
        mixture = torch.randn(1, 2, SAMPLE_RATE)
        with torch.no_grad():
            stems = self.model(mixture)
        self.assertTrue(torch.isfinite(stems).all().item())
        self.assertGreater(stems.abs().max().item(), 0.0)

    def test_loss_backpropagates_to_every_head(self) -> None:
        mixture = torch.randn(1, 2, SAMPLE_RATE)
        target = torch.zeros(1, len(OUTPUT_STEMS), 2, SAMPLE_RATE)
        target[:, 0] = mixture * 0.5
        stems = self.model(mixture)
        loss = separation_loss(stems, target)
        self.assertTrue(torch.isfinite(loss).item())
        loss.backward()
        head_grad = self.model.unet.head.weight.grad
        self.assertIsNotNone(head_grad)
        self.assertGreater(head_grad.abs().sum().item(), 0.0)

    def test_parameter_count_is_reported(self) -> None:
        count = sum(p.numel() for p in self.model.parameters())
        say(f"\nparameters: {count:,}")
        self.assertGreater(count, 1000000)
        self.assertLess(count, 20000000)


if __name__ == "__main__":
    unittest.main(verbosity=2)
