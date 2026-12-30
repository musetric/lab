# ruff: noqa: PLR2004
from __future__ import annotations

import unittest

import numpy as np
import torch

from musetric_toolkit.stem_training.check_loudness import power_of
from musetric_toolkit.stem_training.noise_hand import (
    evened,
    kept_by_hand,
    taken_by_hand,
)
from musetric_toolkit.stem_training.song_unet import RATE
from musetric_toolkit.stem_training.synthetic_catalog import use_catalog
from musetric_toolkit.stem_training.voice_lost import (
    BREATHS,
    ENDS,
    ESSES,
    LEVELS_DB,
    MOMENT,
    SUNG,
    lines_of,
    places_in,
    read_voice,
)

setUpModule = use_catalog


def sung(seconds: float = 12.0) -> torch.Tensor:
    time, draw = (np.arange(int(seconds * RATE)) / RATE, np.random.default_rng(1))
    wave = np.zeros(len(time))
    for first, last in ((1.0, 3.0), (5.0, 7.0), (8.5, 10.5)):
        there = (time >= first) & (time < last)
        wave[there] += sum(
            0.2 / part * np.sin(2 * np.pi * 220 * part * time[there])
            for part in range(1, 12)
        ) * np.minimum(1, (last - time[there]) / 0.2)
    white = np.fft.rfft(draw.standard_normal(len(time)))
    hertz = np.fft.rfftfreq(len(time), 1 / RATE)
    for first, last, low, high, size in (
        (4.0, 4.5, 500, 9000, 0.004),
        (7.02, 7.2, 5000, 12000, 0.05),
    ):
        there = (time >= first) & (time < last)
        wave[there] += (
            size
            * np.fft.irfft(white * ((hertz > low) & (hertz < high)), len(time))[there]
        )
    return torch.from_numpy(wave.astype(np.float32)).expand(2, -1)


def seconds(spans: list[tuple[int, int]]) -> list[list[float]]:
    return [[round(edge * MOMENT / RATE, 1) for edge in span] for span in spans]


class VoiceLost(unittest.TestCase):

    @classmethod
    def setUpClass(cls) -> None:
        cls.voice = sung()
        cls.noise = torch.from_numpy(
            np.random.default_rng(2)
            .standard_normal((1, cls.voice.shape[1]))
            .astype(np.float32)
        ).expand(2, -1)

    def test_the_parts_go_through_the_same_hand_as_the_whole(self) -> None:
        laid = 0.001 * self.noise
        told, sound = (
            evened(power_of(laid), 1, 25),
            evened(power_of(self.voice), 3, 5),
        )
        voice, left = kept_by_hand(self.voice + laid, told, sound, self.voice, laid)
        whole = self.voice + laid - taken_by_hand(self.voice + laid, told, sound)
        torch.testing.assert_close(voice + left, whole, atol=1e-05, rtol=0)

    def test_breaths_s_sounds_and_ends_are_found_where_they_are(self) -> None:
        places = places_in(self.voice)
        self.assertEqual(seconds(places[BREATHS]), [[4.0, 4.5]])
        self.assertTrue(
            any((first <= 7.1 <= last for first, last in seconds(places[ESSES])))
        )
        self.assertEqual([last for _, last in seconds(places[ENDS])][:1], [3.0])
        taken = np.concatenate(
            [np.arange(*span) for spans in places.values() for span in spans]
        )
        self.assertEqual(len(taken), len(set(taken.tolist())))

    def test_a_hand_that_takes_everything_soft_is_seen_at_the_breath_and_one_that_takes_nothing_is_not(  # noqa: E501
        self,
    ) -> None:
        def nothing(wave, *_):
            return (torch.full_like(power_of(wave), 1e-20), power_of(wave), None)

        def harsh(wave, _, noise, voice):
            return (
                30 * evened(power_of(noise), 1, 25),
                evened(power_of(voice), 3, 5),
                None,
            )

        for told_of, stays in ((nothing, True), (harsh, False)):
            rows = [
                {"voice": "made", "person": "nobody", "own_db": -90.0, **row}
                for row in read_voice(
                    self.voice,
                    {"white": self.noise / self.noise.square().mean().sqrt()},
                    told_of,
                )
            ]
            self.assertEqual([row["under_db"] for row in rows], list(LEVELS_DB))
            breath, sung_there = (
                np.median(rows[0]["lost_db"][kind]) for kind in (BREATHS, SUNG)
            )
            self.assertEqual(bool(breath > -0.1), stays)
            self.assertGreater(sung_there, breath - 0.1)
        self.assertIn(
            "breaths, noise at -32 dB: of the voice stays", "\n".join(lines_of(rows))
        )


if __name__ == "__main__":
    unittest.main()
