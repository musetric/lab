# ruff: noqa: PLR2004
from __future__ import annotations

import json
import pathlib
import tempfile
import unittest
from dataclasses import replace

import numpy as np
import torch

from musetric_toolkit.stem_training.examples import (
    LEAST_TAUGHT,
    MOMENT,
    REST_FADE,
    Example,
    Recipe,
    ended_at,
    one_top,
    taught_in,
)
from musetric_toolkit.stem_training.single_seconds import seconds_of, spans_of
from musetric_toolkit.stem_training.song_unet import RATE, STEMS
from musetric_toolkit.stem_training.stem_loss import (
    DEMANDS,
    FLOOR,
    backward,
    demand_errors,
    demand_parts,
    freely_ordered,
    moments_taught,
    sounding_error,
    together_error,
    whose_error,
)
from musetric_toolkit.stem_training.synthetic_catalog import use_catalog
from musetric_toolkit.stem_training.test_different_songs import PLAN
from musetric_toolkit.stem_training.test_training import made_examples
from musetric_toolkit.stem_training.train import Pool, refuse_single_seconds

setUpModule = use_catalog

LONG, BINS, MOMENTS = (5 * RATE, 32, 64)
FFT, HOP = (1024, 441)
OUT = slice(int(1.5 * RATE), int(3.2 * RATE))
ASKED = torch.tensor(
    [[1, 1, 1, 1, 1, 1, 1], [1, 0, 0, 0, 1, 0, 0]], dtype=torch.float32
)


def made(seed: int, *size: int) -> torch.Tensor:
    return 0.1 * torch.randn(*size, generator=torch.Generator().manual_seed(seed))


class LossTests(unittest.TestCase):

    def setUp(self) -> None:
        self.found, self.wanted = (
            made(1, 2, len(STEMS), 2, LONG),
            made(2, 2, len(STEMS), 2, LONG),
        )
        self.wanted[1, 0, :, LONG // 2 :] = 0
        self.taught = torch.ones(2, LONG, dtype=torch.bool)
        self.taught[:, OUT] = False
        cells = -(-(LONG // HOP + 1) // 4)
        self.sounding, self.whose, self.together = (
            made(3, 2, 100, 4),
            made(4, 2, 5, BINS, cells),
            made(5, 2, 6, BINS, cells),
        )

    def told(
        self,
        found: torch.Tensor,
        wanted: torch.Tensor,
        taught: torch.Tensor | None,
        sounding: torch.Tensor | None = None,
    ) -> list[torch.Tensor]:
        leaves = [
            one.clone().requires_grad_()
            for one in (
                found,
                self.sounding if sounding is None else sounding,
                self.whose,
                self.together,
            )
        ]
        wanted = freely_ordered(
            leaves[0].detach(), wanted, torch.tensor([True, False]), taught
        )
        beside = (
            sounding_error(leaves[1], wanted, ASKED, taught)
            + whose_error(leaves[2], wanted, ASKED, FFT, HOP, taught)
            + together_error(leaves[3], wanted, ASKED, FFT, HOP, taught)
        )
        errors = backward(
            leaves[0] * 1.0, wanted, ASKED, demand_parts(STEMS), beside, taught=taught
        )
        return [errors, beside.detach(), *(leaf.grad for leaf in leaves)]

    def test_what_stands_in_a_dropped_second_changes_nothing_to_the_bit(self) -> None:
        first = self.told(self.found, self.wanted, self.taught)
        for changed in ("wanted", "found", "both"):
            found, wanted = (self.found.clone(), self.wanted.clone())
            for wave, name in ((found, "found"), (wanted, "wanted")):
                if changed in (name, "both"):
                    wave[..., OUT] = 3 * made(9, *wave[..., OUT].shape)
            for one, other in zip(
                first, self.told(found, wanted, self.taught), strict=False
            ):
                self.assertTrue(torch.equal(one, other), changed)
        self.assertEqual(float(first[2][..., OUT].abs().max()), 0)
        self.assertGreater(float(first[2][..., : OUT.start - 4096].abs().max()), 0)
        loud = self.wanted.clone()
        loud[..., OUT] *= 3
        self.assertFalse(
            torch.equal(
                self.told(self.found, self.wanted, None)[0],
                self.told(self.found, loud, None)[0],
            )
        )

    def test_at_most_half_the_window_of_a_spectrum_goes_beside_it(self) -> None:
        for fft in (4096, 1024, 256):
            kept = moments_taught(self.taught[:1], fft, fft // 4)[0]
            middle = torch.arange(len(kept)) * (fft // 4)
            self.assertEqual(len(kept), LONG // (fft // 4) + 1)
            self.assertTrue(
                torch.equal(
                    kept == 0,
                    (middle + fft // 2 > OUT.start) & (middle - fft // 2 < OUT.stop),
                )
            )

    def test_a_list_without_dropped_seconds_gives_the_loss_of_today(self) -> None:
        whole = torch.ones_like(self.taught)
        for one, other in zip(
            self.told(self.found, self.wanted, None),
            self.told(self.found, self.wanted, whole),
            strict=False,
        ):
            torch.testing.assert_close(one, other, rtol=0.0001, atol=1e-07)

    def test_the_error_is_that_of_the_seconds_that_count(self) -> None:
        parts, alone = (demand_parts(STEMS), slice(OUT.stop, None))
        whole = demand_errors(self.found, self.wanted, parts, 1024, FLOOR, self.taught)
        apart = [
            demand_errors(self.found[..., some], self.wanted[..., some], parts, 1024)
            for some in (slice(0, OUT.start), alone)
        ]
        shares = (OUT.start, LONG - OUT.stop)
        torch.testing.assert_close(
            whole[0],
            sum((share * one[0] for share, one in zip(shares, apart, strict=False)))
            / sum(shares),
            rtol=0.02,
            atol=0.001,
        )

    def test_a_second_pulls_the_same_in_a_window_with_three_that_count_and_in_a_full_one(  # noqa: E501
        self,
    ) -> None:
        window, second = (11 * RATE, made(6, 1, len(STEMS), 2, RATE))
        wrong, true = (0.5 * second.flip(1), second.repeat(1, 1, 1, 11))
        found = true + wrong.repeat(1, 1, 1, 11)
        pulls = {}
        for counted in (3, 11):
            taught = torch.zeros(1, window, dtype=torch.bool)
            taught[:, 4 * RATE : 7 * RATE] = True
            taught |= counted == 11
            leaf = found.clone().requires_grad_()
            backward(leaf * 1.0, true, ASKED[:1], demand_parts(STEMS), taught=taught)
            drawn = float(
                taught_in(
                    [] if counted == 11 else [(0, 4 * RATE), (7 * RATE, window)],
                    [0],
                    window,
                )[0]
            )
            self.assertEqual(drawn, counted * RATE)
            pulls[counted] = leaf.grad[..., 5 * RATE : 6 * RATE] * drawn
        torch.testing.assert_close(
            pulls[3], pulls[11], rtol=0.03, atol=float(pulls[11].abs().max()) * 0.03
        )

    def test_the_other_questions_weigh_a_window_the_same_however_much_of_it_counts(
        self,
    ) -> None:
        wanted = made(7, 1, len(STEMS), 2, RATE).repeat(1, 1, 1, 5)
        cells = self.whose.shape[-1]
        for error_of, said in (
            (whose_error, torch.zeros(1, 5, BINS, cells)),
            (together_error, made(8, 1, 6, BINS, 1).expand(1, 6, BINS, cells)),
        ):
            errors = [
                float(error_of(said, wanted, ASKED[:1], FFT, HOP, taught))
                for taught in (None, self.taught[:1])
            ]
            self.assertAlmostEqual(errors[1] / errors[0], 1, delta=0.02)
        self.assertAlmostEqual(
            *(
                float(sounding_error(torch.zeros(1, 100, 4), wanted, ASKED[:1], taught))
                for taught in (None, self.taught[:1])
            ),
            places=5,
        )


class WindowTests(unittest.TestCase):

    def example(self, dropped: list[tuple[int, int]], long: int = 40) -> Example:
        stems = torch.zeros(len(STEMS), 2, long * RATE)
        stems[STEMS.index("instrumental")] = 0.1
        stems[STEMS.index("backing"), :, 20 * RATE : 30 * RATE] = 0.1
        return Example(
            "made",
            stems,
            torch.ones(len(DEMANDS)),
            {},
            dropped=[(first * RATE, end * RATE) for first, end in dropped],
        )

    def starts(
        self, example: Example, near: dict[str, float], count: int = 4000
    ) -> np.ndarray:
        examples = made_examples(
            ("dry_lead", "instrumental"), {"song": "made", "dry": True}
        )
        examples.recipe = replace(examples.recipe, near=near)
        example.powers = {
            "backing": example.stems[STEMS.index("backing")]
            .square()
            .mean(0)
            .unfold(0, MOMENT, MOMENT)
            .mean(1)
        }
        draw = np.random.default_rng(1)
        return np.array(
            [examples.window_start(example, 11 * RATE, draw) for _ in range(count)]
        )

    def test_every_second_that_counts_comes_equally_often_and_no_window_has_too_little(
        self,
    ) -> None:
        example = self.example([(0, 5), (12, 19), (20, 21), (33, 40)])
        starts = self.starts(example, {})
        taught = taught_in(example.dropped, starts, 11 * RATE)
        self.assertGreaterEqual(taught.min(), LEAST_TAUGHT)
        places = np.arange(12, 28) + 0.5
        pull = {
            at: sum(
                (
                    11 * RATE / got
                    for start, got in zip(starts, taught, strict=False)
                    if start <= at * RATE < start + 11 * RATE
                )
            )
            for at in places
        }
        counted = [pull[at] for at in places if at > 21]
        self.assertLess(np.std(counted) / np.mean(counted), 0.06)

    def test_a_window_drawn_for_a_voice_has_three_seconds_of_it_that_count(
        self,
    ) -> None:
        example = self.example([(22, 27)])
        starts = self.starts(example, {"backing": 1.0}, 400)
        left = [
            sum(
                1
                for tenth in range(200, 300)
                if not 220 <= tenth < 270
                and start <= tenth * MOMENT
                and ((tenth + 1) * MOMENT <= start + 11 * RATE)
            )
            for start in starts
        ]
        self.assertGreaterEqual(min(left), 30)

    def test_a_song_without_a_window_is_named(self) -> None:
        example = self.example([(2, 14), (16, 28), (30, 40)])
        with self.assertRaisesRegex(ValueError, "no window of made has 3 s"):
            self.starts(example, {}, 1)

    def test_few_places_are_found_as_well(self) -> None:
        example = self.example([(0, 200), (204, 400)], 400)
        starts = self.starts(example, {}, 40)
        self.assertGreaterEqual(
            taught_in(example.dropped, starts, 11 * RATE).min(), LEAST_TAUGHT
        )


class DrawingTests(unittest.TestCase):

    def filled(self, recipe: dict | None = None, **song):
        examples = made_examples(
            ("dry_lead", "backing", "instrumental"),
            {"song": "made", "dry": True, **song},
        )
        examples.recipe = replace(examples.recipe, **recipe or {})
        examples.guest_tops = {}
        return examples.plain(0)

    def test_a_silenced_rest_leaves_the_voice_and_the_mixture_and_nothing_else(
        self,
    ) -> None:
        plain, silenced = (self.filled(), self.filled(silent={"backing": [[1.0, 2.0]]}))
        backing, rest = (STEMS.index("backing"), slice(RATE, 2 * RATE))
        self.assertEqual(
            float(
                silenced.stems[backing, :, RATE + REST_FADE : 2 * RATE - REST_FADE]
                .abs()
                .max()
            ),
            0,
        )
        self.assertGreaterEqual(REST_FADE, 0.02 * RATE)
        edge = (
            silenced.stems[backing, 0, RATE : RATE + REST_FADE].abs()
            <= plain.stems[backing, 0, RATE : RATE + REST_FADE].abs()
        )
        self.assertTrue(edge.all())
        others = [at for at in range(len(STEMS)) if at != backing]
        self.assertTrue(torch.equal(plain.stems[others], silenced.stems[others]))
        self.assertTrue(
            torch.equal(
                plain.stems[..., : rest.start], silenced.stems[..., : rest.start]
            )
            and torch.equal(
                plain.stems[..., rest.stop :], silenced.stems[..., rest.stop :]
            )
        )

    def test_soft_seconds_count_by_one_switch(self) -> None:
        song = {"dropped": [[0.0, 1.0]], "soft": [[1.5, 2.0]]}
        self.assertEqual(self.filled(**song).dropped, [(0, RATE)])
        self.assertEqual(
            self.filled({"soft_by_the_band": False}, **song).dropped,
            [(0, RATE), (int(1.5 * RATE), 2 * RATE)],
        )

    def test_seconds_with_the_band_at_a_known_level_have_a_switch_of_their_own(
        self,
    ) -> None:
        song = {"soft": [[1.5, 2.0]], "measured": [[3.0, 4.0]]}
        self.assertEqual(self.filled(**song).dropped, [])
        self.assertEqual(
            self.filled({"by_the_measured_level": False}, **song).dropped,
            [(3 * RATE, 4 * RATE)],
        )
        self.assertEqual(
            self.filled({"soft_by_the_band": False}, **song).dropped,
            [(int(1.5 * RATE), 2 * RATE)],
        )

    def test_the_higher_top_comes_down_to_the_lower_on_every_stem(self) -> None:
        tops = {"dry_lead": 16000, "instrumental": 20500}
        plain, same = (
            self.filled(),
            self.filled(tops={"dry_lead": 18750, "instrumental": 20500}),
        )
        self.assertTrue(torch.equal(plain.stems, same.stems))
        self.assertTrue(
            torch.equal(plain.stems, self.filled({"one_top": False}, tops=tops).stems)
        )
        lower = self.filled(tops=tops)
        self.assertEqual(lower.notes["top_hz"], 16000)

        def power(stems, low, high):
            return (
                torch.fft.rfft(stems[..., : 3 * RATE])
                .abs()
                .square()[..., 3 * low : 3 * high]
                .sum((-2, -1))
            )

        for at in (
            STEMS.index(name) for name in ("dry_lead", "backing", "instrumental")
        ):
            self.assertLess(
                float(power(lower.stems, 15800, 22000)[at]),
                0.0001 * float(power(plain.stems, 15800, 22000)[at]) + 1e-09,
            )
            self.assertAlmostEqual(
                float(
                    power(lower.stems, 100, 14700)[at]
                    / power(plain.stems, 100, 14700)[at]
                ),
                1,
                delta=0.01,
            )
        whole = plain.stems.sum(0)
        torch.testing.assert_close(
            lower.stems.sum(0),
            ended_at(whole, 16000, 2 * whole.shape[1]),
            atol=0.0001,
            rtol=0,
        )

    def test_the_tops_of_two_songs_laid_together_are_asked(self) -> None:
        examples = made_examples(
            ("dry_lead", "instrumental"),
            {
                "song": "made",
                "dry": True,
                "tops": {"dry_lead": 16000, "instrumental": 16000},
            },
        )
        examples.guest_tops = {"strange": 21000, "alike": 17000}
        audio = dict.fromkeys(("dry_lead", "instrumental"), torch.zeros(2, 4))
        self.assertEqual(
            [
                one_top(examples.tops_of(0, audio, band))
                for band in (None, "strange", "alike", "nobody asked")
            ],
            [None, 16000, None, None],
        )

    def test_the_pool_tells_which_samples_of_each_window_count(self) -> None:
        pool = Pool.__new__(Pool)
        pool.examples = made_examples(
            ("dry_lead", "instrumental"), {"song": "made", "dry": True}
        )
        one, other = (
            Example("made", torch.zeros(5, 2, 100), torch.ones(7), {}, dropped=dropped)
            for dropped in ([(10, 20), (45, 90)], [])
        )
        self.assertIsNone(pool.taught_of([other], [0], 50))
        taught = pool.taught_of([one, other], [5, 40], 50)
        self.assertEqual(
            torch.nonzero(~taught).tolist(),
            [[0, at] for at in [*range(5, 15), *range(40, 50)]],
        )

    def test_a_song_whose_seconds_leave_no_window_stops_the_run_before_its_first_step(
        self,
    ) -> None:
        for soft, poor in ((True, []), (False, ["made"])):
            examples = made_examples(
                ("dry_lead", "instrumental"),
                {
                    "song": "made",
                    "dry": True,
                    "dropped": [[0.0, 0.5]],
                    "soft": [[1.0, 60.0]],
                },
                Recipe(soft_by_the_band=soft),
            )
            self.assertEqual(examples.without_a_window(int(3.5 * RATE)), poor)

    def test_what_knows_nothing_of_single_seconds_is_refused(self) -> None:
        for name in ("dropped", "soft", "measured", "silent", "tops"):
            refuse_single_seconds(PLAN, [{"song": "a", name: [[1, 2]]}])
            with self.assertRaisesRegex(SystemExit, "highs, cells"):
                refuse_single_seconds(
                    replace(PLAN, highs=1.0, cells=1.0),
                    [{"song": "a"}, {"song": "b", name: [[1, 2]]}],
                )
        refuse_single_seconds(replace(PLAN, highs=1.0), [{"song": "a"}])


class ListTests(unittest.TestCase):
    ROWS = [  # noqa: RUF012
        (0, 2, "rest not known"),
        (2, 5, "strict"),
        (5, 6, "soft by the band"),
        (6, 8, "rest music"),
        (8, 9, "rest not known"),
        (9, 12, "rest good"),
        (12, 13, "rest music"),
        (13, 14, "by the measured level"),
        (14, 15, "out"),
        (15, 16, "strict"),
    ]

    def read(self, rows: list[tuple]) -> dict:
        with tempfile.TemporaryDirectory() as folder:
            path = pathlib.Path(folder) / "seconds-1.tsv"
            path.write_text(
                "".join(
                    "\t".join(map(str, row)) + "\n"
                    for row in [
                        ("voice", "from", "to", "kind"),
                        *(("a.dry_lead", *row) for row in rows),
                    ]
                ),
                encoding="utf-8",
            )
            return seconds_of(path)

    def test_rests_are_silenced_and_what_lies_beside_singing_does_not_count(
        self,
    ) -> None:
        spans = spans_of(self.read(self.ROWS)["a.dry_lead"])
        self.assertEqual(spans["silent"], [[0, 2], [6, 9], [12, 13]])
        self.assertEqual([spans["soft"], spans["measured"]], [[[5, 6]], [[13, 14]]])
        self.assertEqual(
            json.loads(json.dumps(spans["dropped"])),
            [[1.7, 2], [6, 6.3], [12.7, 13], [14, 15]],
        )

    def test_a_gap_two_kinds_at_once_or_a_strange_kind_ends_the_whole(self) -> None:
        for wrong, why in (
            (self.ROWS[1:], "gap"),
            ([*self.ROWS, (15, 17, "strict")], "over one another"),
            ([*self.ROWS, (16, 17, "loud")], "nobody knows: loud"),
        ):
            with self.assertRaisesRegex(SystemExit, why):
                self.read(wrong)


if __name__ == "__main__":
    unittest.main()
