from __future__ import annotations

import unittest

import numpy as np
import torch

from musetric_toolkit.stem_training.diagnostics import label_audit as audit
from musetric_toolkit.stem_training.examples import decibels

JUDGES = [f"judge-{i}" for i in range(6)]
LATE = "comparison"

HALVES = 60

SONG = {
    "song": "made",
    "stems": {"dry_lead": {}, "double_harmony": {}, "instrumental": {}},
    "dry": True,
}


def sounds(*parts: tuple[int, int, int, float]) -> torch.Tensor:
    stems = torch.zeros(5, 2, HALVES * audit.HALF)
    for stem, start, end, db in parts:
        noise = torch.randn(
            (end - start) * audit.HALF, generator=torch.Generator().manual_seed(stem)
        )
        stems[stem, :, start * audit.HALF : end * audit.HALF] = noise * decibels(db)
    return stems


def moved(
    stems: torch.Tensor, source: int, to: int, start: int, end: int
) -> torch.Tensor:
    found, place = (stems.clone(), slice(start * audit.HALF, end * audit.HALF))
    found[to, :, place] += stems[source, :, place]
    found[source, :, place] = 0
    return found


def looks(
    stems: torch.Tensor, found: list[torch.Tensor], late: torch.Tensor | None = None
) -> dict[str, np.ndarray]:
    said = {
        judge: audit.products(stems, one)
        for judge, one in zip(JUDGES, found, strict=True)
    }
    return said if late is None else {**said, LATE: audit.products(stems, late)}


class LabelAuditTest(unittest.TestCase):

    def setUp(self) -> None:
        self.stems = sounds((0, 20, 40, 0), (2, 24, 40, -6), (4, 0, 60, 0))

    def places(
        self,
        found: list[torch.Tensor],
        late: torch.Tensor | None = None,
        song: dict = SONG,
    ) -> list[dict]:
        return audit.places_of(
            song,
            looks(self.stems, found, late),
            JUDGES,
            LATE if late is not None else None,
        )

    def test_right_stems_name_no_place(self) -> None:
        self.assertEqual(self.places([self.stems] * 6, self.stems), [])

    def test_unrelated_references_must_not_vote_together(self) -> None:
        first = audit.products(self.stems, self.stems)
        other = first.copy()
        other[0, 0, 0] += 1
        looks = {"first": first, "other": other}
        with self.assertRaisesRegex(ValueError, "same reference"):
            audit.places_of(SONG, looks, list(looks))
        with self.assertRaisesRegex(ValueError, "distinct"):
            audit.places_of(SONG, looks, ["first", "first"])

    def test_a_voice_in_the_band_is_named_with_its_level_and_fades(self) -> None:
        voice = sounds((1, 6, 12, -15))[1]
        labelled = self.stems.clone()
        labelled[4] += voice
        found = labelled.clone()
        found[4] -= voice
        found[0] += voice
        rows = audit.places_of(
            SONG, looks(labelled, [found] * 4 + [labelled] * 2, labelled), JUDGES, LATE
        )
        self.assertEqual(
            [(row["kind"], row["from"], row["to"], row["against"]) for row in rows],
            [(audit.IN_BAND, 3.0, 6.0, 4)],
        )
        self.assertAlmostEqual(rows[0]["strong_db"], -15.1, delta=0.4)
        self.assertTrue(rows[0]["fades"])

    def test_a_laid_voice_is_heard_only_by_the_judge_that_takes_it_out(self) -> None:
        voice = sounds((1, 4, 12, -15))[1]
        labelled = self.stems.clone()
        labelled[4] += voice
        found = labelled.clone()
        found[4] -= voice
        found[0] += voice
        plants = [{"song": "made", "from": 2.0, "to": 6.0}]
        heard, false, clean = audit.laid_places(
            audit.products(labelled, found).astype(np.float64), plants
        )
        self.assertEqual((heard, false), ([1.0], 0))
        self.assertGreater(clean, 0)
        self.assertEqual(
            audit.laid_places(
                audit.products(labelled, labelled).astype(np.float64), plants
            ),
            ([0.0], 0, clean),
        )

    def test_two_judges_of_six_are_not_enough(self) -> None:
        wrong = moved(self.stems, 0, 4, 28, 34)
        self.assertEqual(self.places([wrong] * 2 + [self.stems] * 4), [])
        self.assertEqual(
            [row["kind"] for row in self.places([wrong] * 3 + [self.stems] * 3)],
            [audit.TO_BAND],
        )

    def test_a_lead_and_a_harmony_that_change_places(self) -> None:
        found = self.stems.clone()
        found[0], found[2] = (self.stems[2], self.stems[0])
        rows = self.places([found] * 6)
        self.assertEqual(
            [(row["kind"], row["from"], row["to"]) for row in rows],
            [(audit.SWAPPED, 10.0, 20.0)],
        )
        self.assertEqual(
            self.places(
                [found] * 6, song={**SONG, "stems": {"voices": {}, "instrumental": {}}}
            ),
            [],
        )

    def test_an_effect_on_a_lead_labelled_dry(self) -> None:
        found = self.stems.clone()
        found[1] = found[0] * decibels(-15)
        self.assertEqual([row["kind"] for row in self.places([found] * 6)], [audit.WET])
        self.assertEqual(self.places([found] * 6, song={**SONG, "rooms": [{}]}), [])

    def test_the_list_takes_the_kinds_in_turns(self) -> None:
        rows = [
            {"kind": kind, "score": -place}
            for kind in (audit.IN_BAND, audit.TO_BAND)
            for place in range(4)
        ]
        self.assertEqual(
            [row["kind"] for row in audit.in_turns(rows)[:4]],
            [audit.IN_BAND, audit.TO_BAND, audit.IN_BAND, audit.IN_BAND],
        )
        self.assertEqual(
            audit.number_among({"kind": audit.IN_BAND, "score": -0.5}, rows), 3
        )

    def test_a_voice_that_is_heard_only_in_the_higher_song_is_a_place(self) -> None:
        voice, other = (sounds((1, 6, 10, -15))[1], sounds((1, 12, 16, -15))[1])
        labelled = self.stems.clone()
        labelled[4] += voice + other
        hears = [labelled.clone() for _ in range(3)]
        for found, taken in zip(hears, (voice, other, voice + other), strict=True):
            found[4] -= taken
            found[0] += taken
        higher, taught, judge = (audit.products(labelled, found) for found in hears)
        rows, counts = audit.moved_places(
            taught, higher, np.stack([judge, audit.products(labelled, labelled)])
        )
        self.assertEqual(
            [(row["from"], row["to"], row["judges_that_hear"]) for row in rows],
            [(3.0, 5.0, 1)],
        )
        self.assertAlmostEqual(rows[0]["higher_db"], -15, delta=1)
        self.assertEqual(
            (
                counts["band_alone"],
                counts["rises"],
                counts["falls"],
                counts["heard_as_taught"],
            ),
            (40, 4, 4, 4),
        )


class LikenessTest(unittest.TestCase):

    def test_judges_that_take_the_same_sound_are_alike_and_others_are_not(self) -> None:
        voice, other = (sounds((0, 0, HALVES, -10))[0], sounds((3, 0, HALVES, -10))[3])
        gram = audit.likeness([voice.half(), (0.5 * voice).half(), other.half()])
        self.assertEqual(gram.shape, (HALVES, 3, 3))
        whole = gram.sum(0)
        beside = whole / np.sqrt(np.outer(whole.diagonal(), whole.diagonal()))
        self.assertAlmostEqual(float(beside[0, 1]), 1.0, places=3)
        self.assertLess(abs(float(beside[0, 2])), 0.05)
