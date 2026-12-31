from __future__ import annotations

import unittest

from musetric_toolkit.stem_training.noisy_voices import why_noisy

SONGS = [
    {"song": "a", "stems": {"dry_lead": {}, "backing": {}, "instrumental": {}}},
    {"song": "b", "stems": {"voices": {}, "instrumental": {}}},
]


def row(song: str, track: str, **told) -> dict:
    return {
        "song": song,
        "track": track,
        "word": False,
        "steady": False,
        "old": False,
        "seen": True,
        "judged": False,
        "none": False,
        **told,
    }


class NoisyVoicesTests(unittest.TestCase):

    def test_a_word_or_one_measure_is_enough_and_the_unmeasured_count_as_noisy(
        self,
    ) -> None:
        told = why_noisy(
            SONGS, [row("a", "dry_lead"), row("a", "backing", steady=True)], []
        )
        self.assertEqual(told["a"]["dry_lead"], [])
        self.assertEqual(len(told["a"]["backing"]), 1)
        self.assertEqual(told["b"]["voices"], ["not measured"])

    def test_his_ear_outweighs_one_measure_but_not_two(self) -> None:
        heard = {"judged": True, "none": True}
        told = why_noisy(
            SONGS,
            [
                row("a", "dry_lead", steady=True, **heard),
                row("a", "backing", steady=True, old=True, **heard),
                row("b", "voices", seen=False, **heard),
            ],
            [],
        )
        self.assertEqual(told["a"]["dry_lead"], [])
        self.assertEqual(len(told["a"]["backing"]), 2)
        self.assertEqual(told["b"]["voices"], ["not measured"])

    def test_his_word_about_a_track_we_cannot_name_holds_for_all_voices_of_the_song(
        self,
    ) -> None:
        measured = [row("a", "dry_lead"), row("a", "backing"), row("b", "voices")]
        self.assertEqual(
            why_noisy(
                SONGS,
                measured,
                [{"song": "a", "track": "vocals as published", "kinds": ["hiss"]}],
            )["a"],
            {
                "dry_lead": ["the owner's word: hiss"],
                "backing": ["the owner's word: hiss"],
            },
        )
        self.assertEqual(
            why_noisy(
                SONGS, measured, [{"song": "a", "track": "backing", "kinds": ["knock"]}]
            )["a"]["dry_lead"],
            [],
        )
        self.assertEqual(
            why_noisy(
                SONGS,
                measured,
                [{"song": "b", "track": "voices", "kinds": ["headphones"]}],
            )["b"]["voices"],
            [],
        )
        self.assertEqual(
            why_noisy(
                SONGS,
                measured,
                [{"song": "a", "track": "instrumental", "kinds": ["hiss"]}],
            )["a"]["dry_lead"],
            [],
        )

    def test_a_hiss_between_the_words_is_enough(self) -> None:
        measured = [row("a", "dry_lead", judged=True, none=True), row("a", "backing")]
        told = why_noisy(SONGS, measured, [], {("a", "dry_lead")})
        self.assertEqual((len(told["a"]["dry_lead"]), told["a"]["backing"]), (1, []))


if __name__ == "__main__":
    unittest.main()
