import unittest

from musetric_toolkit.stem_sources.rounds.told_tones import (
    comb_of,
    entry_of,
    on_the_comb,
)


def line(hertz: float, moments: str, **more: object) -> dict:
    return {
        "hz": hertz,
        "moments": moments,
        "over_beside_db": 12.0,
        "under_loud_db": -50.0,
        "of_the_beat": False,
        "read_in": 0.5,
        "of_these_there": 1.0,
        "gone_in": 0.0,
        "swing_db": 1.0,
        "by_fifths_db": [],
        **more,
    }


class ToldTonesTest(unittest.TestCase):
    def test_a_line_is_a_multiple_only_when_it_lies_on_the_base(self) -> None:
        self.assertEqual(on_the_comb({"hz": 180.099}, 60.033), 3)
        self.assertIsNone(on_the_comb({"hz": 185.0}, 60.0))
        self.assertIsNone(on_the_comb({"hz": 349.2}, 50.0))

    def test_a_line_that_goes_with_the_notes_or_the_beat_is_no_part_of_a_hum(
        self,
    ) -> None:
        row = {
            "lines": [
                line(60.0, "1111.111"),
                line(120.0, "1000000100"),
                line(180.0, "11111111", of_the_beat=True),
                line(240.0, "11....."),
            ]
        }
        self.assertEqual(list(comb_of(row, 60.0, 500.0)), [1])

    def test_a_named_line_that_was_not_measured_stops_the_table(self) -> None:
        row = {
            "name": "x",
            "kind": "ours",
            "people": ["y"],
            "file": "z",
            "seconds": 1.0,
            "loud_db": -20.0,
            "lines": [line(60.0, "111111")],
        }
        with self.assertRaises(SystemExit):
            entry_of(
                row,
                {"verdict": "hum", "why": "a line that was typed wrong", "hz": [61.0]},
                [],
                [],
            )


if __name__ == "__main__":
    unittest.main()
