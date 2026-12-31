import unittest

from musetric_toolkit.stem_sources.fetch.authors import (
    people_of,
    rows_of,
)


class RowsTest(unittest.TestCase):
    def test_a_band_and_a_voice_come_together_under_one_name(self) -> None:
        table = [
            {"author": "Ann", "also": ["ann_b"], "state": "held"},
            {"author": "Bo", "state": "no site found"},
        ]
        songs = [
            {"song": "s1", "heard": {"voices": ["Ann"], "band": ["Bo"]}},
            {"song": "s2", "heard": {"voices": ["ANN B"], "band": ["Cy"]}},
        ]
        rows, missing = rows_of(table, people_of(songs))
        self.assertEqual(
            [
                (entry["author"], {song: sorted(parts) for song, parts in of.items()})
                for entry, of in rows
            ],
            [("Ann", {"s1": ["voice"], "s2": ["voice"]}), ("Bo", {"s1": ["band"]})],
        )
        self.assertEqual(list(missing), ["Cy"])


if __name__ == "__main__":
    unittest.main()
