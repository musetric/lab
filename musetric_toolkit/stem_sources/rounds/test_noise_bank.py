import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from musetric_toolkit.stem_sources.rounds import noise_bank as bank

RATE = 44100


def noise(seconds: float, level_db: float, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).normal(
        0, 10 ** (level_db / 20), round(seconds * RATE)
    )


def note(seconds: float, level_db: float, hertz: float = 220.0) -> np.ndarray:
    time = np.arange(round(seconds * RATE)) / RATE
    return 10 ** (level_db / 20) * sum(
        np.sin(2 * np.pi * hertz * order * time) / order for order in range(1, 12)
    )


def song(pause: float = 3.0, times: int = 4, floor_db: float = -60) -> np.ndarray:
    voice = np.concatenate(
        [
            part
            for _ in range(times)
            for part in (note(3.0, -20), np.zeros(round(pause * RATE)))
        ]
    )
    return voice + noise(len(voice) / RATE, floor_db)[: len(voice)]


def found(voice: np.ndarray) -> list[tuple[float, float]]:
    return bank.pauses(voice.astype(np.float32)[:, None], RATE)[0]


def covered(places, start: float, end: float) -> float:
    return sum(max(0.0, min(b, end) - max(a, start)) for a, b in places)


class NoiseBankTest(unittest.TestCase):
    def test_takes_the_noise_and_keeps_off_the_notes(self):
        places = found(song())
        self.assertGreater(covered(places, 0, 24), 7)
        for first in (0, 6, 12, 18):
            self.assertEqual(covered(places, first - 0.25, first + 3.3), 0)

    def test_silence_is_no_noise(self):
        voice = np.concatenate(
            [np.concatenate([note(3.0, -20), np.zeros(3 * RATE)]) for _ in range(4)]
        )
        self.assertEqual(found(voice), [])

    def test_a_breath_no_louder_than_the_noise_stays_out(self):
        voice, start = song(), round(4.3 * RATE)
        breath = noise(0.8, -58, 1) * np.hanning(round(0.8 * RATE))
        voice[start : start + len(breath)] += breath
        self.assertEqual(covered(found(voice), 4.52, 4.88), 0)

    def test_the_end_of_a_phrase_stays_out(self):
        voice, start = song(), 3 * RATE
        time = np.arange(3 * RATE) / RATE
        voice[start : start + len(time)] += noise(3.0, -30, 2) * 10 ** (-30 * time / 20)
        self.assertEqual(covered(found(voice), 3.0, 3.9), 0)

    def test_a_held_hum_between_the_phrases_stays_out(self):
        voice, start = song(), round(9.8 * RATE)
        hum = note(1.4, -48, 180.0)
        voice[start : start + len(hum)] += hum
        self.assertEqual(covered(found(voice), 9.8, 11.2), 0)

    def test_joins_without_a_hole_and_uses_each_piece_once(self):
        pieces = [noise(1.0, -40, seed)[:, None] for seed in range(3)]
        whole = bank.joined(pieces, RATE)
        self.assertEqual(len(whole), 3 * RATE - 2 * round(0.05 * RATE))
        level = [10 * np.log10(np.mean(part**2)) for part in np.array_split(whole, 60)]
        self.assertLess(max(level) - min(level), 1.5)

    def test_names_the_kind(self):
        time = np.arange(2 * RATE) / RATE
        hum = (0.01 * np.sin(2 * np.pi * 50 * time) + noise(2.0, -80))[:, None].astype(
            np.float32
        )
        self.assertEqual(bank.told(hum, RATE, -20.0)["kind"], "hum")
        self.assertEqual(
            bank.told(noise(2.0, -60)[:, None].astype(np.float32), RATE, -20.0)["kind"],
            "hiss",
        )

    def test_the_dither_of_a_file_is_no_noise_of_a_room(self):
        spectrum = np.fft.rfft(noise(2.0, -80))
        spectrum[: 17000 * 2] *= 0.01
        shaped = np.fft.irfft(spectrum)[:, None].astype(np.float32)
        self.assertTrue(bank.of_the_file(shaped, RATE))
        self.assertFalse(
            bank.of_the_file(noise(2.0, -80)[:, None].astype(np.float32), RATE)
        )

    def test_no_recording_gives_more_than_its_share(self):
        kept = bank.at_most([(0.0, 30.0), (40.0, 41.0), (50.0, 75.0)], 40.0)
        self.assertEqual(kept, [(0.0, 30.0), (50.0, 60.0)])
        self.assertEqual(bank.at_most([(3.0, 4.0)], 40.0), [(3.0, 4.0)])

    def test_a_source_of_given_places_adds_none_of_its_own(self):
        wave, given = np.zeros((RATE * 4, 1), np.float32), {
            "song": "s",
            "track": "t",
            "from": 1.0,
            "to": 2.0,
            "steady": False,
            "sure": True,
            "by": "seen",
            "kind": "tap",
        }
        wave[:, 0] = np.random.default_rng(1).normal(0, 1e-3, len(wave))
        source = {
            "song": "s",
            "singer": "x",
            "track": "t",
            "file": "f",
            "half": "learning",
            "only_given": True,
        }
        rows = bank.rows_of(source, [given], wave, RATE, "0")
        self.assertEqual(
            [(row["from"], row["to"], row["kind"]) for row in rows], [(1.0, 2.0, "tap")]
        )

    def test_a_piece_names_whose_recording_it_is(self):
        wave, given = noise(4.0, -60)[:, None].astype(np.float32), {
            "song": "s",
            "track": "t",
            "from": 1.0,
            "to": 2.0,
            "steady": True,
            "sure": True,
            "by": "seen",
        }
        credit = {
            "title": "T",
            "author": "A",
            "page": "https://example.org/1",
            "license": "CC0",
            "author_says": "not read yet",
        }
        source = {
            "song": "s",
            "singer": "x",
            "track": "t",
            "file": "f",
            "half": "learning",
            "only_given": True,
        }
        self.assertEqual(
            {
                key: value
                for key, value in bank.rows_of(
                    {**source, **credit}, [given], wave, RATE, "0"
                )[0].items()
                if key in credit
            },
            credit,
        )
        self.assertNotIn("author", bank.rows_of(source, [given], wave, RATE, "0")[0])

    def test_a_piece_that_waits_is_never_sure(self):
        wave, given = noise(4.0, -60)[:, None].astype(np.float32), {
            "song": "s",
            "track": "t",
            "from": 1.0,
            "to": 2.0,
            "steady": True,
            "sure": True,
            "by": "seen",
        }
        source = {
            "song": "s",
            "singer": "x",
            "track": "t",
            "file": "f",
            "half": "learning",
            "only_given": True,
        }
        row = bank.rows_of(
            {**source, "waits": ["a listener's ear"]}, [given], wave, RATE, "0"
        )[0]
        self.assertEqual((row["sure"], row["waits"]), (False, ["a listener's ear"]))
        row = bank.rows_of(source, [given], wave, RATE, "0")[0]
        self.assertTrue(row["sure"])
        self.assertNotIn("waits", row)

    def test_a_list_with_a_waiting_piece_is_refused_whole(self):
        settled = {"song": "a", "sure": True}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "list.json"
            path.write_text(json.dumps({"pieces": [settled]}), encoding="utf-8")
            self.assertEqual(bank.pieces_of(path), [settled])
            path.write_text(
                json.dumps(
                    {
                        "pieces": [
                            settled,
                            {
                                "song": "b",
                                "sure": False,
                                "waits": ["the author's word"],
                            },
                        ]
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(
                SystemExit, "1 of its 2 pieces wait for the author's word"
            ):
                bank.pieces_of(path)


if __name__ == "__main__":
    unittest.main()
