# ruff: noqa: PLR2004
import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

import numpy as np

from musetric_toolkit.stem_sources.rounds import explained_leak as el
from musetric_toolkit.stem_sources.rounds import leak_filter as lf
from musetric_toolkit.stem_sources.rounds import leak_gate as lg
from musetric_toolkit.stem_sources.rounds.leak_filter_clips import FULL, parted
from musetric_toolkit.stem_sources.rounds.leak_filter_trial import (
    BOTH_WAYS,
    files_of,
    planted,
    that_make,
    trial,
)
from musetric_toolkit.stem_sources.rounds.singer_in_band import singer_told

SECONDS = 40


def singer(draw: np.random.Generator) -> np.ndarray:
    clock = np.arange(SECONDS * lf.RATE) / lf.RATE
    voice = np.zeros(len(clock))
    at = 0.5
    while at < SECONDS - 3:
        size, pitch = draw.uniform(0.8, 2.0), draw.uniform(180, 420)
        inside = (clock >= at) & (clock < at + size)
        phase = (
            2
            * np.pi
            * np.cumsum(pitch * (1 + 0.01 * np.sin(2 * np.pi * 5.5 * clock[inside])))
            / lf.RATE
        )
        voice[inside] += (
            sum(np.sin(part * phase) / part for part in range(1, 20))
            * np.sin(np.pi * (clock[inside] - at) / size) ** 0.5
        )
        at += size + draw.uniform(0.1, 0.8)
    return (0.1 * voice).astype(np.float32)


def players(draw: np.random.Generator) -> dict[str, np.ndarray]:
    clock = np.arange(SECONDS * lf.RATE) / lf.RATE
    beat = np.exp(-((clock * 2) % 1) * 12) * draw.standard_normal(len(clock))
    chords = np.zeros(len(clock))
    for bar in range(SECONDS // 2):
        inside = (clock >= 2 * bar) & (clock < 2 * bar + 2)
        chords[inside] = sum(
            np.sign(np.sin(2 * np.pi * pitch * clock[inside]))
            for pitch in 110 * 2 ** (draw.integers(0, 24, 3) / 12)
        )
    return {
        "beat": (0.1 * beat).astype(np.float32),
        "chords": (0.03 * chords).astype(np.float32),
    }


class LeakFilter(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        draw = np.random.default_rng(3)
        cls.voice, cls.files = singer(draw), players(draw)
        cls.band = np.stack([cls.files["beat"] + cls.files["chords"]] * 2)
        cls.pool = ThreadPoolExecutor(2)

    @classmethod
    def tearDownClass(cls):
        cls.pool.shutdown()

    def ways(self, late: float) -> dict[str, lf.Known]:
        def at(wave):
            return lf.moved(wave, round((late - 0.002) * lf.RATE), len(wave))

        return {
            "band": lf.Known(("band",), (at(self.band[0]),)),
            "files": lf.Known(
                tuple(self.files), tuple(at(one) for one in self.files.values()), taps=2
            ),
        }

    def falls(self, kind: str) -> tuple[float, float, lf.Song]:
        voice, leak, late = planted(
            self.voice, self.band, list(self.files.values()), kind, 40.0, 5
        )
        heard = lf.voice_of(voice + leak)
        song = lf.song_filter(heard, self.ways(late), self.pool)
        taken = lf.taken_by(heard, song.filter)
        self.read = lf.agreed(heard, song.filter)["song"]

        def level(wave):
            return float(
                lf.db(
                    np.square(
                        np.concatenate(
                            [lf.spectra(wave)[heard.sings] * np.sqrt(lf.EAR)]
                        ).view(np.float32)
                    ).mean()
                )
            )

        return level(leak) - level(leak - taken), level(taken) - level(voice), song

    def test_a_spectrum_gives_its_sound_back(self):
        wave = np.random.default_rng(1).standard_normal(100_001).astype(np.float32)
        sound = lf.Sound(len(wave))
        for begin, end in lf.stretches(lf.frame_count(len(wave))):
            sound.add(lf.spectra(wave, begin, end), begin)
        self.assertLess(np.abs(sound.whole(len(wave)) - wave).max(), 1e-4)

    def test_the_song_leaves_from_under_the_singing(self):
        fell, _, _ = self.falls("one room")
        self.assertGreater(fell, 15)
        self.assertAlmostEqual(self.read.under_db, -40.0, delta=1.0)
        self.assertAlmostEqual(self.read.left_db, -fell, delta=3.0)

    def test_other_levels_in_the_headphones_ask_for_the_files_apart(self):
        fell, _, song = self.falls("other levels")
        self.assertGreater(fell, 12)
        self.assertEqual(song.filter.known.names, tuple(self.files))

    def test_where_there_is_no_leak_next_to_nothing_is_taken(self):
        _, taken, _ = self.falls("none")
        self.assertLess(taken, -55)

    def falls_behind_a_gate(self, kind: str) -> tuple[float, float, lg.Gated]:
        voice, leak, late = planted(
            self.voice, self.band, list(self.files.values()), kind, 35.0, 5
        )
        heard = lf.voice_of(voice + leak)
        gated = lg.gated_filter(heard, {"band": self.ways(late)["band"]}, self.pool)
        taken = lg.taken_by(heard, gated)

        def level(wave):
            return float(
                lf.db(
                    np.square(
                        np.concatenate(
                            [lf.spectra(wave)[heard.sings] * np.sqrt(lf.EAR)]
                        ).view(np.float32)
                    ).mean()
                )
            )

        return level(leak) - level(leak - taken), level(taken) - level(voice), gated

    def test_a_gate_does_not_hide_the_song_under_the_singing(self):
        fell, _, gated = self.falls_behind_a_gate("suppressed")
        self.assertGreater(fell, 4)
        opens = gated.opens[gated.heard > 0]
        self.assertTrue((np.diff(opens, axis=1) >= -1e-6).all())
        self.assertLess(np.median(opens[:, 8]), 0.3)

    def test_the_gate_takes_nothing_where_there_is_nothing(self):
        _, taken, _ = self.falls_behind_a_gate("none")
        self.assertLess(taken, -55)

    def test_no_way_is_used_where_the_singer_is_in_the_band(self):
        rows = {
            row["way"]: row
            for row in trial(
                self.voice, self.band, {}, BOTH_WAYS, 40.0, 5, {}, self.pool
            )
        }
        self.assertLess(rows["E"]["falls_sung"], 0)
        self.assertTrue(all(row["refused"] for row in rows.values()))

    def test_a_band_without_the_singer_is_not_refused(self):
        voice, leak, late = planted(
            self.voice, self.band, list(self.files.values()), "one room", 40.0, 5
        )
        self.assertFalse(
            lf.holds_singer(
                lf.singer_in(
                    lf.voice_of(voice + leak), self.ways(late)["band"], self.pool
                )
            )
        )

    def test_a_singer_in_the_band_is_told_with_her_level_and_delay(self):
        late, share = round(0.004 * lf.RATE), 0.05
        hers = lf.moved(self.voice, late, len(self.voice)) * share
        told = singer_told(
            self.voice, (self.band[0] + hers).astype(np.float32), self.pool
        )
        self.assertGreater(told["alike"][0], 0.7)
        self.assertAlmostEqual(
            told["under_own_stem_db"], 20 * np.log10(share), delta=2.0
        )
        self.assertAlmostEqual(told["arrives_ms_db"][0][0], 4.0, delta=0.2)
        self.assertLess(
            singer_told(self.voice, self.band[0], self.pool)["alike"][0], 0.2
        )

    def test_nothing_is_added_to_digital_silence(self):
        voice = self.voice + np.random.default_rng(7).normal(
            0, 1e-3, len(self.voice)
        ).astype(np.float32)
        gaps = (
            slice(5 * lf.RATE, 7 * lf.RATE),
            slice(400_017, 400_145),
            slice(420_001, 421_000),
        )
        for gap in gaps:
            voice[gap] = 0
        taken = lf.only_alive(lf.voice_of(voice), np.ones_like(voice))
        for gap in gaps:
            self.assertEqual(np.abs(taken[gap]).max(), 0)
        self.assertEqual(taken[round(1.5 * lf.RATE)], 1)

    def test_no_music_is_laid_into_a_place_the_leak_was_already_gone_from(self):
        draw = np.random.default_rng(7)
        song = (0.02 * draw.standard_normal(6 * lf.RATE)).astype(np.float32)
        wave = song + (1e-4 * draw.standard_normal(len(song))).astype(np.float32)
        gone = slice(2 * lf.RATE, 3 * lf.RATE)
        wave[gone] -= song[gone]

        def level(one, place):
            return float(lf.db((one[place] ** 2).mean()))

        kept = wave - lf.only_lower(lf.voice_of(wave), song)
        inside, outside = slice(gone.start + 2048, gone.stop - 2048), slice(
            4 * lf.RATE, 5 * lf.RATE
        )
        self.assertGreater(level(wave - song, inside), level(wave, inside) + 30)
        self.assertLess(level(kept, inside), level(wave, inside) + 0.5)
        self.assertLess(level(kept, outside), level(wave, outside) - 30)

    def test_the_voice_is_to_the_bit_what_is_left_and_what_was_taken(self):
        draw = np.random.default_rng(2)
        voice = draw.integers(-FULL // 2, FULL // 2, (1000, 2))
        left, away = parted(
            voice, draw.uniform(-0.1, 0.1, (1, 1000)).astype(np.float32)
        )
        self.assertTrue(np.array_equal(left + away, voice))
        self.assertGreater(np.abs(away).max(), 0)


class FilesOfTheBand(unittest.TestCase):
    def test_an_echo_of_the_lead_is_no_file_of_the_band(self):
        def track(role, name):
            return {"role": role, "sources": [{"path": f"{name}.wav"}]}

        clip = {
            "id": "b10",
            "gain": {"db": 0},
            "samples": 4,
            "tracks": [
                track("vocal", "lead"),
                track("instrumental", "bass"),
                track("effect return", "echo of the lead"),
                track("unclear", "solo"),
            ],
        }
        with tempfile.TemporaryDirectory() as folder:
            place = Path(folder) / "round-1"
            place.mkdir()
            (place / "recipe.json").write_text(
                json.dumps({"data_folder": "round-1", "clips": [clip]}),
                encoding="utf-8",
            )
            with (
                mock.patch("musetric_toolkit.stem_sources.rounds.rebuild.Recipe"),
                mock.patch("musetric_toolkit.stem_sources.rounds.rebuild.song_source"),
                mock.patch(
                    "musetric_toolkit.stem_sources.rounds.rebuild.placed_source",
                    return_value=np.ones((4, 2), np.float32),
                ),
            ):
                files = files_of("b10", Path(folder), Path(folder), None, 4)
        self.assertEqual(list(files), ["0 bass"])

    def test_files_count_only_if_they_make_the_band(self):
        draw = np.random.default_rng(3)
        files = {
            name: draw.standard_normal(1000).astype(np.float32)
            for name in ("bass", "drums")
        }
        band = np.stack([files["bass"] + files["drums"]] * 2)
        self.assertEqual(that_make(band, files), files)
        self.assertEqual(that_make(band, {"bass": files["bass"]}), {})
        self.assertEqual(that_make(band, {}), {})


class ExplainedLeak(unittest.TestCase):
    def test_a_planted_leak_is_told_by_its_share(self):
        draw = np.random.default_rng(4)
        length = SECONDS * el.RATE
        clock = np.arange(length) / el.RATE
        voice = (0.2 * np.sin(2 * np.pi * 200 * clock) * ((clock % 4) < 2)).astype(
            np.float32
        )

        def swells():
            return (
                np.interp(
                    clock,
                    np.arange(0, SECONDS + 1, 0.5),
                    draw.uniform(0, 1, 2 * SECONDS + 2),
                )
                ** 3
            )

        band, foreign = (
            np.stack(
                [(0.05 * draw.standard_normal(length) * swells()).astype(np.float32)]
                * 2
            )
            for _ in range(2)
        )
        for kind, share in (("same", 1.0), ("part, 50% is not ours", 0.5)):
            leak, rest, late = el.planted(voice, band, [], foreign, kind, 6)
            told = el.measured(voice + leak + rest, band, [], [], late, ())
            self.assertAlmostEqual(
                told["share"], el.true_share(leak, rest, voice, band), delta=0.07
            )
            self.assertEqual(told["whole"] > 0.85, share == 1.0)


if __name__ == "__main__":
    unittest.main()
