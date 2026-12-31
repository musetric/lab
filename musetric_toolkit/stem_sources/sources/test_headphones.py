# ruff: noqa: PLR2004
import json
import pathlib
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfiltfilt

from musetric_toolkit.stem_sources.rounds import leak_filter as lf
from musetric_toolkit.stem_sources.sources import headphones
from musetric_toolkit.stem_sources.sources import take_headphones as th

RATE = 44100


def noise(seed: int, size: float, seconds: float) -> np.ndarray:
    return (
        size * np.random.default_rng(seed).standard_normal(round(seconds * RATE))
    ).astype(np.float32)


def loudness(wave: np.ndarray) -> float:
    return float(10 * np.log10(np.square(wave).mean() + 1e-20))


def sung(seconds: float, pauses: list[tuple[float, float]]) -> np.ndarray:
    wave = noise(1, 0.1, seconds)
    for start, stop in pauses:
        wave[round(start * RATE) : round(stop * RATE)] = 0
    return wave + noise(2, 1e-4, seconds)


class HeadphonesTests(unittest.TestCase):
    def test_a_sound_without_a_counterpart_stays(self) -> None:
        breath = noise(3, 0.01, 2)
        voice = lf.voice_of(breath)
        kept = headphones.stays(
            voice, breath, np.zeros((voice.count, lf.BINS), np.float32), 0, voice.count
        )
        self.assertEqual(float(kept.min()), 1.0)

    def test_what_a_source_explains_is_lowered_and_a_louder_breath_is_not(self) -> None:
        leak, breath = noise(4, 0.001, 2), noise(5, 0.01, 2)
        for wave, low, high in ((leak, -30, -20), (leak + breath, -0.3, 0)):
            voice = lf.voice_of(wave)
            expected = lf.smoothed(np.abs(lf.spectra(leak)) ** 2, 9, 9)
            sound = lf.Sound(len(wave))
            sound.add(
                lf.spectra(wave)
                * headphones.stays(voice, wave, expected, 0, voice.count),
                0,
            )
            change = loudness(
                sound.whole(len(wave))[RATE // 2 : -RATE // 2]
            ) - loudness(wave[RATE // 2 : -RATE // 2])
            self.assertTrue(low < change <= high, change)

    def test_every_source_has_a_delay_of_its_own_and_one_that_is_not_there_is_not_heard(
        self,
    ) -> None:
        pauses = [(at, at + 2.5) for at in range(2, 30, 5)]
        voice, waves = sung(32, pauses), {
            "song": noise(6, 0.1, 32),
            "dry_lead": noise(7, 0.1, 32),
            "backing": noise(8, 0.1, 32),
        }
        for name, late in (("song", 0.003), ("dry_lead", 0.0447)):
            voice += 0.01 * lf.moved(waves[name], round(late * RATE), len(voice))
        found, told = headphones.sources_of(
            headphones.paused(lf.voice_of(voice), pauses), waves
        )
        self.assertEqual(set(found), {"song", "dry_lead"})
        for name, late in (("song", 3.0), ("dry_lead", 44.7)):
            ((_, _, heard),) = told[name]["takes"]
            self.assertAlmostEqual(heard, late, delta=0.05)

    def test_a_singer_who_shares_the_leak_or_holds_this_voice_is_no_source(
        self,
    ) -> None:
        pauses = [(at, at + 2.5) for at in range(2, 30, 5)]
        band, voice, other = (
            noise(6, 0.1, 32),
            sung(32, pauses),
            0.1 * np.roll(sung(32, pauses), 3 * RATE),
        )

        def leak(source, late, size):
            return size * lf.moved(source, round(late * RATE), len(source))

        both = {
            "dry_lead": other + leak(band, 0.009, 0.05),
            "backing": other + leak(voice, 0.030, 0.05),
        }
        found, told = headphones.sources_of(
            headphones.paused(lf.voice_of(voice + leak(band, 0.009, 0.05)), pauses),
            {"song": band, **both},
        )
        self.assertEqual(set(found), {"song"})
        self.assertAlmostEqual(
            told["dry_lead"]["not_after_the_source_ms"], 0, delta=0.1
        )
        self.assertAlmostEqual(
            told["backing"]["not_after_the_source_ms"], -30, delta=0.1
        )

    def test_what_is_left_of_a_line_is_not_cut_under_the_floor_of_the_track(
        self,
    ) -> None:
        rest = noise(29, 0.001, 4)
        voice = lf.voice_of(rest)
        level = lf.smoothed(np.abs(lf.spectra(rest)) ** 2, 3, 3)
        leak = np.zeros_like(level)
        leak[:, 100:103] = 10 * level[:, 100:103]
        kept = headphones.stays(
            voice,
            rest,
            leak,
            0,
            voice.count,
            headphones.own_floor_of(
                replace(voice, sings=np.zeros(voice.count, bool)), rest
            ),
        )
        left = (level * kept**2)[8:-8]
        self.assertGreater(left[:, 100:103].mean(), 0.5 * left[:, 110:200].mean())
        self.assertEqual(float(kept[:, 110:200].min()), 1.0)

    def test_a_leak_louder_in_the_rests_than_under_the_singing_leaves_both(
        self,
    ) -> None:
        pauses = [(at, at + 2.5) for at in range(2, 40, 5)]
        clean, band = sung(42, pauses), noise(30, 0.1, 42)
        louder = np.ones(len(clean), np.float32)
        for start, stop in pauses:
            louder[round(start * RATE) : round(stop * RATE)] = 2.5
        leak = 0.01 * lf.moved(band, round(0.01 * RATE), len(clean)) * louder
        with ThreadPoolExecutor(2) as pool:
            taken = headphones.headphones_of(
                clean + leak, pauses, {"song": band}, pool, follows=True
            )
        near = np.convolve(louder > 1, np.ones(2 * (RATE // 10) + 1), "same")
        for where in (louder > 1, near < 0.5):
            self.assertLess(
                loudness((leak - taken.by_filter)[where]), loudness(leak[where]) - 12
            )

    def test_nothing_is_put_into_a_rest_that_was_closed_by_a_gate(self) -> None:
        pauses = [(at, at + 2.5) for at in range(2, 40, 5)]
        clean, band = sung(42, pauses), noise(31, 0.1, 42)
        heard = 0.01 * lf.moved(band, round(0.01 * RATE), len(clean))
        for start, stop in pauses[1::2]:
            heard[round(start * RATE) : round(stop * RATE)] = 0
        with ThreadPoolExecutor(2) as pool:
            taken = headphones.headphones_of(
                clean + heard, pauses, {"song": band}, pool, follows=True
            )
        for start, stop in pauses[1::2]:
            inside = slice(round((start + 0.2) * RATE), round((stop - 0.2) * RATE))
            self.assertLess(
                loudness(taken.by_filter[inside]), loudness(clean[inside]) - 3
            )
        self.assertLessEqual(taken.told["highest_rest_db"], headphones.HIGHER_DB)

    def test_the_program_stops_if_one_band_of_one_rest_stands_higher(self) -> None:
        rest, tone = noise(32, 0.001, 4), 0.0005 * np.sin(
            2 * np.pi * 3000 * np.arange(4 * RATE) / RATE
        ).astype(np.float32)
        voice = lf.voice_of(np.r_[noise(33, 0.1, 4), rest])
        put_in = np.r_[
            np.zeros(5 * RATE, np.float32), tone[:RATE], np.zeros(2 * RATE, np.float32)
        ]
        headphones.ensure_no_rest_higher(voice, voice.wave, 0.99 * voice.wave)
        with self.assertRaises(ValueError):
            headphones.ensure_no_rest_higher(voice, voice.wave, voice.wave + put_in)
        kept = headphones.no_rest_higher(voice, {"song": -put_in})["song"]
        headphones.ensure_no_rest_higher(voice, voice.wave, voice.wave - kept)

    def moving(self, band: np.ndarray) -> np.ndarray:
        at = np.arange(len(band)) / RATE
        return (
            0.01 * np.interp(at - 0.01 - 0.0002 * np.sin(2 * np.pi * at / 7), at, band)
        ).astype(np.float32)

    def test_a_head_that_moves_is_followed(self) -> None:
        pauses = [(at, at + 2.5) for at in range(2, 40, 5)]
        clean, band = sung(42, pauses), noise(34, 0.1, 42)
        leak, low = self.moving(band), butter(
            6, (100, 2000), "bandpass", fs=RATE, output="sos"
        )
        with ThreadPoolExecutor(2) as pool:
            fixed, follows = (
                sosfiltfilt(
                    low,
                    leak
                    - headphones.headphones_of(
                        clean + leak, pauses, {"song": band}, pool, follows=follows
                    ).by_filter,
                )
                for follows in (False, True)
            )
        self.assertLess(loudness(follows), loudness(fixed) - 3)

    def test_a_round_that_brings_the_singer_into_the_source_is_not_kept(self) -> None:
        pauses = [(at, at + 2.5) for at in range(2, 40, 5)]
        clean, band = sung(42, pauses), sosfiltfilt(
            butter(4, 4000, fs=RATE, output="sos"), noise(34, 0.3, 42)
        ).astype(np.float32)
        leak = self.moving(band)
        with ThreadPoolExecutor(2) as pool:
            fixed, follows = (
                headphones.headphones_of(
                    clean + leak, pauses, {"song": band}, pool, follows=follows
                )
                for follows in (False, True)
            )
        self.assertFalse(follows.told["refused"])
        self.assertLess(
            loudness(leak - follows.by_filter), loudness(leak - fixed.by_filter) + 0.5
        )

    def test_the_leak_leaves_under_the_singing_and_in_the_pauses(self) -> None:
        pauses = [(at, at + 2.5) for at in range(2, 40, 5)]
        clean, band = sung(42, pauses), noise(9, 0.1, 42)
        leak = 0.01 * lf.moved(band, round(0.01 * RATE), len(clean))
        with ThreadPoolExecutor(2) as pool:
            taken = headphones.headphones_of(clean + leak, pauses, {"song": band}, pool)
        self.assertEqual(taken.told["way"], "A")
        self.assertLess(loudness(leak - taken.by_filter), loudness(leak) - 12)

    def test_the_level_of_a_leak_is_followed_where_it_jumps(
        self,
    ) -> None:
        pauses = [(at, at + 2.5) for at in range(2, 40, 5)]
        clean, band = sung(42, pauses), noise(19, 0.1, 42)
        steady = 0.01 * lf.moved(band, round(0.01 * RATE), len(clean))
        jumps = steady * np.where(np.arange(len(clean)) < 21 * RATE, 1, 0.25).astype(
            np.float32
        )
        with ThreadPoolExecutor(2) as pool:
            left = {
                (name, follows): loudness(
                    leak
                    - headphones.headphones_of(
                        clean + leak, pauses, {"song": band}, pool, follows=follows
                    ).by_filter
                )
                for name, leak in (("steady", steady), ("jumps", jumps))
                for follows in (False, True)
            }
        self.assertLess(left["jumps", True], left["jumps", False] - 6)
        self.assertLess(left["steady", True], left["steady", False] + 0.5)

    def test_a_faint_stretch_leans_on_the_level_around_it_and_not_on_the_whole_song(
        self,
    ) -> None:
        true = np.r_[np.ones(2000), np.full(2000, 0.1)]
        size = np.r_[np.full(2000, 30.0), np.full(2000, 0.3)]
        level = headphones.level_along(size * true, size).along
        self.assertLess(np.abs(level - true)[2400:3900].max(), 0.1)
        self.assertLess(np.abs(level - true)[:1600].max(), 0.1)

    def test_a_source_that_holds_the_singer_is_told_from_a_leak(
        self,
    ) -> None:
        pauses = [(at, at + 2.5) for at in range(2, 40, 5)]
        singer = sosfiltfilt(
            butter(8, 400, "highpass", fs=RATE, output="sos"), sung(42, pauses)
        ).astype(np.float32)
        band = noise(20, 0.1, 42)
        leak = 0.01 * lf.moved(band, round(0.01 * RATE), len(singer))
        clean = singer + noise(21, 1e-5, 42)
        with ThreadPoolExecutor(2) as pool:
            taken = headphones.headphones_of(clean + leak, pauses, {"song": band}, pool)
            mixed = headphones.singer_held(
                lf.voice_of(clean),
                headphones.known_of({"song": band + 0.1 * singer}, headphones.TAPS),
                pool,
            )
        self.assertFalse(taken.told["refused"])
        self.assertLess(loudness(leak - taken.by_filter), loudness(leak) - 12)
        self.assertTrue(headphones.holds_singer(mixed), mixed)

    def test_a_singer_in_the_source_is_no_danger_where_the_leak_is_far_under_the_voice(
        self,
    ) -> None:
        pauses = [(at, at + 2.5) for at in range(2, 40, 5)]
        singer, band = sung(42, pauses), noise(20, 0.1, 42)
        source, clean = band + 0.05 * singer, singer + noise(21, 1e-5, 42)
        with ThreadPoolExecutor(2) as pool:
            faint, loud = (
                headphones.headphones_of(
                    clean + size * source, pauses, {"song": source}, pool
                )
                for size in (0.001, 0.05)
            )
        self.assertTrue(
            headphones.holds_singer(
                {"song": faint.told["singer_in_the_source"]["song"]}
            )
        )
        self.assertFalse(faint.told["refused"])
        self.assertTrue(loud.told["refused"])

    def test_a_leak_goes_through_the_gains_of_the_noise_and_the_parts_add_up_to_the_bit(
        self,
    ) -> None:
        voice, leak = th.in_24_bits(
            np.stack([noise(10, 0.1, 2), noise(11, 0.1, 2)])
        ).astype(np.float32), noise(12, 0.01, 2)
        frames = th.noise_floor.frames_of(voice.shape[1])
        taken = th.in_24_bits(0.01 * voice[::-1]).astype(np.float32)
        step = th.Noise(
            taken, np.full((frames, lf.BINS), th.noise_floor.WHOLE // 2, np.uint16), ""
        ).step(voice, 1)
        inside = slice(RATE // 4, -RATE // 4)
        self.assertLess(
            loudness((step.through(leak) - leak / 2)[inside]), loudness(leak) - 60
        )
        np.testing.assert_allclose(step.left, voice[1] - taken[1])
        left = th.left_of(voice, taken, th.in_24_bits(np.stack([leak, leak])))
        np.testing.assert_array_equal(th.in_24_bits(left), left)

    def test_the_noise_of_another_source_is_refused(self) -> None:
        voice, stem = th.in_24_bits(noise(13, 0.1, 1)[None]).astype(np.float32), {
            "file": "a.flac",
            "sha256": "1",
        }
        with tempfile.TemporaryDirectory() as home:
            folder = pathlib.Path(home)
            sf.write(folder / "taken-noise.flac", voice.T, RATE, subtype="PCM_24")
            np.savez_compressed(
                folder / "gains.npz",
                gains=np.zeros((th.noise_floor.frames_of(RATE), lf.BINS), np.uint16),
            )
            (folder / "floor.json").write_text(
                json.dumps({"source": stem}), encoding="utf-8"
            )
            np.testing.assert_array_equal(th.noise_in(folder, stem, voice).taken, voice)
            with self.assertRaises(SystemExit):
                th.noise_in(folder, {**stem, "sha256": "2"}, voice)
            with self.assertRaises(SystemExit):
                th.noise_in(folder, stem, voice[:, 1:])

    def test_the_folder_of_a_cut_serves_as_the_noise_of_its_recording(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            folder = pathlib.Path(name)
            voice = np.round(noise(4, 0.1, 1.0)[None] * 2**23) / 2**23
            taken = np.round(0.2 * voice * 2**23) / 2**23
            for file, wave in (("as-it-was", voice), ("taken", taken)):
                sf.write(folder / f"{file}.flac", wave.T, lf.RATE, "PCM_24")
            (folder / "cut.json").write_text("{}", encoding="utf-8")
            found = th.noise_in(folder, {"file": "a"}, voice)
            np.testing.assert_array_equal(found.taken, taken)
            with self.assertRaisesRegex(SystemExit, "another recording"):
                th.noise_in(folder, {"file": "a"}, voice / 2)

    def test_the_gains_are_read_from_the_noise_itself_when_it_has_no_file_of_them(
        self,
    ) -> None:
        voice, leak = noise(14, 0.1, 4), noise(15, 0.01, 4)
        frames = th.noise_floor.frames_of(len(voice))
        gains = np.full((frames, lf.BINS), th.noise_floor.WHOLE, np.uint16)
        gains[:, 200:600], gains[frames // 2 :, 900:1500] = (
            th.noise_floor.WHOLE // 10,
            th.noise_floor.WHOLE // 4,
        )
        left = th.noise_floor.through(voice[:, None].astype(np.float64), gains)[:, 0]
        one, other = (
            th.noise_floor.through(leak[:, None], made)[:, 0]
            for made in (gains, th.gains_between(voice[None], left[None]))
        )
        self.assertLess(loudness(one - other), loudness(leak - one) - 15)

    def test_a_passage_is_written_only_if_it_is_the_cut_of_its_voice(
        self,
    ) -> None:
        voice = th.in_24_bits(noise(16, 0.1, 1)[None]).astype(np.float32)
        with tempfile.TemporaryDirectory() as home:
            heard, out = pathlib.Path(home) / "passages", pathlib.Path(home) / "trial"
            (heard / "x01").mkdir(parents=True)
            sf.write(
                heard / "x01" / "as-it-was.flac",
                voice[:, 100:5000].T,
                RATE,
                subtype="PCM_24",
            )
            (heard / "x01" / "place.json").write_text(
                json.dumps({"song": "x01", "voice": "dry_lead", "from_s": 100 / RATE}),
                encoding="utf-8",
            )
            passages = th.passages_of(heard)["x01.dry_lead"]
            th.write_cuts(out, passages, voice, {"cleaned": voice})
            np.testing.assert_array_equal(
                th.read(out / "x01" / "trial-cleaned.flac"), voice[:, 100:5000]
            )
            self.assertEqual(
                sorted(file.name for file in (heard / "x01").iterdir()),
                ["as-it-was.flac", "place.json"],
            )
            with self.assertRaises(SystemExit):
                th.write_cuts(out, [(heard / "x01", 101)], voice, {"cleaned": voice})


if __name__ == "__main__":
    unittest.main()
