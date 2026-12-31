# ruff: noqa: PLR2004
import json
import pathlib
import tempfile
import unittest
import unittest.mock

import numpy as np
import soundfile as sf
import torch
from scipy.signal import butter, resample_poly, sosfiltfilt

from musetric_toolkit.stem_sources.sources import (
    bars,
    build,
    leaks,
    leave_out,
    places,
    uncut,
)
from musetric_toolkit.stem_sources.sources.lists import lists_of, told
from musetric_toolkit.stem_sources.sources.low_leak import low_leak
from musetric_toolkit.stem_training.examples import as_stored

RATE = 44100


def noise(seed: int, size: float, seconds: float, channels: int = 2) -> np.ndarray:
    return (
        np.random.default_rng(seed)
        .uniform(-size, size, (channels, round(seconds * RATE)))
        .astype(np.float32)
    )


class SourcesTests(unittest.TestCase):
    def test_what_leaves_a_voice_leaves_it_to_the_bit(self) -> None:
        voice = np.round(noise(1, 0.7, 2) * build.WHOLE).astype(np.int32)
        voice[:, :50] = build.WHOLE - 1
        wanted = noise(2, 0.02, 2)
        for gain in (0.0, -3.7, 2.4):
            taken, stuck = build.movable(wanted, voice, gain)
            stored = [
                as_stored((wave.T / build.WHOLE).astype(np.float32), gain).int()
                for wave in (voice, voice - taken, taken)
            ]
            self.assertTrue(torch.equal(stored[1] + stored[2], stored[0]))
            self.assertLess(
                float(np.abs(taken / build.WHOLE - wanted)[:, 50:].max()), 3 / 32767
            )
            self.assertLess(stuck, 0.02 * voice.size)

    def test_the_numbers_are_those_of_the_trainer(self) -> None:
        wave = np.round(noise(3, 0.999, 1) * build.WHOLE).astype(np.int32)
        for gain in (0.0, -5.31, 4.0):
            self.assertTrue(
                torch.equal(
                    as_stored((wave.T / build.WHOLE).astype(np.float32), gain).int(),
                    torch.from_numpy(build.as_trained(wave, gain)),
                )
            )

    def test_a_place_opens_and_closes_softly(self) -> None:
        shown = build.shown_at([{"from": 0.5, "to": 1.0}], RATE * 2)
        self.assertEqual(
            (
                shown[round(0.75 * RATE)],
                shown[round(0.4 * RATE)],
                shown[round(1.1 * RATE)],
            ),
            (1, 0, 0),
        )
        self.assertLess(float(np.abs(np.diff(shown)).max()), 0.01)

    def test_a_song_is_built_and_read_back_by_the_trainer(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = pathlib.Path(folder)
            stems, waves = {}, {
                "dry_lead": noise(4, 0.2, 6),
                "instrumental": noise(5, 0.2, 6),
            }
            waves["dry_lead"][:, 2 * RATE : 4 * RATE] = noise(6, 0.001, 2)
            for name, wave in waves.items():
                stems[name] = {
                    "file": f"{name}.flac",
                    **build.written(
                        root / f"{name}.flac",
                        np.round(wave * build.WHOLE).astype(np.int32),
                    ),
                    "sounds": 5.0,
                }
            song = {
                "song": "one",
                "singer": "a",
                "dry": True,
                "gain_db": -2.5,
                "stems": stems,
            }
            listed = [
                {"from": 2.2, "to": 2.8, "why": "click"},
                {"from": 3.0, "to": 3.6, "why": "leak of instrumental"},
                {"from": 3.7, "to": 3.9, "why": "steady noise"},
            ]
            row = build.of_song(
                {
                    "song": song,
                    "root": folder,
                    "out": str(root / "set"),
                    "leaks": folder,
                    "voices": {"dry_lead": {"loud_db": -20.0, "places": listed}},
                }
            )
            self.assertEqual(
                set(row["files"]),
                {
                    "dry_lead",
                    "dry_lead.taken-headphones",
                    "dry_lead.taken-noise",
                    "dry_lead.cleaned",
                },
            )
            self.assertTrue(
                row["voices"][0]["exact_24"] and row["voices"][0]["exact_trained"]
            )
            cleaned, noises = lists_of([song], {"one": row})
            read = told(song, cleaned[0], noises["one"], row, root)
            self.assertTrue(all(read.values()), json.dumps(read))
            self.assertIn("mixture is less the headphones alone", read)
            whole = sf.read(root / row["files"]["dry_lead.cleaned"]["file"])[0]
            self.assertEqual(
                (row["voices"][0]["leak_places_s"], row["voices"][0]["noise_places_s"]),
                (0.6, 0.8),
            )
            left = sf.read(root / row["files"]["dry_lead.taken-noise"]["file"])[0]
            self.assertEqual(float(np.abs(left[3 * RATE :]).max()), 0.0)
            for start, end, most in (
                (2.3, 2.7, 0.0),
                (3.1, 3.5, 1 / 32767),
                (3.75, 3.85, 1 / 32767),
            ):
                self.assertLessEqual(
                    float(np.abs(whole[round(start * RATE) : round(end * RATE)]).max()),
                    most,
                )

    def test_a_bar_sees_what_it_is_for(self) -> None:
        voice = noise(7, 0.1, 4)
        louder = voice.copy()
        louder[:, RATE : RATE + 9000] *= 1.2
        self.assertEqual(bars.most_louder(voice, voice * 0.9), 0)
        self.assertGreater(bars.most_louder(voice, louder), 1)
        tone = voice[0] + 0.02 * np.sin(
            2 * np.pi * 3000 * np.arange(voice.shape[1]) / RATE
        ).astype(np.float32)
        self.assertEqual(bars.new_cells(voice[0], voice[0] * 0.8, 0.003), 0)
        self.assertGreater(bars.new_cells(voice[0], tone, 0.003), bars.NEW_SHARE)

    def test_noise_that_follows_the_band_is_told(self) -> None:
        beats = np.repeat(
            np.random.default_rng(8).uniform(0.05, 1, 200), RATE // 5
        ).astype(np.float32)
        band = noise(9, 0.1, 40, 1)[0] * beats
        inside = bars.frames_inside(
            build.shown_at([{"from": 2, "to": 20}, {"from": 25, "to": 38}], len(band))
        )
        self.assertTrue(
            bars.holds_band(band * 0.01 + noise(10, 1e-4, 40, 1)[0], band, inside)[
                "holds"
            ]
        )
        self.assertFalse(
            bars.holds_band(noise(11, 1e-3, 40, 1)[0], band, inside)["holds"]
        )
        self.assertIsNone(bars.holds_band(band, band, inside & False)["alike"])

    def test_noise_between_two_places_goes_with_them(self) -> None:
        wave = noise(12, 1e-3, 10, 2)
        wave[:, 6 * RATE : 6 * RATE + 9000] *= 30
        kept = [
            {"from": 1.0, "to": 2.0, "why": "calm noise", "db": 0, "over_db": 0},
            {
                "from": 8.0,
                "to": 9.0,
                "why": "leak of instrumental",
                "db": 0,
                "over_db": 0,
            },
        ]
        found = places.as_beside(wave, kept, [(0.0, 10.0)], [(4.0, 4.5)])
        inside = places.steps_in(
            [
                (place["from"], place["to"])
                for place in found
                if not place["why"].startswith("leak")
            ],
            200,
        )
        for at, taken in (
            (1.5, True),
            (3.0, True),
            (4.2, False),
            (5.0, True),
            (6.1, False),
            (7.0, True),
            (8.5, True),
        ):
            self.assertEqual(bool(inside[round(at / places.STEP_S)]), taken, at)
        self.assertEqual(
            len(
                build.joined(
                    [{"from": 0, "to": 1}, {"from": 1.0, "to": 2}, {"from": 3, "to": 4}]
                )
            ),
            2,
        )

    def test_a_short_pause_is_held_against_the_noise_of_the_whole_voice(self) -> None:
        wave = noise(12, 1e-3, 10, 2)
        kept = [
            {"from": start, "to": end, "why": "calm noise", "db": 0, "over_db": 0}
            for start, end in ((1.0, 2.0), (6.5, 6.65))
        ]
        found = places.as_beside(wave, kept, [(0.0, 5.0), (6.0, 7.0)], [])
        self.assertTrue(
            any(
                place["why"] == places.ALIKE
                and place["from"] < 6.45
                and place["to"] > 6.8
                for place in found
            )
        )

    def test_a_loud_spot_does_not_keep_the_noise_around_it(self) -> None:
        wave = noise(12, 1e-3, 10, 2)
        wave[:, 5 * RATE : round(5.05 * RATE)] *= 30
        (first, second), alone = places.level_parts(wave, 2.0, 8.0), places.level_parts(
            wave, 6.0, 8.0
        )
        self.assertEqual((first[0], second[1], alone), (2.0, 8.0, [(6.0, 8.0)]))
        self.assertTrue(4.9 <= first[1] <= 5.0 and 5.05 <= second[0] <= 5.15)

    def test_nothing_is_taken_out_of_a_cut(self) -> None:
        leak = noise(5, 1e-3, 6, 2)
        heard = noise(6, 1e-2, 6, 2) + leak
        heard[:, 3 * RATE : round(3.2 * RATE)] = 0
        parts, seconds = build.held_back(heard, {"instrumental": leak})
        self.assertEqual(
            float(
                np.abs(
                    parts["instrumental"][:, round(3.02 * RATE) : round(3.18 * RATE)]
                ).max()
            ),
            0.0,
        )
        self.assertLessEqual(
            bars.most_louder(heard, heard - parts["instrumental"]), bars.LOUDER_DB
        )
        self.assertTrue(
            np.array_equal(parts["instrumental"][:, : 2 * RATE], leak[:, : 2 * RATE])
        )
        self.assertTrue(0.2 <= seconds < 0.5)
        heard = noise(6, 1e-2, 6, 2) + leak
        self.assertIs(
            build.held_back(heard, {"instrumental": leak})[0]["instrumental"], leak
        )

    def test_a_short_gap_goes_only_if_nothing_is_named_in_it(self) -> None:
        wave = noise(12, 1e-3, 10, 2)
        wave[:, round(5.0 * RATE) : round(5.1 * RATE)] *= 30
        level = 10 * np.log10(np.square(wave[:, :RATE]).mean())
        kept = [
            {"from": start, "to": end, "why": "calm noise", "db": level, "over_db": 0}
            for start, end in (
                (1.0, 2.0),
                (2.1, 3.0),
                (3.1, 4.0),
                (4.3, 5.0),
                (5.1, 6.0),
            )
        ]
        rows = [
            {"from": 0.0, "to": 10.0, "kind": "steady", "in": [0.0, 10.0]},
            {"from": 3.02, "to": 3.08, "kind": "consonant", "in": [0.0, 10.0]},
        ]
        added = places.without_short_gaps(wave, kept, rows)[len(kept) :]
        self.assertEqual(
            [(place["from"], place["to"]) for place in added], [(2.0, 2.1)]
        )

    def test_the_loud_notes_of_a_leak_go_with_the_quiet_ones(self) -> None:
        wave = noise(12, 1e-3, 10, 2)
        for start, louder in ((2.0, 2), (4.0, 2), (6.0, 30), (8.0, 2)):
            wave[:, round(start * RATE) : round((start + 0.5) * RATE)] *= louder
        level = 10 * np.log10(np.square(wave[:, :RATE]).mean())
        kept = [
            {"from": start, "to": end, "why": "leak of the band", "db": level}
            for start, end in (
                (1.0, 2.0),
                (2.5, 4.0),
                (4.5, 6.0),
                (6.5, 8.0),
                (8.5, 9.0),
            )
        ]
        rows = [
            {"from": 0.0, "to": 10.0, "kind": "steady", "in": [0.0, 10.0]},
            {"from": 4.1, "to": 4.3, "kind": "breath", "in": [0.0, 10.0]},
        ]
        whole = places.without_notes_of_a_leak(
            wave, kept, [{"source": "the band", "from": 0.0, "to": 8.2}], rows, []
        )
        self.assertEqual(
            [(place["from"], place["to"]) for place in whole if place not in kept],
            [(2.0, 2.5)],
        )
        self.assertEqual(places.without_notes_of_a_leak(wave, kept, [], rows, []), kept)
        rows.append({"from": 6.1, "to": 6.2, "kind": "knock", "in": [0.0, 10.0]})
        for marks, more in (
            ([], [2.0]),
            ([{"kind": "click", "from": 6.0, "to": 7.0}], [2.0]),
            ([{"kind": "knock", "from": 6.0, "to": 7.0}], [2.0, 6.0]),
        ):
            whole = places.without_notes_of_a_leak(
                wave,
                kept,
                [{"source": "the band", "from": 0.0, "to": 8.2}],
                rows,
                marks,
            )
            self.assertEqual(
                [place["from"] for place in whole if place not in kept], more
            )

    def test_a_song_with_a_leak_keeps_no_noise_of_its_pauses(self) -> None:
        song = {
            "song": "a",
            "stems": {"dry_lead": {}, "backing": {}, "instrumental": {}},
        }
        with tempfile.TemporaryDirectory() as made:
            folder = pathlib.Path(made)
            calm = {"dry_lead": {"places": [{"why": "calm noise"}]}}
            self.assertFalse(build.holds_a_leak(song, calm, folder))
            self.assertTrue(
                build.holds_a_leak(
                    song,
                    calm
                    | {
                        "backing": {
                            "places": [{"why": "leak of the band, seen from near"}]
                        }
                    },
                    folder,
                )
            )
            np.savez(folder / "a.dry_lead.npz")
            self.assertFalse(build.holds_a_leak(song, calm, folder))
            np.savez(folder / "a.backing.npz", song=np.zeros(4))
            self.assertTrue(build.holds_a_leak(song, calm, folder))

    def test_every_take_gets_a_filter_of_its_own(self) -> None:
        wave, heard = noise(12, 1e-2, 10, 1)[0], []

        def of(one: np.ndarray, cut: slice) -> tuple[dict, dict]:
            self.assertTrue(
                np.array_equal(
                    wave[cut][RATE * 2 : round(RATE * 2.9)],
                    one[RATE * 2 : round(RATE * 2.9)],
                )
            )
            heard.append((np.flatnonzero(one)[[0, -1]] + (cut.start or 0)) / RATE)
            return {"song": one * len(heard)}, {"way": "A", "refused": False}

        parts, row = leaks.by_take(wave, [[[-1, 3.0], [7.0, 11.0]], [[3.0, 7.0]]], of)
        for at, times in ((1, 1), (5, 2), (8, 1)):
            self.assertTrue(
                np.allclose(
                    parts["song"][at * RATE : (at + 1) * RATE],
                    wave[at * RATE : (at + 1) * RATE] * times,
                )
            )
        self.assertEqual(
            (
                row["way"],
                len(row["takes"]),
                [round(float(edge), 1) for edge in heard[1]],
            ),
            ("A", 2, [3.0, 7.0]),
        )
        with self.assertRaises(ValueError):
            leaks.by_take(wave, [[[-1, 3.0]], [[4.0, 11.0]]], of)
        parts, row = leaks.by_take(wave, [[[-1, 3.0]], [[4.0, 11.0]]], of, [[3.0, 4.0]])
        self.assertEqual(
            (
                float(
                    np.abs(parts["song"][round(3.1 * RATE) : round(3.9 * RATE)]).max()
                ),
                len(row["takes"]),
            ),
            (0.0, 2),
        )

    def test_nothing_is_taken_where_the_sound_goes_to_the_band(self) -> None:
        outside = build.outside_of([[0.0, 2.0], [3.0, 4.0]], 5 * RATE)
        self.assertEqual(
            (
                float(outside[: 2 * RATE].max()),
                float(outside[3 * RATE : 4 * RATE].max()),
            ),
            (0.0, 0.0),
        )
        self.assertEqual(
            float(outside[round(2.02 * RATE) : round(2.98 * RATE)].min()), 1.0
        )

    def test_hum_that_has_to_stay_leaves_a_cut_place_with_the_leak(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            tone = (
                0.003
                * np.sin(2 * np.pi * 120 * np.arange(6 * RATE) / RATE).astype(
                    np.float32
                )
                * np.ones((2, 1), np.float32)
            )
            voice = noise(23, 0.2, 6)
            voice[:, 2 * RATE : 4 * RATE], voice[:, 5 * RATE :] = (
                tone[:, 2 * RATE : 4 * RATE],
                0,
            )
            wave = np.round(voice * build.WHOLE).astype(np.int32)
            task = {
                "leaks": folder,
                "leaky": True,
                "voices": {
                    "dry_lead": {
                        "loud_db": -20.0,
                        "lines": [120.0],
                        "places": [
                            {"from": 2.5, "to": 3.5, "why": "leak of instrumental"}
                        ],
                    }
                },
            }
            with unittest.mock.patch.object(
                build,
                "hum_of",
                lambda heard, lines: tone if lines else np.zeros_like(heard),
            ):
                row, files = build.of_voice(
                    {"song": "one", "stems": {"dry_lead": {}, "instrumental": {}}},
                    "dry_lead",
                    wave,
                    task,
                    lambda source, length: np.zeros(length, np.float32),
                )
            self.assertIn("R2: louder", row["hum_left"])
            self.assertTrue(row["exact_24"] and row["exact_trained"])
            self.assertLessEqual(
                float(
                    np.abs(
                        files["dry_lead.cleaned"][
                            :, round(2.6 * RATE) : round(3.4 * RATE)
                        ]
                    ).max()
                )
                / build.WHOLE,
                1 / 32767,
            )

    def test_the_bass_of_a_leak_is_found_under_a_voice(self) -> None:
        length = 60 * RATE
        band = noise(21, 0.2, 60, 1)[0]
        low = sosfiltfilt(
            butter(2, 200, fs=RATE, output="sos"),
            np.concatenate([np.zeros(70), band])[:length],
        ).astype(np.float32)
        voice = noise(22, 0.02, 60, 1)[0]
        voice[20 * RATE : 24 * RATE] = 0
        inside = butter(4, (40, 180), "band", fs=1050, output="sos")

        def power(wave):
            return float(
                np.square(
                    sosfiltfilt(inside, resample_poly(wave, 1, 42).astype(np.float64))[
                        1050 * 25 :
                    ]
                ).mean()
            )

        taken, _ = low_leak(voice + low * 0.2 * (voice != 0), band)
        self.assertLess(power(low * 0.2 - taken), power(low * 0.2) / 30)
        self.assertLess(float(np.abs(taken[21 * RATE : 23 * RATE]).max()), 1 / 65536)
        self.assertLess(power(low_leak(voice, band)[0]), power(low * 0.2) / 100)

    def test_a_leak_without_a_stem_is_no_noise(self) -> None:
        kept = [
            {"from": 1.0, "to": 2.0, "why": "steady noise"},
            {"from": 4.0, "to": 5.0, "why": "steady noise"},
            {"from": 1.2, "to": 1.3, "why": "click"},
        ]
        told = places.with_heard_leaks(
            kept,
            [
                {"source": "other", "from": 0.5, "to": 1.9},
                {"source": "other", "from": 4.8, "to": 6.0},
            ],
        )
        self.assertEqual(
            [place["why"] for place in told], ["leak of other", "steady noise", "click"]
        )

    def test_a_leak_left_in_a_pause_is_found_at_its_delay(self) -> None:
        draw = np.random.default_rng(3)
        band, room = draw.normal(0, 0.1, 44100), draw.normal(0, 0.002, 44100)
        late = np.r_[np.zeros(441), band[:-441]] * 0.03
        sure, delay, _ = uncut.likeness(
            (late + room).astype(np.float32), band.astype(np.float32)
        )
        self.assertGreater(sure, uncut.SURE)
        self.assertAlmostEqual(delay, 10.0, delta=0.1)
        self.assertLess(
            uncut.likeness(room.astype(np.float32), band.astype(np.float32))[0],
            uncut.SURE,
        )

    def test_consonants_sung_together_are_no_leak(self) -> None:
        def find(
            at: float, delay: float, long: float = 1.0, level: float = -30.0
        ) -> dict:
            return {
                "song": "a",
                "voice": "backing",
                "source": "dry_lead",
                "from": at,
                "to": at + long,
                "delay_ms": delay,
                "level_db": level,
            }

        self.assertEqual(
            uncut.one_delay([find(1, 2.0), find(5, 9.0), find(9, 17.0)]), []
        )
        self.assertEqual(
            len(uncut.one_delay([find(1, 2.0), find(5, 2.4, 1.5), find(9, 17.0)])), 2
        )
        self.assertEqual(
            uncut.one_delay([find(1, 8.0), find(7.4, 8.0), find(13.8, 8.0)]), []
        )

    def test_a_song_leaves_with_its_lead_and_stays_without_a_second_voice(self) -> None:
        songs = [
            {
                "song": name,
                "stems": {"dry_lead": {}, "double_harmony": {}, "instrumental": {}},
            }
            for name in ("a", "b", "c")
        ]
        rows = [
            {"song": "a", "voice": "dry_lead", "noise_db": -35.0},
            {"song": "b", "voice": "double_harmony", "noise_db": -39.0},
            {"song": "c", "voice": "dry_lead", "noise_db": None},
        ]
        kept = leave_out.without(songs, leave_out.over(rows, -40.0))
        self.assertEqual(
            {song["song"]: list(song["stems"]) for song in kept},
            {
                "b": ["dry_lead", "instrumental"],
                "c": ["dry_lead", "double_harmony", "instrumental"],
            },
        )

    def test_places_keep_away_from_a_voice(self) -> None:
        self.assertEqual(
            places.less([(0.0, 3.0)], [(1.0, 1.5), (2.8, 4.0)]),
            [(0.0, 1.0), (1.5, 2.8)],
        )
        self.assertEqual(places.both([(0.0, 2.0)], [(1.0, 3.0)]), [(1.0, 2.0)])
        rows = [
            {"kind": "voice", "from": 0.0, "to": 1.0, "pause": 1},
            {"kind": "steady", "from": 1.0, "to": 2.0, "pause": 1},
        ]
        self.assertEqual(
            places.steady_rows(rows), [(1.0 + places.AFTER_VOICE, 2.0 - places.BESIDE)]
        )


if __name__ == "__main__":
    unittest.main()
