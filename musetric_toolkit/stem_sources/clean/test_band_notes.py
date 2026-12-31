# ruff: noqa: PLR2004
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

from musetric_toolkit.stem_sources.clean import band_notes

RATE, SECONDS, LATE = 44100, 24, 0.03
AT = np.arange(SECONDS * RATE) / RATE
WHOLE = [(0.0, float(SECONDS))]
DELAY = [(0.0, SECONDS + 1.0, LATE)]
SCALE = (392.0, 494.0, 587.0, 740.0, 880.0, 1175.0, 1480.0, 1760.0)
NOTE, HUMMED = (12.05, 12.4), 1000.0


def melody(late: float, phases: int, tuned: float = 1.0) -> np.ndarray:
    chosen, turned = np.random.default_rng(1), np.random.default_rng(phases)
    sound = np.zeros(len(AT))
    time = np.arange(int(0.38 * RATE)) / RATE
    fade = np.clip(np.minimum(time, time[-1] - time) / 0.02, 0, 1)
    for start in np.arange(0.2, SECONDS - 1, 0.4):
        first = int((start + late) * RATE)
        for hertz in chosen.choice(SCALE, 2, replace=False):
            wave = np.sin(2 * np.pi * hertz * tuned * time + turned.uniform(0, 6.28))
            sound[first : first + len(time)] += wave * fade
    return sound


def tone(hertz: float, start: float, end: float) -> np.ndarray:
    edge = np.clip(np.minimum(AT - start, end - AT) / 0.05, 0, 1)
    return np.sin(2 * np.pi * hertz * AT) * edge


def level(sound: np.ndarray) -> float:
    return float(10 * np.log10((sound**2).mean() + 1e-20))


def step(sound: np.ndarray, band: np.ndarray) -> tuple[np.ndarray, dict]:
    leak, told = band_notes.led_by_the_band(sound, WHOLE, band, DELAY)
    return leak[0], told


class BandNotes(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.band = 0.1 * melody(0.0, 1)
        cls.room = 1e-4 * np.random.default_rng(5).standard_normal(len(AT))
        cls.notes = 3e-5 * melody(LATE, 2)

    def test_the_notes_go_though_their_wave_does_not_follow_the_band(self) -> None:
        leak, told = step(self.room + self.notes, self.band)
        self.assertGreater(told["taken"], 0.6 * told["paths"])
        self.assertLess(level(self.notes - leak), level(self.notes) - 5)

    def test_nothing_goes_where_the_band_played_something_else(self) -> None:
        others = 3e-5 * melody(LATE, 2, tuned=2 ** (2.5 / 12))
        leak, _ = step(self.room + others, self.band)
        self.assertLess(level(leak), level(others) - 20)

    def test_a_bare_room_stays_as_it_is(self) -> None:
        leak, _ = step(self.room, self.band)
        self.assertLess(level(leak), level(self.room) - 45)

    def test_a_loud_sound_of_the_singer_on_a_note_of_the_band_stays(self) -> None:
        there = slice(int(12.05 * RATE), int(12.35 * RATE))
        played = np.abs(np.fft.rfft(self.band[there], 1 << 16))
        singer = 0.02 * tone(float(played.argmax()) * RATE / (1 << 16), 12.05, 12.38)
        leak, _ = step(self.room + self.notes + singer, self.band)
        self.assertLess(level(leak[there]), level(singer[there]) - 40)

    def test_silence_passes(self) -> None:
        leak, told = step(np.zeros(len(AT)), self.band)
        self.assertFalse(leak.any())
        self.assertEqual(told["taken"], 0)

    def test_the_gaps_are_where_the_voice_is_silent(self) -> None:
        voice = 0.1 * (
            tone(440, 1.0, 5.0) + tone(440, 5.3, 9.0) + tone(440, 9.05, 20.0)
        )
        found = band_notes.gaps(voice)
        self.assertTrue(any(4.9 < s < 5.1 and 5.2 < e < 5.4 for s, e in found))
        self.assertFalse(any(8.9 < s < 9.1 for s, e in found))

    def test_a_note_left_alone_in_the_silence_of_the_voice_goes_and_the_layers_add_up(
        self,
    ) -> None:
        full = band_notes.FULL
        start, end = NOTE
        band = self.band.copy()
        band[int(11 * RATE) : int(13.5 * RATE)] = 0
        band += 0.1 * tone(HUMMED, start - LATE, end - LATE)
        alone = 1e-4 * tone(HUMMED, start, end)
        voice = 0.1 * (tone(330, 1.0, 9.0) + tone(330, 16.0, 23.0)) + alone
        layers = {
            "voice": np.round(voice * full).astype(np.int64),
            "noise": np.round(self.room / 10 * full).astype(np.int64),
            "headphones": np.zeros(len(AT), np.int64),
        }
        layers["as-it-was"] = sum(layers.values())
        with tempfile.TemporaryDirectory() as folder:
            old, new = Path(folder) / "old", Path(folder) / "new"
            old.mkdir()
            for name, sound in layers.items():
                kept = (np.stack([sound, sound], 1) << 8).astype(np.int32)
                sf.write(old / f"{name}.flac", kept, RATE, subtype="PCM_24")
            sf.write(old / "band.flac", band, RATE, subtype="PCM_24")
            asked = [str(old), str(old / "band.flac"), str(new)]
            asked += ["--late", str(LATE * 1000)]
            said = io.StringIO()
            with (
                patch.object(sys, "argv", ["band_notes", *asked]),
                contextlib.redirect_stdout(said),
            ):
                band_notes.main()
            self.assertIn("gaps", json.loads(said.getvalue()))
            after = {name: band_notes.layer(new / f"{name}.flac") for name in layers}
        parts = after["voice"] + after["noise"] + after["headphones"]
        self.assertTrue(np.array_equal(parts, after["as-it-was"]))
        self.assertTrue(np.array_equal(after["as-it-was"][0], layers["as-it-was"]))
        there = slice(int(start * RATE), int(end * RATE))
        self.assertLess(
            level(after["voice"][0, there] / full), level(alone[there]) - 12
        )
        sung = slice(int(2 * RATE), int(8 * RATE))
        self.assertTrue(np.array_equal(after["voice"][0, sung], layers["voice"][sung]))


if __name__ == "__main__":
    unittest.main()
