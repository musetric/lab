# ruff: noqa: PLR2004
from __future__ import annotations

import json
import pathlib
import tempfile
import unittest
from dataclasses import asdict

import numpy as np
import torch

from musetric_toolkit.stem_sources.clean.bank import stands_still, without_long_silence
from musetric_toolkit.stem_sources.clean.beside import (
    give_way,
)
from musetric_toolkit.stem_sources.clean.check_cleaner import Network, in_the_song
from musetric_toolkit.stem_sources.clean.faults import clicks, steady_hiss
from musetric_toolkit.stem_sources.clean.networks import (
    OldNetwork,
    beyond,
    true_pauses,
    under_the_voice,
)
from musetric_toolkit.stem_sources.clean.sounds import end_to_end
from musetric_toolkit.stem_sources.clean.stems_apart import (
    Bank,
    CleanRecipe,
    StemsApart,
)
from musetric_toolkit.stem_sources.clean.train_cleaner import shape_of
from musetric_toolkit.stem_training.cleaner import (
    CLEAN,
    NOISE,
    REVERB,
    Cleaner,
    CleanerConfig,
    backward,
    begun_from,
)
from musetric_toolkit.stem_training.song_unet import (
    RATE,
    SongUNet,
    SongUNetConfig,
)
from musetric_toolkit.stem_training.synthetic_catalog import use_catalog

setUpModule = use_catalog

if __name__ == "__main__":
    give_way()
SMALL = {
    "width": 8,
    "heads": 2,
    "depth": 1,
    "song_width": 16,
    "song_heads": 2,
    "song_depth": 1,
    "frames": 160,
}
CPU = torch.device("cpu")


def said_something(model: Cleaner) -> Cleaner:
    torch.nn.init.normal_(model.head[-1].weight, std=0.1)
    return model


class CleanerTests(unittest.TestCase):

    def setUp(self) -> None:
        torch.manual_seed(0)
        self.model = said_something(Cleaner(CleanerConfig(**SMALL)))

    def heard(self) -> tuple[torch.Tensor, torch.Tensor]:
        stems = 0.1 * torch.randn(2, 3, 2, self.model.config.window)
        mixture = stems.sum(1)
        levels = torch.stack([self.model.song_levels(wave) for wave in mixture])
        return (stems, self.model(mixture, levels, torch.zeros(2)))

    def test_the_three_add_up_to_what_was_given(self) -> None:
        stems, found = self.heard()
        self.assertEqual(found.shape, stems.shape)
        self.assertLess(
            float((found.sum(1) - stems.sum(1)).detach().abs().max()), 1e-06
        )

    def test_parts_go_through_the_masks_of_the_whole(self) -> None:
        parts = 0.1 * torch.randn(2, 2, 3 * RATE)
        whole, apart = (
            self.model.taken_out(parts.sum(0)),
            self.model.taken_out(parts.sum(0), parts),
        )
        self.assertEqual(whole.shape, (1, 2, 2, 3 * RATE))
        self.assertGreater(float(whole.abs().max()), 0.0001)
        self.assertLess(float((apart.sum(0) - whole[0]).abs().max()), 1e-06)

    def test_silence_gives_silence(self) -> None:
        self.assertEqual(
            float(self.model.taken_out(torch.zeros(2, RATE)).abs().max()), 0.0
        )

    def test_a_question_that_is_not_asked_teaches_nothing(self) -> None:
        stems, found = self.heard()
        told = backward(
            found, stems, torch.tensor([True, False]), torch.tensor([True, False])
        )
        self.assertTrue((told[0, [REVERB, NOISE, CLEAN]] > 0).all())
        self.assertEqual(float(told[1].abs().sum()), 0.0)
        self.assertGreater(float(self.model.head[-1].weight.grad.abs().sum()), 0.0)

    def test_a_question_asked_in_its_place_teaches_nothing_beside_it(self) -> None:
        stems, found = self.heard()
        where = torch.zeros(2, stems.shape[-1])
        where[0], where[1, 40000:80000] = (1, 1)
        leaf = found.detach().requires_grad_()
        yes = torch.tensor([True, True])
        backward(leaf, stems, yes, yes, where)
        taught = leaf.grad.abs().amax((1, 2))
        self.assertGreater(float(taught[0, 1000:-1000].min()), 0)
        self.assertGreater(float(taught[1, 42000:78000].min()), 0)
        self.assertEqual(float(taught[1, :40000].max()), 0.0)
        self.assertEqual(float(taught[1, 80000:].max()), 0.0)

    def test_it_takes_its_shape_from_the_weights_it_begins_with(self) -> None:
        old = SongUNet(
            SongUNetConfig(
                **{**SMALL, "depth": 3, "frames": 550}, whose=True, together=4
            )
        )
        with tempfile.TemporaryDirectory() as folder:
            path = pathlib.Path(folder) / "weights.pt"
            torch.save(
                {
                    "config": {**asdict(old.config), "kind": "unet"},
                    "weights": old.state_dict(),
                },
                path,
            )
            shape = shape_of(str(path))
        self.assertEqual(
            {
                key: shape.get(key)
                for key in ("depth", "width", "frames", "whose", "together")
            },
            {"depth": 3, "width": 8, "frames": None, "whose": None, "together": None},
        )
        begun_from(Cleaner(CleanerConfig(**shape)), old.state_dict())
        self.assertEqual(shape_of(""), {})


class OldNetworkTests(unittest.TestCase):

    def setUp(self) -> None:
        torch.manual_seed(0)
        shape = {name: size for name, size in SMALL.items() if name != "frames"}
        self.old = OldNetwork(
            {
                "config": shape,
                "weights": said_something(
                    SongUNet(SongUNetConfig(**shape))
                ).state_dict(),
            },
            CPU,
            over_floor=300.0,
        )
        self.old.model.load_state_dict(said_something(self.old.model).state_dict())

    def test_the_blocks_leave_no_seam_at_any_length(self) -> None:
        for length in (3000, 5 * RATE + 1764, 10 * RATE + 7, 11 * RATE):
            wave = 0.1 * torch.randn(2, length)
            self.old.over_floor = None
            plain = self.old.taken_out(wave)
            self.old.over_floor = 300.0
            capped = self.old.taken_out(wave)
            self.assertEqual(capped.shape, plain.shape)
            if length > 4096:
                low = under_the_voice(wave, 2049)[:, None]
                wanted = torch.istft(
                    self.old.spectrum(plain[0, 1]) * (1 - low)
                    + self.old.spectrum(wave) * low,
                    4096,
                    882,
                    window=torch.hann_window(4096),
                    length=length,
                )
                self.assertLess(
                    float((capped[0, 1] - wanted).abs().max()), 1e-05, length
                )

    def test_a_noise_is_no_louder_than_in_the_pauses(self) -> None:
        wave = 0.001 * torch.randn(2, 12 * RATE)
        wave[:, 3 * RATE : 9 * RATE] += 0.1 * torch.randn(2, 6 * RATE)
        self.old.over_floor = 3.0
        noise = self.old.taken_out(wave)[0, 1]
        spectrum = self.old.spectrum(noise)[:, 100:].abs().square().mean((0, 1))
        self.assertLess(float(spectrum[200:400].mean() / spectrum[20:120].mean()), 3.0)


class ExampleTests(unittest.TestCase):

    def setUp(self) -> None:
        torch.manual_seed(0)
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.path = pathlib.Path(self.folder.name)

    def kept(self, name: str, seconds: float, sides: int = 2) -> dict:
        wave = 3000 * torch.randn(sides, int(seconds * RATE))
        np.save(self.path / f"{name}.npy", wave.numpy().astype(np.int16))
        return {
            "name": name,
            "seconds": seconds,
            "loud_db": -20.0,
            "own_db": -80.0,
            "file_loud_db": -70.0,
        }

    def bank(
        self, half: str, places: dict | None = None, fault: str = "", bands: tuple = ()
    ) -> Bank:
        listed = {
            "voices": [
                {
                    **self.kept("voice", 20, 1),
                    "source": "opera",
                    "singer": "she",
                    "half": half,
                    "dry": True,
                }
            ],
            "noises": [
                {
                    **self.kept(f"own-{at}", 1.5),
                    "song": "n1",
                    "stem": "dry_lead",
                    "half": half,
                    "steady": at < 2,
                    "kind": "hiss",
                }
                for at in range(3)
            ],
            "recorded noises": [
                {
                    **self.kept("outside", 5),
                    "half": half,
                    "kind": "steady",
                    "group": "a fan",
                }
            ],
            "rooms": [{**self.kept("hall", 1), "song": "r1", "half": half}],
            "recorded rooms": [
                {**self.kept("chapel", 1, 1), "place": "a chapel", "half": half}
            ],
        }
        if fault:
            listed["voices"][0]["left_out"] = fault
        return Bank(listed, self.path, half, CPU, list(bands), places)

    def test_noise_from_outside_is_for_the_test_alone(self) -> None:
        self.assertEqual(self.bank("learning").noises["recorded"], {})
        self.assertEqual(list(self.bank("testing").noises["recorded"]), ["a fan"])

    def test_a_voice_that_is_left_out_is_never_drawn(self) -> None:
        self.assertEqual(list(self.bank("learning").voices), ["opera"])
        self.assertEqual(self.bank("learning", fault="hiss -30 dB").voices, {})

    def test_every_noise_that_is_laid_comes_from_our_own_pauses(self) -> None:
        examples = StemsApart(
            self.bank("learning"),
            CleanRecipe(seconds=(12.0, 13.0), noise=1.0, events=0.5, reverb=1.0),
        )
        heard, rooms = (set(), set())
        for seed in range(12):
            made = examples.draw(np.random.default_rng(seed))
            self.assertIsNone(made.where)
            self.assertTrue(bool(torch.isfinite(made.stems).all()))
            heard |= {told[0] for told in made.notes.get("steady", ())} | set(
                made.notes.get("events", ())[:1]
            )
            rooms.add(made.notes["reverb"]["room"])
        self.assertEqual(heard, {"n1 dry_lead", "n1"})
        self.assertEqual(rooms, {"delay", "true effect", "recorded room"})

    def test_a_faint_band_goes_and_a_quiet_second_voice_stays(self) -> None:
        band = torch.zeros(2, 60 * RATE, dtype=torch.int16)
        band[:] = (
            3000 * torch.sin(2 * torch.pi * 3000 * torch.arange(60 * RATE) / RATE)
        ).short()
        examples = StemsApart(
            self.bank("learning", bands=(("b1", band),)),
            CleanRecipe(
                seconds=(12.0, 13.0),
                noise=0.0,
                reverb=0.0,
                behind=1.0,
                behind_db=(-30.0, -30.0),
                second=1.0,
                pressed=0.0,
                gated=0.0,
                toned=0.0,
                dull=0.0,
            ),
        )
        made = examples.draw(np.random.default_rng(2))
        self.assertEqual(made.notes["behind"], ["b1", -30.0])
        self.assertEqual(made.notes["second"][0], "she")
        self.assertTrue(made.noise)
        spectrum = torch.fft.rfft(made.stems.mean(1)).abs()
        near = slice(
            int(2990 * made.stems.shape[2] / RATE),
            int(3010 * made.stems.shape[2] / RATE),
        )
        self.assertGreater(
            float(spectrum[NOISE, near].max()), 100 * float(spectrum[NOISE].median())
        )
        self.assertEqual(float(spectrum[REVERB].max()), 0.0)

    def test_a_short_pause_is_never_repeated_for_long(self) -> None:
        examples = StemsApart(self.bank("learning"), CleanRecipe())
        piece = 0.01 * torch.randn(2, RATE // 2)
        for seed in range(6):
            wave = examples.in_spans([piece], 20 * RATE, np.random.default_rng(seed))
            sounds = (
                wave.square().mean(0).unfold(0, RATE // 50, RATE // 50).mean(1) > 1e-06
            ).tolist()
            longest = max(
                len(run)
                for run in "".join("x" if one else " " for one in sounds).split()
            )
            self.assertEqual(wave.shape, (2, 20 * RATE))
            self.assertLessEqual(longest, 25 + 2)
            self.assertIn(False, sounds)

    def test_a_whole_track_is_asked_in_its_marked_pauses_only(self) -> None:
        stored = torch.zeros(2, 60 * RATE, dtype=torch.int16)
        stored[:, 20 * RATE : 23 * RATE] = 100
        stored[:, 30 * RATE :] = 9000
        examples = StemsApart(
            self.bank("learning", {"n1": {"n1 dry_lead": (stored, [[20.0, 23.0]])}}),
            CleanRecipe(in_place=1.0, toned=0.0),
        )
        for seed in range(8):
            made = examples.draw(np.random.default_rng(seed))
            loud = made.stems[NOISE].abs().amax(0)
            asked = loud[made.where > 0]
            self.assertGreater(len(asked), 0)
            self.assertLess(float(asked.max() - asked.min()), 1e-06)
            self.assertGreater(float(asked.min()), 0)
            self.assertEqual(float(made.stems[[REVERB, CLEAN]].abs().max()), 0.0)
            self.assertTrue(made.reverb and made.noise)

    def test_a_whole_song_tells_what_is_left_and_what_is_lost(self) -> None:
        time = torch.arange(20 * RATE) / RATE
        voice = 0.1 * torch.sin(2 * torch.pi * 440 * time) * (time % 4 < 2)
        noise = 0.001 * torch.randn(2, len(time))
        places = [[at + 2.1, at + 3.9] for at in (0, 4, 8, 12, 16)]

        class Taken:

            def __init__(self, share: float) -> None:
                self.share = share

            def taken_out(
                self, wave: torch.Tensor, parts: torch.Tensor, batch: int
            ) -> torch.Tensor:
                return torch.stack(
                    (torch.zeros_like(parts), (0.9 * noise + self.share * voice)[None]),
                    1,
                )

        clean, lossy = (
            in_the_song(
                Network(Taken(share)),
                voice + noise,
                places,
                [
                    {"kind": "breath", "from": 4.5, "to": 5.5},
                    {"kind": "breath", "from": 2.5, "to": 3.5},
                ],
            )
            for share in (0.0, 0.03)
        )
        self.assertAlmostEqual(clean["pauses"], 20.0, delta=0.5)
        self.assertAlmostEqual(clean["even"], 0.0, delta=0.5)
        self.assertLess(clean["voice lost at most"], -45.0)
        self.assertAlmostEqual(lossy["voice lost at most"], -30.5, delta=0.5)
        self.assertGreater(lossy["least even"], 10.0)
        self.assertEqual(
            [len(told["taken"]["breath"]) for told in (clean, lossy)], [1, 1]
        )
        self.assertLess(clean["taken"]["breath"][0], 0.05)
        self.assertAlmostEqual(lossy["taken"]["breath"][0], 0.09, delta=0.03)


class SoundTests(unittest.TestCase):

    def test_what_lies_under_the_singer_is_no_voice(self) -> None:
        time = torch.arange(4 * RATE) / RATE
        rumble, voice = (
            torch.sin(2 * torch.pi * 32 * time),
            torch.sin(2 * torch.pi * 220 * time),
        )
        low = under_the_voice((0.03 * rumble + 0.1 * voice)[None].repeat(2, 1), 2049)
        self.assertEqual(float(low[3]), 1.0)
        self.assertEqual(float(low[20:].max()), 0.0)

    def test_pauses_laid_end_to_end_have_no_dip_and_no_loop(self) -> None:
        pieces = [0.01 * torch.randn(2, size) for size in (RATE, RATE // 2, 3 * RATE)]
        wave = end_to_end(pieces, 20 * RATE, np.random.default_rng(4))
        self.assertEqual(wave.shape, (2, 20 * RATE))
        level = 10 * torch.log10(
            wave.square().mean(0).unfold(0, RATE // 20, RATE // 20).mean(1) / 0.0001
        )
        self.assertLess(float(level.abs().max()), 1.5)
        size = 2 * wave.shape[1]
        spectrum = torch.fft.rfft(wave[0], n=size)
        itself = torch.fft.irfft(spectrum.abs().square(), n=size)
        self.assertLess(float(itself[RATE // 10 : 19 * RATE].max() / itself[0]), 0.35)
        self.assertEqual(
            end_to_end([pieces[1][:, :4000]], RATE, np.random.default_rng(1)).shape,
            (2, RATE),
        )

    def test_many_short_pieces_make_no_line_and_no_beat(self) -> None:
        from musetric_toolkit.stem_sources.clean.laid import (  # noqa: PLC0415
            comes_back,
            finest_line,
        )

        torch.manual_seed(2)
        whole = 0.01 * torch.randn(2, 20 * RATE)
        pieces = [
            whole[:, at * RATE : at * RATE + int(RATE * long)]
            for at, long in enumerate((0.1, 0.13, 0.2, 0.17, 0.25, 0.12, 0.3))
        ]
        laid, loop = (
            end_to_end(pieces, 20 * RATE, np.random.default_rng(4)),
            pieces[2].repeat(1, 100),
        )
        self.assertLess(finest_line(laid), finest_line(whole) + 4)
        self.assertGreater(finest_line(loop), finest_line(whole) + 7)
        self.assertLess(comes_back(laid), 0.35)
        self.assertGreater(comes_back(loop), 0.9)

    def test_a_hiss_and_a_click_in_a_collection_are_found(self) -> None:
        draw, time = (np.random.default_rng(3), np.arange(24 * RATE) / RATE)
        voice = (0.1 * np.sin(2 * np.pi * 220 * time) * (time % 6 < 3)).astype(
            np.float32
        )
        hiss = draw.normal(size=len(time)).astype(np.float32)
        told = steady_hiss(voice + 0.002 * hiss)
        self.assertTrue(told["heard"])
        self.assertAlmostEqual(
            told["at_most_db"], 20 * np.log10(0.002 / 0.0707) - 1.4, delta=1.0
        )
        self.assertFalse(steady_hiss(voice + 0.0001 * hiss)["heard"])
        self.assertIsNone(steady_hiss(0.1 * hiss)["heard"])
        self.assertEqual(clicks(voice + 0.0001 * hiss), [])
        knocked = voice + 0.0001 * hiss
        knocked[int(10.5 * RATE) : int(10.5 * RATE) + 200] += 0.05 * draw.normal(
            size=200
        ).astype(np.float32)
        self.assertEqual([round(sound["from"]) for sound in clicks(knocked)], [10])

    def test_a_leak_that_comes_and_goes_is_no_steady_noise(self) -> None:
        draw = np.random.default_rng(1)
        steady = draw.uniform(0.8, 1.2, (150, 9)) * 1e-06
        leak = steady * np.where(np.arange(150) // 25 % 2, 10.0, 1.0)[:, None]
        self.assertTrue(stands_still(steady))
        self.assertFalse(stands_still(leak))

    def test_a_long_silence_is_cut_out_and_a_breath_beside_the_voice_stays(
        self,
    ) -> None:
        wave = np.zeros((1, 6 * RATE), np.float32)
        wave[:, :RATE] = 0.1 * np.sin(np.arange(RATE) * 0.1)
        kept = without_long_silence(wave)
        self.assertGreater(kept.shape[1], RATE)
        self.assertLess(kept.shape[1], 2 * RATE)

    def test_a_small_share_of_a_cell_counts_as_nothing(self) -> None:
        mask = torch.tensor([0.2, 0.5, 0.75, 1.0]) + 0j
        self.assertTrue(
            torch.allclose(beyond(mask, 0.5).real, torch.tensor([0.0, 0.0, 0.5, 1.0]))
        )
        self.assertTrue(torch.equal(beyond(mask, 0.0), mask))

    def test_a_breath_in_a_pause_is_no_true_pause(self) -> None:
        torch.manual_seed(1)
        length = 16 * RATE
        wave = 0.0005 * torch.randn(2, length)
        for start in (0, 6, 12):
            wave[:, start * RATE : (start + 3) * RATE] += 0.1 * torch.sin(
                2 * torch.pi * 220 * torch.arange(3 * RATE) / RATE
            )
        breath = torch.randn(2, RATE // 2)
        wave[:, 4 * RATE : 4 * RATE + RATE // 2] += 0.0016 * (
            breath - torch.nn.functional.avg_pool1d(breath[None], 9, 1, 4)[0]
        )
        rests = true_pauses(wave, torch.zeros_like(wave), 882, 3.0).amax(0)

        def moment(second):
            return int(second * RATE / 882)

        self.assertEqual(float(rests[moment(0.2) : moment(2.9)].max()), 0.0)
        self.assertEqual(float(rests[moment(4) : moment(4.5)].max()), 0.0)
        self.assertGreater(float(rests[moment(9.5) : moment(11.5)].mean()), 0.95)
        self.assertGreater(float(rests[moment(4.8) : moment(5.7)].mean()), 0.8)

    def test_a_stem_that_is_cut_to_silence_has_no_floor(self) -> None:
        wave = torch.zeros(2, 20 * RATE)
        for start in (0, 5, 10, 15):
            wave[:, start * RATE : (start + 2) * RATE] = 0.1 * torch.randn(2, 2 * RATE)
            wave[:, (start + 3) * RATE : (start + 3) * RATE + RATE // 2] = (
                0.002 * torch.randn(2, RATE // 2)
            )
        self.assertEqual(float(true_pauses(wave, wave, 882, 9.0).max()), 0.0)

    def test_the_word_of_the_network_alone_proves_no_pause(self) -> None:
        wave = 0.001 * torch.randn(2, 14 * RATE)
        wave[:, : 3 * RATE] += 0.1 * torch.randn(2, 3 * RATE)
        wave[:, 3 * RATE : 6 * RATE] *= 3
        still, said = true_pauses(wave, 0.9 * wave, 882, 3.0)
        self.assertEqual(float(still[:290].max()), 0.0)
        self.assertEqual(float(said[:140].max()), 0.0)
        self.assertGreater(float(said[170:680].min()), 0.99)
        self.assertGreater(float(still[320:680].mean()), 0.9)
        nobody_sings = (
            0.001
            * torch.randn(2, 14 * RATE)
            * torch.linspace(0, 1, 14 * RATE).mul(40).floor().remainder(2)
        )
        self.assertEqual(
            float(true_pauses(nobody_sings, nobody_sings, 882, 3.0).max()), 0.0
        )


class LayerTests(unittest.TestCase):

    def test_the_table_is_swapped_in_whole(self) -> None:
        from musetric_toolkit.stem_sources.clean.layers import swap_in  # noqa: PLC0415

        with tempfile.TemporaryDirectory() as folder:
            path = pathlib.Path(folder) / "layers.json"
            for count in (1, 2):
                swap_in(
                    path,
                    {
                        "format": 1,
                        "network": "n",
                        "tracks": {str(index): {} for index in range(count)},
                    },
                )
                self.assertEqual(
                    len(json.loads(path.read_text(encoding="utf-8"))["tracks"]), count
                )
            self.assertEqual(
                [one.name for one in pathlib.Path(folder).iterdir()], ["layers.json"]
            )

    def test_a_loud_noise_in_the_pauses_is_no_voice_in_the_noise(self) -> None:
        from musetric_toolkit.stem_sources.clean.layers import (  # noqa: PLC0415
            heard_in_the_singing,
        )

        draw = np.random.default_rng(1)
        hiss = (0.01 * draw.standard_normal((2, 8 * RATE))).astype(np.float32)
        voice = 0.1 * draw.standard_normal((2, 8 * RATE)).astype(np.float32)
        voice[:, 2 * RATE : 4 * RATE] = 0
        noise = hiss.copy()
        noise[:, : 2 * RATE], noise[:, 4 * RATE :] = (0, 0)
        self.assertLess(heard_in_the_singing((voice + hiss).T, noise, RATE), -60)
        self.assertGreater(
            heard_in_the_singing((voice + hiss).T, noise + 0.1 * voice, RATE), -25
        )


if __name__ == "__main__":
    unittest.main()
