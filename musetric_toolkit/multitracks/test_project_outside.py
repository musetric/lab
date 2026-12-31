import hashlib
import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

import h5py
import numpy as np
import soundfile as sf
from scipy.io import savemat, wavfile

from musetric_toolkit.multitracks.project_outside import outside
from musetric_toolkit.multitracks.project_tables import NOISE, OUTSIDE, SEPARATION

RATE = 8000
CREDIT = {
    "page": "https://example.org/sounds",
    "author": "Ann",
    "license": "CC0 1.0",
    "license_url": "https://creativecommons.org/publicdomain/zero/1.0/",
}


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def as_wav(wave: np.ndarray) -> bytes:
    file = io.BytesIO()
    sf.write(file, wave.T, RATE, format="WAV", subtype="DOUBLE")
    return file.getvalue()


def as_mat(wave: np.ndarray) -> bytes:
    file = io.BytesIO()
    savemat(file, {"recordings": {"ir": wave.T}})
    return file.getvalue()


def as_sofa(wave: np.ndarray) -> bytes:
    file = io.BytesIO()
    with h5py.File(file, "w") as held:
        held["Data.IR"] = np.stack([np.zeros_like(wave), wave])
    return file.getvalue()


def packed(files: dict[str, bytes]) -> bytes:
    file = io.BytesIO()
    with zipfile.ZipFile(file, "w") as archive:
        for name, data in files.items():
            archive.writestr(name, data)
    return file.getvalue()


class OutsideTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root, self.project, self.downloads = (
            Path(tmp.name) / name for name in ("dataset", "project", "downloads")
        )
        (self.project / "tools" / "train").mkdir(parents=True)
        (self.project / "tools" / "rounds").mkdir()
        self.ours = {"file": "stems/taught/dry_lead.flac"}
        self.write("rounds/steady_noises", {"left_out": [], "pieces": [self.ours]})
        self.write("train/authors", [{"author": "Known One", "state": "held"}])
        self.rows: dict[str, list[dict]] = {name: [] for name in OUTSIDE}
        draw = np.random.default_rng(1)
        self.wave = 0.2 + draw.normal(0, 0.1, (4, 400))
        self.noise("steady", "a/hum.wav", None)
        self.piece("p1", "learning", "Ann", 1)

    def write(self, name: str, value: object) -> None:
        path = self.project / "tools" / f"{name}.json"
        path.write_text(json.dumps(value), encoding="utf-8")

    def read(self, name: str) -> list | dict:
        path = self.project / "tools" / f"{name}.json"
        return json.loads(path.read_text(encoding="utf-8"))

    def piece(self, key: str, side: str, author: str, channel: int | None) -> None:
        data = as_wav(self.wave)
        heard = self.wave[[channel or 0], 80:239].T.astype("<f4")
        told = dict(noise=f"{author}: a fan", kind="hum", sound="a fan", side=side)
        told["experiment"] = NOISE
        place = dict(start_s=0.01, end_s=0.03, top_hz=None, holes=[1.0] * 5)
        place |= dict(sample_rate=RATE, channels=4)
        where = dict(archive=None, file="fans/four.wav")
        cut = dict(
            sha256=sha(data) if channel is None else None,
            take_channels=None if channel is None else [channel],
            samples_sha256=None if channel is None else sha(heard.tobytes()),
        )
        credited = CREDIT | {"author": author, "source_page": "https://example.org/a"}
        self.rows["outside_steady_noises"].append(
            dict(id=key, **told, **place, **where, **cut, **credited)
        )
        self.lay("fans/four.wav", data)

    def lay(self, name: str, data: bytes) -> None:
        path = self.downloads / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)

    def noise(self, key: str, file: str, archive: str | None) -> bytes:
        data = as_wav(self.wave[:1] * (1 + len(self.rows["outside_noises"])))
        told = dict(side="testing", sort="steady", kind="hum", sound="a fan")
        told["experiment"] = SEPARATION
        place = dict(start_s=0.01, end_s=0.04, recorder=None)
        place |= dict(sample_rate=RATE, channels=1)
        where = dict(archive=archive, file=file, sha256=sha(data))
        self.rows["outside_noises"].append(
            dict(id=key, **told, **place, **where, **CREDIT)
        )
        return data

    def room(self, key: str, files: dict[str, bytes], **told: object) -> np.ndarray:
        capsules = told["capsules"]
        wave = np.stack(
            [
                self.wave[place if len(files) > 1 else capsule]
                for place, capsule in enumerate(capsules)
            ]
        )
        if told["remove_mean"]:
            wave = wave - wave.mean(1)[:, None]
        wave = wave[:, 20:300] / 0.5 * 0.9
        for step in range(50):
            wave[:, 230 + step] *= np.cos(step / 49 * np.pi / 2) ** 2
        samples = wave.T.astype("<f4")
        named = [dict(file=name, sha256=sha(data)) for name, data in files.items()]
        cut = dict(start_sample=20, end_sample=300, peak=0.5, fade_out_samples=50)
        about = dict(side="learning", room="a hall", set="halls", position="1")
        about["experiment"] = SEPARATION
        echo = dict(reverb_s=0.4, echo_from_s=0.0, echo_to_s=0.03, sample_rate=RATE)
        self.rows["outside_rooms"].append(
            dict(
                {"archive": None, "inner_archive": None, "measurement": None},
                id=key,
                files=named,
                samples_sha256=sha(samples.tobytes()),
                **about,
                **echo,
                **cut,
                **CREDIT,
                **told,
            )
        )
        return samples

    def added(self) -> list[dict]:
        for name, rows in self.rows.items():
            path = self.root / OUTSIDE[name][0]
            path.parent.mkdir(parents=True, exist_ok=True)
            text = "".join(json.dumps(row) + "\n" for row in rows)
            path.write_text(text, encoding="utf-8")
        return outside(self.root, self.project, self.downloads)

    def listed(self, name: str) -> list[dict]:
        path = self.project / "tools" / "train" / f"recorded_{name}.json"
        rows = json.loads(path.read_text(encoding="utf-8"))
        for row in rows:
            data = (self.project / "audio" / row["file"]).read_bytes()
            self.assertEqual(sha(data), row["sha256"])
        return rows

    def test_rooms_come_out_as_the_dataset_tells(self) -> None:
        self.lay("a/hum.wav", as_wav(self.wave[:1]))
        sofa, mat = (as_sofa(self.wave), as_mat(self.wave))
        two = {"in/x.wav": as_wav(self.wave[:1]), "in/y.wav": as_wav(self.wave[1:2])}
        many = dict(capsules=[0, 3], remove_mean=False)
        expected = [
            self.room(
                "r1",
                {"deep/r.sofa": sofa},
                variable="Data.IR",
                **many | {"measurement": 1},
            ),
            self.room("r2", {"r.mat": mat}, variable="recordings.ir", **many),
            self.room(
                "r3",
                two,
                variable=None,
                capsules=[0, 0],
                remove_mean=True,
                archive="outer.zip",
                inner_archive="in/inner.zip",
            ),
        ]
        self.lay("unpacked/deep/r.sofa", sofa)
        self.lay("r.mat", mat)
        self.lay("outer.zip", packed({"in/inner.zip": packed(two)}))
        self.assertEqual(self.added(), [])
        rows = self.listed("rooms")
        self.assertEqual([row["channels"] for row in rows], [[0, 1]] * 3)
        for row, samples in zip(rows, expected, strict=True):
            rate, made = wavfile.read(self.project / "audio" / row["file"])
            self.assertEqual(rate, RATE)
            np.testing.assert_array_equal(made, samples)

    def test_without_h5py_the_way_out_is_told(self) -> None:
        self.lay("a/hum.wav", as_wav(self.wave[:1]))
        sofa = {"r.sofa": as_sofa(self.wave)}
        self.lay("r.sofa", sofa["r.sofa"])
        self.room(
            "r1",
            sofa,
            variable="Data.IR",
            capsules=[0, 3],
            remove_mean=False,
            measurement=1,
        )
        with (
            mock.patch.dict("sys.modules", {"h5py": None}),
            self.assertRaisesRegex(SystemExit, "^r.sofa .* `uv sync`"),
        ):
            self.added()

    def test_an_unpacked_file_is_known_by_its_hash(self) -> None:
        self.lay("a/hum.wav", as_wav(self.wave[:1]))
        self.room("r1", {"r.wav": b""}, variable=None, capsules=[0], remove_mean=True)
        cell = as_wav(self.wave[1:2])
        other = as_wav(self.wave[2:3])
        for key, data in {"cell": cell, "gone": other}.items():
            self.noise(key, f"audio.microphone/{key}", "part.parquet")
            self.rows["outside_noises"][-1]["sha256"] = sha(data)
        self.lay("part.parquet", b"not a zip")
        self.lay("by hand/one.wav", as_wav(self.wave[3:]))
        self.lay("by hand/two.wav", cell)
        self.lay("by hand/three.wav", b"no sound")
        missing = {row["id"]: row["why"] for row in self.added()}
        self.assertEqual(missing, {"gone": "not found", "r1": "not found"})
        self.assertEqual(self.listed("noises")[1]["sha256"], sha(cell))

    def test_another_room_than_the_one_told_is_refused(self) -> None:
        self.lay("a/hum.wav", as_wav(self.wave[:1]))
        file = {"r.wav": as_wav(self.wave[:1])}
        self.room("r1", file, variable=None, capsules=[0], remove_mean=True)
        self.lay("r.wav", file["r.wav"])
        self.rows["outside_rooms"][0]["peak"] = 0.6
        with self.assertRaisesRegex(ValueError, "^r1: .* samples_sha256"):
            self.added()

    def test_what_is_not_there_is_named_and_left_out(self) -> None:
        self.noise("absent", "b/fan.wav", "fans.zip")
        self.noise("other", "c/fan.wav", None)
        inside = self.noise("inside", "d/fan.wav", "fans.zip")
        self.room("r1", {"r.wav": b""}, variable=None, capsules=[0], remove_mean=True)
        self.lay("elsewhere/hum.wav", b"another hum")
        self.lay("z/a/hum.wav", as_wav(self.wave[:1]))
        self.lay("c/fan.wav", b"another fan")
        self.lay("fans.zip", packed({"d/fan.wav": inside}))
        missing = {row["id"]: row["why"] for row in self.added()}
        self.assertEqual(
            missing,
            {
                "absent": "another file has its name",
                "other": "another file has its name",
                "r1": "not found",
            },
        )
        rows = self.listed("noises")
        self.assertEqual(
            [row["file"] for row in rows],
            ["outside/noises/steady.wav", "outside/noises/inside.wav"],
        )
        self.assertEqual((rows[0]["half"], rows[0]["place"]), ("testing", [0.01, 0.04]))
        self.assertEqual(self.listed("rooms"), [])

    def test_steady_noises_stand_beside_those_of_the_dataset(self) -> None:
        self.lay("a/hum.wav", as_wav(self.wave[:1]))
        self.room("r1", {"r.wav": b""}, variable=None, capsules=[0], remove_mean=True)
        self.piece("p2", "testing", "Eve", None)
        self.piece("p3", "learning", "known_one", None)
        self.piece("p4", "learning", "Eve", None)
        self.rows["outside_steady_noises"][-1]["experiment"] = SEPARATION
        by_hand = CREDIT | {"sha256": "0" * 64}
        self.write("train/licensed_recordings", [by_hand])
        for _ in range(2):
            self.added()
        ours, cut, whole, known = self.read("rounds/steady_noises")["pieces"]
        self.assertEqual(ours, self.ours)
        self.assertEqual((cut["person"], cut["half"]), ("Ann", "learning"))
        self.assertEqual((cut["from"], cut["to"]), (0.0, 0.02))
        self.assertEqual((whole["from"], whole["to"]), (0.01, 0.03))
        rate, made = wavfile.read(self.project / "audio" / cut["file"])
        self.assertEqual(rate, RATE)
        np.testing.assert_array_equal(made, self.wave[1, 80:239].astype(np.float32))
        self.assertEqual(whole["sha256"], sha(as_wav(self.wave)))
        self.assertEqual(known["person"], "known_one")
        others, registered = self.read("train/licensed_recordings")
        self.assertEqual(others, by_hand)
        self.assertEqual(registered["sha256"], cut["sha256"])
        for channel in (2, 7):
            self.rows["outside_steady_noises"][0]["take_channels"] = [channel]
            missing = {row["id"]: row["why"] for row in self.added()}
            self.assertEqual(missing["p1"], "another file has its name")


if __name__ == "__main__":
    unittest.main()
