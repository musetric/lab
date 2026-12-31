from __future__ import annotations

import argparse
import hashlib
import io
import logging
import zipfile
from collections import defaultdict
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING

import h5py
import numpy as np
import soundfile as sf
from scipy.io import loadmat, wavfile

from musetric_toolkit.multitracks.project import TRAIN, written
from musetric_toolkit.multitracks.project_tables import table

if TYPE_CHECKING:
    from collections.abc import Iterator

FOLDER, PEAK = (Path("outside"), 0.9)


class NotThereError(Exception):
    def __init__(self, **told: str | None) -> None:
        super().__init__(told)
        self.told = told


class Downloads:
    def __init__(self, folder: Path) -> None:
        self.named: dict[str, list[Path]] = defaultdict(list)
        for path in sorted(folder.resolve(strict=True).rglob("*")):
            if path.is_file():
                self.named[path.name].append(path)
        self.opened: dict[tuple[str, ...], list[zipfile.ZipFile]] = {}
        self.last: tuple[str, bytes] = ("", b"")

    def on_disk(self, name: str) -> list[Path]:
        wanted = PurePosixPath(name).parts[::-1]

        def alike(path: Path) -> int:
            pairs = zip(wanted, path.parts[::-1], strict=False)
            return next(
                (n for n, (a, b) in enumerate(pairs) if a != b), len(path.parts)
            )

        return sorted(self.named.get(wanted[0], []), key=alike, reverse=True)

    def packed(self, archives: tuple[str, ...]) -> list[zipfile.ZipFile]:
        if archives not in self.opened:
            self.opened[archives] = [
                zipfile.ZipFile(found)
                for found in self.copies(archives[-1], archives[:-1])
                if zipfile.is_zipfile(found)
            ]
        return self.opened[archives]

    def copies(
        self, name: str, archives: tuple[str, ...]
    ) -> Iterator[Path | io.BytesIO]:
        yield from self.on_disk(name)
        for archive in self.packed(archives) if archives else ():
            if name in archive.namelist():
                yield io.BytesIO(archive.read(name))

    def read(self, row: dict, file: str, sha256: str) -> bytes:
        if self.last[0] == sha256:
            return self.last[1]
        why = "not found"
        archives = tuple(
            name for name in (row["archive"], row.get("inner_archive")) if name
        )
        for found in self.copies(file, archives):
            data = found.read_bytes() if isinstance(found, Path) else found.getvalue()
            if hashlib.sha256(data).hexdigest() == sha256:
                self.last = (sha256, data)
                return data
            why = "another file has its name"
        raise NotThereError(
            page=row["page"], archive=row["archive"], file=file, why=why
        )


def measured(row: dict, file: str, data: bytes) -> np.ndarray:
    kind = PurePosixPath(file).suffix.lower()
    if kind == ".sofa":
        with h5py.File(io.BytesIO(data)) as held:
            wave = held[row["variable"]][row["measurement"]]
    elif kind == ".mat":
        wave = loadmat(io.BytesIO(data), simplify_cells=True)
        for name in row["variable"].split("."):
            wave = wave[name]
    else:
        wave, _ = sf.read(io.BytesIO(data), always_2d=True)
    wave = np.atleast_2d(np.asarray(wave, dtype=np.float64))
    return wave if wave.shape[-1] == max(wave.shape) else wave.T


def prepared(row: dict, waves: list[np.ndarray]) -> np.ndarray:
    one_file = len(waves) == 1
    wave = np.stack(
        [
            waves[0 if one_file else place][capsule]
            for place, capsule in enumerate(row["capsules"])
        ]
    )
    if row["remove_mean"]:
        wave = wave - wave.mean(1, keepdims=True)
    wave = wave[:, row["start_sample"] : row["end_sample"]] / row["peak"] * PEAK
    fade = row["fade_out_samples"]
    wave[:, wave.shape[1] - fade :] *= np.cos(np.linspace(0, np.pi / 2, fade)) ** 2
    samples = np.ascontiguousarray(wave.T, dtype="<f4")
    if hashlib.sha256(samples.tobytes()).hexdigest() != row["samples_sha256"]:
        raise ValueError(
            f"{row['id']}: the files are those of the dataset, and the room made "
            "of them is another one than samples_sha256 tells"
        )
    return samples


def credit(row: dict) -> dict[str, str]:
    return {
        "page": row["page"],
        "author": row["author"],
        "licence": f"{row['license']}, {row['license_url']}",
    }


def noise(row: dict, downloads: Downloads, audio: Path) -> dict:
    data = downloads.read(row, row["file"], row["sha256"])
    place = FOLDER / "noises" / f"{row['id']}{PurePosixPath(row['file']).suffix}"
    (audio / place).write_bytes(data)
    return {
        "sort": row["sort"],
        "half": row["side"],
        "kind": row["kind"],
        "thing": row["sound"],
        "recorder": row["recorder"],
        "file": place.as_posix(),
        "place": [row["start_s"], row["end_s"]],
        **credit(row),
        "sha256": row["sha256"],
    }


def room(row: dict, downloads: Downloads, audio: Path) -> dict:
    waves = [
        measured(row, named["file"], downloads.read(row, **named))
        for named in row["files"]
    ]
    samples = prepared(row, waves)
    place = FOLDER / "rooms" / f"{row['id']}.wav"
    wavfile.write(audio / place, row["sample_rate"], samples)
    return {
        "half": row["side"],
        "place": row["room"],
        "set": row["set"],
        "position": row["position"],
        "rt_s": row["reverb_s"],
        "channels": list(range(samples.shape[1])),
        "sounds": [row["echo_from_s"], row["echo_to_s"]],
        "file": place.as_posix(),
        "sha256": hashlib.sha256((audio / place).read_bytes()).hexdigest(),
        **credit(row),
    }


def outside(root: Path, project: Path, folder: Path) -> list[dict]:
    if not (project / TRAIN).is_dir():
        raise ValueError(f"{project} is not a project: no {TRAIN.as_posix()}")
    downloads, missing = (Downloads(folder), [])
    for name, make in (("noises", noise), ("rooms", room)):
        (project / "audio" / FOLDER / name).mkdir(parents=True, exist_ok=True)
        rows = []
        for row in table(root, f"outside_{name}"):
            try:
                rows.append(make(row, downloads, project / "audio"))
            except NotThereError as told:
                missing.append({"id": row["id"], **told.told})
        written(project / TRAIN / f"recorded_{name}.json", rows)
        logging.info("recorded_%s.json: %d", name, len(rows))
    written(project / TRAIN / "outside_missing.json", missing)
    return missing


def main_cli(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Add the noises and the rooms that others recorded to a project, from "
            "the files that somebody has downloaded from the pages in the dataset."
        )
    )
    parser.add_argument("dataset", type=Path)
    parser.add_argument("project", type=Path)
    parser.add_argument("downloads", type=Path, help="the folder with the files")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    missing = outside(args.dataset, args.project, args.downloads)
    of: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in missing:
        of[row["page"], row["archive"] or row["file"]].append(row)
    for (page, wanted), rows in of.items():
        logging.warning("left out %d: %s of %s", len(rows), wanted, page)
    if missing:
        logging.warning("Each one and why: tools/train/outside_missing.json")


if __name__ == "__main__":
    main_cli()
