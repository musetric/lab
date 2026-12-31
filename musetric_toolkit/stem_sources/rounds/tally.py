# ruff: noqa: S603
from __future__ import annotations

import argparse
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from musetric_toolkit.stem_sources.locations import catalog
from musetric_toolkit.stem_sources.output import emit

SETTINGS = catalog(
    "rounds",
    "tally",
    "the songs of each class, the rounds of songs heard again and the songs whose "
    "voices are laid over each other",
)
RATE = 22050
FRAME = 2205
RANGE_DB = 24
WORKERS = 6
WIDEN_FRAMES = 7
END = 10000
VOICES = ("dry_lead", "double_harmony", "backing", "fx")
ROUNDS = {
    "a": "round-2",
    "b": "round-3",
    "c": "round-4",
    "d": "round-5",
    "e": "round-6",
    "f": "round-7",
    "g": "round-8",
    "h": "round-9",
    "0": "effects-check",
    "1": "effects-check",
    "x": "effects-check",
}
OVERLAP = (
    (
        "dry_lead",
        {"double_harmony": "harmony"},
    ),
    (
        "dry_lead",
        {"double_harmony": "harmony"},
    ),
    (
        "dry_lead",
        {"double_harmony": "harmony", "backing": "backing"},
    ),
    (
        "dry_lead",
        {"double_harmony": "harmony", "backing": "backing"},
    ),
    (
        "dry_lead",
        {"double_harmony": "harmony"},
    ),
    (
        "dry_lead",
        {"double_harmony": "harmony", "backing": "backing"},
    ),
    (
        "dry_lead",
        {"double_harmony": "harmony"},
    ),
    (
        "dry_lead",
        {"double_harmony": "harmony", "backing": "backing"},
    ),
    (
        "main-vox",
        {"double-vox": "harmony"},
    ),
    (
        "lead-vocals",
        {
            "lead-vocals-ending-double": "harmony",
            "backing-vox-1 backing-vox-2": "backing",
        },
    ),
    (
        "vox-lead",
        {
            "vox2-re-do": "harmony",
            "vox-tag-harmony": "unsure",
            "vox-tax-harmony-hi": "unsure",
        },
    ),
    (
        "spinningmerkaba",
        {
            "kara-square@0-90 kara-square@135-END": "harmony",
            "kara-square@90-135": "backing",
        },
    ),
    (
        "vocals",
        {
            "sackjo-vox-hi": "drifts",
            "sackjo-vox-mid": "drifts",
            "sackjo-vox-lo": "drifts",
        },
    ),
    (
        "snowflake-pell snowflake-vocal-scat",
        {"sackjo22-vox": "drifts"},
    ),
    (
        "vocals",
        {"backing-choir-silke": "backing"},
    ),
    (
        "lead-vox",
        {
            "bvox2@0-40 bvox3@0-40": "harmony",
            "bvox2@120-END bvox3@120-END": "backing",
            "bvox1": "backing",
            "kara-square": "backing",
        },
    ),
    (
        "vox-main spoken-words",
        {
            "vox-backings@0-105 vox-backings@120-END": "harmony",
            "vox-backings@105-120": "backing",
        },
    ),
    (
        "mr-yesterday",
        {"sille-uhh": "backing", "chor": "backing"},
    ),
    (
        "phil-vocal",
        {"andy-bvs": "harmony"},
    ),
    (
        "lead-vox",
        {
            "doubles-and-harm-vox": "harmony",
            "guttural-vox": "harmony",
            "backing-vocals-and-harms": "drifts",
        },
    ),
    (
        "ldc2",
        {
            "bg1": "drifts",
            "bgd1": "drifts",
            "bg2": "drifts",
            "bgd2": "drifts",
            "bg3": "drifts",
            "bgd3": "backing",
            "bg4": "backing",
            "bgd4": "backing",
        },
    ),
)


class Songs:

    def __init__(self, data: Path, ffmpeg: str):
        self.data = data
        self.ffmpeg = ffmpeg
        self.masks: dict[Path, np.ndarray] = {}

    def stem(self, song: str, name: str) -> Path:
        return (
            self.data
            / SETTINGS["heard_again"].get(song, ROUNDS[song[0]])
            / "stems"
            / song
            / f"{name}.flac"
        )

    def path(self, song: str, name: str) -> Path:
        if song[0] == "a":
            return self.stem(song, name)
        return self.data / ROUNDS[song[0]] / "clips" / song / f"{name}.flac"

    def samples(self, path: Path) -> np.ndarray:
        command = [
            self.ffmpeg,
            "-v",
            "error",
            "-i",
            str(path),
            "-ac",
            "1",
            "-ar",
            str(RATE),
            "-f",
            "f32le",
            "-",
        ]
        return np.frombuffer(
            subprocess.run(command, capture_output=True, check=True).stdout,
            np.float32,
        ).astype(float)

    def mask(self, path: Path) -> np.ndarray:
        if path not in self.masks:
            x = self.samples(path)
            frames = len(x) // FRAME
            level = 10 * np.log10(
                np.mean(x[: frames * FRAME].reshape(frames, FRAME) ** 2, 1) + 1e-14
            )
            self.masks[path] = level > level.max() - RANGE_DB
        return self.masks[path]

    def part(self, song: str, spec: str) -> np.ndarray:
        name, _, span = spec.partition("@")
        mask = self.mask(self.path(song, name)).copy()
        if span:
            start, end = (
                END if edge == "END" else int(edge) for edge in span.split("-")
            )
            keep = np.zeros(len(mask), bool)
            keep[start * 10 : end * 10] = True
            mask &= keep
        return mask

    def union(self, song: str, specs: str) -> np.ndarray:
        parts = [self.part(song, spec) for spec in specs.split()]
        size = min(len(part) for part in parts)
        return np.any([part[:size] for part in parts], axis=0)

    def seconds(self, song: str) -> np.ndarray:
        length = len(self.samples(self.stem(song, "dry_lead"))) / RATE
        voices = [self.stem(song, name) for name in VOICES]
        return np.array(
            [length]
            + [self.mask(path).sum() / 10 if path.exists() else 0.0 for path in voices]
        )


def minutes(songs: Songs) -> None:
    totals = []
    for title, group in SETTINGS["classes"].items():
        with ThreadPoolExecutor(WORKERS) as pool:
            rows = dict(zip(group, pool.map(songs.seconds, group), strict=False))
        for song, row in rows.items():
            emit(title, song, *np.round(row, 1))
        totals.append(sum(rows.values()))
        emit(
            title,
            "minutes: length, lead, harmony, backing, fx",
            *np.round(totals[-1] / 60, 1),
        )
        if title == "class 1":
            emit(
                "of it AlbumDB",
                *np.round(
                    sum((row for song, row in rows.items() if song[0] == "a")) / 60, 1
                ),
            )
    emit("both", *np.round(sum(totals) / 60, 1))


def one_by_one(songs: Songs, chosen: list[str]) -> None:
    with ThreadPoolExecutor(WORKERS) as pool:
        rows = dict(zip(chosen, pool.map(songs.seconds, chosen), strict=False))
    for song, row in rows.items():
        emit(song, "seconds: length, lead, harmony, backing, fx", *np.round(row, 1))


def overlap(songs: Songs) -> None:
    rows = []
    songs_of_it = SETTINGS.numbered("overlap", 3, 23)
    for song, (lead_specs, parts) in zip(songs_of_it, OVERLAP, strict=True):
        lead = (
            np.convolve(songs.union(song, lead_specs), np.ones(WIDEN_FRAMES), "same")
            > 0
        )
        for specs, role in parts.items():
            part = songs.union(song, specs)
            size = min(len(part), len(lead))
            seconds = part[:size].sum() / 10
            share = (part[:size] & lead[:size]).sum() / 10 / seconds
            rows.append((role, seconds, share))
            emit(
                f"{song}  {role:8} {seconds:6.1f} s  with the lead {share:5.0%}  {specs}"  # noqa: E501
            )
    for role in ("harmony", "backing"):
        chosen = [(seconds, share) for name, seconds, share in rows if name == role]
        total = sum((seconds for seconds, _ in chosen))
        together = sum((seconds * share for seconds, share in chosen)) / total
        emit(
            f"{role}: {total:.0f} s, with the lead {together:.0%}, the least of a part {min((share for _, share in chosen)):.0%}"  # noqa: E501
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Count what the labelled songs of rounds 2 to 9 and of "
            "the effects check hold, for docs/dataset.md. Plays "
            "nothing and writes nothing."
        )
    )
    parser.add_argument(
        "table",
        choices=["minutes", "overlap", "songs"],
        help=(
            "minutes of every voice in the stems of classes 1 and "
            "2, how much of each harmony and backing part sounds "
            "with the lead, or the seconds of every voice in the "
            "stems of --only"
        ),
    )
    parser.add_argument(
        "--only",
        nargs="+",
        default=[],
        metavar="ID",
        help="the songs of the table songs",
    )
    parser.add_argument(
        "--data",
        type=Path,
        required=True,
        help=(
            "the folder that holds round-2 to round-9 and "
            "effects-check, with their stems and clips"
        ),
    )
    parser.add_argument("--ffmpeg", required=True)
    args = parser.parse_args()
    SETTINGS.check()
    songs = Songs(args.data, args.ffmpeg)
    if args.table == "songs":
        one_by_one(songs, args.only)
    else:
        {"minutes": minutes, "overlap": overlap}[args.table](songs)


if __name__ == "__main__":
    main()
