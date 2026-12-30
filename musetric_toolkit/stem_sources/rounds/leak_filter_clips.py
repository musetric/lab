# ruff: noqa: PLR0913
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np

from musetric_toolkit.stem_sources.output import emit

RATE, FULL, SPARE_BITS = (44100, 1 << 23, 8)


def whole_samples(ffmpeg: str, path: Path) -> np.ndarray:
    raw = subprocess.run(  # noqa: S603
        [
            ffmpeg,
            "-v",
            "error",
            "-i",
            str(path),
            "-f",
            "s32le",
            "-c:a",
            "pcm_s32le",
            "-",
        ],
        capture_output=True,
        check=True,
    ).stdout
    return (np.frombuffer(raw, "<i4").reshape(-1, 2) >> SPARE_BITS).astype(np.int64)


def written(ffmpeg: str, path: Path, samples: np.ndarray) -> None:
    if np.abs(samples).max(initial=0) >= FULL:
        raise SystemExit(f"{path}: louder than 24 bits hold")
    command = [
        ffmpeg,
        "-v",
        "error",
        "-y",
        "-f",
        "s32le",
        "-ar",
        str(RATE),
        "-ac",
        "2",
        "-i",
        "-",
        "-c:a",
        "flac",
        "-sample_fmt",
        "s32",
        "-bits_per_raw_sample",
        "24",
        "-map_metadata",
        "-1",
        str(path),
    ]
    subprocess.run(  # noqa: S603
        command,
        input=np.ascontiguousarray(samples << SPARE_BITS, "<i4").tobytes(),
        check=True,
    )
    if not np.array_equal(whole_samples(ffmpeg, path), samples):
        raise SystemExit(f"{path}: what was written is not what was meant")


def parted(voice: np.ndarray, taken: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    away = np.rint(taken.T.astype(np.float64) * FULL).astype(np.int64)
    away = np.repeat(away, 2, 1) if away.shape[1] == 1 else away
    return (voice - away, away)


def clips_of(
    passage: dict, song: dict, root: Path, work: Path, out: Path, ffmpeg: str
) -> list[dict]:
    begin, end = (round(passage[edge] * RATE) for edge in ("from", "to"))
    known = ["instrumental", *passage.get("also", [])]
    stems = {
        name: whole_samples(ffmpeg, root / song["stems"][name]["file"])
        for name in (passage["voice"], *known)
    }
    voice = stems[passage["voice"]]
    title = (
        f"{passage['song']}-{passage['voice'].replace('_', '-')}-{int(passage['from'])}"
    )
    base = {key: passage[key] for key in ("song", "voice", "from", "to")}
    rows = []

    def keep(algorithm: str | None, what: str, samples: np.ndarray) -> None:
        name = (
            "-".join(
                [
                    title,
                    *(
                        [algorithm.replace(" ", "-").replace(",", "")]
                        if algorithm
                        else []
                    ),
                    what.replace(" ", "-").replace("_", "-"),
                ]
            )
            + ".flac"
        )
        written(ffmpeg, out / name, samples[begin:end])
        rows.append(
            {**base, "algorithm": algorithm, "what": what, "file": f"clips/{name}"}
        )

    keep(None, "original", voice)
    with np.load(work / f"{passage['song']}-{passage['voice']}.npz") as held:
        for algorithm in passage["algorithms"]:
            left, away = parted(voice, held[algorithm])
            keep(algorithm, "cleaned", left)
            keep(algorithm, "taken out", away)
    for name in known:
        keep(
            None,
            name,
            np.pad(stems[name], ((0, max(0, end - len(stems[name]))), (0, 0))),
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Cuts the passages for the ear: the voice, what each "
            "way leaves and takes, and the instrumental, so that "
            "the voice is to the bit the sum of the two."
        )
    )
    parser.add_argument("--songs", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--ffmpeg", required=True)
    parser.add_argument(
        "--work", type=Path, required=True, help="what leak_filter_song.py has taken"
    )
    parser.add_argument(
        "--passages",
        type=Path,
        required=True,
        help=(
            "song, voice, from, to and algorithms of each passage, "
            "and also the other stems to hear beside the "
            "instrumental"
        ),
    )
    parser.add_argument(
        "--round",
        type=Path,
        required=True,
        help="the folder of the round, with clips/ and work/",
    )
    args = parser.parse_args()
    songs = {
        song["song"]: song
        for song in json.loads(args.songs.read_text(encoding="utf-8"))
    }
    (args.round / "clips").mkdir(parents=True, exist_ok=True)
    (args.round / "work").mkdir(parents=True, exist_ok=True)
    rows = [
        row
        for passage in json.loads(args.passages.read_text(encoding="utf-8"))
        for row in clips_of(
            passage,
            songs[passage["song"]],
            args.root,
            args.work,
            args.round / "clips",
            args.ffmpeg,
        )
    ]
    (args.round / "work" / "passages.json").write_text(
        json.dumps(rows, indent=1) + "\n", encoding="utf-8", newline="\n"
    )
    emit(len(rows), "files")


if __name__ == "__main__":
    main()
