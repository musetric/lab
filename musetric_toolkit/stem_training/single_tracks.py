from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf

from musetric_toolkit.stem_sources.locations import FFPROBE
from musetric_toolkit.stem_sources.rounds.rebuild import Recipe as Steps
from musetric_toolkit.stem_sources.rounds.rebuild import Tools, decode, placed_source
from musetric_toolkit.stem_training.examples import read_pinned
from musetric_toolkit.stem_training.manifest import DATA, from_workspace, say
from musetric_toolkit.stem_training.moved_copies import (
    accounts_of_others,
    recipes,
    test_players,
)
from musetric_toolkit.stem_training.song_unet import RATE
from musetric_toolkit.stem_training.voice_levels import FFMPEG

KINDS = ("guitar", "keys and pads", "winds and bowed")
SURE = 0.75
SIDES = re.compile("[ ._-]+(l|r|c)$", re.IGNORECASE)
MICROPHONES = re.compile("\\bT\\d (top|btm)|room mic|\\bfx\\b", re.IGNORECASE)
SAME_BAND_DB, BESIDE_DB, SOUNDS_DB = (-30.0, 12.0, 40.0)
HALF, JOINED, LEAST, LEAST_S = (RATE // 2, 2, 3, 8.0)
MOST_FILES = 40


def weight_of(hertz: np.ndarray) -> np.ndarray:
    turn = np.exp(-2j * np.pi * hertz / 48000)
    shelf = (
        1.53512485958697 - 2.69169618940638 * turn + 1.19839281085285 * turn**2
    ) / (1 - 1.69065929318241 * turn + 0.73248077421585 * turn**2)
    low = (1 - 2 * turn + turn**2) / (
        1 - 1.99004745483398 * turn + 0.99007225036621 * turn**2
    )
    return np.abs(shelf * low).astype(np.float32) ** 2


def halves(wave: np.ndarray) -> np.ndarray:
    count, weight = (wave.shape[1] // HALF, weight_of(np.fft.rfftfreq(HALF, 1 / RATE)))
    return np.array(
        [
            (
                np.abs(np.fft.rfft(wave[:, at * HALF : (at + 1) * HALF], axis=1)) ** 2
                * weight
            ).sum()
            for at in range(count)
        ]
    )


def passages(near: np.ndarray) -> list[list[float]]:
    found: list[list[int]] = []
    for at in np.flatnonzero(near).tolist():
        if found and at - found[-1][1] <= JOINED:
            found[-1][1] = at + 1
        else:
            found.append([at, at + 1])
    return [[begin / 2, end / 2] for begin, end in found if end - begin >= LEAST]


def together(paths: list[str]) -> dict[str, list[str]]:
    named: dict[str, list[str]] = {}
    for path in paths:
        named.setdefault(SIDES.sub("", Path(path).stem), []).append(path)
    return named


def made(job: dict) -> dict:
    ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1), 16384)
    recipe, clip, track = job["recipe"]
    steps, tools, base = (
        Steps(recipe),
        Tools(FFMPEG, FFPROBE),
        from_workspace(recipe["data_folder"]),
    )
    band = read_pinned(DATA, job["pinned"])[0].T
    whole, groups = (np.zeros_like(band), {})
    of_group = {
        path: name for name, paths in together(job["paths"]).items() for path in paths
    }
    for source in track["sources"]:
        samples = decode(
            tools,
            steps,
            base / source["path"],
            source.get("read_as_rate"),
            source.get("side"),
        )
        placed = placed_source(
            np.repeat(samples, 2, axis=1) if samples.shape[1] == 1 else samples,
            source,
            clip["samples"],
        ).T.astype(np.float32)[:, : band.shape[1]]
        whole[:, : placed.shape[1]] += placed
        if name := of_group.get(source["path"]):
            groups.setdefault(name, np.zeros_like(band))[:, : placed.shape[1]] += placed
    scale = float(
        (whole * band).sum(dtype=np.float64) / np.square(whole).sum(dtype=np.float64)
    )
    apart = float(
        10
        * np.log10(
            np.square(band - scale * whole).sum(dtype=np.float64)
            / np.square(band).sum(dtype=np.float64)
            + 1e-12
        )
    )
    row = {
        "song": job["song"],
        "band": job["pinned"]["sha256"],
        "apart_db": round(apart, 1),
        "tracks": [],
    }
    del whole
    if apart > SAME_BAND_DB:
        return row
    loud = halves(band)
    heard = loud > np.quantile(loud, 0.95) * 10 ** (-SOUNDS_DB / 10)
    for number, (name, wave) in enumerate(sorted(groups.items())):
        wave *= scale  # noqa: PLW2901
        near = passages(heard & (halves(wave) > loud * 10 ** (-BESIDE_DB / 10)))
        if (
            sum((end - begin for begin, end in near)) < LEAST_S
            or np.abs(wave).max() >= 1
        ):
            continue
        path = Path(job["into"]) / f"{job['song']}-{number}.flac"
        sf.write(path, wave.T, RATE, subtype="PCM_16")
        row["tracks"].append(
            {
                "name": name,
                "near": near,
                "file": path.relative_to(DATA).as_posix(),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        )
    return row


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Lay out, ahead of a training, the single recorded "
            "instruments behind the bands of its songs, each as "
            "it stands in its own band, so that one of them can "
            "move there while the others stand. Drums, basses, "
            "voices and files whose kind nobody is sure of are "
            "left out, bands that are no longer the sum of their "
            "files, and whatever a player of the test solos plays."
        )
    )
    parser.add_argument("songs", type=Path, help="the list of songs of the training")
    parser.add_argument(
        "sorted",
        type=Path,
        help="the single files behind the bands with what each of them is",
    )
    parser.add_argument(
        "table", type=Path, help="where the list for --single-tracks goes"
    )
    parser.add_argument(
        "--into", type=Path, required=True, help="folder under the data for the files"
    )
    parser.add_argument("--only", type=lambda told: set(told.split(",")), default=set())
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args(argv)
    songs = {
        song["song"]: song
        for song in json.loads(args.songs.read_text(encoding="utf-8"))
        if (not args.only or song["song"] in args.only)
        and "instrumental" in song["stems"]
    }
    asked = {player.lower() for player in test_players()}
    songs = {
        name: song
        for name, song in songs.items()
        if not asked & {player.lower() for player in song["heard"]["band"]}
    }
    theirs, paths = accounts_of_others(), {}
    for row in json.loads(args.sorted.read_text(encoding="utf-8")):
        instrument = row["kind"] in KINDS or (
            row["kind"] in ("unnamed", "?")
            and row.get("told") == "rest"
            and (row.get("sure", 0) >= SURE)
        )
        if (
            row["song"] in songs
            and instrument
            and (not MICROPHONES.search(Path(row["path"]).stem))
            and (not theirs.search(row["path"]))
        ):
            paths.setdefault(row["song"], []).append(row["path"])
    known = recipes(set(paths))
    args.into.mkdir(parents=True, exist_ok=True)
    jobs = [
        {
            "song": song,
            "pinned": songs[song]["stems"]["instrumental"],
            "paths": paths[song],
            "recipe": known[song],
            "into": str(args.into.resolve()),
        }
        for song in paths
        if song in known and len(known[song][2]["sources"]) <= MOST_FILES
    ]
    rows = []
    with ProcessPoolExecutor(args.workers) as pool:
        for row in pool.map(made, jobs):
            say(
                row["song"],
                row["apart_db"],
                [
                    (
                        track["name"][-28:],
                        sum((end - begin for begin, end in track["near"])),
                    )
                    for track in row["tracks"]
                ],
                flush=True,
            )
            rows.append(row)
    args.table.write_text(
        json.dumps([row for row in rows if row["tracks"]], indent=1),
        encoding="utf-8",
        newline="\n",
    )


if __name__ == "__main__":
    main()
