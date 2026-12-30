from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

import musetric_toolkit.denoise_audio.noise_floor as nf
from musetric_toolkit.denoise_audio.tensors import array
from musetric_toolkit.stem_sources.output import emit

RUN, HIGHER_BANDS, WITHIN_DB, SAME_SHAPE_DB = (8, 4, 3.0, 4.0)
FEWEST_FILES, LEAST_REST_S, MOST_REST_S, INSIDE = (5, 2.0, 12.0, nf.SIZE // nf.HOP // 2)


@dataclass
class Short:
    file: Path
    level: np.ndarray
    heard: np.ndarray
    rate: int
    seconds: float


@dataclass
class Room:
    bands_db: np.ndarray
    files: int


def short_of(file: Path) -> Short:
    audio, rate = sf.read(file, always_2d=True)
    power = nf.power_of(audio)
    return Short(
        file,
        np.asarray(nf.in_bands(array(power), rate)),
        np.asarray(array(nf.whole_frames(audio, len(power)))).astype(bool),
        rate,
        len(audio) / rate,
    )


def quietest_of(short: Short) -> np.ndarray | None:
    if len(short.level) < RUN:
        return None
    whole = np.convolve(short.heard, np.ones(RUN), "valid") == RUN
    means = np.lib.stride_tricks.sliding_window_view(short.level, RUN, 0).mean(2)
    return (
        means[int(np.where(whole, means[:, HIGHER_BANDS:].mean(1), np.inf).argmin())]
        if whole.any()
        else None
    )


def alike(levels: np.ndarray, room: np.ndarray) -> np.ndarray:
    apart = levels - room
    return (np.abs(apart[:, HIGHER_BANDS:].mean(1)) <= WITHIN_DB) & (
        np.sqrt(np.square(apart).mean(1)) <= SAME_SHAPE_DB
    )


def room_of(shorts: list[Short]) -> Room | None:
    quietest = np.array([one for one in map(quietest_of, shorts) if one is not None])
    if not len(quietest):
        return None
    for one in quietest[np.argsort(quietest[:, HIGHER_BANDS:].mean(1))]:
        agree = alike(quietest, one)
        if agree.sum() >= FEWEST_FILES:
            middle = np.median(quietest[agree], 0)
            return Room(middle, int(alike(quietest, middle).sum()))
    return None


def rests_in(short: Short, room: Room) -> list[list[float]]:
    runs = [
        run
        for run in nf.runs_of(short.heard & alike(short.level, room.bands_db))
        if run[1] - run[0] >= RUN
    ]
    return [
        [
            round((first - INSIDE) * nf.HOP / short.rate, 3),
            round((last - 1 + INSIDE) * nf.HOP / short.rate, 3),
        ]
        for first, last in runs
        if first >= INSIDE
        and (last - 1 + INSIDE) * nf.HOP <= short.seconds * short.rate
    ]


def longest_of(rests: list[dict]) -> list[dict]:
    every = sorted(
        (
            (ends - begins, one["file"], [begins, ends])
            for one in rests
            for begins, ends in one["seconds"]
        ),
        reverse=True,
    )
    before = np.r_[0, np.cumsum([seconds for seconds, *_ in every])[:-1]]
    kept: dict[str, list[list[float]]] = {}
    for (_, file, place), so_far in zip(every, before, strict=False):
        if so_far < MOST_REST_S:
            kept.setdefault(file, []).append(place)
    return [
        {"file": file, "seconds": sorted(places)}
        for file, places in sorted(kept.items())
    ]


def rows_of(singer: str, shorts: list[Short], root: Path) -> tuple[list[dict], dict]:
    room = room_of(shorts)
    rests = (
        []
        if room is None
        else [
            {"file": short.file.relative_to(root).as_posix(), "seconds": found}
            for short in shorts
            if (found := rests_in(short, room))
        ]
    )
    seconds = sum((ends - begins for one in rests for begins, ends in one["seconds"]))
    told = {
        "singer": singer,
        "files": len(shorts),
        "agree": room.files if room else 0,
        "rests_s": round(seconds, 1),
    }
    if room is None or seconds < LEAST_REST_S:
        return ([], told | {"cut": 0})
    used = longest_of(rests)
    lowest = [quietest_of(short) for short in shorts]
    softer = [
        one is not None
        and one[HIGHER_BANDS:].mean() < room.bands_db[HIGHER_BANDS:].mean() - WITHIN_DB
        for one in lowest
    ]
    shown = [
        one is not None and bool(alike(one[None], room.bands_db)[0]) for one in lowest
    ]
    rows = [
        {
            "song": singer,
            "stem": short.file.stem,
            "file": short.file.relative_to(root).as_posix(),
            "band": False,
            "seconds": round(short.seconds, 2),
            "shows_the_room": shows,
            "rests_from": used,
        }
        for short, other, shows in zip(shorts, softer, shown, strict=False)
        if not other
    ]
    return (
        rows,
        told
        | {
            "cut": len(rows),
            "show_the_room": sum(shown),
            "another_noise": [
                short.file.name
                for short, other in zip(shorts, softer, strict=False)
                if other
            ],
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Make a list for cut_songs.py out of many short files "
            "of singers, each recorded in one room at one gain. The "
            "floor of a singer is read from the pauses of all his "
            "files together. It counts only when the quietest "
            "moments of several files agree. A file that falls "
            "lower than that has another noise and is left out, and "
            "so is a singer whose files do not agree."
        )
    )
    parser.add_argument("folder", type=Path)
    parser.add_argument(
        "--singer",
        required=True,
        help="a pattern for the path under the folder; its first group is the singer",
    )
    parser.add_argument(
        "--root",
        type=Path,
        required=True,
        help="the files of the list are named from here",
    )
    parser.add_argument("--list", type=Path, required=True)
    args = parser.parse_args()
    singers: dict[str, list[Path]] = {}
    for file in sorted(args.folder.rglob("*.wav")):
        if found := re.search(args.singer, file.relative_to(args.folder).as_posix()):
            singers.setdefault(found.group(1), []).append(file)
    rows = []
    for singer, files in singers.items():
        made, told = rows_of(singer, [short_of(file) for file in files], args.root)
        rows += made
        emit(json.dumps(told), flush=True)
    args.list.write_text(
        "[\n" + ",\n".join(f" {json.dumps(row)}" for row in rows) + "\n]\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
