# ruff: noqa: PLR0913
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from musetric_toolkit.stem_sources.listening import picture
from musetric_toolkit.stem_sources.locations import STEM_AUDIO, STEM_PROJECT

ROOT = STEM_PROJECT
DATA = STEM_AUDIO
LOUD, HEIGHTS = (99.7, {"voice": 170, "part": 120, "band": 120})
TITLES = {
    "app": "what the app's model takes for music",
    "new": "the same, new network",
    "old": "the same, old network",
}


def level(path: Path, start: float, end: float | None, height: int) -> np.ndarray:
    picture.HEIGHT = height
    return picture.spectrum(picture.read(str(path), start, end))


def sheet_of(
    stems: dict,
    track: str,
    apart: Path,
    name: str,
    start: float,
    end: float | None,
    lift: float,
) -> picture.Image.Image:
    voice, band = (DATA / stems[track]["file"], stems.get("instrumental"))
    loud = np.percentile(level(voice, 0, None, HEIGHTS["voice"]), LOUD)
    rows = [
        (
            f"{name}: the voice as it is taught",
            picture.heat(level(voice, start, end, HEIGHTS["voice"]), loud),
        )
    ]
    for network, title in TITLES.items():
        if (path := (apart / network / f"{name}.flac")).exists():
            rows.append(
                (
                    title,
                    picture.heat(level(path, start, end, HEIGHTS["part"]), loud - lift),
                )
            )
    if band:
        told = level(DATA / band["file"], start, end, HEIGHTS["band"])
        rows.append(
            ("the band of the song", picture.heat(told, np.percentile(told, LOUD)))
        )
    seconds = min(picture.sf.info(voice).duration, end or np.inf) - start
    return stacked(rows, start, seconds)


def stacked(
    rows: list[tuple[str, np.ndarray]], start: float, seconds: float
) -> picture.Image.Image:
    parts = []
    for row in rows:
        picture.HEIGHT = row[1].shape[0]
        parts.append(picture.sheet([row], start, seconds))
    keep = [
        part.crop(
            (
                0,
                0,
                part.width,
                part.height - (0 if part is parts[-1] else picture.FOOT - 4),
            )
        )
        for part in parts
    ]
    whole = picture.Image.new(
        "RGB", (keep[0].width, sum(part.height for part in keep)), (18, 22, 27)
    )
    top = 0
    for part in keep:
        whole.paste(part, (0, top))
        top += part.height
    return whole


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Draw a voice stem of our songs, under it what each of "
            "three networks takes for music in it, and the band of "
            "the song, to see what in the voice is no voice."
        )
    )
    parser.add_argument("list", type=Path)
    parser.add_argument(
        "tracks",
        nargs="+",
        help="<song>.<track>, or <song>.<track>@<from>-<to> in seconds",
    )
    parser.add_argument(
        "--apart", type=Path, required=True, help="the folder written by magnify.py"
    )
    parser.add_argument(
        "--lift",
        type=float,
        default=22,
        help="how many dB brighter the parts are drawn than the voice",
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    songs = {
        song["song"]: song["stems"]
        for song in json.loads(args.list.read_text(encoding="utf-8"))
    }
    args.out.mkdir(parents=True, exist_ok=True)
    for asked in args.tracks:
        name, _, span = asked.partition("@")
        start, end = map(float, span.split("-")) if span else (0, None)
        song, track = name.rsplit(".", 1)
        sheet_of(songs[song], track, args.apart, name, start, end, args.lift).save(
            args.out / f"{name}{(f'-{start:g}' if span else '')}.png"
        )


if __name__ == "__main__":
    main()
