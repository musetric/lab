from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from musetric_toolkit.stem_sources.locations import FFMPEG
from musetric_toolkit.stem_sources.output import emit
from musetric_toolkit.stem_sources.rounds import second_voice

LEADS = ("dry_lead", "voices")
PLACE_SECONDS = 2.0
LEAST_IN_PLACE = 8
PLACE_SHARE = 0.2
TRACK_SHARE = 0.1


def with_another(combs: np.ndarray) -> dict:
    if not len(combs):
        return {"share": 0.0, "places": []}
    clear, window = (
        combs[:, 1] > second_voice.CLEAR_DB,
        (combs[:, 0] // PLACE_SECONDS).astype(int),
    )
    places = []
    for number in np.unique(window):
        inside = clear[window == number]
        if len(inside) >= LEAST_IN_PLACE and inside.mean() >= PLACE_SHARE:
            places.append(
                {
                    "from": number * PLACE_SECONDS,
                    "to": (number + 1) * PLACE_SECONDS,
                    "share": round(float(inside.mean()), 2),
                }
            )
    return {
        "share": round(float(clear.mean()), 3),
        "places": sorted(places, key=lambda place: -place["share"]),
    }


def of_track(task: tuple[str, Path, str, str]) -> dict:
    ffmpeg, path, song, track = task
    samples = second_voice.signal.decoded(ffmpeg, path, second_voice.RATE, 2).mean(1)
    return {
        "song": song,
        "track": track,
        **with_another(
            second_voice.other_pitch(samples, second_voice.pitch_of(samples))
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "How often a clear second pitch sounds in the lead of "
            "every song of a list, and where."
        )
    )
    parser.add_argument("--songs", type=Path, required=True)
    parser.add_argument(
        "--root",
        type=Path,
        required=True,
        help="the folder with the data of all rounds",
    )
    parser.add_argument("--ffmpeg", default=FFMPEG)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    songs = json.loads(args.songs.read_text(encoding="utf-8"))
    tasks = [
        (args.ffmpeg, args.root / song["stems"][track]["file"], song["song"], track)
        for song in songs
        for track in LEADS
        if track in song["stems"]
    ]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(of_track, tasks))
    args.out.write_text(
        json.dumps(rows, indent=1) + "\n", encoding="utf-8", newline="\n"
    )
    emit(
        len(rows),
        "tracks,",
        sum(row["share"] >= TRACK_SHARE for row in rows),
        "with another pitch all along,",
        sum(bool(row["places"]) for row in rows),
        "with places",
    )


if __name__ == "__main__":
    main()
