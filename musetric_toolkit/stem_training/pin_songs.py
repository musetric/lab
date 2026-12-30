from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from musetric_toolkit.stem_training.examples import (
    MOMENT,
    RATE,
    Recipe,
    chances,
    files_of,
    held_by,
    read_pinned,
)
from musetric_toolkit.stem_training.manifest import CATALOG, DATA, say

SONGS = CATALOG / "songs.json"
SOUNDS_DB = -24.0


def sounding_seconds(audio: np.ndarray) -> float:
    whole = len(audio) // MOMENT * MOMENT
    power = (
        np.square(audio[:whole], dtype=np.float64).mean(1).reshape(-1, MOMENT).mean(1)
    )
    return round(
        float((power > max(power.max() * 10 ** (SOUNDS_DB / 10), 1e-12)).sum())
        * MOMENT
        / RATE,
        1,
    )


def pinned_again(song: dict) -> tuple[dict, list[str]]:
    changed = []
    for name, pinned in files_of(song).items():
        audio, found = read_pinned(DATA, pinned)
        if pinned.get("sha256") != found:
            changed.append(f"{song['song']} {name}")
        pinned["sha256"] = found
        if name != "instrumental":
            pinned["sounds"] = sounding_seconds(audio)
    return (song, changed)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Read every file that songs.json names and write its "
            "SHA-256 and the seconds in which its voice sounds "
            "into the list. The training refuses a file that is "
            "not the pinned one. Prints which files changed, and "
            "how often each kind of song will be drawn."
        )
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="write nothing, end with an error if a file changed",
    )
    args = parser.parse_args(argv)
    songs = json.loads(SONGS.read_text(encoding="utf-8"))
    with ThreadPoolExecutor(6) as pool:
        done = list(pool.map(pinned_again, songs))
    songs, changed = (
        [song for song, _ in done],
        [name for _, names in done for name in names],
    )
    say("changed:", ", ".join(changed) or "nothing")
    if args.check:
        raise SystemExit(bool(changed))
    rows = ",\n".join("  " + json.dumps(song, ensure_ascii=False) for song in songs)
    SONGS.write_text(f"[\n{rows}\n]\n", encoding="utf-8", newline="\n")
    for kind, share in Recipe().shares.items():
        of_kind = [
            chance
            for song, chance in zip(
                songs, chances(songs, Recipe().shares), strict=False
            )
            if held_by(song) == kind
        ]
        say(
            f"{kind}: {len(of_kind)} songs, {share:.0%} of the examples, the likeliest {max(of_kind, default=0):.1%}"  # noqa: E501
        )


if __name__ == "__main__":
    main()
