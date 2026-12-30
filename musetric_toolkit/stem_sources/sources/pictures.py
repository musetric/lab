from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from musetric_toolkit.stem_sources.eyes import near, pauses
from musetric_toolkit.stem_sources.locations import STEM_PROJECT
from musetric_toolkit.stem_sources.output import emit

HERE = STEM_PROJECT / "tools" / "sources"
RATE, HEIGHT, REACH = (44100, 200, 80)
SECONDS, APART_S = (12.0, 20.0)
FAINTER_DB = 30


def loudest(taken: np.ndarray, count: int) -> list[float]:
    step = RATE // 2
    power = np.square(taken[: len(taken) // step * step].reshape(-1, step)).mean(1)
    level = (
        np.convolve(power, np.ones(round(SECONDS * 2)), "valid")
        if len(power) > SECONDS * 2
        else power[:1]
    )
    found = []
    for at in np.argsort(-level):
        if len(found) == count or level[at] <= 0:
            break
        if all(abs(at / 2 - one) >= APART_S for one in found):
            found.append(float(at / 2))
    return sorted(found)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Draws a voice before and after the cleaning, what came "
            "through the headphones and what the noise was, one "
            "under the other, at the places where most was taken. "
            "The lower two are drawn 30 dB brighter than the upper "
            "two."
        )
    )
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--songs", type=Path, required=True)
    parser.add_argument("--built", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--places", type=int, default=2, help="how many of each kind")
    parser.add_argument("voices", nargs="+", help="song/voice, or song/voice@seconds")
    args = parser.parse_args()
    pauses.idle()
    args.out.mkdir(parents=True, exist_ok=True)
    songs = {
        song["song"]: song
        for song in json.loads(args.songs.read_text(encoding="utf-8"))
    }
    built = {
        row["song"]: row
        for row in map(json.loads, args.built.read_text(encoding="utf-8").splitlines())
    }
    for asked in args.voices:
        key, _, at = asked.partition("@")
        song, voice = key.split("/")
        files = built[song]["files"]
        before = near.read(args.root / songs[song]["stems"][voice]["file"])
        taken = {
            what: (
                near.read(args.root / files[f"{voice}.taken-{what}"]["file"])
                if f"{voice}.taken-{what}" in files
                else np.zeros_like(before)
            )
            for what in ("headphones", "noise")
        }
        places = (
            [float(at)]
            if at
            else sorted(
                {
                    place
                    for wave in taken.values()
                    for place in loudest(wave, args.places)
                }
            )
        )
        for start in places:
            end = start + SECONDS
            top = near.brightest(near.level_of(before, start, end, HEIGHT))
            strips = [
                near.strip(
                    before,
                    start,
                    end,
                    HEIGHT,
                    REACH,
                    f"{song} {voice} {near.clock(start, 1)}: before",
                    top,
                ),
                near.strip(
                    before - sum(taken.values()),
                    start,
                    end,
                    HEIGHT,
                    REACH,
                    "after",
                    top,
                ),
            ]
            strips += [
                near.strip(
                    wave,
                    start,
                    end,
                    HEIGHT,
                    REACH,
                    f"taken: {what}, {FAINTER_DB} dB brighter",
                    top - FAINTER_DB,
                )
                for what, wave in taken.items()
            ]
            path = args.out / f"{song}-{voice}-{round(start)}.png"
            near.under(strips).save(path)
            emit(path)


if __name__ == "__main__":
    main()
