from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from musetric_toolkit.stem_training.check import (
    CHECK,
    SONGS,
    asked_of,
    scored,
    stems_of,
)
from musetric_toolkit.stem_training.manifest import say
from musetric_toolkit.stem_training.separate import load_model

DECIDE = ("lead", "harmony", "backing", "instrumental")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Does a trained network use the whole song? Separates "
            "each song three times: hearing the song itself, a "
            "silent song in its place, and the next song of the "
            "list. Prints dB near the truth of every stem and the "
            "means. A network that decides by the song loses "
            "without it."
        )
    )
    parser.add_argument("weights", type=Path)
    parser.add_argument(
        "--songs", required=True, help="names of check_songs.json, by commas"
    )
    args = parser.parse_args(argv)
    device = torch.device("cuda")
    model = load_model(args.weights, device)
    hears = model.song_levels
    listed = {
        song["song"]: song for song in json.loads(SONGS.read_text(encoding="utf-8"))
    }
    known = {
        song["song"]: song
        for song in json.loads(CHECK.read_text(encoding="utf-8"))
        if "place" not in song
    }
    names = args.songs.split(",")
    heard, held = ({}, defaultdict(list))
    for name in names:
        mixture = stems_of(known[name], listed, device).sum(0)
        heard[name] = hears(mixture / mixture.square().mean().sqrt())
    for name, other in zip(names, names[1:] + names[:1], strict=False):
        stems = stems_of(known[name], listed, device)
        asked, row = (known[name].get("asked") or asked_of(stems), {})
        for song, levels in (
            ("itself", heard[name]),
            ("silent", hears(torch.zeros_like(stems[0]))),
            ("another", heard[other]),
        ):
            model.song_levels = lambda _, levels=levels: levels
            with torch.autocast("cuda", torch.bfloat16, enabled=False):
                row[song] = {
                    stem: db
                    for stem, db in scored(
                        stems, model.separate(stems.sum(0)), asked
                    ).items()
                    if stem in DECIDE
                }
            for stem, db in row[song].items():
                held[song, stem].append(db)
        say(json.dumps({"song": name, "another": other, **row}), flush=True)
    for song in ("itself", "silent", "another"):
        say(
            f"{song:8s}",
            "  ".join(
                f"{stem} {np.mean(held[song, stem]):6.2f} ({len(held[song, stem])})"
                for stem in DECIDE
                if held[song, stem]
            ),
        )


if __name__ == "__main__":
    main()
