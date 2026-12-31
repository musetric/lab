from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from musetric_toolkit.stem_training.diagnostics.label_looks import (
    leads_of,
    singers_to_lay,
    with_voices,
)
from musetric_toolkit.stem_training.diagnostics.validation import (
    COUNTED,
    TRIES,
    counts_of,
    drawn,
    missing_somewhere,
)
from musetric_toolkit.stem_training.examples import Examples, Recipe
from musetric_toolkit.stem_training.manifest import CATALOG, say, told_by
from musetric_toolkit.stem_training.separate import DATA, SONGS
from musetric_toolkit.stem_training.song_unet import RATE
from musetric_toolkit.stem_training.spread import known_traits, told

LEFT_OUT = CATALOG / "left_out.json"
LAID_DB, LAID_A_SONG = (-10, -15), 2


def twin(
    songs: list[dict], kinds: list[list[str]], seed: int, tries: int = TRIES
) -> list[str]:
    rest, draw = [
        song for song in songs if not any(song["song"] in left for left in kinds)
    ], np.random.default_rng(seed)
    held = np.stack([counts_of(song) for song in rest])
    whole = sum(
        counts_of(song) for song in songs for left in kinds if song["song"] in left
    ) / len(kinds)
    picks = [draw.permutation(len(rest))[: math.ceil(whole[0])] for _ in range(tries)]
    uneven = [
        np.square((held[pick].sum(0) - whole) / np.maximum(whole, 1)).sum()
        for pick in picks
    ]
    return sorted(rest[index]["song"] for index in picks[int(np.argmin(uneven))])


def with_laid(  # noqa: PLR0913
    songs: list[dict],
    count: int,
    seed: int,
    folder: Path,
    listed: dict[str, dict],
    root: Path = DATA,
) -> tuple[list[dict], list[dict]]:
    singers = leads_of(singers_to_lay(), listed, root)
    order = [
        songs[index] for index in np.random.default_rng(seed).permutation(len(songs))
    ]
    changed, plants = {}, []
    for song in order:
        if len(changed) == count:
            break
        if (
            "instrumental" not in song["stems"]
            or song.get("gain_db")
            or song.get("away")
        ):
            continue
        stems, laid = with_voices(
            song["song"],
            Examples([song], root, Recipe(), torch.device("cpu")).plain(0).stems,
            singers,
            LAID_DB,
            LAID_A_SONG,
        )
        if len(laid) < LAID_A_SONG:
            continue
        path = folder / f"{song['song']}.flac"
        folder.mkdir(parents=True, exist_ok=True)
        sf.write(path, stems[4].clamp(-1, 1).T.numpy(), RATE, subtype="PCM_24")
        pinned = {
            "file": path.relative_to(root).as_posix(),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
        changed[song["song"]] = {
            **song,
            "stems": {**song["stems"], "instrumental": pinned},
        }
        plants += laid
    return [changed.get(song["song"], song) for song in songs], plants


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Draw the songs of networks that each miss others: whole singers together,"
            " every singer in as many of the parts as is said, and every part with"
            " nearly as many songs, minutes, harmony and backing. Says how singers,"
            " players, styles and instruments are spread over the parts, and who stands"
            " in one alone. With --laid, some songs get a foreign voice in their band,"
            " as mistakes that are learned. Writes the list that the networks learn"
            " from and the parts."
        )
    )
    parser.add_argument(
        "folder",
        type=Path,
        help="where the list, the parts and the laid files go, outside git",
    )
    parser.add_argument("--list", type=Path, default=SONGS)
    parser.add_argument("--without", type=lambda told: told.split(","), default=[])
    parser.add_argument("--parts", type=int, default=10)
    parser.add_argument("--of-each", type=int, default=3)
    parser.add_argument(
        "--laid",
        type=int,
        default=0,
        help="songs that get two foreign phrases into their band",
    )
    parser.add_argument("--seed", type=int, default=20261226)
    parser.add_argument(
        "--heard-everywhere",
        action="store_true",
        help=(
            "of the draws that are nearly as even as the best, take the one where the"
            " fewest styles and instruments with two songs and more are missing in a"
            " part"
        ),
    )
    parser.add_argument(
        "--kinds",
        type=int,
        default=0,
        help=(
            "leave out one kind of left_out.json at a time instead, and for the kinds"
            " of one size so many times as many other songs, minutes, harmony and"
            " backing by chance"
        ),
    )
    args = parser.parse_args(argv)
    songs = [
        song
        for song in json.loads(args.list.read_text(encoding="utf-8"))
        if song["song"] not in args.without
    ]
    args.folder.mkdir(parents=True, exist_ok=True)
    if args.laid:
        now = {
            song["song"]: song for song in json.loads(SONGS.read_text(encoding="utf-8"))
        }
        songs, plants = with_laid(
            songs, args.laid, args.seed, args.folder.resolve() / "laid", now
        )
        (args.folder / "laid.json").write_text(
            json.dumps(plants, indent=1) + "\n", encoding="utf-8", newline="\n"
        )
        say(
            f"foreign voices laid into {len({plant['song'] for plant in plants})}"
            f" songs: {', '.join(sorted({plant['song'] for plant in plants}))}"
        )
    if args.kinds:
        asked = told_by(LEFT_OUT, "the kinds of songs that are left out one at a time")
        left = dict(asked["kinds"])
        for kinds in asked["share_a_twin"]:
            for number in range(args.kinds):
                left[f"chance for {' and '.join(kinds)}, {number + 1}"] = twin(
                    songs, [left[kind] for kind in kinds], args.seed + number
                )
        for kind, names in left.items():
            whole = sum(counts_of(song) for song in songs if song["song"] in names)
            say(
                f"{kind:<44} "
                + ", ".join(
                    f"{value:.0f} {name}"
                    for name, value in zip(COUNTED, whole, strict=False)
                )
                + f": {', '.join(names)}"
            )
        (args.folder / "left-out.json").write_text(
            json.dumps(left, indent=1) + "\n", encoding="utf-8", newline="\n"
        )
        say(told(left, known_traits()))
        return
    traits = known_traits()
    parts = drawn(
        songs,
        args.parts,
        args.of_each,
        args.seed,
        traits=traits if args.heard_everywhere else None,
    )
    (args.folder / "songs.json").write_text(
        json.dumps(songs, indent=1) + "\n", encoding="utf-8", newline="\n"
    )
    (args.folder / f"parts-{args.parts}-{args.of_each}.json").write_text(
        json.dumps(parts, indent=1) + "\n", encoding="utf-8", newline="\n"
    )
    by_name = {song["song"]: song for song in songs}
    for number, part in enumerate(parts, 1):
        whole = sum(counts_of(by_name[name]) for name in part)
        say(
            f"{number:>3}: "
            + ", ".join(
                f"{value:.0f} {name}"
                for name, value in zip(COUNTED, whole, strict=False)
            )
            + f", {len({by_name[name]['singer'] for name in part})} singers"
        )
    say(told({str(number): part for number, part in enumerate(parts, 1)}, traits))
    say(
        "with two songs and more, and missing in a part:"
        f" {', '.join(missing_somewhere(parts, traits)) or 'nothing'}"
    )


if __name__ == "__main__":
    main()
