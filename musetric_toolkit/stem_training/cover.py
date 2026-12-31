from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from musetric_toolkit.stem_training.check import CHECK, SONGS, singers_of, stems_of
from musetric_toolkit.stem_training.diagnostics.label_audit import level, products
from musetric_toolkit.stem_training.diagnostics.label_looks import write
from musetric_toolkit.stem_training.manifest import say
from musetric_toolkit.stem_training.separate import DATA, learned_songs, load_model
from musetric_toolkit.stem_training.song_unet import STEMS

OUT = DATA / "first-training" / "cover"
SOUNDS = {"lead": (0, 1), "harmony": (2,), "backing": (3,), "instrumental": (4,)}
COVER = (3, 4)
LEFT_DB, BESIDE_DB, AUDIBLE_DB = -15.0, -15.0, -40.0
TINY = 1e-12


def rows_for(names: tuple[int, ...], found: bool) -> np.ndarray:
    row = np.zeros(2 * len(STEMS))
    row[[index + (len(STEMS) if found else 0) for index in names]] = 1
    return row


def left_in_the_cover(look: np.ndarray) -> dict[str, dict[str, float]]:
    look = look.astype(np.float64)
    true, cover = np.stack(
        [rows_for(names, False) for names in SOUNDS.values()]
    ), rows_for(COVER, True)
    gram, asked = np.einsum("ai,tij,bj->tab", true, look, true), np.einsum(
        "ai,tij,j->ta", true, look, cover
    )
    power = np.einsum("taa->ta", gram)
    ridge = 1e-6 * power.max(1, keepdims=True) + TINY
    held = np.linalg.solve(
        gram + ridge[..., None] * np.eye(len(SOUNDS)), asked[..., None]
    )[..., 0]
    whole = np.einsum("i,tij,j->t", true.sum(0), look, true.sum(0)).mean() + TINY
    band, told = power[:, list(SOUNDS).index("instrumental")], {}
    for at, name in enumerate(SOUNDS):
        if name in ("lead", "harmony"):
            sounds = (level(power[:, at] / whole) > AUDIBLE_DB) & (
                power[:, at] > band * 10 ** (BESIDE_DB / 10)
            )
            left = sounds & (level(np.square(held[:, at])) > LEFT_DB)
            told[name] = {
                "sounds": float(sounds.sum() / 2),
                "left": float(left.sum() / 2),
            }
    return told


def printed(title: str, rows: list[dict]) -> None:
    cells = []
    for name in ("lead", "harmony"):
        some = [row[name] for row in rows if row[name]["sounds"] >= 1]
        sounds, left = sum(cell["sounds"] for cell in some), sum(
            cell["left"] for cell in some
        )
        by_song = (
            np.mean([cell["left"] / cell["sounds"] for cell in some]) if some else 0
        )
        cells.append(
            f"{name} {left:6.0f} of {sounds:6.0f} s,"
            f" {100 * left / max(sounds, 1):4.1f}%, by songs {100 * by_song:4.1f}%"
            f" ({len(some)})"
        )
    say(f"{title:<30}" + "  |  ".join(cells), flush=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "What is left of the singer when the app plays the instrumental and the"
            " backing with the lead off? Counts the seconds in which the lead, its"
            " effect included, or the harmony stands in that sum less than"
            f" {-LEFT_DB:g} dB under itself, of those in which it is over the band's"
            f" level less {-BESIDE_DB:g} dB. For all check songs with a voice."
        )
    )
    parser.add_argument(
        "weights", type=Path, nargs="+", help="weights kept by a run, inside its folder"
    )
    parser.add_argument("--every", action="store_true", help="print every song too")
    parser.add_argument(
        "--voiceless",
        type=int,
        default=4,
        help=(
            "bins of the spectrum from below whose voices belong to the band; 0 reads"
            " the truth as the tries did"
        ),
    )
    parser.add_argument("--batch", type=int, default=4)
    args = parser.parse_args(argv)
    device = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.35)
    listed = {
        song["song"]: song for song in json.loads(SONGS.read_text(encoding="utf-8"))
    }
    songs = [
        song
        for song in json.loads(CHECK.read_text(encoding="utf-8"))
        if "place" not in song
    ]
    for path in args.weights:
        kept = (
            OUT
            / f"{path.parent.name}-{path.stem.removeprefix('weights-')}-{args.voiceless}"  # noqa: E501
        )
        learned, model, rows = learned_songs(path), None, {}
        singers = singers_of(learned, songs)
        for song in songs:
            file = kept / f"{song['song']}.npz"
            if not file.exists():
                model = model or load_model(path, device)
                with torch.inference_mode():
                    stems = stems_of(song, listed, device, args.voiceless)
                    write(
                        file,
                        look=products(
                            stems, model.separate(stems.sum(0), batch=args.batch)
                        ),
                    )
            with np.load(file) as held:
                rows[song["song"]] = left_in_the_cover(held["look"])
        say(f"\n{path.parent.name}, {path.stem}")
        groups = {"new singer": [], "known singer": [], "learned": []}
        for song in songs:
            group = (
                "learned"
                if song["song"] in learned
                else "known singer" if song["singer"] in singers else "new singer"
            )
            groups[group].append(rows[song["song"]])
            if args.every:
                printed(f"  {song['song']} {group}", [rows[song["song"]]])
        printed("unseen, all", groups["new singer"] + groups["known singer"])
        for group, held in groups.items():
            if held:
                printed(group, held)


if __name__ == "__main__":
    main()
