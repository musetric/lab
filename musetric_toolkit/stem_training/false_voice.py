from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from musetric_toolkit.stem_training.check import CHECK, SONGS, stems_of
from musetric_toolkit.stem_training.manifest import say
from musetric_toolkit.stem_training.separate import learned_songs, load_model
from musetric_toolkit.stem_training.song_unet import RATE

BAND = 4
NOBODY, PLAYS = (0.0001, 0.03)
HEARD_DB, LOUD_DB = (-20.0, -10.0)
MOSTLY = 0.5
FEWEST_SECONDS = 8
PARTS = {
    "any voice": slice(0, 4),
    "lead or effects": slice(0, 2),
    "harmony or backing": slice(2, 4),
}


def by_second(stems: torch.Tensor) -> torch.Tensor:
    return stems.square().mean(1).unfold(1, RATE, RATE).mean(2)


def band_alone(stems: torch.Tensor) -> torch.Tensor:
    power = by_second(stems)
    whole = power.sum(0).mean()
    return (power[:BAND].sum(0) < NOBODY * whole) & (power[BAND] > PLAYS * whole)


def false_voice(stems: torch.Tensor, found: torch.Tensor) -> dict:
    alone = band_alone(stems)
    said, band = (by_second(found)[:, alone], by_second(stems)[BAND, alone])
    under = {
        part: 10 * torch.log10(said[which].sum(0) / band + 1e-09)
        for part, which in PARTS.items()
    }
    return {
        "seconds": int(alone.sum()),
        "heard": {
            part: float((level > HEARD_DB).float().mean())
            for part, level in under.items()
        },
        "loud": float((under["any voice"] > LOUD_DB).float().mean()),
        "at": [
            int(second)
            for second in torch.nonzero(alone).flatten()[under["any voice"] > LOUD_DB]
        ],
        "levels": [
            [int(second), round(float(level), 1)]
            for second, level in zip(
                torch.nonzero(alone).flatten(), under["any voice"], strict=False
            )
        ],
    }


def lost_voice(stems: torch.Tensor, found: torch.Tensor) -> dict:
    power = by_second(stems)
    sung = power[:BAND].sum(0) > PLAYS * power.sum(0).mean()
    voice, stayed = (stems[:BAND].sum(0), found[BAND] - stems[BAND])
    asked, kept = (
        (wave * voice).unfold(1, RATE, RATE).sum((0, 2))[sung]
        for wave in (voice, stayed)
    )
    share = kept / asked.clamp(min=1e-09)
    return {
        "sung": int(sung.sum()),
        "lost": float(kept.sum() / asked.sum()),
        "mostly": int((share > MOSTLY).sum()),
    }


def told(title: str, rows: list[dict]) -> None:
    seconds = [row["seconds"] for row in rows]
    for name, weights in (("by songs", None), ("by seconds", seconds))[
        : min(len(rows), 2)
    ]:
        heard = [
            100 * np.average([row["heard"][part] for row in rows], weights=weights)
            for part in PARTS
        ]
        loud = 100 * np.average([row["loud"] for row in rows], weights=weights)
        lost = 100 * np.average(
            [row["lost"] for row in rows],
            weights=None if weights is None else [row["sung"] for row in rows],
        )
        say(
            f"{title:<20} {name:<10} {sum(seconds):>5} s | {heard[0]:5.1f}% | {heard[1]:5.1f}% | {heard[2]:5.1f}% | {loud:5.1f}% || {sum(row['sung'] for row in rows):>5} s | {lost:5.1f}% | {sum(row['mostly'] for row in rows):>4} s",  # noqa: E501
            flush=True,
        )


def main(argv: list[str] | None = None) -> None:  # noqa: C901
    parser = argparse.ArgumentParser(
        description=(
            "How much voice does a network find where nobody "
            "sings, and how much of the true voice does it leave "
            "in the band? The one is easily bought with the "
            "other, so both stand in one line. First, over the "
            "seconds of the check songs in which the band plays "
            "and every true voice is silent, what the voice stems "
            "hold is set against the band. Then, over the seconds "
            "with a voice, what the found band has beside the "
            "true one is projected on the true voices. Songs the "
            "weights learned from stand apart."
        )
    )
    parser.add_argument(
        "weights", type=Path, nargs="+", help="weights kept by a run, inside its folder"
    )
    parser.add_argument(
        "--every",
        action="store_true",
        help="print every song too, and the seconds with a loud false voice",
    )
    parser.add_argument(
        "--unseen",
        action="store_true",
        help="leave out the songs that any of the networks learned from",
    )
    parser.add_argument(
        "--levels",
        type=Path,
        help=(
            "write the level of the false voice against the band, "
            "second by second, one line for a network and a song"
        ),
    )
    parser.add_argument(
        "--processor", action="store_true", help="compute on the processor"
    )
    args = parser.parse_args(argv)
    device = torch.device("cpu" if args.processor else "cuda")
    if not args.processor:
        torch.cuda.set_per_process_memory_fraction(0.35)
    listed = {
        song["song"]: song for song in json.loads(SONGS.read_text(encoding="utf-8"))
    }
    known = (
        {name for path in args.weights for name in learned_songs(path)}
        if args.unseen
        else set()
    )
    models, counted = (
        {path: load_model(path, device) for path in args.weights},
        {path: {} for path in args.weights},
    )
    for song in json.loads(CHECK.read_text(encoding="utf-8")):
        if (
            "place" in song
            or "instrumental" not in song["asked"]
            or song["song"] in known
        ):
            continue
        stems = stems_of(song, listed, device)
        if int(band_alone(stems).sum()) >= FEWEST_SECONDS:
            for path, model in models.items():
                with torch.inference_mode():
                    found = model.separate(stems.sum(0))
                    counted[path][song["song"]] = {
                        **false_voice(stems, found),
                        **lost_voice(stems, found),
                    }
    if args.levels:
        rows = [
            {
                "net": path.parent.name,
                "step": path.stem,
                "song": name,
                "levels": row["levels"],
            }
            for path, songs in counted.items()
            for name, row in songs.items()
        ]
        args.levels.write_text(
            "".join(json.dumps(row) + "\n" for row in rows),
            encoding="utf-8",
            newline="\n",
        )
    for path, songs in counted.items():
        learned_from = learned_songs(path)
        say(
            f"\n{path.parent.name}, {path.stem}: share of the seconds of "
            f"band alone with a false voice, {', '.join(PARTS)} within {-HEARD_DB:.0f} dB of the band, then any within {-LOUD_DB:.0f} dB || the seconds with a voice, how much of the voices stays in the band, and seconds in which more than half does",  # noqa: E501
            flush=True,
        )
        held = {"unseen": [], "learned": []}
        for name, row in songs.items():
            group = "learned" if name in learned_from else "unseen"
            held[group].append(row)
            if args.every:
                told(f"{name} {group}", [row])
                if row["at"]:
                    say(
                        f"{'':<28} loud at {', '.join(f'{second // 60}:{second % 60:02d}' for second in row['at'][:20])}"  # noqa: E501
                    )
        for group, rows in held.items():
            if rows:
                told(f"{group}, {len(rows)} songs", rows)


if __name__ == "__main__":
    main()
