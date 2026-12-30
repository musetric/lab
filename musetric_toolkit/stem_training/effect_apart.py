from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np
import torch

from musetric_toolkit.stem_training.card import free_gib
from musetric_toolkit.stem_training.check import CHECK, SONGS, stems_of
from musetric_toolkit.stem_training.coverage_map import table
from musetric_toolkit.stem_training.examples import decibels, effect, smooth_size
from musetric_toolkit.stem_training.manifest import CATALOG, say
from musetric_toolkit.stem_training.markers import OUT, enough, memory, wait_for_memory
from musetric_toolkit.stem_training.recorded_rooms import rooms_for
from musetric_toolkit.stem_training.separate import load_model
from musetric_toolkit.stem_training.song_unet import STEMS
from musetric_toolkit.stem_training.voice_levels import BUSY, run_idle


def comparison_songs() -> list[str]:
    return json.loads((CATALOG / "effect_songs.json").read_text(encoding="utf-8"))


LEVELS_DB, KINDS = ((-10.0, -18.0), 2)
SHARE_GIB, NEED_GIB = (2.6, 3.7)


def laid_effect(
    lead: torch.Tensor, song: int, kind: int, rooms: list
) -> tuple[torch.Tensor, dict]:
    echo, notes = effect(np.random.default_rng([song, kind]), rooms, lead.device)
    size = smooth_size(lead.shape[1] + echo.shape[1])
    wet = torch.fft.irfft(
        torch.fft.rfft(lead, n=size) * torch.fft.rfft(echo, n=size), n=size
    )[:, : lead.shape[1]]
    return (wet * (lead.square().mean() / wet.square().mean()).sqrt(), notes)


def shares(plain: torch.Tensor, found: torch.Tensor, laid: torch.Tensor) -> list[float]:
    return [
        round(float((stem * laid).sum() / laid.square().sum()), 4)
        for stem in found - plain
    ]


def rows_at(weights: Path) -> Path:
    return (
        OUT
        / f"effect-in-real-rooms-{weights.parent.name}-{weights.stem.split('-')[1]}.jsonl"  # noqa: E501
    )


def kept_rows(weights: Path) -> list[dict]:
    path = rows_at(weights)
    return (
        [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        if path.exists()
        else []
    )


@torch.inference_mode()
def measure(weights: Path, device: torch.device, until: float) -> None:
    model = load_model(weights, device)
    listed = {
        song["song"]: song for song in json.loads(SONGS.read_text(encoding="utf-8"))
    }
    asked = {
        song["song"]: song for song in json.loads(CHECK.read_text(encoding="utf-8"))
    }
    done, rooms = ({row["song"] for row in kept_rows(weights)}, rooms_for("testing"))

    def separate(sound: torch.Tensor) -> torch.Tensor:
        return model.separate(sound.to(device)).cpu()

    for index, name in enumerate(comparison_songs()):
        if name in done:
            continue
        if time.monotonic() > until or BUSY.exists() or (not enough(memory())):
            raise SystemExit(f"stopped in {weights.parent.name}")
        stems = stems_of(asked[name], listed, torch.device("cpu"))
        lead, mixture = (stems[0], stems.sum(0))
        plain, row = (separate(mixture), {"song": name, "effects": [], "copies": []})
        for level in LEVELS_DB:
            for kind in range(KINDS):
                wet, notes = laid_effect(lead, index, kind, rooms)
                wet = wet * decibels(level)
                row["effects"].append(
                    {
                        "db": level,
                        "kind": "+".join(notes),
                        "shares": shares(plain, separate(mixture + wet), wet),
                    }
                )
            copy = lead * decibels(level)
            row["copies"].append(
                {"db": level, "shares": shares(plain, separate(mixture + copy), copy)}
            )
        with rows_at(weights).open("a", encoding="utf-8", newline="\n") as file:
            file.write(json.dumps(row) + "\n")


def told_of(row: dict) -> dict[str, float]:
    wet, copy = (
        [
            statistics.mean(one["shares"][place] for one in row[what])
            for place in range(len(STEMS))
        ]
        for what in ("effects", "copies")
    )
    return {
        "apart": wet[1] - copy[1],
        "to the effect": wet[1],
        "to the lead": wet[0],
        "to the band": wet[4],
        "a copy of the lead to the effect": copy[1],
    }


def by_songs(weights: list[Path], songs: set[str]) -> dict[str, dict[str, float]]:
    found = [{row["song"]: told_of(row) for row in kept_rows(one)} for one in weights]
    return {
        name: {
            key: statistics.mean(one[name][key] for one in found)
            for key in found[0][name]
        }
        for name in comparison_songs()
        if name in songs and all(name in one for one in found)
    }


def told(old: list[Path], new: list[Path], songs: set[str]) -> str:
    rows = []
    for one in (*old, *new):
        mine = by_songs([one], songs)
        rows.append(
            [
                f"{one.parent.name}, {int(one.stem.split('-')[1]):,} steps",
                *(
                    f"{100 * statistics.mean(song[key] for song in mine.values()):.1f}"
                    for key in next(iter(mine.values()))
                ),
            ]
        )
    text = (
        f"{len(mine)} songs; of a known effect over a dry lead, percent of it.\n\n"
        + table(
            [
                "Network",
                "found apart",
                "to the effect",
                "to the lead",
                "to the band",
                "a copy of the lead to the effect",
            ],
            rows,
        )
    )
    if new:
        first, second = (by_songs(old, songs), by_songs(new, songs))
        change = [
            100 * (second[name]["apart"] - first[name]["apart"])
            for name in first
            if name in second
        ]
        text += f"\n\nNew less old, found apart: {statistics.mean(change):+.1f} +/- {statistics.stdev(change) / len(change) ** 0.5:.1f} by songs"  # noqa: E501
    for group, runs in (("old", old), ("new", new)):
        if len(runs) > 1:
            text += f"\nOne run of the {group} scatters by {statistics.stdev(100 * statistics.mean(song['apart'] for song in by_songs([one], songs).values()) for one in runs):.2f}"  # noqa: E501
    return text


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Whether a network asks the effect apart from a dry "
            "voice: a recorded room that is never learned from, "
            "or an echo, is laid over dry leads that no network "
            "has learned, and what changes in each stem is laid "
            "beside it. Found apart is the share of the effect "
            "that comes out as the effect, less the share of a "
            "plain copy of the lead that does. Without --card or "
            "--processor it prints what the kept rows say."
        )
    )
    parser.add_argument("--old", type=Path, nargs="+", required=True)
    parser.add_argument("--new", type=Path, nargs="*", default=[])
    parser.add_argument(
        "--songs",
        type=lambda names: set(names.split(",")),
        default=set(comparison_songs()),
    )
    parser.add_argument(
        "--card", action="store_true", help="separate on the card, by its rules"
    )
    parser.add_argument("--processor", action="store_true")
    parser.add_argument("--minutes", type=float, default=30)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args(argv)
    run_idle()
    torch.set_num_threads(args.threads)
    until = time.monotonic() + 60 * args.minutes
    if args.card or args.processor:
        wait_for_memory(until)
        if not enough(memory()):
            raise SystemExit("nothing done: too little memory is free")
        if args.card:
            if BUSY.exists() or free_gib() < NEED_GIB:
                raise SystemExit("nothing measured: the card is taken")
            torch.cuda.set_per_process_memory_fraction(
                SHARE_GIB / (torch.cuda.get_device_properties(0).total_memory / 2**30)
            )
        for weights in (*args.old, *args.new):
            measure(weights, torch.device("cuda" if args.card else "cpu"), until)
            say(time.strftime("%H:%M:%S"), weights.parent.name, flush=True)
    say(told(args.old, args.new, args.songs))


if __name__ == "__main__":
    main()
