from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from musetric_toolkit.stem_training.card import beside, free_gib
from musetric_toolkit.stem_training.examples import decibels
from musetric_toolkit.stem_training.manifest import CATALOG, say
from musetric_toolkit.stem_training.separate import (
    DATA,
    keep_to,
    learned_songs,
    load_model,
)
from musetric_toolkit.stem_training.song_unet import RATE, STEMS

FOLDER = DATA / "first-training/voice-left"
ROWS = FOLDER / "rows.jsonl"


def listings() -> list[dict]:
    return json.loads((CATALOG / "voice_left.json").read_text(encoding="utf-8"))


LEVELS = (0, -12)
FFT, HOP = (2048, 1024)
LOW, HIGH = (round(hertz * FFT / RATE) for hertz in (80, 12000))
SUNG_DB = -25
VOICES = slice(0, STEMS.index("instrumental"))


def spectrum(wave: torch.Tensor) -> torch.Tensor:
    cut = wave.mean(0).unfold(0, FFT, HOP)
    return torch.fft.rfft(
        cut * torch.hann_window(FFT, periodic=False, device=wave.device), dim=1
    )[:, LOW:HIGH]


def left_behind(voice: torch.Tensor, found: torch.Tensor) -> float:
    true, got = (spectrum(voice), spectrum(found))
    level = true.abs().square().sum(1)
    sung = level > torch.quantile(level, 0.95) * 10 ** (SUNG_DB / 10)
    return 1 - float((got * true.conj()).real[sung].sum() / level[sung].sum())


def clip_of(listed: dict) -> torch.Tensor:
    path = FOLDER / listed["file"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != listed["sha256"]:
        raise SystemExit(f"not the pinned clip: {path}")
    return torch.from_numpy(np.load(path))


def measured(model, device: torch.device) -> list[dict]:
    rows = []
    for listed in listings():
        voice, band = clip_of(listed).to(device)
        for level in LEVELS:
            softer = voice * decibels(level)
            found = model.separate(softer + band)[VOICES].sum(0)
            rows.append(
                {
                    "song": listed["song"],
                    "level": level,
                    "left": round(100 * left_behind(softer, found), 2),
                }
            )
    return rows


def name_of(weights: Path) -> str:
    return f"{weights.parent.name}:{int(weights.stem.removeprefix('weights-'))}"


def rows_of(path: Path) -> dict[str, dict[tuple[str, int], float]]:
    told = {}
    for row in map(
        json.loads,
        path.read_text(encoding="utf-8").splitlines() if path.exists() else [],
    ):
        told.setdefault(row["net"], {})[row["song"], row["level"]] = row["left"]
    return told


def refuse_learned(weights: Path) -> None:
    if learned := sorted(
        {listed["song"] for listed in listings()} & learned_songs(weights).keys()
    ):
        raise SystemExit(f"{name_of(weights)} has learned from {', '.join(learned)}")


def told(nets: dict[str, dict[tuple[str, int], float]], against: str = "") -> str:
    songs = [listed["song"] for listed in listings()]
    groups = {
        "all": songs,
        "cliff": [listed["song"] for listed in listings() if listed["cliff"]],
        "others": [listed["song"] for listed in listings() if not listed["cliff"]],
    }
    lines = [
        "voice left in the band, %, mean of the songs",
        "| network | "
        + " | ".join(
            (
                f"{level:+d} dB, {name} ({len(names)})"
                for level in LEVELS
                for name, names in groups.items()
            )
        )
        + " |",
        "| --- |" + " ---: |" * (len(LEVELS) * len(groups)),
    ]
    for net, left in nets.items():
        cells = []
        for level in LEVELS:
            for names in groups.values():
                cell = f"{np.mean([left[song, level] for song in names]):.1f}"
                if against and net != against:
                    more = np.array(
                        [
                            left[song, level] - nets[against][song, level]
                            for song in names
                        ]
                    )
                    cell += f" ({more.mean():+.1f} +/- {more.std(ddof=1) / len(more) ** 0.5:.1f}, less in {(more < 0).sum()})"  # noqa: E501
                cells.append(cell)
        lines.append(f"| {net} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "How much of a strange voice stays in the band, in "
            "percent of its energy between 80 Hz and 12 kHz while "
            "it is sung: 16 clips of 22 s of songs nobody "
            "learned, each over its own band as in the song and "
            "with the voice 12 dB softer. The songs of the cliff "
            "are the seven in which the reference at 20,000 fell "
            "furthest behind the app's model when the voice "
            "became softer; they were picked by that network, so "
            "a new one is held against its partner and never "
            "against the reference"
        )
    )
    parser.add_argument(
        "weights",
        type=Path,
        nargs="*",
        help="weights-<step>.pt of runs; what has been read is not read again",
    )
    parser.add_argument(
        "--against",
        default="",
        metavar="RUN:STEP",
        help="tell the differences to this network, song by song",
    )
    parser.add_argument(
        "--show",
        nargs="*",
        default=[],
        metavar="RUN:STEP",
        help="networks read before, told as well",
    )
    parser.add_argument("--rows", type=Path, default=ROWS)
    parser.add_argument(
        "--gib",
        type=float,
        default=3.0,
        help="the most memory of the card this may take",
    )
    args = parser.parse_args(argv)
    waiting = [
        weights
        for weights in args.weights
        if name_of(weights) not in rows_of(args.rows)
    ]
    for weights in waiting:
        refuse_learned(weights)
    if waiting:
        if free_gib() < beside(args.gib):
            raise SystemExit("nothing measured: too little memory is free on the card")
        keep_to(args.gib)
    for weights in waiting:
        with torch.inference_mode():
            rows = measured(
                load_model(weights, torch.device("cuda")), torch.device("cuda")
            )
        with args.rows.open("a", encoding="utf-8", newline="\n") as out:
            out.writelines(
                json.dumps({"net": name_of(weights), **row}) + "\n" for row in rows
            )
    known = rows_of(args.rows)
    names = [
        *dict.fromkeys(
            [
                *([args.against] if args.against else []),
                *args.show,
                *map(name_of, args.weights),
            ]
        )
    ] or [*known]
    if missing := [name for name in names if name not in known]:
        raise SystemExit(f"not read yet: {', '.join(missing)}")
    say(told({name: known[name] for name in names}, args.against))


if __name__ == "__main__":
    main()
