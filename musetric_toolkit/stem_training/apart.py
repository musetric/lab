from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional

from musetric_toolkit.stem_training.check import CHECK, SONGS, stems_of
from musetric_toolkit.stem_training.manifest import say, setting
from musetric_toolkit.stem_training.separate import load_model

WINDOWS = 8
LOUD = 1e-3
HOLDS = 0.7
FEWEST = 50
CELL = (8, 32)
PIECE = 2
FEWEST_OF_PIECE = 15
PAIRS = {
    "harmony from lead": (1, 0),
    "backing from lead": (2, 0),
    "backing from harmony": (2, 1),
    "voices from band": (4, 3),
}
EITHER = ("either order", "by loudness")


def powers(waves: torch.Tensor, fft: int, hop: int) -> torch.Tensor:
    spectrum = torch.stft(
        waves.flatten(0, 1),
        fft,
        hop,
        window=torch.hann_window(fft, device=waves.device),
        return_complex=True,
    )
    power = spectrum[:, : fft // 2].abs().square().unflatten(0, (len(waves), 2)).sum(1)
    lead, effect, harmony, backing, band = functional.avg_pool2d(
        power, CELL, ceil_mode=True
    )
    return torch.stack(
        (lead + effect, harmony, backing, band, lead + effect + harmony + backing)
    )


def surely(ones: torch.Tensor, others: torch.Tensor) -> float:
    together = torch.cat((ones, others))
    rank = torch.empty_like(together, dtype=torch.float64)
    rank[together.argsort()] = torch.arange(
        1, len(together) + 1, dtype=torch.float64, device=together.device
    )
    return float(
        (rank[: len(ones)].sum() - len(ones) * (len(ones) + 1) / 2)
        / (len(ones) * len(others))
    )


def pieces(cells: torch.Tensor) -> torch.Tensor:
    kept = cells[:, :, : cells.shape[2] // PIECE * PIECE]
    return kept.unflatten(2, (-1, PIECE)).transpose(1, 2).flatten(0, 1).flatten(1)


@torch.no_grad()
def apart(model, stems: torch.Tensor) -> dict[str, float]:
    window, mixture = model.config.window, stems.sum(0)
    level = mixture.square().mean().sqrt()
    levels = model.song_levels(mixture / level)[None]
    starts = range(0, max(1, stems.shape[2] - window // 2), window)
    voices = {
        start: stems[2:4, :, start : start + window].square().sum().item()
        for start in starts
    }
    true, found = [], []
    for start in sorted(starts, key=lambda start: -voices[start])[:WINDOWS]:
        part = stems[:, :, start : start + window] / level
        part = functional.pad(part, (0, window - part.shape[2]))
        out = model(
            part.sum(0)[None], levels, torch.tensor([float(start)], device=stems.device)
        )[0]
        true.append(powers(part, model.config.fft, model.config.hop))
        found.append(powers(out, model.config.fft, model.config.hop))
    true, found = torch.stack(true, 1), torch.stack(found, 1) + 1e-12
    whole = true[3] + true[4]
    loud = whole > whole.mean() * LOUD
    holds = (true / whole > HOLDS) & loud
    told = {}
    for name, (one, other) in PAIRS.items():
        if min(holds[one].sum(), holds[other].sum()) >= FEWEST:
            ratio = (found[one] / found[other]).log()
            told[name] = round(surely(ratio[holds[one]], ratio[holds[other]]), 3)
    either = [
        [
            max(sure, 1 - sure)
            for sure in (surely(cue[harmony], cue[lead]) for cue in cues)
        ]
        for lead, harmony, *cues in zip(
            *map(pieces, (holds[0], holds[1], (found[1] / found[0]).log(), whole)),
            strict=False,
        )
        if min(lead.sum(), harmony.sum()) >= FEWEST_OF_PIECE
    ]
    return (
        {
            **told,
            **dict(zip(EITHER, np.mean(either, 0).round(3).tolist(), strict=False)),
            "pieces": len(either),
        }
        if either
        else told
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "How surely a network tells one role from another, whatever its stems sound"
            " like: in how many of 100 pairs of a cell of the spectrum that is the"
            " harmony's and one that is the lead's it puts more of the harmony's cell"
            " into the harmony. 50 is a guess, 100 is always right. Beside it, over"
            " pieces of 1.3 seconds where lead and harmony sing at once, in how many"
            " pairs it holds the two apart in whichever order, and in how many the"
            " loudness of the cell in the mixture does. Runs on the processor, beside a"
            " training."
        )
    )
    parser.add_argument("weights", type=Path, nargs="+")
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args(argv)
    torch.set_num_threads(args.threads)
    device = torch.device("cpu")
    listed = {
        song["song"]: song for song in json.loads(SONGS.read_text(encoding="utf-8"))
    }
    unseen = [
        song
        for song in json.loads(CHECK.read_text(encoding="utf-8"))
        if {"harmony", "backing"} & set(song["asked"])
    ]
    learned = [
        {"song": name}
        for name in setting(
            "apart", "learned", "songs with a second voice that every run has learned"
        )
        if name not in {song["song"] for song in unseen}
    ]
    songs = [
        (group, song["song"], stems_of(song, listed, device))
        for group, them in (("unseen", unseen), ("learned", learned))
        for song in them
    ]
    for path in args.weights:
        model, held = load_model(path, device), defaultdict(list)
        for group, name, stems in songs:
            told = apart(model, stems)
            for pair, value in told.items():
                held[group, pair].append(value)
            say(
                json.dumps(
                    {
                        "weights": f"{path.parent.name}/{path.stem}",
                        "group": group,
                        "song": name,
                        **told,
                    }
                ),
                flush=True,
            )
        for group in ("unseen", "learned"):
            cells = [
                f"{pair} {100 * np.mean(held[group, pair]):.0f}"
                f" ({len(held[group, pair])})"
                for pair in PAIRS
                if held[group, pair]
            ]
            cells += [
                f"{pair}"
                f" {100 * np.average(held[group, pair], weights=held[group, 'pieces']):.0f}"  # noqa: E501
                for pair in EITHER
                if held[group, pair]
            ]
            say(
                f"{path.parent.name:<18} {path.stem[-5:]} {group:<8} "
                + "  ".join(cells),
                flush=True,
            )


if __name__ == "__main__":
    main()
