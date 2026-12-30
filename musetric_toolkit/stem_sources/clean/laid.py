from __future__ import annotations

import json

import numpy as np
import torch
from torch.nn import functional

from musetric_toolkit.stem_sources.clean.bank import BANK, LEARNING, LISTED
from musetric_toolkit.stem_sources.clean.beside import give_way
from musetric_toolkit.stem_sources.clean.sounds import end_to_end
from musetric_toolkit.stem_sources.clean.stems_apart import (
    LEAST_TO_LAST,
    Bank,
    CleanRecipe,
    StemsApart,
)
from musetric_toolkit.stem_sources.locations import STEM_PROJECT
from musetric_toolkit.stem_sources.output import emit
from musetric_toolkit.stem_training.song_unet import RATE

ROOT = STEM_PROJECT
if __name__ == "__main__":
    give_way()
SECONDS = 20
LINES_HERTZ, SMOOTH = ((60, 12000), 61)
BANDS = ((100, 300), (300, 1000), (1000, 3000), (3000, 7000), (7000, 15000))
COURSE, HOP, COMES_BACK = (1024, 220, (0.05, 2.0))


def finest_line(wave: torch.Tensor) -> float:
    size = RATE // 2 * 2
    power = (
        torch.stft(
            wave.mean(0),
            size,
            size // 4,
            window=torch.hann_window(size),
            return_complex=True,
        )
        .abs()
        .square()
        .mean(1)
    )
    hertz = torch.fft.rfftfreq(size, 1 / RATE)
    power = power[(hertz >= LINES_HERTZ[0]) & (hertz < LINES_HERTZ[1])]
    beside = functional.avg_pool1d(
        power[None, None], SMOOTH, 1, SMOOTH // 2, count_include_pad=False
    )[0, 0]
    return round(float((10 * torch.log10(power / beside)).max()), 1)


def comes_back(wave: torch.Tensor) -> float:
    power = (
        torch.stft(
            wave.mean(0),
            COURSE,
            HOP,
            window=torch.hann_window(COURSE),
            return_complex=True,
        )
        .abs()
        .square()
    )
    hertz, most = (torch.fft.rfftfreq(COURSE, 1 / RATE), 0.0)
    for low, high in BANDS:
        course = 10 * torch.log10(power[(hertz >= low) & (hertz < high)].sum(0) + 1e-12)
        course = course - course.mean()
        itself = torch.fft.irfft(
            torch.fft.rfft(course, n=2 * len(course)).abs().square()
        )
        first, last = (int(seconds * RATE / HOP) for seconds in COMES_BACK)
        risen = itself[: last + 1] - torch.cummin(itself[: last + 1], 0).values
        most = max(most, float(risen[first:last].max() / itself[0]))
    return round(most, 2)


def main() -> None:
    listed = json.loads(LISTED.read_text(encoding="utf-8"))
    bank = Bank(
        {"voices": (), "rooms": (), "noises": listed["noises"]},
        BANK,
        LEARNING,
        torch.device("cpu"),
        [],
    )
    emit(
        "track, seconds in pieces, longest | the finest line "
        "over its surroundings in dB: laid, one piece in a loop "
        "| how much of its course comes back within 0.05 to 2 "
        "s: laid, one piece in a loop"
    )
    for track, rows in sorted(StemsApart(bank, CleanRecipe()).laid.items()):
        pieces = bank.pieces(rows)
        whole = sum(piece.shape[1] for piece in pieces) / RATE
        if whole < LEAST_TO_LAST:
            continue
        laid = end_to_end(pieces, SECONDS * RATE, np.random.default_rng(3))
        middle = sorted(pieces, key=lambda piece: piece.shape[1])[len(pieces) // 2]
        loop = middle.repeat(1, SECONDS * RATE // middle.shape[1] + 1)[
            :, : SECONDS * RATE
        ]
        longest = max(pieces, key=lambda piece: piece.shape[1])
        true = (
            [finest_line(longest), comes_back(longest)]
            if longest.shape[1] >= 4 * RATE
            else ["-", "-"]
        )
        emit(
            track,
            round(whole, 1),
            len(rows),
            round(longest.shape[1] / RATE, 2),
            "| line:",
            finest_line(laid),
            finest_line(loop),
            "longest piece alone",
            true[0],
            "| comes back:",
            comes_back(laid),
            comes_back(loop),
            "longest piece alone",
            true[1],
            flush=True,
        )


if __name__ == "__main__":
    main()
