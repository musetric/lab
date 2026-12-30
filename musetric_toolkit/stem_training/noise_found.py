from __future__ import annotations

import numpy as np
import torch
from torch.nn import functional

from musetric_toolkit.stem_training.examples import (
    as_stored,
    decibels,
    read_pinned,
)
from musetric_toolkit.stem_training.false_voice import band_alone
from musetric_toolkit.stem_training.noises import repeated, thrown
from musetric_toolkit.stem_training.recorded_noises import read_noise
from musetric_toolkit.stem_training.separate import (
    DATA,
)
from musetric_toolkit.stem_training.song_unet import RATE, SongUNetConfig

UNDER_MIX_DB, EVENTS_UNDER_DB, EACH = (30.0, 20.0, 3)
SOUNDS_DB, MUCH = (35.0, 0.1)
STEADY_EACH, SINGLE_OF, FRAMES = (3, 6, 2000)
FFT, HOP = (SongUNetConfig.fft, SongUNetConfig.hop)
VOICES, BAND, NOISE = (slice(0, 4), 4, 5)


def lead(song: dict) -> np.ndarray:
    return (
        as_stored(
            read_pinned(DATA, song["stems"]["dry_lead"])[0], song.get("gain_db", 0.0)
        )
        .numpy()
        .astype(np.float32)
        / 32767
    )


def power(wave: torch.Tensor) -> float:
    return float(wave.square().sum())


def cells(wave: torch.Tensor) -> torch.Tensor:
    return (
        torch.stft(
            wave,
            FFT,
            HOP,
            window=torch.hann_window(FFT, device=wave.device),
            center=False,
            return_complex=True,
        )
        .abs()
        .square()
    )


def missed_where_louder(
    missed: torch.Tensor, laid: torch.Tensor, mix: torch.Tensor
) -> dict:
    waves, sums = (
        [
            functional.pad(wave[None], (FFT // 2, FFT // 2), "reflect")[0]
            for wave in (laid, mix, missed)
        ],
        np.zeros(5),
    )
    frames = 1 + laid.shape[1] // HOP
    for first in range(0, frames, FRAMES):
        here = slice(first * HOP, (min(first + FRAMES, frames) - 1) * HOP + FFT)
        noise, rest, lost = (cells(wave[:, here]) for wave in waves)
        over, best = (noise > rest, noise * rest / (noise + rest + 1e-20))
        sums += [
            float(part.sum(dtype=torch.float64))
            for part in (noise * over, lost * over, best * over, noise, best)
        ]
    whole, lost, at_best, noise, best = np.maximum(sums, (1e-12, 0, 0, 1e-12, 0))
    return {
        "clear_db": in_db(lost / whole),
        "clear_at_best_db": in_db(at_best / whole),
        "clear_share": round(whole / noise, 3),
        "left_at_best_db": in_db(best / noise),
    }


def in_db(share: float) -> float:
    return round(float(10 * np.log10(share + 1e-12)), 1)


def recorded_over(
    length: int, number: int, withheld: list[dict]
) -> dict[str, dict[str, np.ndarray]]:
    device, draw = (torch.device("cpu"), np.random.default_rng([number, 77]))
    rooms, others, single = (
        [row for row in withheld if test(row)]
        for test in (
            lambda row: row["sort"] == "steady" and row["kind"] == "room",
            lambda row: row["sort"] == "steady" and row["kind"] != "room",
            lambda row: row["sort"] == "single",
        )
    )
    chosen = [
        rooms[number % len(rooms)],
        others[2 * number % len(others)],
        others[(2 * number + 1) % len(others)],
    ]
    laid = {
        "steady": {
            f"{at} {row['kind']}: {row['thing']}": repeated(
                torch.from_numpy(read_noise(row)), length, draw
            ).numpy()
            for at, row in enumerate(chosen)
        }
    }
    picked = [
        single[int(at)] for at in draw.choice(len(single), SINGLE_OF, replace=False)
    ]
    laid["single"] = {
        ", ".join(sorted({row["thing"] for row in picked})): thrown(
            [torch.from_numpy(read_noise(row)) for row in picked], length, draw, device
        ).numpy()
    }
    return laid


def short_of_the_best(rows: list[dict]) -> float:
    return float(
        np.mean(
            [
                row["clear_db"] - row["clear_at_best_db"]
                for row in rows
                if row["what"] == "laid"
            ]
        )
    )


def voices_and_noise(
    model: torch.nn.Module, mix: torch.Tensor, has: bool
) -> tuple[torch.Tensor, torch.Tensor | None]:
    found = model.separate(mix, noise=has)
    return (found[VOICES].sum(0), found[NOISE].clone() if has else None)


def noise_told(  # noqa: PLR0913
    model: torch.nn.Module,
    stems: torch.Tensor,
    noises: dict[str, np.ndarray],
    has: bool,
    under_db: float = UNDER_MIX_DB,
    bare: tuple | None = None,
) -> dict:
    mix, silent = (stems.sum(0), band_alone(stems))
    where = silent.float().repeat_interleave(RATE)
    where = functional.pad(where, (0, mix.shape[1] - len(where)))
    bare_voices, bare_noise = bare or voices_and_noise(model, mix, has)
    rows = {}
    for name, noise in noises.items():
        laid = (
            torch.from_numpy(noise).to(mix)
            * mix.square().mean().sqrt()
            * decibels(-under_db)
        )
        laid = laid.expand(2, -1)
        voices, noise_found = voices_and_noise(model, mix + laid, has)
        rows[name] = {
            "silent_s": int(silent.sum()),
            "in_voices": (
                power((voices - bare_voices) * where) / max(power(laid * where), 1e-09)
                if silent.any()
                else None
            ),
        }
        if has:
            missed = noise_found - bare_noise - laid
            rows[name]["left_db"] = in_db(power(missed) / power(laid))
            rows[name].update(missed_where_louder(missed, laid, mix))
            rows[name]["left_as_it_is_db"] = in_db(
                power(noise_found - laid) / power(laid)
            )
    return rows
