from __future__ import annotations

import numpy as np
import torch

from musetric_toolkit.stem_training.song_unet import RATE

WINDOW, HOP, MOMENT = (2048, 512, 8)

OCTAVES = (
    (125, 250),
    (250, 500),
    (500, 1000),
    (1000, 2000),
    (2000, 4000),
    (4000, 8000),
    (8000, 16000),
)

AROUND, RISES_DB, SURE, SHARE, FAINT_DB, GAP = (101, 6.0, 5.0, 0.3, -60.0, 2)

MOMENT_S = MOMENT * HOP / RATE

TINY = 1e-12


def spectra(wave: torch.Tensor) -> torch.Tensor:
    return torch.stft(
        wave,
        WINDOW,
        HOP,
        window=torch.hann_window(WINDOW, device=wave.device),
        return_complex=True,
    )


def by_moment(cells: torch.Tensor) -> np.ndarray:
    hertz = torch.linspace(0, RATE / 2, cells.shape[1], device=cells.device)
    moments = cells.shape[2] // MOMENT
    rows = [
        cells[:, (hertz >= low) & (hertz < high)]
        .sum((0, 1))[: moments * MOMENT]
        .view(moments, MOMENT)
        .sum(1)
        for low, high in OCTAVES
    ]
    return torch.stack(rows).cpu().double().numpy()


def usual(level: np.ndarray) -> np.ndarray:
    half = AROUND // 2
    padded = np.pad(
        level,
        ((0, 0), (half, half)),
        mode="reflect" if level.shape[1] > half else "edge",
    )
    return np.median(
        np.lib.stride_tricks.sliding_window_view(padded, AROUND, axis=1), axis=2
    )


AUDIO_AXES = 2


@torch.no_grad()
def measured(
    found: torch.Tensor, clean: torch.Tensor, taken: torch.Tensor
) -> dict[str, np.ndarray]:
    if found.shape != clean.shape or taken.shape != clean.shape:
        raise ValueError("Expected aligned estimate, clean audio and removed layer")
    if clean.ndim != AUDIO_AXES or clean.shape[0] < 1 or clean.shape[1] < MOMENT * HOP:
        raise ValueError("Expected channels by samples covering at least one moment")
    wrong, cut, sung = (spectra(found - clean), spectra(taken), spectra(clean + taken))
    size = by_moment(cut.abs().square())
    projection = by_moment((wrong * cut.conj()).real)
    level = 10 * np.log10(size + TINY)
    voice = 10 * np.log10(by_moment(sung.abs().square()).sum(0) + TINY)
    return {
        "share": projection / (size + TINY),
        "sure": projection
        / np.sqrt(by_moment(wrong.abs().square() * cut.abs().square()) / 2 + TINY),
        "rises": level - usual(level),
        "under_loud": level - np.percentile(voice, 97),
    }


def places_in(told: dict[str, np.ndarray]) -> list[dict]:
    voice = (
        (told["sure"] > SURE)
        & (told["share"] > SHARE)
        & (told["rises"] > RISES_DB)
        & (told["under_loud"] > FAINT_DB)
    )
    rows: list[dict] = []
    for at in np.flatnonzero(voice.any(0)):
        loudest = float(
            np.where(voice[:, at], told["under_loud"][:, at], -np.inf).max()
        )
        octaves = {
            f"{OCTAVES[row][0]}-{OCTAVES[row][1]}"
            for row in np.flatnonzero(voice[:, at])
        }
        if rows and at - rows[-1]["last"] <= GAP:
            rows[-1] |= {
                "last": int(at),
                "under_loud_db": max(loudest, rows[-1]["under_loud_db"]),
                "octaves": rows[-1]["octaves"] | octaves,
            }
        else:
            rows.append(
                {
                    "first": int(at),
                    "last": int(at),
                    "under_loud_db": loudest,
                    "octaves": octaves,
                }
            )
    return [
        {
            "from": round(row["first"] * MOMENT_S, 2),
            "to": round((row["last"] + 1) * MOMENT_S, 2),
            "under_loud_db": round(row["under_loud_db"], 1),
            "octaves": sorted(row["octaves"], key=lambda name: int(name.split("-")[0])),
        }
        for row in rows
    ]
