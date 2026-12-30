from __future__ import annotations

import hashlib
import json
from functools import cache

import numpy as np
import soundfile as sf
import torch

from musetric_toolkit.stem_sources.locations import room_path
from musetric_toolkit.stem_training.manifest import CATALOG
from musetric_toolkit.stem_training.recorded_noises import at_rate

LISTED = CATALOG / "recorded_rooms.json"
RATE = 44100
CAPSULES = {1: (0,), 4: (0, 1), 6: (0, 3), 7: (0, 3)}
CUT_S, RISE_S, FALL_S = (0.0025, 0.0025, 0.05)
BLOCK_S, OVER_NOISE = (0.02, 4.0)


def sounding_part(wave: np.ndarray, rate: int) -> list[float]:
    direct, block = (int(np.abs(wave).sum(0).argmax()), int(BLOCK_S * rate))
    after = np.square(wave[:, direct:]).mean(0)
    power = after[: len(after) // block * block].reshape(-1, block).mean(1)
    noise = max(np.quantile(power, 0.05), power.max() * 1e-09)
    gone = np.flatnonzero(power < OVER_NOISE * noise)
    end = int(gone[0]) if len(gone) and gone[0] > 0 else len(power)
    return [round(direct / rate, 5), round(direct / rate + end * BLOCK_S, 2)]


def echo_of(wave: np.ndarray, rate: int, sounds: list[float]) -> np.ndarray:
    begin, end = (int(sounds[0] * rate), int(sounds[1] * rate))
    echo, cut, rise, fall = (
        wave[:, begin:end].copy(),
        int(CUT_S * rate),
        int(RISE_S * rate),
        int(FALL_S * rate),
    )
    echo[:, :cut] = 0
    echo[:, cut : cut + rise] *= np.linspace(0, 1, rise)
    echo[:, -fall:] *= np.linspace(1, 0, fall)
    return at_rate(echo, rate).astype(np.float32)


def read_room(row: dict) -> np.ndarray:
    path = room_path(row["file"])
    if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
        raise SystemExit(f"{row['file']} is not the file that was pinned")
    wave, rate = sf.read(path, dtype="float64", always_2d=True)
    return echo_of(wave.T[row["channels"]], rate, row["sounds"])


def recorded_rooms(half: str) -> list[dict]:
    return [
        row
        for row in json.loads(LISTED.read_text(encoding="utf-8"))
        if row["half"] == half
    ]


@cache
def rooms_for(half: str) -> list[tuple[str, list[tuple[float, torch.Tensor]]]]:
    return by_place(recorded_rooms(half))


def by_place(rows: list[dict]) -> list[tuple[str, list[tuple[float, torch.Tensor]]]]:
    places = {}
    for row in rows:
        places.setdefault(row["place"], []).append(
            (row["rt_s"], torch.from_numpy(read_room(row)))
        )
    return sorted(places.items())
