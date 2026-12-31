from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from functools import cache
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from musetric_toolkit.stem_sources.locations import room_path
from musetric_toolkit.stem_training.manifest import (
    CATALOG,
    WORKSPACE,
    say,
    told_by,
    write_rows,
)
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
        for row in told_by(LISTED, "recorded_rooms.py pins the rooms of the reverbs")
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


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Pin the responses of real rooms from which a reverb is laid over a dry "
            "voice. Of every response the direct sound is cut off, "
            f"{1000 * CUT_S:.1f} ms after its peak, and the end where the room falls "
            "into the noise of its recording. Of the rooms for testing nothing is "
            "ever learned."
        )
    )
    parser.add_argument("rooms", type=Path, help="the measured candidates")
    args = parser.parse_args(argv)
    rows = []
    for row in json.loads(args.rooms.read_text(encoding="utf-8")):
        path = Path(row["file"])
        path = path if path.is_absolute() else WORKSPACE / path
        wave, rate = sf.read(path, dtype="float64", always_2d=True)
        channels = list(CAPSULES[wave.shape[1]])
        rows.append(
            {
                **{key: row[key] for key in ("half", "place", "set", "position")},
                "rt_s": row["rt_s"],
                "channels": channels,
                "sounds": sounding_part(wave.T[channels], rate),
                "file": path.relative_to(WORKSPACE).as_posix(),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                **{key: row[key] for key in ("page", "author", "licence")},
            }
        )
    write_rows(LISTED, rows)
    for half in ("learning", "testing"):
        mine = [row for row in rows if row["half"] == half]
        longest: dict[str, float] = {}
        for row in mine:
            longest[row["place"]] = max(longest.get(row["place"], 0), row["rt_s"])
        lengths = Counter(length_of(seconds) for seconds in longest.values())
        say(half, len(mine), "responses of", len(longest), "rooms:", dict(lengths))


def length_of(seconds: float) -> str:
    return next(
        (f"under {bound:g} s" for bound in (0.5, 1, 1.9) if seconds < bound),
        "1.9 s and more",
    )


if __name__ == "__main__":
    main()
