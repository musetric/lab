from __future__ import annotations

import hashlib
import json

import soundfile as sf
import torch

from musetric_toolkit.stem_training.examples import (
    LEAD_OVER_BAND_DB,
    as_loud_as,
    decibels,
)
from musetric_toolkit.stem_training.manifest import CATALOG, DATA
from musetric_toolkit.stem_training.song_unet import RATE

LISTED = CATALOG / "own_effects.json"
SECONDS, HOP = (90, RATE // 10)


def loudest(wave: torch.Tensor, seconds: float) -> list[float]:
    length = min(int(seconds * RATE), wave.shape[1])
    power = wave.square().mean(0).unfold(0, HOP, HOP).mean(1).double()
    summed = torch.cat((torch.zeros(1, dtype=torch.float64), power.cumsum(0)))
    many = length // HOP
    begin = int((summed[many:] - summed[:-many]).argmax()) * HOP / RATE
    return [round(begin, 1), round(begin + many * HOP / RATE, 1)]


def read(path: str, place: list[float] | None = None) -> torch.Tensor:
    begin, end = (int(at * RATE) for at in place) if place else (0, -1)
    audio, rate = sf.read(
        DATA / path,
        start=begin,
        stop=None if end < 0 else end,
        dtype="float32",
        always_2d=True,
    )
    if rate != RATE:
        raise ValueError(f"{path} at {rate} Hz")
    return torch.from_numpy(audio.T.repeat(2, 0) if audio.shape[1] == 1 else audio.T)


def sha(path: str) -> str:
    return hashlib.sha256((DATA / path).read_bytes()).hexdigest()


def own_effects() -> list[dict]:
    return json.loads(LISTED.read_text(encoding="utf-8"))


def parts_of(row: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    for part in row["parts"].values():
        if sha(part["file"]) != part["sha256"]:
            raise SystemExit(f"{part['file']} is not the file that was pinned")
    waves = {
        name: read(part["file"], part["place"]) for name, part in row["parts"].items()
    }
    length = min(wave.shape[1] for wave in waves.values())
    waves = {name: wave[:, :length] for name, wave in waves.items()}
    lead = waves["lead"]
    band = (
        as_loud_as(lead * decibels(-LEAD_OVER_BAND_DB), waves["lent"])
        if "lent" in waves
        else waves["band"]
    )
    return (lead, lead + waves.get("others", 0) + band, waves["fx"])
