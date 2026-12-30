from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from musetric_toolkit.stem_sources.clean.survey import RATE, read
from musetric_toolkit.stem_sources.locations import STEM_AUDIO, STEM_PROJECT
from musetric_toolkit.stem_sources.output import emit

RESPONSE = 2**16 + 2**15


def measure(dry: torch.Tensor, room: torch.Tensor) -> dict:
    frames = min(dry.numel(), room.shape[1])
    half = frames // 2
    if not half:
        raise ValueError("The dry signal and the room recording must overlap")
    size = 1 << (frames + RESPONSE - 1).bit_length()
    first = torch.fft.rfft(dry[:half], size)
    heard = torch.fft.rfft(room[:, :half], size)
    power = first.abs().square()
    target = room[:, half:frames]
    if not power.any() or not target.any():
        raise ValueError("Missing dry excitation or room response")
    transfer = heard * first.conj() / (power + 1e-3 * power.mean())
    response = torch.fft.irfft(transfer, size)[:, :RESPONSE].clone()
    energy = response.square().sum(0)
    if not energy.any():
        raise ValueError("Missing first-half response")
    cumulative = torch.cumsum(energy, 0) / energy.sum()
    times = [
        round(float((cumulative < share).sum()) / RATE, 3) for share in (0.05, 0.5, 0.9)
    ]
    second = torch.fft.rfft(dry[half:frames], size)
    estimate = torch.fft.irfft(second * torch.fft.rfft(response, size), size)[
        :, : frames - half
    ]
    explained = 1 - float((estimate - target).square().sum() / target.square().sum())
    relative = float(10 * torch.log10(room.square().sum() / 2 / dry.square().sum()))
    return {
        "explained_second_half": explained,
        "energy_05_50_90_s": times,
        "fx_dry_db": relative,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Test a room response on the second half of the recording."
    )
    parser.add_argument(
        "--songs", type=Path, default=STEM_PROJECT / "tools" / "train" / "songs.json"
    )
    parser.add_argument("--audio", type=Path, default=STEM_AUDIO)
    args = parser.parse_args()
    for song in json.loads(args.songs.read_text(encoding="utf8")):
        if not song.get("rooms") or "dry_lead" not in song["stems"]:
            continue
        dry = (
            torch.from_numpy(read(args.audio / song["stems"]["dry_lead"]["file"]))
            .mean(0)
            .double()
        )
        for index, item in enumerate(song["rooms"]):
            room = torch.from_numpy(read(args.audio / item["file"])).double()
            emit(
                json.dumps({"song": song["song"], "room": index, **measure(dry, room)}),
                flush=True,
            )


if __name__ == "__main__":
    main()
