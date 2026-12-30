from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from musetric_toolkit.stem_sources.locations import STEM_AUDIO, STEM_PROJECT
from musetric_toolkit.stem_sources.output import emit
from musetric_toolkit.stem_sources.rounds.place_clips import loudness, write
from musetric_toolkit.stem_training.against_production import (
    by_production,
    load_production,
)
from musetric_toolkit.stem_training.check import VOICELESS
from musetric_toolkit.stem_training.separate import load_model, read_audio
from musetric_toolkit.stem_training.song_unet import STEMS, lowest_to_the_band
from musetric_toolkit.stem_training.voice_levels import run_idle

ROOT = STEM_PROJECT
DATA = STEM_AUDIO
COMPARE = DATA / "first-training" / "compare"
OURS = {
    "new": COMPARE / "long-fall-20" / "weights-0003000.pt",
    "old": COMPARE / "fall-20" / "weights-0003000.pt",
}
LOUDNESS, CARD_GIB = (-24.0, 6.5)


def band_by_ours(model: torch.nn.Module, wave: torch.Tensor) -> torch.Tensor:
    return dict(
        zip(STEMS, lowest_to_the_band(model.separate(wave), VOICELESS), strict=False)
    )["instrumental"]


def band_by_app(model: torch.nn.Module, wave: torch.Tensor) -> torch.Tensor:
    return by_production(model, wave.cuda())["instrumental"].cpu()


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Give every voice stem of a list to three networks, "
            "alone and without its song, and keep what each of them "
            "takes for music. In a clean voice that would be "
            "nothing; what is there is a leak of the band, a noise, "
            "or voice that the network does not know as a voice. "
            "For looking only: nothing learns from it and no "
            "network labels anything. Needs the card, free of a "
            "training, and the environment of the lab."
        )
    )
    parser.add_argument("list", type=Path, help="a list of songs as a run learns them")
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="folder for <network>/<song>.<track>.flac",
    )
    parser.add_argument(
        "--networks",
        nargs="+",
        choices=("app", "new", "old"),
        default=["app", "new", "old"],
    )
    parser.add_argument(
        "--first",
        nargs="+",
        default=[],
        metavar="SONG",
        help="songs to be done before the others",
    )
    args = parser.parse_args()
    run_idle()
    torch.cuda.set_per_process_memory_fraction(
        CARD_GIB / (torch.cuda.get_device_properties(0).total_memory / 2**30)
    )
    songs = json.loads(args.list.read_text(encoding="utf-8"))
    tracks = [
        (song["song"], name, DATA / stem["file"])
        for song in songs
        for name, stem in song["stems"].items()
        if name != "instrumental"
    ]
    tracks.sort(
        key=lambda track: (
            args.first.index(track[0]) if track[0] in args.first else len(args.first)
        )
    )
    for part in (
        tracks[: sum(track[0] in args.first for track in tracks)],
        tracks[sum(track[0] in args.first for track in tracks) :],
    ):
        for network in args.networks if part else ():
            model, take = (
                (load_production(torch.device("cuda")), band_by_app)
                if network == "app"
                else (load_model(OURS[network], torch.device("cuda")), band_by_ours)
            )
            begun = time.monotonic()
            for song, name, path in part:
                target = args.out / network / f"{song}.{name}.flac"
                if target.exists():
                    continue
                gain = 10 ** ((LOUDNESS - loudness(path)) / 20)
                write(target, (take(model, read_audio(path) * gain) / gain).numpy())
            emit(
                time.strftime("%H:%M:%S"),
                network,
                len(part),
                "tracks",
                round(time.monotonic() - begun),
                "s",
                flush=True,
            )
            del model
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
