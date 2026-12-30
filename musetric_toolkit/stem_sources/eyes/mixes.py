from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from musetric_toolkit.stem_sources.eyes.magnify import OURS, band_by_app, band_by_ours
from musetric_toolkit.stem_sources.locations import STEM_PROJECT
from musetric_toolkit.stem_sources.output import emit
from musetric_toolkit.stem_sources.rounds.place_clips import write
from musetric_toolkit.stem_training.against_production import load_production
from musetric_toolkit.stem_training.check import CHECK, SONGS, stems_of
from musetric_toolkit.stem_training.separate import load_model
from musetric_toolkit.stem_training.song_unet import STEMS
from musetric_toolkit.stem_training.voice_levels import run_idle

ROOT = STEM_PROJECT


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Separate the mixes of songs whose stems we have with "
            "three networks and keep the voices of each beside the "
            "true ones, to see what is lost and what is let in. For "
            "looking only."
        )
    )
    parser.add_argument("songs", nargs="+")
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="folder for <song>/<true, band, app, new, old>.flac",
    )
    parser.add_argument(
        "--networks",
        nargs="+",
        choices=("app", "new", "old"),
        default=["app", "new", "old"],
    )
    parser.add_argument("--gib", type=float, default=6.0)
    args = parser.parse_args()
    run_idle()
    device = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(
        args.gib / (torch.cuda.get_device_properties(0).total_memory / 2**30)
    )
    listed = {
        song["song"]: song for song in json.loads(SONGS.read_text(encoding="utf-8"))
    }
    asked = {
        song["song"]: song for song in json.loads(CHECK.read_text(encoding="utf-8"))
    }
    for network in args.networks:
        model, take = (
            (load_production(device), band_by_app)
            if network == "app"
            else (load_model(OURS[network], device), band_by_ours)
        )
        begun = time.monotonic()
        for name in args.songs:
            if (args.out / name / f"{network}.flac").exists():
                continue
            truth = stems_of(asked.get(name, listed.get(name)), listed, device).cpu()
            band = truth[STEMS.index("instrumental")]
            mix, folder = (truth.sum(0), args.out / name)
            write(folder / f"{network}.flac", (mix - take(model, mix)).numpy())
            if not (folder / "true.flac").exists():
                write(folder / "true.flac", (mix - band).numpy())
                write(folder / "band.flac", band.numpy())
        emit(
            time.strftime("%H:%M:%S"),
            network,
            len(args.songs),
            "songs",
            round(time.monotonic() - begun),
            "s",
            flush=True,
        )
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
