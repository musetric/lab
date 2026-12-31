from __future__ import annotations

import argparse
import json
import time
from hashlib import sha256
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from torch.nn import functional

from musetric_toolkit.stem_sources.clean.beside import LEAST_COMMIT_GB, free_commit_gb
from musetric_toolkit.stem_sources.rounds.place_clips import loudness, write
from musetric_toolkit.stem_training.against_production import (
    PRODUCTION,
    by_production,
    load_production,
)
from musetric_toolkit.stem_training.card import beside, waited_for
from musetric_toolkit.stem_training.check import DATA, VOICELESS
from musetric_toolkit.stem_training.manifest import say
from musetric_toolkit.stem_training.separate import (
    RATE,
    keep_to,
    load_model,
    read_audio,
)
from musetric_toolkit.stem_training.song_unet import STEMS, lowest_to_the_band
from musetric_toolkit.stem_training.voice_levels import run_idle

LOUDNESS, OFF_LUFS, MOST_OFF_DB = -24.0, 0.1, -80.0
APP = "app"
OF_THE_APP = {
    "lead": "lead+fx",
    "others": "harmony+backing",
    "instrumental": "instrumental",
}


def hash_of(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def mix_of(song: dict, root: Path) -> torch.Tensor:
    if changed := [
        part["file"]
        for part in song["mix"]
        if hash_of(root / part["file"]) != part["sha256"]
    ]:
        raise SystemExit(
            f"{song['song']}: not the files of the list: {', '.join(changed)}"
        )
    waves = [read_audio(root / part["file"]) for part in song["mix"]]
    length = max(wave.shape[1] for wave in waves)
    return sum(functional.pad(wave, (0, length - wave.shape[1])) for wave in waves)


def as_loud_as_all(
    name: str, mix: torch.Tensor, out: Path
) -> tuple[torch.Tensor, float]:
    path, told = out / "mixes" / f"{name}.flac", out / "gains.json"
    gains = json.loads(told.read_text(encoding="utf-8")) if told.exists() else {}
    if name not in gains or not path.exists():
        write(path, mix.numpy())
        gains[name] = round(LOUDNESS - loudness(path), 2)
        write(path, (mix * 10 ** (gains[name] / 20)).numpy())
        told.write_text(
            json.dumps(gains, indent=1) + "\n", encoding="utf-8", newline="\n"
        )
    return mix * 10 ** (gains[name] / 20), loudness(path)


def taken_apart(
    model: torch.nn.Module, mix: torch.Tensor, device: torch.device, network: str
) -> dict[str, torch.Tensor]:
    if network == APP:
        found = by_production(model, mix.to(device))
        return {name: found[theirs].cpu() for name, theirs in OF_THE_APP.items()}
    return dict(
        zip(STEMS, lowest_to_the_band(model.separate(mix), VOICELESS), strict=False)
    )


def off_the_mix_db(stems: list[np.ndarray], mix: np.ndarray) -> float:
    return round(
        float(
            10
            * np.log10(np.square(mix - sum(stems)).sum() / np.square(mix).sum() + 1e-12)
        ),
        1,
    )


def written_and_read(
    folder: Path, stems: dict[str, torch.Tensor], mix: torch.Tensor
) -> dict:
    hashes = {
        name: write(folder / f"{name}.flac", wave.numpy())
        for name, wave in stems.items()
    }
    heard = [
        sf.read(folder / f"{name}.flac", dtype="float64", always_2d=True)[0].T
        for name in stems
    ]
    peak = max(float(np.abs(wave).max()) for wave in heard)
    off = off_the_mix_db(heard, mix.double().numpy())
    if off > MOST_OFF_DB or peak >= 0.99999:  # noqa: PLR2004
        raise SystemExit(
            f"{folder}: the stems miss the song by {off} dB and reach {peak:.3f}"
        )
    return {"off_the_mix_db": off, "peak": round(peak, 3), "sha256": hashes}


def device_for(threads: int | None, gib: float) -> torch.device:
    run_idle()
    if threads:
        if (free := free_commit_gb()) < LEAST_COMMIT_GB:
            raise SystemExit(
                f"nothing taken apart: {free:.1f} GB of promised memory are free,"
                f" {LEAST_COMMIT_GB:g} are asked"
            )
        torch.set_num_threads(threads)
        return torch.device("cpu")
    ready, free = waited_for(beside(gib), 600)
    if not ready:
        raise SystemExit(f"nothing taken apart: {free:.1f} GiB of the card are free")
    keep_to(gib)
    return torch.device("cuda")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Songs taken apart by networks for a listening page: every song at"
            f" {LOUDNESS:g} LUFS, with one gain for the mix and all stems of all"
            " networks. Writes mixes/<song>.flac, stems/<network>/<song>/<stem>.flac,"
            " gains.json and told.jsonl, and reads every file again: the stems of a"
            " network add up to the song. For listening only, nothing of it is learned"
            " from. Our networks give five stems and are computed with the exact last"
            " level; the model of the app gives lead, others and instrumental, and"
            " needs the environment of the lab."
        )
    )
    parser.add_argument(
        "songs",
        type=Path,
        help="a list of songs, each with the files of its mix and their SHA-256",
    )
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--network",
        nargs="+",
        required=True,
        metavar="NAME=WEIGHTS",
        help=f"names and kept weights of ours, or {APP} for the model of the app",
    )
    parser.add_argument("--only", nargs="+", metavar="SONG")
    parser.add_argument("--root", type=Path, default=DATA)
    parser.add_argument(
        "--gib", type=float, default=3.0, help="the most it takes of the card"
    )
    parser.add_argument(
        "--processor", type=int, metavar="THREADS", help="leave the card alone"
    )
    args = parser.parse_args(argv)
    songs = [
        song
        for song in json.loads(args.songs.read_text(encoding="utf-8"))["songs"]
        if not args.only or song["song"] in args.only
    ]
    device = device_for(args.processor, args.gib)
    args.out.mkdir(parents=True, exist_ok=True)
    for given in args.network:
        network, _, path = given.partition("=")
        if (network == APP) == bool(path):
            parser.error(f"{given}: weights belong to every network but {APP}")
        weights = Path(path) if path else PRODUCTION / "model.safetensors"
        model = (
            load_model(weights, device, exact_last=True)
            if path
            else load_production(device)
        )
        for song in songs:
            begun = time.monotonic()
            mix, loud = as_loud_as_all(song["song"], mix_of(song, args.root), args.out)
            if abs(loud - LOUDNESS) > OFF_LUFS:
                raise SystemExit(f"{song['song']}: the mix stands at {loud} LUFS")
            row = {
                "network": network,
                "song": song["song"],
                "weights": weights.as_posix(),
                "weights_sha256": hash_of(weights),
                "lufs": loud,
                "seconds_long": round(mix.shape[1] / RATE, 1),
            }
            row |= written_and_read(
                args.out / "stems" / network / song["song"],
                taken_apart(model, mix, device, network),
                mix,
            )
            row["took"] = round(time.monotonic() - begun, 1)
            with (args.out / "told.jsonl").open(
                "a", encoding="utf-8", newline="\n"
            ) as file:
                file.write(json.dumps(row) + "\n")
            say(
                time.strftime("%H:%M:%S"),
                *(
                    f"{key} {value}"
                    for key, value in row.items()
                    if "sha256" not in key and key != "weights"
                ),
                flush=True,
            )
        del model


if __name__ == "__main__":
    main()
