from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from torch.nn import functional

from musetric_toolkit.stem_training.examples import Examples, Recipe
from musetric_toolkit.stem_training.manifest import CATALOG, DATA, say
from musetric_toolkit.stem_training.shapes import built
from musetric_toolkit.stem_training.song_unet import RATE, STEMS, SongNetwork

SONGS = CATALOG / "songs.json"
PAGE_DB = -24.0
EXACT_LAST = (
    "compute the last level of the network in full precision, with the same weights"
)


def load_model(path: Path, device: torch.device, **shape) -> SongNetwork:
    state = torch.load(path, map_location=device, weights_only=True)
    model = built({**state["config"], **shape}).to(device)
    model.load_state_dict(state["weights"])
    return model.eval()


def keep_to(gib: float, threads: int = 3) -> None:
    torch.cuda.set_per_process_memory_fraction(
        gib / (torch.cuda.get_device_properties(0).total_memory / 2**30)
    )
    torch.set_num_threads(threads)


def learned_songs(weights: Path) -> dict[str, dict]:
    step = int(weights.stem.removeprefix("weights-"))
    starts = map(
        json.loads,
        (weights.parent / "starts.jsonl").read_text(encoding="utf-8").splitlines(),
    )
    return {
        song["song"]: song
        for start in starts
        if start["step"] < step
        for song in start["songs"]
    }


def read_audio(path: Path) -> torch.Tensor:
    audio, rate = sf.read(path, dtype="float32", always_2d=True)
    wave = torch.from_numpy(audio.T)
    if rate != RATE:
        from torchaudio.functional import resample  # noqa: PLC0415

        wave = resample(wave, rate, RATE)
    return wave[:2] if len(wave) > 1 else wave.repeat(2, 1)


def read_mix(path: Path) -> torch.Tensor:
    waves = [
        read_audio(part)
        for part in (sorted(path.glob("*.flac")) if path.is_dir() else [path])
    ]
    length = max(wave.shape[1] for wave in waves)
    return sum(functional.pad(wave, (0, length - wave.shape[1])) for wave in waves)


def ratio_db(wanted: torch.Tensor, found: torch.Tensor) -> float:
    return round(
        float(
            10 * torch.log10(wanted.square().sum() / (wanted - found).square().sum())
        ),
        1,
    )


def nearness(wanted: torch.Tensor, found: torch.Tensor) -> dict:
    mixture, rows = (wanted.sum(0), {})
    for index, name in enumerate(STEMS):
        if wanted[index].abs().max() > 0:
            rows[name] = {
                "db": ratio_db(wanted[index], found[index]),
                "mixture_db": ratio_db(wanted[index], mixture),
            }
        else:
            leak = found[index].square().sum() / mixture.square().sum()
            rows[name] = {
                "silent_leak_db": round(float(10 * torch.log10(leak + 1e-12)), 1)
            }
    return rows


def write_stems(folder: Path, stems: torch.Tensor) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    stems = stems * 10 ** (PAGE_DB / 20) / stems.sum(0).square().mean().sqrt()
    for name, wave in zip(STEMS, stems.cpu().numpy(), strict=False):
        sf.write(
            folder / f"{name}.flac", np.clip(wave.T, -1, 1), RATE, subtype="PCM_24"
        )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Separate whole songs with the weights of a run. For "
            "a song of songs.json, print beside every stem how "
            "near it is to the true one, in dB, and how near the "
            "untouched mixture is."
        )
    )
    parser.add_argument("weights", type=Path)
    parser.add_argument(
        "songs",
        nargs="+",
        help=(
            "names of songs.json, or name=path of an audio file, "
            "or of a folder whose FLAC files are summed"
        ),
    )
    parser.add_argument(
        "--out",
        type=Path,
        help=f"Output folder. Apply the same gain to all stems so their "
        f"sum has {PAGE_DB:.0f} dB RMS. Omit this option to skip writing.",
    )
    parser.add_argument("--exact-last", action="store_true", help=EXACT_LAST)
    args = parser.parse_args(argv)
    device = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.5)
    model = load_model(
        args.weights, device, **{"exact_last": True} if args.exact_last else {}
    )
    listed = {
        song["song"]: song for song in json.loads(SONGS.read_text(encoding="utf-8"))
    }
    for wanted in args.songs:
        name, _, path = wanted.partition("=")
        if Path(name).name != name or name in ("", ".", "..") or "\\" in name:
            raise ValueError("Use a single file name as the output identifier")
        if path:
            found = model.separate(read_mix(Path(path)).to(device))
        else:
            truth = Examples([listed[name]], DATA, Recipe(), device).plain(0).stems
            found = model.separate(truth.sum(0))
            say(json.dumps({"song": name, **nearness(truth, found)}))
        if args.out:
            write_stems(args.out / name, found)


if __name__ == "__main__":
    main()
