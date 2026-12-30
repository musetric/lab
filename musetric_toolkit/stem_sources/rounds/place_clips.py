from __future__ import annotations

import argparse
import json
import re
import subprocess
import time
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from musetric_toolkit.stem_sources.locations import STEM_PROJECT
from musetric_toolkit.stem_sources.output import emit
from musetric_toolkit.stem_training.separate import DATA, load_model
from musetric_toolkit.stem_training.song_unet import RATE
from musetric_toolkit.stem_training.voice_levels import (
    CREATE_NO_WINDOW,
    FFMPEG,
    may_compute,
    read,
    run_idle,
)

ROOT = STEM_PROJECT
LOUDNESS, PEAK = (-23.0, 10 ** (-1.5 / 20))


def write(path: Path, wave: np.ndarray) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial.flac")
    subprocess.run(  # noqa: S603
        [
            FFMPEG,
            "-nostdin",
            "-v",
            "error",
            "-y",
            "-f",
            "f32le",
            "-ar",
            str(RATE),
            "-ac",
            "2",
            "-i",
            "-",
            "-c:a",
            "flac",
            "-sample_fmt",
            "s32",
            "-bits_per_raw_sample",
            "24",
            "-fflags",
            "+bitexact",
            "-flags:a",
            "+bitexact",
            str(partial),
        ],
        input=np.ascontiguousarray(wave.T, dtype="<f4").tobytes(),
        check=True,
        creationflags=CREATE_NO_WINDOW,
    )
    partial.replace(path)
    return sha256(path.read_bytes()).hexdigest()


def loudness(path: Path) -> float:
    told = subprocess.run(  # noqa: S603
        [
            FFMPEG,
            "-nostdin",
            "-hide_banner",
            "-i",
            str(path),
            "-af",
            "ebur128=framelog=quiet",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        check=True,
        creationflags=CREATE_NO_WINDOW,
    )
    return float(re.findall(b"I:\\s+(-?[\\d.]+) LUFS", told.stderr)[-1])


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "For every chosen place write the whole mix as FLAC "
            "with its SHA-256, and a clip of it beside what the "
            "weights took for a voice there, both at one gain."
        )
    )
    parser.add_argument("places", type=Path, help="what choose_places.py wrote")
    parser.add_argument("out", type=Path, help="the round's data folder")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--processor", type=int, metavar="THREADS")
    parser.add_argument("--until", default="")
    args = parser.parse_args()
    device = torch.device("cpu" if args.processor else "cuda")
    torch.set_num_threads(args.processor or 2)
    if not args.processor:
        torch.cuda.set_per_process_memory_fraction(0.25)
        if why := may_compute(args.until, 4.5):
            raise SystemExit(f"nothing computed: {why}")
    model = load_model(args.weights, device)
    page = json.loads(args.places.read_text(encoding="utf-8"))["page"]
    told_path = args.out / "work" / "clips.json"
    told = (
        json.loads(told_path.read_text(encoding="utf-8")) if told_path.exists() else {}
    )
    songs: dict[str, list[dict]] = {}
    for place in page:
        if (
            told.get(place["id"], {}).get("name") != place["name"]
            or told[place["id"]]["clip"] != place["clip"]
        ):
            songs.setdefault(place["path"], []).append(place)
    for path, places in songs.items():
        if not args.processor and (why := may_compute(args.until, 0)):
            raise SystemExit(f"stopped: {why}")
        mix = read(DATA / path)
        with torch.inference_mode():
            voices = model.separate(mix.to(device))[:4].sum(0).cpu().numpy()
        mix = mix.numpy()
        scale = min(1.0, 0.99 / float(np.abs(mix).max()))
        whole = args.out / "mixes" / f"{places[0]['name']}.flac"
        whole_hash = write(whole, mix * scale)
        for place in places:
            start, end = (round(second * RATE) for second in place["clip"])
            song, heard = (mix[:, start:end], voices[:, start:end])
            folder = args.out / "clips" / place["id"]
            write(folder / "song.flac", song * scale)
            gain = 10 ** ((LOUDNESS - loudness(folder / "song.flac")) / 20) * scale
            gain = min(
                gain,
                PEAK / float(np.abs(song).max()),
                PEAK / max(1e-09, float(np.abs(heard).max())),
            )
            told[place["id"]] = {
                "name": place["name"],
                "clip": place["clip"],
                "start_sample": start,
                "samples": end - start,
                "gain_db": round(20 * np.log10(gain), 2),
                "mix": whole.relative_to(args.out).as_posix(),
                "mix_sha256": whole_hash,
                "mix_gain_db": round(20 * np.log10(scale), 2),
                "song_sha256": write(folder / "song.flac", song * gain),
                "heard_sha256": write(folder / "heard.flac", heard * gain),
                "heard_db": round(
                    float(10 * np.log10((heard**2).mean() / (song**2).mean() + 1e-12)),
                    1,
                ),
            }
            told_path.write_text(json.dumps(told, indent=1) + "\n", encoding="utf-8")
        emit(
            time.strftime("%H:%M:%S"),
            places[0]["name"],
            ", ".join(
                f"{place['id']} {told[place['id']]['gain_db']:+.1f} dB"
                for place in places
            ),
            flush=True,
        )
    emit("all done", flush=True)


if __name__ == "__main__":
    run_idle()
    main()
