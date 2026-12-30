# ruff: noqa: PLR2004
from __future__ import annotations

import argparse
import ctypes
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from musetric_toolkit.stem_sources.locations import FFMPEG
from musetric_toolkit.stem_training.card import free_gib
from musetric_toolkit.stem_training.manifest import say
from musetric_toolkit.stem_training.separate import DATA, load_model
from musetric_toolkit.stem_training.song_unet import RATE

HALF = RATE // 2
BUSY = DATA / "first-training" / "CARD-BUSY.txt"
IDLE = 64
CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def run_idle() -> None:
    if sys.platform != "win32":
        return
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    kernel.SetPriorityClass.argtypes = (ctypes.c_void_p, ctypes.c_uint32)
    if not kernel.SetPriorityClass(kernel.GetCurrentProcess(), IDLE):
        raise ctypes.WinError(ctypes.get_last_error())


def read(path: Path) -> torch.Tensor:
    told = subprocess.run(  # noqa: S603
        [
            FFMPEG,
            "-nostdin",
            "-v",
            "error",
            "-i",
            str(path),
            "-map",
            "0:a:0",
            "-ac",
            "2",
            "-ar",
            str(RATE),
            "-f",
            "f32le",
            "-",
        ],
        capture_output=True,
        check=True,
        creationflags=CREATE_NO_WINDOW,
    )
    return torch.from_numpy(
        np.frombuffer(told.stdout, dtype="<f4").reshape(-1, 2).T.copy()
    )


def by_half_second(waves: torch.Tensor) -> torch.Tensor:
    return (
        waves[..., : waves.shape[-1] // HALF * HALF]
        .unflatten(-1, (-1, HALF))
        .square()
        .mean((-1, -3))
    )


def decibels(power: torch.Tensor) -> list:
    return [round(float(level), 1) for level in 10 * torch.log10(power + 1e-09)]


def told_of(model, mix: torch.Tensor, whole: torch.Tensor) -> dict:
    with torch.inference_mode():
        power = by_half_second(model.separate(mix)).cpu() / whole
    return {"voices": decibels(power[:4].sum(0)), "stems_mean": decibels(power.mean(1))}


def may_compute(until: str, need: float) -> str | None:
    if until and time.strftime("%H:%M") >= until:
        return "the hour has come"
    if BUSY.exists():
        return f"{BUSY.name} is there"
    return None if free_gib() >= need else "too little memory is free"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Separate whole tracks with several weights and "
            "write, for every half second, how loud the four "
            "voice stems together are, in dB against the mean "
            "power of the track. One line of JSON a track, with "
            "the level of the track itself. Tracks already in the "
            "file are passed over."
        )
    )
    parser.add_argument(
        "tracks",
        type=Path,
        help="JSON list of {name, path}, paths from the data folder",
    )
    parser.add_argument("out", type=Path)
    parser.add_argument("--weights", type=Path, nargs="+", required=True)
    parser.add_argument(
        "--processor", type=int, metavar="THREADS", help="compute on the processor"
    )
    parser.add_argument(
        "--minutes", type=float, default=5, help="on the card: stop after this long"
    )
    parser.add_argument(
        "--until", default="", help="on the card: stop at this time of day, HH:MM"
    )
    parser.add_argument("--first", type=int, help="only this many tracks")
    args = parser.parse_args(argv)
    torch.set_num_threads(args.processor or 2)
    device = torch.device("cpu" if args.processor else "cuda")
    done = (
        {
            json.loads(line)["name"]
            for line in args.out.read_text(encoding="utf-8").splitlines()
        }
        if args.out.exists()
        else set()
    )
    wanted = [
        track
        for track in json.loads(args.tracks.read_text(encoding="utf-8"))
        if track["name"] not in done and (DATA / track["path"]).exists()
    ][: args.first]
    begun = time.monotonic()
    if not args.processor:
        torch.cuda.set_per_process_memory_fraction(0.25)
        if why := may_compute(args.until, 4.5):
            raise SystemExit(f"nothing computed: {why}")
    models = {path.stem: load_model(path, device) for path in args.weights}
    with ThreadPoolExecutor(1) as ahead, args.out.open("a", encoding="utf-8") as out:
        mixes = [ahead.submit(read, DATA / wanted[0]["path"])] if wanted else []
        for index, track in enumerate(wanted):
            if index + 1 < len(wanted):
                mixes.append(ahead.submit(read, DATA / wanted[index + 1]["path"]))
            if not args.processor and (
                time.monotonic() - begun > 60 * args.minutes
                or (
                    BUSY.exists()
                    or (args.until and time.strftime("%H:%M") >= args.until)
                )
            ):
                say(
                    f"stopped after {index} tracks, {len(wanted) - index} left",
                    flush=True,
                )
                break
            try:
                mix = mixes[index].result()
            except subprocess.CalledProcessError as error:
                say(
                    track["name"],
                    "cannot be read:",
                    error.stderr.decode("utf-8", "replace")[-120:].strip(),
                    flush=True,
                )
                continue
            mixes[index] = None
            song = by_half_second(mix[None])[0]
            whole = song.mean() + 1e-12
            row = {
                "name": track["name"],
                "path": track["path"],
                "seconds": round(mix.shape[1] / RATE, 2),
                "song": decibels(song / whole),
            }
            on_device = mix.to(device)
            row["found"] = {
                name: told_of(model, on_device, whole) for name, model in models.items()
            }
            out.write(json.dumps(row) + "\n")
            out.flush()
            loud = {
                name: sum(level > -18 for level in found["voices"]) / 2
                for name, found in row["found"].items()
            }
            say(
                f"{time.strftime('%H:%M:%S')} {track['name']} {row['seconds']:.0f} s, seconds above -18 dB: {', '.join(f'{seconds:g}' for seconds in loud.values())}",  # noqa: E501
                flush=True,
            )
        else:
            say("all done", flush=True)


if __name__ == "__main__":
    run_idle()
    main()
