# ruff: noqa: PLR2004
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio

from musetric_toolkit.stem_sources.clean.bank import DATA, of_the_page
from musetric_toolkit.stem_sources.clean.beside import give_way
from musetric_toolkit.stem_sources.clean.networks import OldNetwork, loaded
from musetric_toolkit.stem_sources.locations import STEM_PROJECT
from musetric_toolkit.stem_sources.output import emit
from musetric_toolkit.stem_training.cleaner import OUTPUTS, Cleaner
from musetric_toolkit.stem_training.song_unet import RATE
from musetric_toolkit.stem_training.voice_levels import CREATE_NO_WINDOW, FFMPEG

ROOT = STEM_PROJECT
if __name__ == "__main__":
    give_way()
QUEUE, ORDER = (DATA / "queue", ROOT / "rounds" / "queue" / "queue.json")
OUT = DATA / "first-training" / "cleaner"
FULL_24 = 2**23
LOWEST_FREE_GB = 50
AHEAD = 2
LOW_HERTZ, MOST_DB = ((100, 120), -40.0)
VOICES = (
    "vocal",
    "single",
    "voice",
    "lead",
    "choir",
    "together",
    "taken",
    "known vocal",
    "known voice",
    "known r",
)
VOICED_GROUPS = (
    "One voice alone",
    "Raps and screams",
    "A choir",
    "Choirs",
    "Talk box and vocoder",
)


def named(src: str) -> str:
    return f"layers/{src.rsplit('.', 1)[0]}"


def waiting_first(queue: dict, page: dict, made: dict) -> list[dict]:
    about = {item.get("from") or item["id"]: item for item in page["items"]}
    placed = [
        (name, group["title"]) for group in queue["groups"] for name in group["items"]
    ]
    placed += [(name, "") for name in about if name not in {name for name, _ in placed}]
    rows, seen = ([], set())
    for name, title in placed:
        item = about.get(name)
        if not item:
            continue
        kinds = {part["file"]: part["kind"] for part in item.get("parts", ())}
        for track in made[item["id"]]["tracks"]:
            if track["src"] in seen:
                continue
            seen.add(track["src"])
            voice = (
                kinds[track["key"]].startswith(VOICES)
                if track["key"] in kinds
                else title in VOICED_GROUPS
                or (bool(kinds) and track["key"] != "instrumental")
            )
            rows.append(
                {
                    "item": name,
                    "src": track["src"],
                    "file": str(of_the_page(track["src"])),
                    "voice": voice,
                    "seconds": track["duration"],
                }
            )
    return rows


def of_the_page_in(folder: Path) -> list[dict]:
    def load(path):
        return json.loads(path.read_text(encoding="utf-8"))

    order = folder / "queue.json"
    return waiting_first(
        load(order if order.exists() else ORDER),
        load(folder / "listen-meta.json"),
        load(folder / "clips" / "manifest.json")["items"],
    )


def of_a_list(path: Path) -> list[dict]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    return [
        (
            {"voice": True, **row}
            if isinstance(row, dict)
            else {
                "src": re.sub("^\\w:", "", str(row).replace("\\", "/")).lstrip("/"),
                "file": row,
                "voice": True,
            }
        )
        for row in rows
    ]


def with_patience(model: Cleaner | OldNetwork, wave: torch.Tensor) -> torch.Tensor:
    for wait in (0, 2, 10, 30, 60, 120, 240):
        time.sleep(wait)
        try:
            return model.taken_out(wave, batch=1 if wait else 2)
        except (torch.OutOfMemoryError, torch.AcceleratorError) as error:
            if "out of memory" not in str(error).lower():
                raise
            emit(
                f"the card is full, again in a while ({torch.cuda.mem_get_info()[0] / 2 ** 30:.1f} GiB free)",  # noqa: E501
                flush=True,
            )
        torch.cuda.empty_cache()
    raise SystemExit("the card stays full")


def taken_apart(
    model: Cleaner | OldNetwork, audio: np.ndarray, rate: int, device: torch.device
) -> np.ndarray:
    wave = torch.from_numpy(audio.T.copy()).to(device)
    sides, length = wave.shape
    if sides > 2:
        raise ValueError(f"{sides} channels")
    inside = wave if rate == RATE else torchaudio.functional.resample(wave, rate, RATE)
    found = with_patience(model, inside.expand(2, -1))[0]
    found = found.mean(1, keepdim=True) if sides == 1 else found
    if rate != RATE:
        found = torchaudio.functional.resample(found, RATE, rate)
        found = torch.nn.functional.pad(found, (0, max(0, length - found.shape[-1])))[
            ..., :length
        ]
    return found.cpu().numpy()


def over_the_low(wave: torch.Tensor) -> torch.Tensor:
    hertz = torch.fft.rfftfreq(wave.shape[1], 1 / RATE, device=wave.device)
    return torch.fft.irfft(
        torch.fft.rfft(wave)
        * ((hertz - LOW_HERTZ[0]) / (LOW_HERTZ[1] - LOW_HERTZ[0])).clamp(0, 1),
        n=wave.shape[1],
    )


def heard_in_the_singing(audio: np.ndarray, noise: np.ndarray, rate: int) -> float:
    size = rate // 50
    voice, noise = (
        torch.from_numpy(wave)[:, : len(audio) // size * size]
        for wave in (audio.T.copy(), noise.copy())
    )
    power = voice.square().mean(0).unfold(0, size, size).mean(1)
    loud = power[power >= power.max() / 1000].mean().clamp(min=1e-14)
    quiet = power[power > loud * 1e-10].quantile(0.1)
    sings = power > (10 * quiet).clamp(loud / 100, loud / 10)
    under = over_the_low(noise).square().mean(0).unfold(0, size, size).mean(1)
    return (
        float(10 * torch.log10(under[sings].mean() / loud + 1e-14))
        if sings.any()
        else -140.0
    )


def write_flac(path: Path, layer: np.ndarray, rate: int) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial.flac")
    whole = (
        np.clip(
            np.round(layer.T.astype(np.float64) * FULL_24), -FULL_24, FULL_24 - 1
        ).astype("<i4")
        << 8
    ).tobytes()
    subprocess.run(  # noqa: S603
        [
            FFMPEG,
            "-nostdin",
            "-v",
            "error",
            "-y",
            "-f",
            "s32le",
            "-ar",
            str(rate),
            "-ac",
            str(len(layer)),
            "-i",
            "-",
            "-threads",
            "1",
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
        input=whole,
        check=True,
        creationflags=CREATE_NO_WINDOW,
    )
    os.replace(partial, path)
    return path.stat().st_size


def swap_in(path: Path, table: dict) -> None:
    partial = path.with_suffix(".partial.json")
    partial.write_text(
        json.dumps(table, indent=1, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    for _ in range(50):
        try:
            os.replace(partial, path)
            return
        except PermissionError:
            time.sleep(0.1)
    raise SystemExit(f"{path} is held by another program")


def network_name(weights: Path) -> str:
    return f"{weights.parent.name}/{weights.stem} {hashlib.sha256(weights.read_bytes()).hexdigest()[:12]}"  # noqa: E501


def main() -> None:  # noqa: C901, PLR0915
    parser = argparse.ArgumentParser(
        description=(
            "Write what a cleaner takes out of every track, its "
            "reverb and its noise, as files of 24 bits as long as "
            "the track, and layers.json, which lists them. Tracks "
            "that layers.json already holds for the same weights "
            "are passed over."
        )
    )
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument(
        "--list",
        type=Path,
        help=(
            "JSON list of files or of {src, file, voice}; without "
            "it every track of the listening page, those that wait "
            "for the listener first"
        ),
    )
    parser.add_argument(
        "--page", type=Path, default=QUEUE, help="folder of the listening page"
    )
    parser.add_argument(
        "--items",
        nargs="*",
        default=(),
        help="items of the page whose tracks go before all others",
    )
    parser.add_argument("--only", choices=OUTPUTS, help="write this layer alone")
    parser.add_argument("--name", help="what layers.json calls the network")
    parser.add_argument(
        "--limits",
        type=float,
        nargs=2,
        default=(0.0, 0.0),
        help=(
            "of the old network: the share of a cell under which "
            "its reverb and its noise count as nothing"
        ),
    )
    parser.add_argument(
        "--over-floor",
        type=float,
        help=(
            "of the old network: dB over its own quietest moments "
            "that its noise may have where a voice sounds"
        ),
    )
    parser.add_argument(
        "--pauses",
        type=float,
        help=(
            "of the old network: dB over the quietest level of "
            "every band of the hearing up to which a moment counts "
            "as a true pause, in which all is noise"
        ),
    )
    parser.add_argument(
        "--out", type=Path, default=OUT, help="folder of layers.json and layers/"
    )
    parser.add_argument("--first", type=int, help="write that many tracks at most")
    parser.add_argument(
        "--again-before",
        type=datetime.fromisoformat,
        help="write the tracks anew whose layers were written before this local time",
    )
    parser.add_argument(
        "--rest",
        type=float,
        default=0.0,
        help="rest after every track, as a multiple of the time it took on the card",
    )
    parser.add_argument(
        "--voices-only", action="store_true", help="leave out bands and instruments"
    )
    parser.add_argument(
        "--count",
        action="store_true",
        help="only tell how many tracks and hours there are",
    )
    parser.add_argument(
        "--memory", type=float, default=3.0, help="GiB of the graphics card at most"
    )
    parser.add_argument("--writers", type=int, default=3)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    rows = of_a_list(args.list) if args.list else of_the_page_in(args.page)
    rows = sorted(
        rows,
        key=lambda row: (
            args.items.index(row["item"])
            if row.get("item") in args.items
            else len(args.items)
        ),
    )
    rows = [row for row in rows if row["voice"] or not args.voices_only]
    if args.count:
        for voice in (True, False):
            of = [row for row in rows if row["voice"] is voice]
            emit(
                "voices" if voice else "bands and instruments",
                len(of),
                "tracks,",
                round(sum(row.get("seconds", 0) for row in of) / 3600, 2),
                "hours",
            )
        return
    device = torch.device("cpu" if args.cpu else "cuda")
    if device.type == "cuda":
        if "RTX 5070 Ti" not in torch.cuda.get_device_name():
            raise SystemExit(f"the wrong card: {torch.cuda.get_device_name()}")
        torch.cuda.set_per_process_memory_fraction(
            min(1.0, args.memory * 2**30 / torch.cuda.mem_get_info()[1])
        )
    model, names = (
        loaded(args.weights, device, tuple(args.limits), args.over_floor, args.pauses),
        (args.only,) if args.only else OUTPUTS,
    )
    table = {
        "format": 1,
        "network": args.name or network_name(args.weights),
        "tracks": {},
    }
    index = args.out / "layers.json"
    if (
        index.exists()
        and (earlier := json.loads(index.read_text(encoding="utf-8")))["network"]
        == table["network"]
    ):
        table["tracks"] = earlier["tracks"]

    def old(row):
        return (
            args.again_before
            and (args.out / named(row["src"]) / f"{names[0]}.flac").stat().st_mtime
            < args.again_before.timestamp()
        )

    rows = [row for row in rows if row["src"] not in table["tracks"] or old(row)][
        : args.first
    ]
    began, size, seconds, saved = (time.monotonic(), 0, 0.0, time.monotonic())
    args.out.mkdir(parents=True, exist_ok=True)

    def finish(row: dict, kept: list[str], writes: list, long: float) -> None:
        nonlocal size, seconds, saved
        size += sum(write.result() for write in writes)
        seconds += long
        table["tracks"][row["src"]] = {
            name: {"src": f"{named(row['src'])}/{name}.flac"} for name in kept
        }
        if time.monotonic() - saved > 20:
            swap_in(index, table)
            saved = time.monotonic()
            emit(
                f"{len(table['tracks'])} tracks, {seconds / 3600:.2f} h of sound, {size / 1000000000.0:.2f} GB, {(time.monotonic() - began) / 60:.1f} min",  # noqa: E501
                flush=True,
            )

    with (
        ThreadPoolExecutor(AHEAD) as readers,
        ThreadPoolExecutor(args.writers) as writers,
    ):
        coming, going, left = ([], [], iter(rows))
        while True:
            while len(coming) < AHEAD and (row := next(left, None)):
                coming.append(
                    (
                        row,
                        readers.submit(
                            sf.read, row["file"], dtype="float32", always_2d=True
                        ),
                    )
                )
            if not coming:
                break
            row, sound = coming.pop(0)
            audio, rate = sound.result()
            if shutil.disk_usage(args.out).free / 1000000000.0 < LOWEST_FREE_GB:
                raise SystemExit(f"less than {LOWEST_FREE_GB} GB are free")
            started = time.monotonic()
            found = taken_apart(model, audio, rate, device)
            time.sleep(args.rest * (time.monotonic() - started))
            kept = [name for name in names if row["voice"] or name == "noise"]
            if (
                row["voice"]
                and "noise" in kept
                and (
                    (
                        heard := heard_in_the_singing(
                            audio, found[OUTPUTS.index("noise")], rate
                        )
                    )
                    > MOST_DB
                )
            ):
                kept.remove("noise")
                emit(
                    f"no noise for {row['src']}: {heard:.0f} dB under the voice while it sings",  # noqa: E501
                    flush=True,
                )
            writes = [
                writers.submit(
                    write_flac,
                    args.out / named(row["src"]) / f"{name}.flac",
                    found[OUTPUTS.index(name)],
                    rate,
                )
                for name in kept
            ]
            going.append((row, kept, writes, len(audio) / rate))
            while going and (
                len(going) > 2 * args.writers
                or all(write.done() for write in going[0][2])
            ):
                finish(*going.pop(0))
        for one in going:
            finish(*one)
    swap_in(index, table)
    emit(
        f"done: {len(table['tracks'])} tracks, {seconds / 3600:.2f} h of sound, {size / 1000000000.0:.2f} GB, {(time.monotonic() - began) / 60:.1f} min"  # noqa: E501
    )


if __name__ == "__main__":
    main()
