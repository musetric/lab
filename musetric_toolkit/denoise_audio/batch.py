# ruff: noqa: PLC0415
from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import numpy as np

from musetric_toolkit.denoise_audio.audio_io import (
    decoded,
    diagnostic,
    digest,
    environment,
    pcm_hash,
    save_layer,
)
from musetric_toolkit.denoise_audio.main_cli import select_device
from musetric_toolkit.denoise_audio.parameters import DEFAULTS, SCALE

RECORDING, CLEANED, TAKEN, RECORD = "as-it-was", "cleaned", "taken", "cut.json"
METHODS = ("steady", "fixed_lines", "floor", "hum50")
STOP = "stop"


@dataclass(frozen=True)
class Shelf:
    root: Path
    places: dict[str, dict]

    def find(self, key: str, expected: str | None) -> tuple[Path, str]:
        place = self.places.get(key)
        if place is None:
            raise ValueError(f"No path for {key}, name it in the list or in --files")
        path = self.root / place["path"]
        found = digest(path)
        for known in (expected, place.get("sha256")):
            if known is not None and known != found:
                raise ValueError(f"{path} is another version of {key}")
        return path, found


def read_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def names_a_folder(key: str) -> bool:
    parts = PurePosixPath(key).parts
    return (
        bool(parts)
        and "/".join(parts) == key
        and not {".", "..", STOP} & set(parts)
        and not set(key) & set('\\:*?"<>|')
    )


def shelf_of(root: Path, rows: list[dict], files: Path | None) -> Shelf:
    named = [row["id"] for row in rows]
    if twice := [key for key, count in Counter(named).items() if count > 1]:
        raise ValueError(f"The list names {', '.join(twice)} more than once")
    if odd := [key for key in named if not names_a_folder(key)]:
        raise ValueError(f"These ids cannot name a folder {odd}")
    known = {row["id"]: row for row in (read_rows(files) if files else [])}
    return Shelf(root, known | {row["id"]: row for row in rows if "path" in row})


def code_of_the_cut() -> dict[str, str]:
    home = Path(__file__).resolve().parent
    return {
        path.relative_to(home).with_suffix("").as_posix(): digest(path)
        for path in sorted(home.rglob("*.py"))
        if not path.name.startswith(("test_", "__init__"))
    }


def donors_of(
    rule: dict, shelf: Shelf, rate: int
) -> tuple[dict, tuple[np.ndarray, ...], list[str]]:
    given = rule.get("borrowed_rests")
    if given is None:
        return rule, (), []
    waves, hashes, windows = [], [], []
    for entry in given if isinstance(given, list) else [given]:
        window = dict(entry)
        path, found = shelf.find(window.pop("track"), window.pop("sha256", None))
        waves.append(decoded(path, rate)[0])
        hashes.append(found)
        windows.append(window)
    lent = windows if isinstance(given, list) else windows[0]
    return rule | {"borrowed_rests": lent}, tuple(waves), hashes


def steps_off(folder: Path) -> int:
    recording, cleaned, taken = (
        np.rint(decoded(folder / f"{name}.flac")[0] * SCALE).astype(np.int64)
        for name in (RECORDING, CLEANED, TAKEN)
    )
    return int(np.abs(cleaned + taken - recording).max())


def level_db(audio: np.ndarray) -> float:
    return round(float(10 * np.log10(np.square(audio).mean() + 1e-30)), 1)


def asked_of(row: dict) -> tuple[str, dict, str | None]:
    method = row.get("method", "steady")
    if method not in METHODS:
        raise ValueError(f"The list takes the methods {', '.join(METHODS)}")
    rule = {
        name: value
        for name, value in row["noise_settings"].items()
        if value is not None
    }
    return method, rule, rule.get("profile", DEFAULTS[method].get("profile"))


def cut_before(home: Path, row: dict, found: str) -> bool:
    if not home.exists():
        return False
    told = json.loads((home / RECORD).read_text(encoding="utf-8"))
    method, _, profile = asked_of(row)
    if (
        told["recording_sha256"],
        told["method"],
        told["noise_settings"],
        told["parameters"].get("profile"),
    ) != (found, method, row["noise_settings"], profile):
        raise ValueError(f"{home} holds a cut with other settings, move it away")
    return True


def cut_row(row: dict, shelf: Shelf, home: Path, code: dict[str, str]) -> dict | None:
    from musetric_toolkit.denoise_audio.inference import Inputs, denoise

    begun = time.monotonic()
    path, found = shelf.find(row["id"], row.get("noise_target_sha256"))
    if cut_before(home, row, found):
        return None
    method, rule, _ = asked_of(row)
    audio, rate = decoded(path)
    rule, donors, hashes = donors_of(rule, shelf, rate)
    made = denoise(audio, rate, method, parameters=rule, inputs=Inputs(donors=donors))
    near = home.with_name(f"{home.name}.part")
    shutil.rmtree(near, ignore_errors=True)
    near.mkdir(parents=True)
    layers = {RECORDING: audio, CLEANED: made.remainder, TAKEN: made.estimate}
    files = {
        name: save_layer(near / f"{name}.flac", wave, rate, True)
        for name, wave in layers.items()
    }
    if off := steps_off(near):
        raise ValueError(f"The layers miss the recording by {off} steps of 24 bits")
    told = dict(
        id=row["id"],
        file=path.as_posix(),
        recording_sha256=found,
        method=method,
        noise_settings=row["noise_settings"],
        parameters=made.details["parameters"],
        donor_sha256=hashes,
        seconds=round(len(audio) / rate, 2),
        rate=rate,
        recording_db=level_db(audio),
        taken_db=level_db(made.estimate),
        steps_off=off,
        flac_sha256={name: file["sha256"] for name, file in files.items()},
        pcm_s32le_sha256={name: pcm_hash(wave) for name, wave in layers.items()},
        took_s=round(time.monotonic() - begun, 1),
        device=made.details["device"],
        environment=environment(),
        code_sha256=code,
        told=made.details["analysis"],
    )
    (near / RECORD).write_text(
        json.dumps(diagnostic(told), allow_nan=False, indent=1) + "\n",
        encoding="utf-8",
    )
    near.rename(home)
    return told


def cut_list(rows: list[dict], shelf: Shelf, output: Path) -> int:
    from musetric_toolkit.denoise_audio import tensors

    output.mkdir(parents=True, exist_ok=True)
    code, failed = code_of_the_cut(), 0
    for row in rows:
        if (output / STOP).exists():
            logging.info("Stopped before %s", row["id"])
            break
        try:
            told = cut_row(row, shelf, output / row["id"], code)
        except Exception as fault:
            logging.error("%s failed: %s: %s", row["id"], type(fault).__name__, fault)
            failed += 1
            continue
        if told is None:
            logging.info("%s was cut before", row["id"])
            continue
        logging.info(
            "%s cut in %s s, recording %s dB, taken %s dB",
            row["id"],
            told["took_s"],
            told["recording_db"],
            told["taken_db"],
        )
        if tensors.DEVICE.type == "cuda":
            tensors.torch.cuda.empty_cache()
    return failed


def main_cli(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Cut the noise out of every recording of a list, one folder each. "
            "A run started again goes on where it ended, "
            f"and a file named {STOP} in the output ends it before the next recording."
        )
    )
    parser.add_argument(
        "list",
        type=Path,
        help="JSON Lines, a row for a recording: id, noise_settings, path",
    )
    parser.add_argument("output", type=Path, help="Directory of the finished folders")
    parser.add_argument(
        "--root", type=Path, default=Path(), help="Directory the paths begin from"
    )
    parser.add_argument(
        "--files",
        type=Path,
        help="JSON Lines with id, path and sha256 for rows and donors without a path",
    )
    parser.add_argument("--only", nargs="+", metavar="ID", help="Cut only these rows")
    parser.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default=os.environ.get("MUSETRIC_DENOISE_DEVICE", "cpu"),
    )
    parser.add_argument(
        "--log-level", choices=["debug", "info", "warn", "error"], default="info"
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=args.log_level.upper())
    listed = read_rows(args.list)
    try:
        shelf = shelf_of(args.root, listed, args.files)
    except ValueError as fault:
        parser.error(str(fault))
    rows = [row for row in listed if row.get("noise_settings") is not None]
    if args.only:
        if unknown := set(args.only) - {row["id"] for row in rows}:
            parser.error(f"No noise_settings in the list for {sorted(unknown)}")
        rows = [row for row in rows if row["id"] in args.only]
    logging.info("%s recordings to cut", len(rows))
    select_device(parser, args.device)
    if failed := cut_list(rows, shelf, args.output):
        logging.error("%s recordings failed", failed)
        sys.exit(1)


if __name__ == "__main__":
    main_cli()
