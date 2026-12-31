# ruff: noqa: S603, PLC0415
from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

EVERY_VOICE = Path("tools") / "sources" / "recordings.json"
PAUSES = Path("eyes") / "pauses"


def pieces_of(task: tuple[str, dict]) -> tuple[list[dict], list[dict]]:
    from musetric_toolkit.stem_sources.eyes import pause_pieces

    folder, voice = task
    named = {key: voice[key] for key in ("song", "track", "file", "loud_db")}
    frames = Path(folder) / "frames" / f"{voice['song']}.{voice['track']}.npz"
    rows = pause_pieces.of_track(frames)
    return (
        [
            {
                **{key: row[key] for key in ("pause", "from", "to", "in")},
                **named,
            }
            for row in rows
        ],
        [row["told"] for row in rows],
    )


def write_pieces(folder: Path, jobs: int) -> int:
    voices = [
        json.loads(line)
        for line in (folder / "pauses.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    pieces, told = ([], [])
    with ProcessPoolExecutor(jobs) as pool:
        for rows, values in pool.map(
            pieces_of, [(str(folder), voice) for voice in voices]
        ):
            pieces += rows
            told += values
    if not pieces:
        raise ValueError(f"{folder}: no pause in any voice")
    names = list(told[0])
    if any(list(row) != names for row in told):
        raise ValueError("The pieces of the pauses are told by different numbers")
    with (folder / "pieces.jsonl").open("w", encoding="utf-8", newline="\n") as file:
        file.writelines(json.dumps(piece) + "\n" for piece in pieces)
    np.savez(
        folder / "told.npz",
        names=np.array(names),
        told=np.array([list(row.values()) for row in told], np.float32),
    )
    return len(pieces)


def map_pauses(project: Path, jobs: int) -> Path:
    voices = project / EVERY_VOICE
    if not voices.is_file():
        raise ValueError(f"{project} is not a project: no {EVERY_VOICE.as_posix()}")
    folder = project / "audio" / PAUSES
    environment = {
        **os.environ,
        "MUSETRIC_STEM_PROJECT": str(project),
        "MUSETRIC_STEM_AUDIO": str(project / "audio"),
    }

    def run(module: str, *options: str) -> None:
        subprocess.run(
            [
                sys.executable,
                "-m",
                f"musetric_toolkit.stem_sources.eyes.{module}",
                *options,
            ],
            env=environment,
            check=True,
        )

    run("pauses", str(voices), "--jobs", str(jobs))
    logging.info("Pieces of the pauses: %d", write_pieces(folder, jobs))
    run("pause_kinds")
    return folder / "map.jsonl"


def main_cli(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Find the pauses of every voice of a project and name what stands in "
            "them, after the pauses that the dataset names. The headphone filter "
            "learns from this map."
        )
    )
    parser.add_argument(
        "project", type=Path, help="the folder that the project command wrote"
    )
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument(
        "--log-level", default="info", choices=["debug", "info", "warn", "error"]
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=args.log_level.upper(), format="%(message)s")
    logging.info("%s", map_pauses(args.project.resolve(strict=True), args.jobs))


if __name__ == "__main__":
    main_cli()
