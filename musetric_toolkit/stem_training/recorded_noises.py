# ruff: noqa: PLR2004
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import soundfile as sf

from musetric_toolkit.stem_training.examples import FULL, read_file
from musetric_toolkit.stem_training.manifest import (
    CATALOG,
    WORKSPACE,
    from_workspace,
    say,
    told_by,
    write_rows,
)
from musetric_toolkit.stem_training.noises import end_to_end

if TYPE_CHECKING:
    import torch

LISTED = CATALOG / "recorded_noises.json"
RATE = 44100
STEADY_LEAST_S, STEADY_MOST_S = (3.0, 30.0)
WITHOUT_PEOPLE = "no sign"
PURE_LEAST_S = 1.0


def steady_place(row: dict) -> list[float] | None:
    start, end = max(
        ([a, b] for a, b, _ in row["steady"]),
        key=lambda place: place[1] - place[0],
        default=(0, 0),
    )
    return (
        [start, round(min(end, start + STEADY_MOST_S), 2)]
        if end - start >= STEADY_LEAST_S
        else None
    )


def taken(rows: list[dict]) -> list[dict]:
    kept = []
    for row in rows:
        if row["voice_like"] or row["people"] != WITHOUT_PEOPLE:
            continue
        place = [0.0, row["seconds"]] if row["kind"] == "single" else steady_place(row)
        if place:
            kept.append(
                {
                    "sort": "single" if row["kind"] == "single" else "steady",
                    **{
                        name: row[name]
                        for name in ("half", "kind", "thing", "recorder", "file")
                    },
                    "place": place,
                    "author": row["author"],
                    "licence": row["licence"],
                }
            )
    return kept


def path_of(row: dict) -> Path:
    return from_workspace(row["file"])


def at_rate(wave: np.ndarray, rate: int) -> np.ndarray:
    if rate == RATE:
        return wave
    size, new = (wave.shape[1], round(wave.shape[1] * RATE / rate))
    spectrum = np.fft.rfft(wave)[:, : new // 2 + 1]
    return (
        np.fft.irfft(
            np.pad(spectrum, ((0, 0), (0, new // 2 + 1 - spectrum.shape[1]))), new
        )
        * new
        / size
    )


def read_noise(row: dict) -> np.ndarray:
    path = path_of(row)
    if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
        raise SystemExit(f"{row['file']} is not the file that was pinned")
    with sf.SoundFile(path) as file:
        file.seek(int(row["place"][0] * file.samplerate))
        wave, rate = (
            file.read(
                int((row["place"][1] - row["place"][0]) * file.samplerate),
                dtype="float64",
                always_2d=True,
            ).T,
            file.samplerate,
        )
    wave = at_rate(wave, rate)
    return (wave if len(wave) == 2 else np.repeat(wave[:1], 2, 0)).astype(np.float32)


def recorded_noises(half: str) -> list[dict]:
    return [
        row
        for row in told_by(LISTED, "recorded_noises.py pins the noises of the lessons")
        if row["half"] == half
    ]


def pure_noises(
    rows: list[dict], root: Path, decoded: Path | None
) -> dict[str, list[tuple[str, torch.Tensor]]]:
    recordings, single = ({}, [])
    for row in rows:
        if row["half"] != "learning":
            raise SystemExit(
                f"{row['song']} {row['track']}: not of the half that is learned from"
            )
        wave = (
            read_file(root, row, decoded=decoded)[
                :, round(row["from"] * RATE) : round(row["to"] * RATE)
            ].float()
            / FULL
        )
        wave, name = (
            wave.expand(2, -1).clone(),
            f"{row['song']} {row['track']} {row['kind']}",
        )
        if row["steady"]:
            recordings.setdefault(name, []).append(wave)
        else:
            single.append((name, wave))
    joined = {name: end_to_end(pieces) for name, pieces in recordings.items()}
    return {
        "steady": [
            (name, wave)
            for name, wave in joined.items()
            if wave.shape[1] >= PURE_LEAST_S * RATE
        ],
        "single": single,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Pin the recorded noises that may be laid over a song: those in which "
            "nothing sounds like a person or a voice, of the steady ones the longest "
            f"even place of {STEADY_LEAST_S:.0f} to {STEADY_MOST_S:.0f} s, of the "
            "single sounds the whole file. Of the half for testing nothing is ever "
            "learned."
        )
    )
    parser.add_argument("noises", type=Path, help="the measured candidates")
    args = parser.parse_args(argv)
    rows = taken(json.loads(args.noises.read_text(encoding="utf-8")))
    for row in rows:
        path = Path(row["file"])
        path = path if path.is_absolute() else WORKSPACE / "assets" / path
        row["file"] = path.relative_to(WORKSPACE).as_posix()
        row["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    write_rows(LISTED, rows)
    for half in ("learning", "testing"):
        mine = [row for row in rows if row["half"] == half]
        steady = [row["place"] for row in mine if row["sort"] == "steady"]
        say(
            half,
            dict(Counter(f"{row['sort']}: {row['kind']}" for row in mine)),
            round(sum(end - start for start, end in steady)),
            "s of steady noise",
        )


if __name__ == "__main__":
    main()
