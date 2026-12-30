# ruff: noqa: PLR2004
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torchaudio

from musetric_toolkit.stem_sources.clean.bank import BANK, LEARNING, LISTED, written
from musetric_toolkit.stem_sources.clean.beside import give_way
from musetric_toolkit.stem_sources.clean.networks import true_pauses
from musetric_toolkit.stem_sources.locations import STEM_PROJECT
from musetric_toolkit.stem_sources.output import emit
from musetric_toolkit.stem_sources.rounds.noise_in_voices import RATE as LISTENING_RATE
from musetric_toolkit.stem_sources.rounds.single_sounds import single_sounds
from musetric_toolkit.stem_training.song_unet import RATE

ROOT = STEM_PROJECT
if __name__ == "__main__":
    give_way()
HEARD_HERTZ = (100, 16000)
HISS_DB, CLICK_DB = (-45.0, -34.0)
MOMENT, OVER_FLOOR_DB, LEAST_MOMENTS = (RATE // 50, 9.0, 11)
QUIETEST, SILENT_DB, UNDER_THE_VOICE_DB = (2, -100.0, -20.0)


def between(wave: np.ndarray) -> np.ndarray:
    spectrum, hertz = (np.fft.rfft(wave), np.fft.rfftfreq(len(wave), 1 / RATE))
    return np.fft.irfft(
        spectrum * ((hertz >= HEARD_HERTZ[0]) & (hertz < HEARD_HERTZ[1])), len(wave)
    ).astype(np.float32)


def steady_hiss(wave: np.ndarray) -> dict:
    heard, given = (between(wave), torch.from_numpy(wave).expand(2, -1))
    level = (
        np.square(heard[: len(heard) // MOMENT * MOMENT]).reshape(-1, MOMENT).mean(1)
    )
    told = 10 * np.log10(level / level[level >= level.max() * 0.001].mean() + 1e-14)
    living = told > SILENT_DB
    quietest = float(np.percentile(told[living], QUIETEST))
    if quietest <= HISS_DB:
        return {"at_most_db": round(quietest, 1), "heard": False}
    still = (
        true_pauses(given, torch.zeros_like(given), MOMENT, OVER_FLOOR_DB)[0].numpy()[
            : len(told)
        ]
        > 0.5
    )
    paused = told[: len(still)][still & living[: len(still)]]
    if len(paused) < LEAST_MOMENTS or np.median(paused) > UNDER_THE_VOICE_DB:
        return {"at_most_db": round(quietest, 1), "heard": None}
    return {
        "at_most_db": round(float(min(quietest, np.median(paused))), 1),
        "heard": True,
    }


def clicks(wave: np.ndarray) -> list[dict]:
    heard = torchaudio.functional.resample(
        torch.from_numpy(wave), RATE, LISTENING_RATE
    ).numpy()
    found = single_sounds(heard, np.zeros_like(heard))
    return [
        {key: sound[key] for key in ("from", "to", "db", "band")}
        for sound in (found or {"sounds": ()})["sounds"]
        if not sound["mouth"] and (not sound["edge"]) and (sound["db"] > CLICK_DB)
    ]


def faults_of(row: dict) -> dict:
    wave = np.load(BANK / f"{row['name']}.npy").mean(0).astype(np.float32) / 32767
    return {"hiss": steady_hiss(wave), "clicks": clicks(wave)}


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Look for a steady hiss and for clicks in the voices of "
            "the collections that the cleaner learns from, by the "
            "finder of true pauses and the measure for single "
            "sounds of our own songs, and leave out what fails."
        )
    )
    parser.add_argument(
        "--out", type=Path, required=True, help="where the finds of every file go"
    )
    args = parser.parse_args()
    listed, found = (json.loads(LISTED.read_text(encoding="utf-8")), {})
    for row in listed["voices"]:
        row.pop("left_out", None)
        if row["half"] != LEARNING or row["source"] == "our leads":
            continue
        own = found[row["name"]] = {
            "source": row["source"],
            "singer": row["singer"],
            **faults_of(row),
        }
        why = [
            *([f"hiss {own['hiss']['at_most_db']} dB"] if own["hiss"]["heard"] else []),
            *([f"{len(own['clicks'])} clicks"] if own["clicks"] else []),
        ]
        if why:
            row["left_out"] = ", ".join(why)
    args.out.write_text(
        json.dumps(found, indent=1) + "\n", encoding="utf-8", newline="\n"
    )
    LISTED.write_text(written(listed), encoding="utf-8", newline="\n")
    for source in sorted({row["source"] for row in found.values()}):
        rows = [
            row
            for row in listed["voices"]
            if row["name"] in found and row["source"] == source
        ]
        emit(
            source,
            len(rows),
            "files,",
            sum("left_out" in row for row in rows),
            "left out;",
            round(sum(row["seconds"] for row in rows if "left_out" not in row) / 60, 1),
            "min stay of",
            len({row["singer"] for row in rows if "left_out" not in row}),
            "singers;",
            {
                word: sum(found[row["name"]]["hiss"]["heard"] is heard for row in rows)
                for word, heard in (
                    ("no hiss", False),
                    ("hiss", True),
                    ("no pause, so not known", None),
                )
            },
        )


if __name__ == "__main__":
    main()
