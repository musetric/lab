from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from musetric_toolkit.stem_sources.clean.bank import BANK, LEARNING, LISTED
from musetric_toolkit.stem_sources.clean.beside import give_way
from musetric_toolkit.stem_sources.clean.sounds import through
from musetric_toolkit.stem_sources.clean.stems_apart import Bank, loud_power
from musetric_toolkit.stem_sources.locations import STEM_PROJECT
from musetric_toolkit.stem_sources.output import emit
from musetric_toolkit.stem_training.examples import decibels
from musetric_toolkit.stem_training.song_unet import RATE

ROOT = STEM_PROJECT
if __name__ == "__main__":
    give_way()
VOICE_SECONDS, ROOM_SECONDS, REST_SECONDS, EDGE_SECONDS = (3.4, 6.0, 0.35, 0.03)
LOUD_DB, HIGHEST, ROOM_DB = (-18.0, 0.89, -8.0)
OF_THE_ROOMS = "opera"


def loudest_part(bank: Bank, name: str, seconds: float) -> torch.Tensor:
    wave, size = (bank.cut(name, 0, 10**9), int(seconds * RATE))
    if wave.shape[1] <= size:
        return wave
    power = wave.square().mean(0).cumsum(0)
    starts = torch.arange(0, wave.shape[1] - size, RATE // 10)
    middle = (power[starts + size] - power[starts]).argsort()[len(starts) * 7 // 10]
    return wave[:, int(starts[middle]) :][:, :size]


def as_heard(wave: torch.Tensor) -> torch.Tensor:
    wave, edge = (wave.expand(2, -1).clone(), int(EDGE_SECONDS * RATE))
    rise = torch.linspace(0, 1, edge)
    wave[:, :edge] *= rise
    wave[:, -edge:] *= rise.flip(0)
    gain = decibels(LOUD_DB) / float(loud_power(wave).sqrt())
    return wave * min(gain, HIGHEST / float(wave.abs().max()))


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "A tape for the listener's ear: one short piece of "
            "every singer of the collections that the cleaner "
            "learns from, and one voice in a room of every set of "
            "measured rooms, at one loudness, with a list of what "
            "sounds when."
        )
    )
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    listed = json.loads(LISTED.read_text(encoding="utf-8"))
    bank, singers, sets, parts = (
        Bank(listed, BANK, LEARNING, torch.device("cpu"), []),
        {},
        {},
        [],
    )
    for row in listed["voices"]:
        if (
            row["half"] == LEARNING
            and row["source"] != "our leads"
            and ("left_out" not in row)
        ):
            singers.setdefault((row["source"], row["singer"]), []).append(row)
    for row in listed["recorded rooms"]:
        if row["half"] == LEARNING:
            sets.setdefault(row["page"], []).append(row)
    for (source, singer), rows in sorted(singers.items()):
        row = max(rows, key=lambda row: row["seconds"])
        parts.append(
            (
                {
                    "what": f"{source}, {singer.removeprefix(source).strip()}",
                    "file": row["file"],
                },
                loudest_part(bank, row["name"], VOICE_SECONDS),
            )
        )
    sung = max(
        (
            row
            for (source, _), rows in singers.items()
            if source == OF_THE_ROOMS
            for row in rows
        ),
        key=lambda row: row["seconds"],
    )
    dry = loudest_part(bank, sung["name"], ROOM_SECONDS)
    parts.append(({"what": "the voice of the rooms, dry", "file": sung["file"]}, dry))
    for page, rows in sorted(sets.items()):
        row = sorted(rows, key=lambda row: row["rt_s"])[len(rows) // 2]
        voice = dry.expand(2, -1)
        parts.append(
            (
                {
                    "what": f"the same voice in a room: {row['place']}, {row['rt_s']} s",  # noqa: E501
                    "page": page,
                },
                voice + through(voice, bank.echo(row["name"])) * decibels(ROOM_DB),
            )
        )
    rows, waves, at = ([], [], 0.0)
    for told, wave in parts:
        wave = as_heard(wave)  # noqa: PLW2901
        rows.append({"at": f"{int(at) // 60}:{at % 60:04.1f}", **told})
        waves += [wave, torch.zeros(2, int(REST_SECONDS * RATE))]
        at += wave.shape[1] / RATE + REST_SECONDS
    args.folder.mkdir(parents=True, exist_ok=True)
    sf.write(
        args.folder / "tape.flac",
        np.concatenate([wave.numpy() for wave in waves], 1).T,
        RATE,
        subtype="PCM_24",
    )
    (args.folder / "tape.json").write_text(
        json.dumps(rows, indent=1, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    emit(len(rows), "pieces,", f"{int(at) // 60}:{int(at) % 60:02d}")


if __name__ == "__main__":
    main()
