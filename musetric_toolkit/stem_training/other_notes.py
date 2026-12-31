from __future__ import annotations

import argparse
import itertools
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from musetric_toolkit.stem_training.examples import OTHER_VOICES, read_pinned, seconds
from musetric_toolkit.stem_training.manifest import say
from musetric_toolkit.stem_training.separate import DATA, SONGS
from musetric_toolkit.stem_training.song_unet import RATE
from musetric_toolkit.stem_training.tuning import STEP_S, Line, line_of
from musetric_toolkit.stem_training.voice_levels import run_idle

FRAME, LOUD_PART, PAUSE_FRAMES = RATE // 10, 1e-3, 5
PASSAGE_S = (2.0, 8.0)
SAME_NOTE, DOUBLE, LEAST_BOTH_S, LEAST_SUNG = 50, 0.5, 1.0, 0.5


def sounding(wave: np.ndarray) -> np.ndarray:
    loud = (
        np.square(wave[: len(wave) // FRAME * FRAME]).mean(1).reshape(-1, FRAME).mean(1)
    )
    there = loud > LOUD_PART * loud.max(initial=1e-12)
    edges = np.flatnonzero(
        np.diff(np.concatenate(([0], (~there).astype(np.int8), [0])))
    ).reshape(-1, 2)
    for begin, end in edges:
        if begin > 0 and end < len(there) and end - begin <= PAUSE_FRAMES:
            there[begin:end] = True
    return there


def passages(
    both: np.ndarray, skipped: list[tuple[float, float]]
) -> list[tuple[int, int]]:
    both, second = both.copy(), RATE / FRAME
    for start, end in skipped:
        both[int(start * second) : int(np.ceil(end * second))] = False
    edges = np.flatnonzero(
        np.diff(np.concatenate(([0], both.astype(np.int8), [0])))
    ).reshape(-1, 2)
    least, most = (round(length * second) for length in PASSAGE_S)
    found = []
    for begin, end in edges:
        parts = max(1, int(np.ceil((end - begin) / most)))
        cuts = np.linspace(begin, end, parts + 1).round().astype(int)
        found += [
            (int(a), int(b)) for a, b in itertools.pairwise(cuts) if b - a >= least
        ]
    return found


def within(line: Line, times: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    at = np.clip(np.searchsorted(line.at, times), 0, len(line.at) - 1)
    near = np.abs(line.at[at] - times) < 2 * STEP_S
    return line.hertz[at], line.voiced[at] & near


def shared_notes(
    lead: Line, second: Line, begin: float, end: float
) -> tuple[float, float, float]:
    times = np.arange(begin, end, STEP_S)
    (one, one_sung), (other, other_sung) = within(lead, times), within(second, times)
    both, sung = one_sung & other_sung, float(one_sung.mean())
    if not both.any():
        return 0.0, 0.0, sung
    apart = 1200 * np.log2(one[both] / other[both])
    return (
        float((np.abs((apart + 600) % 1200 - 600) <= SAME_NOTE).mean()),
        float(both.sum() * STEP_S),
        sung,
    )


def listed(song: dict) -> dict:
    run_idle()
    waves = {
        name: read_pinned(DATA, song["stems"][name])[0]
        for name in ("dry_lead", *OTHER_VOICES)
        if name in song["stems"]
    }
    length = min(len(wave) for wave in waves.values())
    waves = {name: wave[:length] for name, wave in waves.items()}
    skipped = [(seconds(start), seconds(end)) for start, end in song.get("skip", ())]
    there, lines, rows = {name: sounding(wave) for name, wave in waves.items()}, {}, {}
    for name in OTHER_VOICES:
        if name not in waves:
            continue
        for begin, end in passages(there["dry_lead"] & there[name], skipped):
            for who in ("dry_lead", name):
                if who not in lines:
                    lines[who] = line_of(waves[who].mean(1))
            here = slice(begin * FRAME, end * FRAME)
            same, both, sung = shared_notes(
                lines["dry_lead"], lines[name], begin * FRAME / RATE, end * FRAME / RATE
            )
            over = 10 * np.log10(
                np.square(waves[name][here]).sum()
                / np.square(waves["dry_lead"][here]).sum()
            )
            rows.setdefault(name, []).append(
                {
                    "at": [
                        round(begin * FRAME / RATE, 1),
                        round(end * FRAME / RATE, 1),
                    ],
                    "over_db": round(float(over), 1),
                    "same": round(same, 2),
                    "both_s": round(both, 1),
                    "lead_sings": round(sung, 2),
                    "other_notes": (
                        both >= LEAST_BOTH_S and same <= DOUBLE and sung >= LEAST_SUNG
                    ),
                }
            )
    return {
        "of": {name: song["stems"][name]["sha256"] for name in waves},
        "passages": rows,
    }


def written(done: dict[str, dict]) -> str:
    return (
        "{\n"
        + ",\n".join(
            f"{json.dumps(name)}: {json.dumps(told)}" for name, told in done.items()
        )
        + "\n}\n"
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "List the passages of the learned songs in which the lead and a second"
            " voice sound together, with how much louder the second is and how many of"
            " their notes are the same; those with other notes, in which the lead sings"
            " for half of the time or more, are the ones where a second voice may be"
            " raised over it."
        )
    )
    parser.add_argument(
        "--songs",
        type=lambda told: told.split(","),
        help=(
            "names of songs.json, by commas; all with a lead and second voices if"
            " left out"
        ),
    )
    parser.add_argument("--pin", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args(argv)
    songs = [
        song
        for song in json.loads(SONGS.read_text(encoding="utf-8"))
        if "dry_lead" in song["stems"] and set(OTHER_VOICES) & song["stems"].keys()
    ]
    songs = [song for song in songs if not args.songs or song["song"] in args.songs]
    done, begun = {}, time.monotonic()
    with ProcessPoolExecutor(args.jobs) as pool:
        for song, told in zip(songs, pool.map(listed, songs), strict=False):
            done[song["song"]] = told
            rows = [row for part in told["passages"].values() for row in part]
            say(
                song["song"],
                len(rows),
                "passages,",
                sum(row["other_notes"] for row in rows),
                "with other notes,",
                round(time.monotonic() - begun),
                "s",
                flush=True,
            )
    args.pin.write_text(written(done), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
