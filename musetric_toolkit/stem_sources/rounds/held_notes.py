from __future__ import annotations

import argparse
import ctypes
import json
import os
import re
import subprocess
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from musetric_toolkit.stem_sources.output import emit
from musetric_toolkit.stem_training.tuning import RATE, notes_held

os.environ |= {
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
}
LIKE_A_SINGER_CENTS, A_LITTLE_CENTS, SAME_KEY_AT_LEAST = (7.5, 3, 3)
LOWEST_HERTZ, LEAD_IN_S = (100, 3)
PIECE_S, LEVEL_STEP, GAP_S, GAP_DB, QUIET_DB, SILENT = (14, 441, 0.6, 40, 30, 0.0001)
WORKERS, IDLE, NO_WINDOW, TO_START_GIB, TO_GO_ON_GIB, LOOK_S = (
    4,
    64,
    134217728,
    12,
    10,
    15,
)
REACH, TURNS_LEFT, ALIKE = (0.1, 2, 0.5)
SOUND = re.compile("\\.(wav|flac|mp3|ogg|aiff?|m4a|opus)$", re.I)


def run_idle() -> None:
    kernel = ctypes.WinDLL("kernel32")
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    kernel.SetPriorityClass.argtypes = (ctypes.c_void_p, ctypes.c_uint32)
    if not kernel.SetPriorityClass(kernel.GetCurrentProcess(), IDLE):
        raise ctypes.WinError()


def free_gib() -> float:
    whole = (ctypes.c_uint64 * 8)(64)
    if not ctypes.WinDLL("kernel32").GlobalMemoryStatusEx(whole):
        raise ctypes.WinError()
    return min(whole[2], whole[4]) / 2**30


def wait_for_room(least_gib: float, pause: Path | None) -> None:
    while free_gib() < least_gib or (pause and pause.exists()):
        time.sleep(LOOK_S)


def returning(notes: list[dict[str, float]]) -> tuple[float, int] | None:
    keys = defaultdict(list)
    for note in notes:
        cents = 1200 * np.log2(note["hertz"] / 440)
        keys[round(cents / 100)].append(cents)
    apart = [
        abs(cents - np.median(same))
        for same in keys.values()
        if len(same) >= SAME_KEY_AT_LEAST
        for cents in same
    ]
    return (float(np.median(apart)), len(apart)) if apart else None


def summed(notes: list[dict[str, float]]) -> dict[str, float]:
    held = sum(note["seconds"] for note in notes)
    if not held:
        return {"held_s": 0.0, "moving_s": 0.0, "middle": 0.0}
    order = sorted(notes, key=lambda note: note["strays"])
    middle = order[
        int(np.searchsorted(np.cumsum([note["seconds"] for note in order]), held / 2))
    ]["strays"]
    return {
        "held_s": held,
        "moving_s": sum(
            note["seconds"] for note in notes if note["strays"] >= LIKE_A_SINGER_CENTS
        ),
        "middle": middle,
    }


def straying(
    notes: list[dict[str, float]], from_hertz: float = LOWEST_HERTZ
) -> dict[str, float]:
    heard = [note for note in notes if note["hertz"] >= from_hertz]

    def between(least, most):
        return sum(note["seconds"] for note in heard if least <= note["strays"] < most)

    return {
        "held_s": between(0, np.inf),
        "a_little_s": between(A_LITTLE_CENTS, LIKE_A_SINGER_CENTS),
        "like_a_singer_s": between(LIKE_A_SINGER_CENTS, np.inf),
    }


def passage(
    row: dict, length: float, from_hertz: float = LOWEST_HERTZ
) -> tuple[float, dict[str, float]]:
    last = max(0.0, row["seconds"] - length)
    begins = sorted(
        {
            0.0,
            *(
                min(max(0.0, note["at"] - LEAD_IN_S), last)
                for note in row["notes"]
                if note["hertz"] >= from_hertz and note["strays"] >= A_LITTLE_CENTS
            ),
        }
    )
    told = [
        (
            begin,
            straying(
                [
                    note
                    for note in row["notes"]
                    if begin <= note["at"]
                    and note["at"] + note["seconds"] <= begin + length
                ],
                from_hertz,
            ),
        )
        for begin in begins
    ]
    return max(told, key=lambda one: one[1]["a_little_s"] + one[1]["like_a_singer_s"])


def exact_hertz(wave: np.ndarray, hertz: float) -> float:
    period, turns = (RATE / hertz, 2)
    while period * (turns + TURNS_LEFT) < len(wave) / 2:
        shifts = np.arange(
            int(period * (turns - REACH)) - 1, int(period * (turns + REACH)) + 3
        )
        head = wave[: len(wave) - shifts[-1]]
        moved = [wave[shift : shift + len(head)] for shift in shifts]
        alike = np.array(
            [
                head @ later / np.sqrt(head @ head * (later @ later) + 1e-20)
                for later in moved
            ]
        )
        top = int(np.argmax(alike))
        if alike[top] < ALIKE or not 0 < top < len(shifts) - 1:
            break
        before, peak, after = alike[top - 1 : top + 2]
        period = (
            shifts[top] + (before - after) / (2 * (before - 2 * peak + after))
        ) / turns
        turns *= 2
    return float(RATE / period)


def notes_of(piece: np.ndarray, begin: float) -> list[dict[str, float]]:
    power = np.sqrt(np.mean(np.square(piece)))
    if len(piece) < 2 * RATE or power < SILENT:
        return []
    found = notes_held(np.tile(piece / power * 0.1, (2, 1)))
    return [
        {
            **note,
            "at": note["at"] + begin,
            "hertz": exact_hertz(
                piece[
                    int(note["at"] * RATE) : int((note["at"] + note["seconds"]) * RATE)
                ],
                note["hertz"],
            ),
        }
        for note in found
    ]


def look(path: Path, ffmpeg: str, pause: Path | None = None) -> dict:
    stream = subprocess.Popen(  # noqa: S603
        [
            ffmpeg,
            "-nostdin",
            "-v",
            "error",
            "-i",
            str(path),
            "-map",
            "0:a:0",
            "-ac",
            "1",
            "-ar",
            str(RATE),
            "-f",
            "f32le",
            "-",
        ],
        stdout=subprocess.PIPE,
        creationflags=NO_WINDOW,
    )
    levels, pieces, length = ([np.zeros(0)], [], 0)
    while block := stream.stdout.read(PIECE_S * RATE * 4):
        wait_for_room(TO_GO_ON_GIB, pause)
        piece = np.frombuffer(block[: len(block) // 4 * 4], dtype="<f4").astype(
            np.float64
        )
        levels.append(
            np.sqrt(
                np.mean(
                    np.square(
                        piece[: len(piece) // LEVEL_STEP * LEVEL_STEP].reshape(
                            -1, LEVEL_STEP
                        )
                    ),
                    1,
                )
            )
        )
        pieces.append(
            (
                20 * np.log10(np.sqrt(np.mean(np.square(piece))) + 1e-09),
                notes_of(piece, length / RATE),
            )
        )
        length += len(piece)
    if stream.wait() or not length:
        raise ValueError(f"ffmpeg cannot read {path}")
    level = 20 * np.log10(
        np.convolve(np.concatenate(levels), np.ones(50) / 50, "same") + 1e-09
    )
    loud = np.percentile(level, 95)
    edges = (
        np.flatnonzero(
            np.diff(np.concatenate(([0], (level < loud - GAP_DB).astype(np.int8), [0])))
        ).reshape(-1, 2)
        * LEVEL_STEP
        / RATE
    )
    notes = [
        note for power, found in pieces if power >= loud - QUIET_DB for note in found
    ]
    return {
        "seconds": round(length / RATE, 1),
        "gaps": [
            [round(begin, 1), round(end, 1)]
            for begin, end in edges
            if end - begin >= GAP_S
        ],
        "notes": [
            {what: round(value, 2) for what, value in note.items()} for note in notes
        ],
    }


def line(row: dict) -> str:
    told, high, back = (
        summed(row["notes"]),
        straying(row["notes"]),
        returning(row["notes"]),
    )
    same = (
        f"same key within {back[0]:4.1f} c, {back[1]:3} times"
        if back
        else "no key comes back      "
    )
    return f"{row['seconds']:6.0f} s, held {told['held_s']:5.0f} s, moving {told['moving_s']:5.0f} s, {told['moving_s'] / max(told['held_s'], 1e-09):4.0%}, middle {told['middle']:5.1f} c, from {LOWEST_HERTZ} Hz up {high['a_little_s']:4.0f} + {high['like_a_singer_s']:4.0f} s, {same} | {row['file']}"  # noqa: E501


def main() -> None:
    asked = argparse.ArgumentParser(
        description=(
            "Says how long the held notes of whole files are, how "
            "much of that time strays from its pitch as a singer "
            "does (7.5 cents and more), and how near the same key "
            "comes back: within half a cent only from a machine."
        )
    )
    asked.add_argument(
        "paths",
        nargs="+",
        help="files or folders under --data, or @list, a file with one path a line",
    )
    asked.add_argument("--data", type=Path, required=True)
    asked.add_argument("--ffmpeg", required=True)
    asked.add_argument(
        "--out",
        type=Path,
        required=True,
        help="JSON lines, one a file; files that stand there are not measured again",
    )
    asked.add_argument(
        "--pause", type=Path, help="the work rests while this file exists"
    )
    given = asked.parse_args()
    known = (
        {
            json.loads(row)["file"]
            for row in given.out.read_text(encoding="utf-8").splitlines()
        }
        if given.out.exists()
        else set()
    )
    paths = [
        path
        for one in given.paths
        for path in (
            Path(one[1:]).read_text(encoding="utf-8").splitlines()
            if one.startswith("@")
            else [one]
        )
    ]
    found = [
        file
        for path in paths
        for file in (
            [given.data / path]
            if (given.data / path).is_file()
            else sorted((given.data / path).rglob("*"))
        )
    ]
    names = [
        name
        for name in dict.fromkeys(
            file.relative_to(given.data).as_posix()
            for file in found
            if file.is_file()
            and SOUND.search(file.name)
            and (not file.name.startswith("._"))
        )
        if name not in known
    ]
    run_idle()
    wait_for_room(TO_START_GIB, given.pause)
    with (
        ProcessPoolExecutor(WORKERS, initializer=run_idle) as pool,
        given.out.open("a", encoding="utf-8", newline="\n") as out,
    ):
        works = {
            pool.submit(look, given.data / name, given.ffmpeg, given.pause): name
            for name in names
        }
        for work in as_completed(works):
            try:
                row = {"file": works[work], **work.result()}
            except ValueError as problem:
                emit(problem, flush=True)
                continue
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()
            emit(line(row), flush=True)


if __name__ == "__main__":
    main()
