# ruff: noqa: PLR2004
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from musetric_toolkit.stem_training.examples import read_pinned
from musetric_toolkit.stem_training.manifest import DATA, say
from musetric_toolkit.stem_training.reading import EVERY, read_ahead
from musetric_toolkit.stem_training.song_unet import RATE

VOICES = ("dry_lead", "voices", "double_harmony", "backing")
COARSER, HOP, WINDOW = (2, 110, 1024)
LOWEST, HIGHEST, SIZE, AT_ONCE = (70.0, 1000.0, 2048, 4096)
CLEAR, FIRST_OF, SOUNDS_DB = (0.8, 0.9, -40.0)
EVENED_S, NOTE_COSTS, SHORTEST_S, LONGEST_S = (0.18, 30000.0, 0.06, 4.0)
JOINED_S, LEAST_RUN_S = (0.02, 0.08)
MOST_CENTS, MOST_FASTER, PASSES = (200.0, 0.05, 2)
NEAR_CENTS, LEAST_CLEAR = (15.0, 0.5)
FRAME_S = HOP * COARSER / RATE


def coarse(mono: np.ndarray) -> np.ndarray:
    size = 2 ** int(np.ceil(np.log2(len(mono) + 1)))
    return (
        np.fft.irfft(
            np.fft.rfft(mono, size)[: size // COARSER // 2 + 1], size // COARSER
        )[: len(mono) // COARSER].astype(np.float32)
        / COARSER
    )


def pitch(mono: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    wave, rate = (coarse(mono), RATE / COARSER)
    least, most = (int(rate / HIGHEST), int(np.ceil(rate / LOWEST)))
    count, reach = (max(0, (len(wave) - WINDOW - most - 1) // HOP), WINDOW + most + 1)
    frames = np.lib.stride_tricks.sliding_window_view(wave, reach)[::HOP][:count]
    lags = np.arange(least - 1, most + 1)
    at, cents, clear, level = (np.zeros(count) for _ in range(4))
    for begin in range(0, count, AT_ONCE):
        some = frames[begin : begin + AT_ONCE]
        here = np.fft.rfft(some[:, :WINDOW], SIZE, axis=1)
        alike = np.fft.irfft(
            here.conj() * np.fft.rfft(some, SIZE, axis=1), SIZE, axis=1
        )[:, lags]
        summed = np.pad(
            np.cumsum(some.astype(np.float64) ** 2, axis=1), ((0, 0), (1, 0))
        )
        power = (
            summed[:, WINDOW : WINDOW + 1] + summed[:, lags + WINDOW] - summed[:, lags]
        )
        told = 2 * alike / (power + 1e-09)
        peaks = (
            (told[:, 1:-1] > told[:, :-2])
            & (told[:, 1:-1] >= told[:, 2:])
            & (told[:, 1:-1] > 0)
        )
        highest = np.where(peaks, told[:, 1:-1], 0).max(1)
        first = (peaks & (told[:, 1:-1] >= FIRST_OF * highest[:, None])).argmax(1) + 1
        rows = np.arange(len(some))
        left, middle, right = (told[rows, first + by] for by in (-1, 0, 1))
        bent = left - 2 * middle + right
        lag = lags[first] + np.where(
            bent < 0, (left - right) / (2 * np.minimum(bent, -1e-09)), 0
        )
        piece = slice(begin, begin + len(some))
        at[piece], cents[piece], clear[piece] = (
            (begin + rows) * HOP + (WINDOW + lag) / 2,
            1200 * np.log2(rate / np.maximum(lag, 1) / 55),
            highest,
        )
        level[piece] = 10 * np.log10(summed[:, WINDOW] / WINDOW + 1e-12)
    grid = np.arange(count) * HOP + WINDOW / 2 + least
    nearest = np.clip(np.searchsorted(at, grid), 0, max(count - 1, 0))
    return (
        cents[nearest],
        np.where(
            level[nearest] > level.max(initial=-120) + SOUNDS_DB, clear[nearest], -1.0
        ),
        grid * COARSER,
    )


def runs(there: np.ndarray, joined: int, least: int) -> list[tuple[int, int]]:
    edges = np.flatnonzero(
        np.diff(np.concatenate(([False], there, [False])).astype(int))
    )
    kept: list[list[int]] = []
    for begin, end in edges.reshape(-1, 2).tolist():
        if kept and begin - kept[-1][1] <= joined:
            kept[-1][1] = end
        else:
            kept.append([begin, end])
    return [(begin, end) for begin, end in kept if end - begin >= least]


def notes(cents: np.ndarray) -> list[tuple[int, int]]:
    count, half = (len(cents), round(EVENED_S / FRAME_S / 2))
    summed = np.concatenate(([0.0], np.cumsum(cents)))
    ends = np.arange(count)
    first, last = (np.maximum(ends - half, 0), np.minimum(ends + half + 1, count))
    even = (summed[last] - summed[first]) / (last - first)
    even = even - even.mean()
    one, two = (
        np.concatenate(([0.0], np.cumsum(values))) for values in (even, even**2)
    )
    least, most = (max(1, round(SHORTEST_S / FRAME_S)), round(LONGEST_S / FRAME_S))
    best, before = (np.full(count + 1, np.inf), np.zeros(count + 1, int))
    best[0] = 0.0
    for end in range(min(least, count), count + 1):
        begins = np.arange(max(0, end - most), max(end - least, 0) + 1)
        size = end - begins
        cost = (
            best[begins]
            + two[end]
            - two[begins]
            - (one[end] - one[begins]) ** 2 / size
            + NOTE_COSTS
        )
        chosen = int(cost.argmin())
        best[end], before[end] = (cost[chosen], begins[chosen])
    found, end = ([], count)
    while end > 0:
        found.append((int(before[end]), end))
        end = int(before[end])
    return found[::-1]


def held(cents: np.ndarray, clear: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    aims, sung = (np.full(len(cents), np.nan), np.zeros(len(cents), bool))
    for begin, end in runs(
        clear >= CLEAR, round(JOINED_S / FRAME_S), round(LEAST_RUN_S / FRAME_S)
    ):
        own = np.flatnonzero(clear[begin:end] >= CLEAR)
        line = np.interp(np.arange(end - begin), own, cents[begin:end][own])
        for first, last in notes(line):
            whole = line[first:last]
            close = np.abs(whole - np.sort(whole)[len(whole) // 2]) <= MOST_CENTS
            aims[begin + first : begin + last] = whole[close].mean()
        sung[begin:end] = clear[begin:end] >= CLEAR
    return (aims, sung)


def ahead_by(by: np.ndarray, at: np.ndarray, length: int) -> np.ndarray:
    count = (length - 1) // EVERY + 2
    faster = 2 ** (
        np.interp(np.arange(count) * EVERY, at, by, left=0.0, right=0.0) / 1200
    )
    spent = np.concatenate(([0.0], np.cumsum(2 / (faster[1:] + faster[:-1])))) * EVERY
    grid = np.arange(count) * EVERY
    return np.interp(grid, spent, grid) + np.maximum(grid - spent[-1], 0) - grid


def back_in_place(by: np.ndarray, sung: np.ndarray) -> np.ndarray:
    by, away, upto = (by.copy(), 0.0, 0)
    for begin, end in runs(~sung, 0, 1):
        away += float((2 ** (-by[upto:begin] / 1200) - 1).sum())
        faster = np.clip(away / (end - begin), -MOST_FASTER, MOST_FASTER)
        by[begin:end] = -1200 * np.log2(1 - faster)
        away, upto = (away - faster * (end - begin), end)
    return by


def near(cents: np.ndarray, clear: np.ndarray, aims: np.ndarray) -> float:
    told = (clear >= CLEAR) & np.isfinite(aims)
    return (
        float((np.abs(cents - aims)[told] <= NEAR_CENTS).mean()) if told.any() else 0.0
    )


def stilled(wave: np.ndarray) -> tuple[np.ndarray | None, dict]:
    mono = wave.mean(0)
    cents, clear, at = pitch(mono)
    aims, sung = held(cents, clear)
    told = {
        "clear": round(float(sung.sum() / max((clear >= 0).sum(), 1)), 3),
        "sung_s": round(float(sung.sum()) * FRAME_S, 1),
        "near_before": round(near(cents, clear, aims), 3),
    }
    if told["clear"] < LEAST_CLEAR:
        return (None, told)

    def even(values):
        return np.convolve(np.pad(values, 1, mode="edge"), (0.25, 0.5, 0.25), "valid")

    by = np.where(sung, np.clip(aims - cents, -MOST_CENTS, MOST_CENTS), 0.0)
    source = torch.from_numpy(mono[None].astype(np.float32))
    for turn in range(PASSES + 1):
        ahead = ahead_by(even(back_in_place(by, sung)), at, len(mono))
        now, plain, _ = pitch(read_ahead(source, ahead)[0].numpy())
        heard_at = at + np.interp(at, np.arange(len(ahead)) * EVERY, ahead)
        wanted = np.interp(heard_at, at, np.nan_to_num(aims, nan=-1000000.0))
        size = min(len(now), len(at))
        there = (plain[:size] >= CLEAR) & (wanted[:size] > 0)
        off = np.where(there, wanted[:size] - now[:size], 0.0)
        if turn == PASSES:
            break
        off = np.where(np.abs(off) < 100, off, 0.0)
        by = np.where(
            sung,
            np.clip(by + np.interp(at, heard_at[:size], off), -MOST_CENTS, MOST_CENTS),
            0.0,
        )
    told["near_after"] = (
        round(float((np.abs(off[there]) <= NEAR_CENTS).mean()), 3)
        if there.any()
        else 0.0
    )
    told["away_ms"] = round(float(np.abs(ahead).max()) / RATE * 1000, 1)
    return (ahead, told)


def made(job: dict) -> dict:
    ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1), 16384)
    torch.set_num_threads(1)
    wave = read_pinned(DATA, job["pinned"])[0].T
    ahead, told = stilled(wave)
    row = {"song": job["song"], "stem": job["stem"], **told}
    if ahead is None:
        return row
    row["files"] = {}
    for name, pinned in {job["stem"]: job["pinned"], **job["beside"]}.items():
        own = wave if name == job["stem"] else read_pinned(DATA, pinned)[0].T
        length = own.shape[1]
        count = (length - 1) // EVERY + 2
        its = (
            ahead[:count]
            if count <= len(ahead)
            else np.pad(ahead, (0, count - len(ahead)), mode="edge")
        )
        read = read_ahead(torch.from_numpy(np.ascontiguousarray(own)), its).numpy()
        path = Path(job["into"]) / f"{job['song']}-{name.replace(' ', '-')}.flac"
        sf.write(path, np.clip(read, -1, 32767 / 32768).T, RATE, subtype="PCM_16")
        row["files"][name] = {
            "of": pinned["sha256"],
            "file": path.relative_to(DATA).as_posix(),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
    return row


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Make, ahead of a training, a copy of every voice "
            "with one clear pitch in which each note stands on "
            "one height, by reading the recording faster and "
            "slower and nothing else, and list them. A recorded "
            "room of a lead is read along with it."
        )
    )
    parser.add_argument("songs", type=Path, help="the list of songs of the training")
    parser.add_argument(
        "table", type=Path, help="where the list for --still-copies goes"
    )
    parser.add_argument(
        "--into", type=Path, required=True, help="folder under the data for the files"
    )
    parser.add_argument(
        "--not-by",
        type=lambda told: set(told.split(",")),
        default=set(),
        help="singers whose voices get no copy, by commas: those of the test voices",
    )
    parser.add_argument("--only", type=lambda told: set(told.split(",")), default=set())
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args(argv)
    songs = [
        song
        for song in json.loads(args.songs.read_text(encoding="utf-8"))
        if (not args.only or song["song"] in args.only)
        and (not args.not_by & set(song["heard"]["voices"]))
    ]
    args.into.mkdir(parents=True, exist_ok=True)
    jobs = [
        {
            "song": song["song"],
            "stem": stem,
            "pinned": song["stems"][stem],
            "into": str(args.into.resolve()),
            "beside": (
                {f"room {i}": room for i, room in enumerate(song.get("rooms", ()))}
                if stem == "dry_lead"
                else {}
            ),
        }
        for song in songs
        for stem in VOICES
        if stem in song["stems"] and stem not in song.get("away", {})
    ]
    rows: dict[str, dict] = {}
    with ProcessPoolExecutor(args.workers) as pool:
        for row in pool.map(made, jobs):
            say(
                json.dumps(
                    {name: value for name, value in row.items() if name != "files"}
                ),
                flush=True,
            )
            rows.setdefault(row["song"], {})[row["stem"]] = {
                name: value
                for name, value in row.items()
                if name not in ("song", "stem")
            }
    args.table.write_text(json.dumps(rows, indent=1), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
