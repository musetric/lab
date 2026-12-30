from __future__ import annotations

import argparse
import itertools
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import musetric_toolkit.stem_sources.rounds.noise_in_voices as noise
from musetric_toolkit.stem_sources.locations import FFMPEG
from musetric_toolkit.stem_sources.output import emit

EDGES = (20.0, 45.0, 80.0, 125.0, 200.0, 400.0, 800.0, 1600.0, 3200.0, 6400.0, 16000.0)
LOW_HZ = (20.0, 200.0)
SIZE, HOP, SMOOTH = (8192, 4096, 4)
LEAST, SPREAD = (10, (5, 15))
STILL_DB = 4.0
LEAST_SECONDS = 8.0
STILL_LEAST_DB = -52.0
STILL_MOST_DB = -20.0
MUTED_DB = -72.0
SHORT, SHORT_HOP = (2048, 512)
PAUSE_DB = -25.0
PAUSE_SECONDS = 0.35
END_SECONDS = 0.2
END_SPREAD_DB = 3.0
TOGETHER_DB = 4.0
TOGETHER_SHARE = 0.35
TOGETHER_LEAST = 5
PAUSES_LEAST_DB = -55.0
LINE_LEAST_DB = -60.0
MOST_PLACES = 8


def still_bands(voice: np.ndarray, loud: float) -> dict | None:
    alive = np.lib.stride_tricks.sliding_window_view(
        noise.levels(voice, SIZE, HOP, 16).min(1) > loud * 10 ** (MUTED_DB / 10), SMOOTH
    ).all(1)
    seconds = float(alive.sum() * HOP / noise.RATE)
    if seconds < LEAST_SECONDS:
        return None
    own = noise.spectra(voice, SIZE, HOP)
    sums = np.concatenate(
        [np.zeros((1, own.power.shape[1])), np.cumsum(own.power, 0, dtype=np.float64)]
    )
    smooth = ((sums[SMOOTH:] - sums[:-SMOOTH]) / SMOOTH)[: len(alive)][
        alive[: len(sums) - SMOOTH]
    ]
    low, least, high = np.percentile(smooth, [SPREAD[0], LEAST, SPREAD[1]], axis=0)
    spread, bands = (noise.decibels(high) - noise.decibels(low), {})
    for start, end in itertools.pairwise(EDGES):
        inside = (own.hertz >= start) & (own.hertz < end)
        if np.median(spread[inside]) < STILL_DB:
            bands[f"{start:.0f}-{end:.0f}"] = float(least[inside].sum() / loud)
    if not bands:
        return None
    return {
        "db": round(float(noise.decibels(sum(bands.values()))), 1),
        "seconds": round(seconds, 1),
        "bands": {
            name: round(float(noise.decibels(power)), 1)
            for name, power in bands.items()
        },
    }


def ends_of_pauses(voice: np.ndarray, loud: float) -> list[dict]:
    own = noise.spectra(voice, SHORT, SHORT_HOP)
    low, high = (own.band(*LOW_HZ) / loud, own.band(LOW_HZ[1], EDGES[-1]) / loud)
    whole, width, found = (low + high, int(END_SECONDS * own.rate), [])
    level = noise.decibels(whole)
    for start, stop in noise.runs(level < PAUSE_DB):
        if (stop - start) / own.rate < PAUSE_SECONDS:
            continue
        smooth = np.convolve(whole[start:stop], np.ones(width) / width, "valid")
        living = noise.decibels(smooth) > MUTED_DB
        if living.any():
            least = int(np.where(living, smooth, np.inf).argmin())
            inside = slice(start + least, start + least + width)
            found.append(
                {
                    "at": round(float((start + least) / own.rate), 1),
                    "from": round(float(start / own.rate), 1),
                    "to": round(float(stop / own.rate), 1),
                    "db": float(noise.decibels(smooth[least])),
                    "spread": float(level[inside].std()),
                    "low": float(low[inside].mean()),
                    "high": float(high[inside].mean()),
                }
            )
    return found


def pauses_that_end_together(pauses: list[dict]) -> dict | None:
    still = [pause for pause in pauses if pause["spread"] < END_SPREAD_DB]
    if len(still) < TOGETHER_LEAST:
        return None
    levels = np.sort([pause["db"] for pause in still])
    counts = np.searchsorted(levels, levels + TOGETHER_DB, "right") - np.arange(
        len(levels)
    )
    best = int(counts.argmax())
    if counts[best] < max(TOGETHER_LEAST, TOGETHER_SHARE * len(pauses)):
        return None
    chosen = [
        pause
        for pause in still
        if levels[best] <= pause["db"] <= levels[best] + TOGETHER_DB
    ]
    longest = sorted(chosen, key=lambda pause: pause["from"] - pause["to"])[
        :MOST_PLACES
    ]
    low, high = (
        float(noise.decibels(np.median([pause[part] for pause in chosen])))
        for part in ("low", "high")
    )
    return {
        "db": round(float(np.median([pause["db"] for pause in chosen])), 1),
        "low": round(low, 1),
        "high": round(high, 1),
        "pauses": len(chosen),
        "of": len(pauses),
        "places": [[pause["from"], pause["to"]] for pause in longest],
    }


def steady(voice: np.ndarray, line: dict | None) -> dict | None:
    loud = noise.loudness(voice)
    if loud is None:
        return None
    bands, together = (
        still_bands(voice, loud),
        pauses_that_end_together(ends_of_pauses(voice, loud)),
    )
    signs = []
    if bands and STILL_LEAST_DB <= bands["db"] <= STILL_MOST_DB:
        signs.append("stands still")
    if together and together["db"] >= PAUSES_LEAST_DB:
        signs.append("pauses end on it")
    if line and line["db"] >= LINE_LEAST_DB:
        signs.append("line")
    return {
        "signs": signs,
        "still": bands,
        "pauses": together,
        "line": line and {name: line[name] for name in ("hz", "db", "seen_in")},
    }


def of_track(task: tuple[str, str, dict, dict | None]) -> dict:
    ffmpeg, root, row, line = task
    return {
        "song": row["song"],
        "track": row["track"],
        "steady": steady(noise.read(ffmpeg, Path(root) / row["file"]), line),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Steady noise in a voice, also where it has no pauses "
            "or muted ones. Three signs: narrow bands whose least "
            "loud moments lie close together, pauses that all end "
            "on one level, and a line that noise_in_voices.py has "
            "found. Levels are dB under the loud voice."
        )
    )
    parser.add_argument(
        "--tracks", type=Path, required=True, help="rows with song, track and file"
    )
    parser.add_argument(
        "--lines",
        type=Path,
        nargs="+",
        required=True,
        help="finds of noise_in_voices.py",
    )
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--ffmpeg", default=FFMPEG)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    lines = {
        (find["song"], find["track"]): find["value"]
        for path in args.lines
        for find in json.loads(path.read_text(encoding="utf-8"))
        if find["kind"] == "line"
    }
    tasks = [
        (args.ffmpeg, str(args.root), row, lines.get((row["song"], row["track"])))
        for row in json.loads(args.tracks.read_text(encoding="utf-8"))
    ]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(of_track, tasks))
    args.out.write_text(
        "[\n" + ",\n".join(json.dumps(row) for row in rows) + "\n]\n",
        encoding="utf-8",
        newline="\n",
    )
    found = [row for row in rows if row["steady"] and row["steady"]["signs"]]
    emit(len(rows), "tracks,", len(found), "with a steady noise")


if __name__ == "__main__":
    main()
