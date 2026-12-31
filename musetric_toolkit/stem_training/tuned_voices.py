from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import soundfile as sf

from musetric_toolkit.stem_training.examples import as_stored, read_pinned
from musetric_toolkit.stem_training.manifest import say
from musetric_toolkit.stem_training.markers import wait_for_memory
from musetric_toolkit.stem_training.separate import DATA, SONGS
from musetric_toolkit.stem_training.song_unet import RATE
from musetric_toolkit.stem_training.tuning import (
    DECIDING_S,
    FINE,
    FINER,
    ON_NOTE_CENTS,
    Run,
    cents_of,
    cut_up,
    laid_again,
    line_of,
    nearest,
    notes_of,
    periods_of,
    resampled,
    scale_of,
    smooth,
)
from musetric_toolkit.stem_training.voice_levels import run_idle

VOICES = ("dry_lead", "double_harmony", "backing")
LEAST_LINE, LEAST_HELD = 0.6, 0.8
LAGS_S = (0.0, 0.0, 0.01, 0.025)
PASSAGE_S, PAUSE_S = 15.0, 0.4


def lagging(wanted: np.ndarray, marks: np.ndarray, lag: float) -> np.ndarray:
    if not lag:
        return wanted
    kept = np.exp(-np.diff(marks, prepend=marks[0]) / FINE / lag)
    moved = np.empty_like(wanted)
    last = wanted[0]
    for at, (here, keep) in enumerate(zip(wanted, kept, strict=False)):
        last = keep * last + (1 - keep) * here
        moved[at] = last
    return moved


def strengths(sung: list[Run], draw: np.random.Generator) -> list[float]:
    lags, begun, last = [], None, None
    for run in sung:
        begin, end = run.marks[0] / FINE, run.marks[-1] / FINE
        if begun is None or (begin - begun > PASSAGE_S and begin - last > PAUSE_S):
            begun, lag = begin, float(draw.choice(LAGS_S))
        lags.append(lag)
        last = end
    return lags


def held_share(
    sung: list[Run], moves: list[np.ndarray], scale: np.ndarray, which: np.ndarray
) -> float | None:
    if not which.any():
        return None
    cents, periods = (
        np.concatenate(
            [part for part, chosen in zip(parts, which, strict=False) if chosen]
        )
        for parts in (
            [cents_of(run) + move for run, move in zip(sung, moves, strict=False)],
            [periods_of(run) for run in sung],
        )
    )
    return round(
        float(
            periods
            @ (np.abs(cents - nearest(cents, scale)) <= ON_NOTE_CENTS)
            / periods.sum()
        ),
        3,
    )


def tuned_copy(wave: np.ndarray, seed: int) -> tuple[np.ndarray | None, dict]:
    line = line_of(wave.mean(0))
    sings = float(line.voiced.sum() / max(line.sounds.sum(), 1))
    if sings < LEAST_LINE:
        return None, {"sings_a_line": round(sings, 3)}
    fine = resampled(wave, wave.shape[1] * FINER).astype(np.float32)
    cut = cut_up(fine.mean(0), line)
    sung = [run for run in cut if run.voiced]
    middles = np.concatenate(
        [smooth(cents_of(run), run.marks, DECIDING_S) for run in sung]
    )
    scale = scale_of(middles, np.concatenate([periods_of(run) for run in sung]))
    lags = strengths(sung, np.random.default_rng(seed))
    moves = []
    for run, lag in zip(sung, lags, strict=False):
        cents = cents_of(run)
        moves.append(lagging(notes_of(run, cents, scale) - cents, run.marks, lag))
    given = iter(moves)
    again = resampled(
        laid_again(
            fine, cut, [next(given) if run.voiced else np.zeros(1) for run in cut]
        ),
        wave.shape[1],
    )
    seconds = [(run.marks[-1] - run.marks[0]) / FINE for run in sung]
    told = {
        "sings_a_line": round(sings, 3),
        "seconds": {
            str(lag): round(
                sum(s for s, own in zip(seconds, lags, strict=False) if own == lag), 1
            )
            for lag in sorted(set(LAGS_S))
        },
        "on_notes_before": held_share(
            sung, [np.zeros(1)] * len(sung), scale, np.ones(len(sung), bool)
        ),
        "on_notes_hard": held_share(sung, moves, scale, np.array(lags) == 0),
        "on_notes": held_share(sung, moves, scale, np.ones(len(sung), bool)),
    }
    return again * np.sqrt(np.square(wave).mean() / np.square(again).mean()), told


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Make, ahead of a training, a tuned copy of every voice stem that sings one"
            " line: moved onto the notes of the singer's own scale, at once or with a"
            " lag of 10 or 25 ms, another strength after a pause every 15 s or more."
            " The copy is as long and as loud as the stem and is itself the truth of"
            " the example that uses it. Idle, one stem after another; what is there"
            " already is kept."
        )
    )
    parser.add_argument("songs", type=lambda told: told.split(","))
    parser.add_argument(
        "--write", type=Path, required=True, help="folder under the data for the files"
    )
    parser.add_argument(
        "--pin",
        type=Path,
        required=True,
        help=(
            "where the list of the files goes, with their hashes and what was measured"
        ),
    )
    parser.add_argument("--minutes", type=float, default=240)
    args = parser.parse_args(argv)
    run_idle()
    listed = {
        song["song"]: song for song in json.loads(SONGS.read_text(encoding="utf-8"))
    }
    args.write.mkdir(parents=True, exist_ok=True)
    done = json.loads(args.pin.read_text(encoding="utf-8")) if args.pin.exists() else {}
    begun = time.monotonic()
    for name in args.songs:
        song = listed[name]
        for stem in VOICES:
            if (
                stem not in song["stems"]
                or stem in done.get(name, {})
                or time.monotonic() - begun > args.minutes * 60
            ):
                continue
            wait_for_memory(begun + args.minutes * 60)
            pinned = song["stems"][stem]
            wave = (
                as_stored(read_pinned(DATA, pinned)[0]).numpy().astype(np.float32)
                / 32767
            )
            start = time.monotonic()
            made, told = tuned_copy(wave, int(pinned["sha256"][:8], 16))
            if (
                made is not None
                and told["on_notes_hard"] is not None
                and told["on_notes_hard"] < LEAST_HELD
            ):
                made = None
            if made is not None:
                path = args.write / f"{name}-{stem}.flac"
                sf.write(path, as_stored(made.T).numpy().T, RATE, subtype="PCM_16")
                told = {
                    "file": path.relative_to(DATA).as_posix(),
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    **told,
                }
            done.setdefault(name, {})[stem] = {"of": pinned["sha256"], **told}
            args.pin.write_text(
                json.dumps(done, indent=1) + "\n", encoding="utf-8", newline="\n"
            )
            say(name, stem, told, f"{time.monotonic() - start:.0f} s", flush=True)


if __name__ == "__main__":
    main()
