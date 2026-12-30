# ruff: noqa: PLR2004
from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from musetric_toolkit.stem_training.examples import read_file
from musetric_toolkit.stem_training.manifest import say
from musetric_toolkit.stem_training.separate import DATA, SONGS
from musetric_toolkit.stem_training.song_unet import RATE
from musetric_toolkit.stem_training.still_lines import alive, lines_of, without_lines
from musetric_toolkit.stem_training.still_lines_trial import louder, standing, trial
from musetric_toolkit.stem_training.voice_levels import run_idle
from musetric_toolkit.stem_training.voice_noise import (
    SOFT_DB,
    by_moments,
    held_notes,
    loudness,
    moments,
    notes,
    slowed,
    with_soft_notes,
)

FALLS_DB, CHANGED, SOFT_CHANGED, VOICE_UNDER_DB = (10.0, 0.5, 5.0, 50.0)
NOTE_WITHIN, SUNG_DB, LEAST_NOTES = (0.05, 20.0, 3)
BESIDE_HZ, CLEAR_OF_HZ = ((7.0, -7.0, 9.0, -9.0, 11.0, -11.0, 13.0, -13.0), 5.0)
KEEPS: set[tuple[str, str]] = set()


def decibels(power: np.ndarray) -> np.ndarray:
    return 10 * np.log10(np.maximum(power, 1e-20))


def falls(wave: np.ndarray, taken: np.ndarray, hertz: float) -> float:
    return round(standing(wave, hertz)[0] - standing(wave - taken, hertz)[0], 1)


def beside(hertz: float, lines: list[float], most: int = 2) -> list[float]:
    return [
        hertz + off
        for off in BESIDE_HZ
        if hertz + off > 20
        and all(abs(hertz + off - other) >= CLEAR_OF_HZ for other in lines)
    ][:most]


def tuned_onto(piece: np.ndarray, hertz: float) -> np.ndarray | None:
    sung = by_moments(notes(slowed(piece)), len(moments(piece)))
    if np.isnan(sung).all():
        return None
    note = float(np.nanmedian(sung))
    part = round(hertz / note)
    if part < 1:
        return None
    size = 8 * piece.shape[1]
    power, bins = (
        np.abs(np.fft.rfft(piece.mean(0) * np.hanning(piece.shape[1]), size)),
        np.arange(size // 2 + 1) * RATE / size,
    )
    near = np.abs(bins / (part * note) - 1) < NOTE_WITHIN
    speed = hertz / float(bins[near][power[near].argmax()])
    at = np.arange(int(piece.shape[1] / speed)) * speed
    return np.stack([np.interp(at, np.arange(piece.shape[1]), side) for side in piece])[
        :, : piece.shape[1]
    ]


def soft_changed(
    wave: np.ndarray, taken: np.ndarray, pieces: list[np.ndarray], hertz: list[float]
) -> tuple[float, float]:
    if not pieces:
        return (0.0, 0.0)
    size = max(piece.shape[1] for piece in pieces)
    laid, where = with_soft_notes(
        wave - taken,
        [np.pad(piece, ((0, 0), (0, size - piece.shape[1]))) for piece in pieces],
        10 - SOFT_DB,
    )
    laid += taken
    level = moments(laid - taken)
    inside = where & (moments(laid - wave) > loudness(moments(wave)) + SOFT_DB - 10)
    change = np.abs(moments(laid - without_lines(laid, hertz)[0]) - level)
    return (
        round(100 * float((change[inside] > 1).mean()), 1) if inside.any() else 0.0,
        round(float(inside.sum()) / 50, 1),
    )


def judged(
    wave: np.ndarray, lines: list[float], lent: list[np.ndarray] | tuple = ()
) -> dict:
    every, _ = without_lines(wave, lines)
    fall = {one: falls(wave, every, one) for one in lines}
    level = {one: standing(wave, one)[0] for one in lines}
    strongest = max(lines, key=level.get)
    chosen = [one for one in lines if fall[one] >= FALLS_DB]
    row = {
        "strongest_hz": strongest,
        "lines": [
            {
                "hz": one,
                "db": round(level[one] - loudness(moments(wave)), 1),
                "less_db": fall[one],
            }
            for one in lines
        ],
        "chosen": chosen,
    }
    if strongest not in chosen:
        return {**row, "passes": False, "why": ["the hum falls by less than 10 dB"]}
    taken, _ = without_lines(wave, chosen)
    voice = decibels(np.square(wave).mean())
    laid, there = ([], np.maximum(*(alive(side) for side in wave)))
    for one in chosen:
        under = loudness(moments(wave)) - float(
            decibels(np.square(without_lines(wave, [one])[0]).mean())
        )
        for seed, other in enumerate(beside(one, lines)):
            laid.append(
                {
                    **trial(wave, other, round(under, 1), seed, there),
                    "voice_taken_db": trial(wave, other, None, seed)["voice_taken_db"],
                }
            )
    alarm, changed = (
        max(one["voice_taken_db"] for one in laid),
        max(one["changed_1db"] for one in laid),
    )
    own = held_notes(wave - taken, under_db=SUNG_DB)
    held = own if len(own) >= LEAST_NOTES else [*own, *lent][:6]
    as_sung, seconds = soft_changed(wave, taken, held, chosen)
    onto = [
        moved
        for one in chosen
        for piece in held
        if (moved := tuned_onto(piece, one)) is not None
    ][:6]
    on_line, on_seconds = soft_changed(wave, taken, onto, chosen)
    row |= {
        "less_db": falls(wave, taken, strongest),
        "changed_percent": changed,
        "beside_db": alarm,
        "louder_percent": louder(wave, wave - taken),
        "own_notes": len(own),
        "soft_percent": as_sung,
        "soft_s": seconds,
        "soft_on_the_line_percent": on_line,
        "soft_on_the_line_s": on_seconds,
        "taken_db": round(float(decibels(np.square(taken).mean()) - voice), 1),
        "laid": laid,
    }
    why = [
        told
        for told, missed in (
            ("the hum falls by less than 10 dB", row["less_db"] < FALLS_DB),
            ("more than 0.5% of the moments change otherwise", changed > CHANGED),
            (
                "more than 0.5% of the moments get louder",
                row["louder_percent"] > CHANGED,
            ),
            ("soft held notes change", max(as_sung, on_line) > SOFT_CHANGED),
            (
                "soft held notes could not be asked",
                not seconds or (bool(onto) and (not on_seconds)),
            ),
            (
                "where no line is, too much of the voice is taken",
                alarm > -VOICE_UNDER_DB,
            ),
        )
        if missed
    ]
    return {**row, "passes": not why, "why": why}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Asks of every voice track with a line whether "
            "still_lines.py may take it: the rule is in "
            "docs/first-training.md, one track at a time, and a "
            "track that misses one part of it keeps its hum."
        )
    )
    parser.add_argument(
        "--finds", type=Path, default=DATA / "queue/noise-in-voices.json"
    )
    parser.add_argument("--only", type=lambda told: told.split(","))
    parser.add_argument(
        "--lends",
        required=True,
        help="whose lead lends its held notes to a track that holds fewer than three",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=3,
        help="tracks at a time, about 1.5 GB of memory each",
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    run_idle()
    finds, rows = (json.loads(args.finds.read_text(encoding="utf-8")), [])
    songs = {
        song["song"]: song for song in json.loads(SONGS.read_text(encoding="utf-8"))
    }
    asked = [
        (find["song"], find["track"])
        for find in finds
        if find["kind"] == "line" and (not args.only or find["song"] in args.only)
    ]

    def wave_of(name: str, stem: str) -> np.ndarray:
        return (
            read_file(DATA, songs[name]["stems"][stem], songs[name].get("gain_db", 0.0))
            .numpy()
            .astype(np.float32)
            / 32767
        )

    lent = held_notes(wave_of(args.lends, "dry_lead"), under_db=SUNG_DB)

    def asked_of(track: tuple[str, str]) -> dict:
        name, stem = track
        if stem not in songs[name]["stems"]:
            return {
                "song": name,
                "stem": stem,
                "passes": False,
                "why": ["songs.json has no such stem"],
            }
        row = judged(
            wave_of(name, stem), list(dict.fromkeys(lines_of(finds, name, stem))), lent
        )
        if track in KEEPS:
            row |= {
                "passes": False,
                "why": [*row["why"], "keeps its hum by the coordinator's word"],
            }
        return {"song": name, "stem": stem, **row}

    with ThreadPoolExecutor(args.jobs) as pool:
        for row in pool.map(asked_of, asked):
            rows.append(row)
            say(json.dumps(row), flush=True)
            args.out.write_text(
                json.dumps(rows, indent=1) + "\n", encoding="utf-8", newline="\n"
            )


if __name__ == "__main__":
    main()
