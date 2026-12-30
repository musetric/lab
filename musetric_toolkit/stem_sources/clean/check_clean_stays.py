# ruff: noqa: PLR2004
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf

import musetric_toolkit.denoise_audio.noise_floor as nf
from musetric_toolkit.stem_sources.clean.beside import give_way
from musetric_toolkit.stem_sources.clean.check_noise_floor import (
    DATA,
    RATE,
    between,
    by_network,
    db,
    loud_power,
    part,
)
from musetric_toolkit.stem_sources.locations import STEM_PROJECT
from musetric_toolkit.stem_sources.output import emit

ROOT = STEM_PROJECT
if __name__ == "__main__":
    give_way()
LISTS = DATA / "round-36" / "noises"
SECONDS = 60
HELD_S, HELD_FALLS_DB, HELD_UNDER_LOUD_DB, HELD_FROM_HZ, HELD_TO_HZ, MOST_HELD = (
    5.0,
    20.0,
    40.0,
    60.0,
    3000.0,
    6,
)


def a_minute(path: Path, around: float | None = None) -> tuple[np.ndarray, float]:
    whole = part(path, 0, 10000)
    size = min(len(whole), SECONDS * RATE)
    if around is not None:
        start = int(np.clip(round((around - SECONDS / 3) * RATE), 0, len(whole) - size))
        return (whole[start : start + size], start / RATE)
    power = np.r_[0, np.cumsum(np.square(whole))]
    starts = np.arange(0, len(whole) - size + 1, RATE)
    start = int(starts[np.argmax(power[starts + size] - power[starts])])
    return (whole[start : start + size], start / RATE)


def held_tones(power: np.ndarray, loud: float) -> list[tuple[int, int, int]]:
    level, least = (
        10 * np.log10(nf.boxed(power, 5, 0) / loud + 1e-20),
        round(HELD_S * RATE / nf.HOP),
    )
    first, last = (int(hertz * nf.SIZE / RATE) for hertz in (HELD_FROM_HZ, HELD_TO_HZ))
    peak = (
        (level[:, first:last] >= level[:, first - 1 : last - 1])
        & (level[:, first:last] >= level[:, first + 1 : last + 1])
        & (level[:, first:last] > -HELD_UNDER_LOUD_DB)
    )
    found = []
    for line in np.flatnonzero(peak.sum(0) >= least):
        for begin, end in nf.runs_of(
            nf.boxed(peak[:, line].astype(np.float32), 9, 0) > 0.5
        ):
            if (
                end - begin >= least
                and np.ptp(level[begin + 2 : end - 2, line + first]) < HELD_FALLS_DB
            ):
                found.append((begin, end, int(line + first)))
    found.sort(key=lambda one: one[0] - one[1])
    kept: list[tuple[int, int, int]] = []
    for one in found:
        if len(kept) < MOST_HELD and all(
            abs(one[2] - other[2]) > 2 or one[0] >= other[1] or one[1] <= other[0]
            for other in kept
        ):
            kept.append(one)
    return kept


def told_of(wave: np.ndarray, taken: np.ndarray) -> dict:
    loud, power, gone = (
        loud_power(wave),
        nf.power_of(wave[:, None]),
        nf.power_of(taken[:, None]),
    )
    second, tones = (round(RATE / nf.HOP), [])
    for begin, end, line in held_tones(power, loud):
        near = slice(line - 1, line + 2)
        share = [
            float(
                gone[at : at + second, near].sum() / power[at : at + second, near].sum()
            )
            for at in (begin, end - second)
        ]
        tones.append(
            {
                "hertz": round(line * RATE / nf.SIZE),
                "seconds": round((end - begin) * nf.HOP / RATE, 1),
                "first_second_%": round(100 * share[0], 2),
                "last_second_%": round(100 * share[1], 2),
            }
        )
    whole = db(np.square(wave).mean())
    return {
        "taken_db": round(db(np.square(taken).mean()) - whole, 1),
        "taken_150_up_db": round(
            db(np.square(between(taken, 150, 12000)).mean()) - whole, 1
        ),
        "held": tones,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "What the noise step takes from sounds that hold no "
            "noise: withheld clean voices, bands, single "
            "instruments and whole songs as they are. Nothing "
            "should go; and a held tone may not go more in its last "
            "second than in its first."
        )
    )
    parser.add_argument("--clean", type=Path, default=LISTS / "clean.json")
    parser.add_argument(
        "--as-they-are",
        type=Path,
        help=(
            "a list of recordings with a noise of their own, to see "
            "in pictures what goes with it; nothing is read from "
            "numbers there"
        ),
    )
    parser.add_argument(
        "--pictures",
        type=Path,
        help="folder for the taken sound as FLAC, to be drawn and looked at",
    )
    parser.add_argument("--network", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = (
        json.loads(args.as_they_are.read_text(encoding="utf-8"))
        if args.as_they_are
        else [
            row
            for row in json.loads(args.clean.read_text(encoding="utf-8"))
            if row["half"] == "testing"
        ]
    )
    network = (
        by_network(args.network, True, args.device, True) if args.network else None
    )
    out = []
    for row in rows:
        wave, start = a_minute(DATA / row["file"], row.get("from_s"))
        found = nf.noise_of(wave[:, None], RATE, sings=row["kind"] == "voice")
        taken = {"the rule": found.noise[:, 0]}
        if network:
            taken["the two together"] = network(wave, {"voice": wave}, found)["voice"]
        for taker, noise in taken.items():
            out.append(
                {
                    "kind": row["kind"],
                    "song": row["song"],
                    "track": row["track"],
                    "from_s": start,
                    "taker": taker,
                    **told_of(wave, noise),
                }
            )
            emit(json.dumps(out[-1], ensure_ascii=False), flush=True)
            if args.pictures:
                home = args.pictures / f"{row['song']} {row['track']}"
                home.mkdir(parents=True, exist_ok=True)
                sf.write(home / f"{taker}.flac", noise, RATE, subtype="PCM_24")
                sf.write(home / "as-it-was.flac", wave, RATE, subtype="PCM_24")
    args.out.write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
