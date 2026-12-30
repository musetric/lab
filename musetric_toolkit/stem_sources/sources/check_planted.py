# ruff: noqa: PLR2004
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

import musetric_toolkit.stem_sources.rounds.leak_filter as lf
from musetric_toolkit.stem_sources.eyes import pauses
from musetric_toolkit.stem_sources.locations import STEM_PROJECT
from musetric_toolkit.stem_sources.output import emit
from musetric_toolkit.stem_sources.rounds.leak_filter_trial import ear_level
from musetric_toolkit.stem_sources.sources import bars
from musetric_toolkit.stem_sources.sources.build import joined, shown_at

HERE = STEM_PROJECT / "tools" / "sources"
RATE = 44100
KINDS = ("breath", "consonant")
OVER_DB = 6.0


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Holds what the chain took from the planted voices "
            "against the truth: the voice that is lost, in breaths "
            "and consonants too, and the dirt that is left."
        )
    )
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument(
        "--map", type=Path, required=True, help="map.jsonl of the clean voices"
    )
    parser.add_argument("--places", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    pauses.idle()
    known, rows = (defaultdict(list), [])
    for line in args.map.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["kind"] in KINDS and row["sure"] >= 0.5 and (row["track"] == "dry_lead"):
            known[row["song"]].append(row)
    told = args.folder / "leaks" / "rows.jsonl"
    ways = (
        {
            row["song"]: row["channels"]
            for row in map(json.loads, told.read_text(encoding="utf-8").splitlines())
        }
        if told.exists()
        else {}
    )
    for line in args.places.read_text(encoding="utf-8").splitlines():
        found = json.loads(line)
        with np.load(args.folder / f"{found['song']}.npz") as truth:
            clean, leak, noise, strokes = (
                truth[name] for name in ("clean", "leak", "noise", "strokes")
            )
        dirt, path = (
            leak + noise + strokes,
            args.folder / "leaks" / f"{found['song']}.dry_lead.npz",
        )
        taken = np.zeros_like(clean)
        if path.exists():
            with np.load(path) as parts:
                taken = sum(parts[name][0] for name in parts.files)
        gone = shown_at(found["places"], len(clean))
        lost, left = (clean * gone, (dirt - taken) * (1 - gone))
        voice = lf.voice_of(clean)

        def ear(wave, among):
            return ear_level(wave, among)

        every = np.ones(voice.count, bool)

        def level(one, two):
            return round(float(lf.db(one) - lf.db(two)), 1)

        sounds, most, sums = (0, 0.0, [0.0, 0.0])
        for row in known[found["song"].rsplit("-", 1)[0]]:
            part = slice(round(row["from"] * RATE), round(row["to"] * RATE))
            whole, away = (
                float(np.square(clean[part]).sum()),
                float(np.square(lost[part]).sum()),
            )
            if whole:
                sounds, sums = (sounds + 1, [sums[0] + whole, sums[1] + away])
                most = max(
                    most,
                    -float(lf.db(np.square(clean[part] - lost[part]).sum() / whole)),
                )
        quiet = ~voice.sings
        rows.append(
            {
                "song": found["song"],
                "way": [one["way"] for one in ways.get(found["song"], [])],
                "refused": any(one["refused"] for one in ways.get(found["song"], [])),
                "P1 voice lost": level(ear(lost, every), ear(clean, every)),
                "P2 of breaths and consonants": (
                    round(float(lf.db(sums[1] / sums[0])), 1) if sums[0] else None
                ),
                "P2 most in one": round(most, 2),
                "sounds": sounds,
                "P3 louder": bars.most_louder(
                    clean + dirt, clean + dirt - lost - (dirt - left)
                ),
                "P4 dirt under singing before": (
                    level(ear(dirt, voice.sings), ear(clean, voice.sings))
                    if dirt.any()
                    else None
                ),
                "P4 after": level(ear(left, voice.sings), ear(clean, voice.sings)),
                "leak alone after": level(
                    ear(leak - taken, voice.sings), ear(clean, voice.sings)
                ),
                "pauses before": (
                    level(ear(dirt, quiet), ear(clean, voice.sings))
                    if dirt.any()
                    else None
                ),
                "pauses after": level(ear(left, quiet), ear(clean, voice.sings)),
                "P5 taken under singing": level(
                    ear(taken * (1 - gone) + (clean + dirt) * gone, voice.sings),
                    ear(clean, voice.sings),
                ),
                "pieces": len(joined(found["places"])),
                "why": dict(Counter(place["why"] for place in found["places"])),
                "places_s": round(
                    sum(place["to"] - place["from"] for place in found["places"]), 1
                ),
            }
        )
        emit(json.dumps(rows[-1]), flush=True)
    args.out.write_text(json.dumps(rows, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
