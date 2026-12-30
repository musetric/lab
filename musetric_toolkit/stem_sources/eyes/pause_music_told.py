from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from musetric_toolkit.stem_sources.output import emit

SETS, WAYS = (("steady", "wide"), ("predicted", "moves"))
OWN, WRONG, PLANTED = ("own", "another song's", "planted")
LEAST_LEAK_DB = -100.0
SPLIT_DB = (-50.0, -60.0)


def score(row: dict, name: str, way: str) -> float | None:
    found = row.get(name, {}).get(way)
    return None if found is None else found["score"]


def bars_of(rows: list[dict]) -> dict[tuple[str, str], float]:
    out = {}
    for name in SETS:
        for way in WAYS:
            chance = [
                value
                for row in rows
                if row["band"] == WRONG and (value := score(row, name, way)) is not None
            ]
            out[name, way] = max(chance, default=float("inf"))
    return out


def heard_by(row: dict, bars: dict[tuple[str, str], float]) -> list[tuple[str, str]]:
    return [
        key
        for key, bar in bars.items()
        if (value := score(row, *key)) is not None and value > bar
    ]


def told(row: dict, bars: dict[tuple[str, str], float]) -> dict:
    asked = [key for key in bars if score(row, *key) is not None]
    ways = heard_by(row, bars)
    levels = [
        each
        for name in SETS
        if (name, "predicted") in ways
        and (each := row[name]["predicted"]).get("under_noise_db", LEAST_LEAK_DB)
        > LEAST_LEAK_DB
    ]
    return {
        "song": row["song"],
        "voice": row["track"],
        "open_s": {name: row[name]["open"] for name in SETS if name in row},
        "answer": (
            "heard"
            if ways
            else (
                "not seen"
                if any((name == "steady" for name, _ in asked))
                else "too little pause"
            )
        ),
        "ways": [" ".join(key) for key in ways],
        "scores": {" ".join(key): score(row, *key) for key in asked},
        "under_voice_db": max(
            (each["under_voice_db"] for each in levels), default=None
        ),
        "under_noise_db": levels[0]["under_noise_db"] if levels else None,
        "delay_ms": levels[0]["delay_ms"] if levels else None,
    }


def how_loud(row: dict) -> str:
    level, (loud, faint) = (row["under_voice_db"], SPLIT_DB)
    if level is None:
        return "heard, too faint for a level"
    return (
        f"louder than {-loud:g} dB under the voice"
        if level > loud
        else (
            f"{-loud:g} to {-faint:g} dB under"
            if level > faint
            else f"more than {-faint:g} dB under"
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Say of every voice whether its song's band stands in "
            "its pauses. The bar of every way is the highest score "
            "that the band of a wrong song reached in any voice."
        )
    )
    parser.add_argument("music", type=Path)
    parser.add_argument(
        "--planted",
        type=Path,
        help="the answers for a band laid under the noise by hand",
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = [
        json.loads(line) for line in args.music.read_text(encoding="utf-8").splitlines()
    ]
    bars = bars_of(rows)
    out = [told(row, bars) for row in rows if row["band"] == OWN]
    args.out.write_text(
        "".join(json.dumps(row) + "\n" for row in out), encoding="utf-8", newline="\n"
    )
    emit("bars", {" ".join(key): bar for key, bar in bars.items()})
    emit(Counter(row["answer"] for row in out))
    emit(Counter(how_loud(row) for row in out if row["answer"] == "heard"))
    laid = (
        [
            json.loads(line)
            for line in args.planted.read_text(encoding="utf-8").splitlines()
        ]
        if args.planted
        else []
    )
    laid = [row for row in laid if row["band"] == PLANTED]
    for under in sorted({row["under_noise_db"] for row in laid}):
        those = [
            row
            for row in laid
            if row["under_noise_db"] == under
            and any(score(row, "steady", way) is not None for way in WAYS)
        ]
        heard = [
            row["steady"]["predicted"]
            for row in those
            if ("steady", "predicted") in heard_by(row, bars)
        ]
        off = sorted(
            -under - each["under_noise_db"]
            for each in heard
            if each.get("under_noise_db", LEAST_LEAK_DB) > LEAST_LEAK_DB
        )
        told_low = (
            f", its level told {off[len(off) // 2]:.0f} dB too low in the middle"
            if off
            else ""
        )
        emit(
            f"laid {under:g} dB under the noise: heard in {sum(bool(heard_by(row, bars)) for row in those)} of {len(those)}{told_low}"  # noqa: E501
        )


if __name__ == "__main__":
    main()
