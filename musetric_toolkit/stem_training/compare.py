from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from musetric_toolkit.stem_training.manifest import say

FLOOR_DB = -20.0
FOUR = {
    "lead": ("lead", "lead+fx"),
    "harmony": ("harmony",),
    "backing": ("backing",),
    "instrumental": ("instrumental",),
}
GAINS = ("instrumental",)


def rows_of(run: Path) -> list[dict]:
    path = run / "check.jsonl"
    return (
        [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        if path.exists()
        else []
    )


def asked_in(row: dict, names: tuple[str, ...]) -> str | None:
    return next((name for name in names if name in row["db"]), None)


def value_of(row: dict, name: str, gain: bool) -> float:
    near = max(row["db"][name], FLOOR_DB)
    return near - max(row["mixture_db"][name], FLOOR_DB) if gain else near


def four_of(rows: list[dict]) -> dict[str, tuple[float, int]]:
    found = {}
    for told, names in FOUR.items():
        values = [
            value_of(row, name, told in GAINS)
            for row in rows
            if (name := asked_in(row, names))
        ]
        found[told] = (
            (float(np.mean(values)), len(values)) if values else (float("nan"), 0)
        )
    return found


def parted(rows: list[dict]) -> dict[str, list[dict]]:
    unseen = [row for row in rows if row["group"].startswith(("new", "known"))]
    return {
        "unseen": unseen,
        "new singer": [row for row in unseen if row["group"].startswith("new")],
        "known singer": [row for row in unseen if row["group"].startswith("known")],
        "learned": [row for row in rows if row["group"] == "learned"],
        "lead moved": [row for row in rows if row["group"].startswith("lead")],
    }


def minutes_at(run: Path, step: int) -> float:
    told = [
        json.loads(line)
        for line in (run / "log.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    return next(
        (row["minutes"] for row in reversed(told) if row["step"] <= step), float("nan")
    )


def tell_songs(run: Path, step: int | None) -> None:
    rows = rows_of(run)
    last = step or max(row["step"] for row in rows)
    say(f"{run.name}, step {last}: dB near the truth (the untouched mixture)")
    for row in sorted(
        (row for row in rows if row["step"] == last),
        key=lambda row: (row["group"], row["song"]),
    ):
        cells = [
            f"{name} {value:+.1f} ({row['mixture_db'][name]:+.1f})"
            for name, value in row["db"].items()
        ]
        leaks = [f"{name} {value:.0f}" for name, value in row["silent_leak_db"].items()]
        say(
            f"{row['group']:<29} {row['song']:<4} "
            + "  ".join(cells)
            + ("  silent: " + ", ".join(leaks) if leaks else "")
        )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Put the runs of a comparison side by side from their check.jsonl: the four"
            " numbers that decide, each a mean over songs with the number of songs in"
            " brackets. Lead, harmony and backing are dB near the truth, the"
            " instrumental is dB nearer than the untouched mixture; the sum is over the"
            " unseen songs."
        )
    )
    parser.add_argument("folder", type=Path, help="folder of the comparison")
    parser.add_argument("runs", nargs="*", help="names of runs; all if left out")
    parser.add_argument(
        "--songs",
        action="store_true",
        help="print every song of the runs' last step, or of --step",
    )
    parser.add_argument("--step", type=int)
    args = parser.parse_args(argv)
    runs = [args.folder / name for name in args.runs] or sorted(
        path.parent for path in args.folder.glob("*/check.jsonl")
    )
    for run in runs:
        if args.songs:
            tell_songs(run, args.step)
            continue
        rows = rows_of(run)
        for step in sorted({row["step"] for row in rows}):
            if args.step and step != args.step:
                continue
            for group, chosen in parted(
                [row for row in rows if row["step"] == step]
            ).items():
                four = four_of(chosen)
                cells = "  ".join(
                    f"{name} {value:+5.2f} ({count:>2})"
                    for name, (value, count) in four.items()
                )
                total = (
                    f"  sum {sum(value for value, _ in four.values()):+6.2f}"
                    if group == "unseen"
                    else ""
                )
                say(
                    f"{run.name:<16} {step:>6} {minutes_at(run, step):>5.1f} min "
                    f" {group:<12} {cells}{total}"
                )


if __name__ == "__main__":
    main()
