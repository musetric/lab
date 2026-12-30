from __future__ import annotations

import json
import statistics
from itertools import islice
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path

LOSSES = ("lead", "fx", "harmony", "backing", "instrumental")

GROUPS = {
    "instrumental, new singers": ("new singer", "instrumental"),
    "lead": ("singer", "lead"),
    "harmony": ("singer", "harmony"),
    "backing": ("singer", "backing"),
}

SPAN = 1000


def rows_of(path: Path, first: int | None = None) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as lines:
        return [json.loads(line) for line in islice(lines, first)]


def by_thousands(
    log: list[dict], names: tuple[str, ...] = LOSSES
) -> dict[int, dict[str, float]]:
    spans: dict[int, list[dict]] = {}
    for row in log:
        spans.setdefault((row["step"] - 1) // SPAN * SPAN + SPAN, []).append(row)
    full = max((len(rows) for rows in spans.values()), default=0)
    return {
        end: {
            name: statistics.mean(row[name] for row in rows)
            for name in names
            if name in rows[0]
        }
        for end, rows in spans.items()
        if len(rows) == full
    }


def by_kept_point(checked: list[dict]) -> dict[int, dict[str, tuple[float, int]]]:
    found: dict[int, dict[str, tuple[float, int]]] = {}
    for step in sorted({row["step"] for row in checked}):
        for told, (group, stem) in GROUPS.items():
            values = [
                row["db"][stem]
                for row in checked
                if row["step"] == step and group in row["group"] and (stem in row["db"])
            ]
            if values:
                found.setdefault(step, {})[told] = (
                    statistics.mean(values),
                    len(values),
                )
    return found


def same_examples(run: Path, other: Path, first: int = 200) -> float:
    pairs = list(
        zip(
            rows_of(run / "examples.jsonl", first),
            rows_of(other / "examples.jsonl", first),
            strict=False,
        )
    )
    return sum((one == two for one, two in pairs)) / max(1, len(pairs))
