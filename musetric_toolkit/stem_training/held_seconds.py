from __future__ import annotations

import json
from functools import cache
from typing import TYPE_CHECKING

from musetric_toolkit.stem_training.manifest import CATALOG
from musetric_toolkit.stem_training.real_seconds import RATE, STEP, sounds_in

if TYPE_CHECKING:
    from pathlib import Path

    import torch

PLACES, MOST_HELD = (CATALOG / "held_seconds.json", 0.25)
OVER_THE_QUARTER: tuple[str, ...] = ()
NOISE, CLEAN_SOUND, BOTH = USES = ("noise", "clean sound", "both")


@cache
def listed(path: Path | None = None) -> list[dict]:
    path = PLACES if path is None else path
    rows = json.loads(path.read_text(encoding="utf-8"))

    def named(row):
        return row["voice"].count(".") == 1 or (
            row["voice"].count(".") == 0 and row.get("forbids") == NOISE
        )

    if wrong := [
        row
        for row in rows
        if not (
            named(row)
            and 0 <= row["from"] < row["to"]
            and row["reason"]
            and (row.get("forbids", BOTH) in USES)
        )
    ]:
        raise SystemExit(
            f"{path.name}: a held stretch needs a voice as song.stem, or a whole take of which it forbids the noise, from before to, a reason, and for what it forbids one of {', '.join(USES)}: {wrong}"  # noqa: E501
        )
    return rows


def that_forbid(use: str, rows: list[dict] | None = None) -> list[dict]:
    return [
        row
        for row in (listed() if rows is None else rows)
        if row.get("forbids", BOTH) in (use, BOTH)
    ]


def held_in(
    song: str, stem: str, cut: str = "", rows: list[dict] | None = None
) -> list[list[float]]:
    return sorted(
        [row["from"], row["to"]]
        for row in that_forbid(CLEAN_SOUND, rows)
        if row["voice"] == f"{song}.{stem}" and (not cut or row.get("of", cut) == cut)
    )


def share_held(wave: torch.Tensor, held: list[list[float]]) -> float:
    sings = sounds_in(wave.mean(0))
    free = sings.clone()
    for first, last in held:
        free[int(first * RATE / STEP) : -int(-last * RATE // STEP)] = False
    return 1 - float(free.sum()) / float(sings.sum()) if sings.any() else 0.0


def too_much_held(wave: torch.Tensor, held: list[list[float]], voice: str = "") -> str:
    share = share_held(wave, held) if held and voice not in OVER_THE_QUARTER else 0.0
    return (
        f"{share:.0%} of its singing is held by {PLACES.name}, and at most {MOST_HELD:.0%} may be"  # noqa: E501
        if share > MOST_HELD
        else ""
    )


def still_there(
    row: dict, cut: str, rows: list[dict] | None = None
) -> list[list[float]]:
    return [
        [first, last]
        for first, last in held_in(row["song"], row["track"], cut, rows)
        if not any(
            (start <= first and last <= end for start, end, *_ in row.get("out", ()))
        )
    ]
