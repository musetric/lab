from __future__ import annotations

import csv
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path

STRICT, SOFT, MEASURED, GOOD_REST, MUSIC_REST, UNKNOWN_REST, OUT = KINDS = (
    "strict",
    "soft by the band",
    "by the measured level",
    "rest good",
    "rest music",
    "rest not known",
    "out",
)
SUNG, SILENCED = ((STRICT, SOFT, MEASURED, OUT), (MUSIC_REST, UNKNOWN_REST))
BESIDE_SINGING_S, MAY_TEACH = (0.3, "may teach")


def table(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file, delimiter="\t"))


def voices_of(path: Path) -> dict[str, dict]:
    return {
        row["voice"]: row
        for row in table(path.with_name(path.name.replace("seconds", "voices")))
    }


def fault_of_voice(row: dict | None, original: str, word: dict) -> str:
    if row is None:
        return "nobody has asked which of its seconds count"
    if row["of"] != original:
        return "its seconds were read on another file"
    if row["group"] != MAY_TEACH:
        return f"headphones: {row['group']}"
    if row["layer"] and word.get("layer") != row["layer"]:
        return (
            f"its seconds count only once {row['layer']} is out of "
            f"it, and no word says so of this cut"
        )
    return ""


def seconds_of(path: Path) -> dict[str, list[dict]]:
    voices: dict[str, list[dict]] = {}
    for row in table(path):
        voices.setdefault(row["voice"], []).append(
            {"from": float(row["from"]), "to": float(row["to"]), "kind": row["kind"]}
        )
    for voice, rows in voices.items():
        if strange := sorted({row["kind"] for row in rows} - set(KINDS)):
            raise SystemExit(
                f"{path}: {voice} has kinds that nobody knows: {', '.join(strange)}"
            )
        ends = [0.0, *(row["to"] for row in rows)]
        if any(
            (
                row["from"] != end or row["to"] <= row["from"]
                for row, end in zip(rows, ends, strict=False)
            )
        ):
            raise SystemExit(
                f"{path}: the rows of {voice} leave a gap or lie over one another"
            )
    return voices


def spans_of(rows: list[dict]) -> dict[str, list[list[float]]]:
    def of(kinds):
        return [[row["from"], row["to"]] for row in rows if row["kind"] in kinds]

    rests, beside = ([], [])
    for before, row, after in zip([None, *rows], rows, [*rows[1:], None], strict=False):
        if row["kind"] not in SILENCED:
            continue
        if rests and rests[-1][1] == row["from"]:
            rests[-1][1] = row["to"]
        else:
            rests.append([row["from"], row["to"]])
        if before and before["kind"] in SUNG:
            beside.append([row["from"], min(row["to"], row["from"] + BESIDE_SINGING_S)])
        if after and after["kind"] in SUNG:
            beside.append([max(row["from"], row["to"] - BESIDE_SINGING_S), row["to"]])
    return {
        "dropped": sorted([*of((OUT,)), *beside]),
        "soft": of((SOFT,)),
        "measured": of((MEASURED,)),
        "silent": rests,
    }
