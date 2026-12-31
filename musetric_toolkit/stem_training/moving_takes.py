from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from musetric_toolkit.stem_training.coverage_probe import (
    SOUNDING,
    densest,
    leveled,
    power,
)
from musetric_toolkit.stem_training.markers import MOVES
from musetric_toolkit.stem_training.separate import DATA
from musetric_toolkit.stem_training.solo_probe import KEPT, rows_of
from musetric_toolkit.stem_training.song_unet import RATE
from musetric_toolkit.stem_training.tuning import (
    STEP_S,
    Line,
    line_of,
    movement,
    notes_held,
    sings_a_line,
)
from musetric_toolkit.stem_training.voice_levels import read

SOUNDS = KEPT / "sounds.jsonl"
WORKERS, SHUFFLINGS, SURE = 2, 10000, 0.05
PIECE_S, LEAST_LINE_S, SAME_CENTS, SAME_HALF = 16, 1, 50, 0.5
NOTHING_HELD = dict.fromkeys(
    ("moves", "held_s", "with_changes", "slow", "vibrato", "tremble", "rate", "change"),
    0.0,
)


def ranks(values: np.ndarray) -> np.ndarray:
    order = np.sort(values)
    return (
        np.searchsorted(order, values, "left")
        + np.searchsorted(order, values, "right")
        - 1
    ) / 2


def without(values: np.ndarray, groups: np.ndarray) -> np.ndarray:
    return values - np.array([values[groups == group].mean() for group in groups])


def correlation(one: np.ndarray, other: np.ndarray) -> float:
    one, other = one - one.mean(), other - other.mean()
    whole = np.sqrt((one @ one) * (other @ other))
    return float(one @ other / whole) if whole else 0.0


def goes_together(
    one: np.ndarray, other: np.ndarray, groups: np.ndarray | None = None
) -> tuple[float, float]:
    draw = np.random.default_rng(0)
    groups = (
        np.zeros(len(one), int)
        if groups is None
        else np.unique(groups, return_inverse=True)[1]
    )
    one, other = without(ranks(one), groups), without(ranks(other), groups)
    found, by_group = correlation(one, other), np.argsort(groups, kind="stable")
    chance = 0
    for _ in range(SHUFFLINGS):
        mixed = np.empty(len(other))
        mixed[by_group] = other[np.lexsort((draw.random(len(other)), groups))]
        chance += correlation(one, mixed) >= found - 1e-12
    return found, chance / SHUFFLINGS


def movement_of(file: str, seconds: int) -> dict[str, float]:
    wave = leveled(densest(read(DATA / file), seconds)).double().numpy()
    line = line_of(wave.mean(0))
    height = (
        round(float(np.median(line.hertz[line.voiced]))) if line.voiced.any() else 0
    )
    moves = {
        part: round(value, 3)
        for part, value in (movement(wave) or NOTHING_HELD).items()
    }
    return {"line": round(sings_a_line(wave), 3), "height": height, **moves}


def measured(sources: list[dict], seconds: int) -> list[dict]:
    kept, sounds = (
        {row["sha256"]: row for row in rows_of(path)} for path in (MOVES, SOUNDS)
    )
    asked = [source for source in sources if source["sha256"] not in kept]
    if not asked:
        return [kept[source["sha256"]] for source in sources]
    MOVES.parent.mkdir(parents=True, exist_ok=True)
    with (
        ProcessPoolExecutor(WORKERS) as pool,
        MOVES.open("a", encoding="utf-8") as file,
    ):
        files = [source["file"] for source in asked]
        for source, told in zip(
            asked, pool.map(movement_of, files, [seconds] * len(asked)), strict=True
        ):
            about = {key: source[key] for key in ("sha256", "name", "kind", "player")}
            height = sounds.get(source["sha256"], told)["height"]
            rest = {part: value for part, value in told.items() if part != "height"}
            kept[source["sha256"]] = row = {**about, "height": height, **rest}
            file.write(json.dumps(row) + "\n")
    return [kept[source["sha256"]] for source in sources]


def own_pitch(note: dict[str, float], line: Line) -> bool:
    during = (line.at >= note["at"]) & (line.at < note["at"] + note["seconds"])
    cents = 1200 * np.log2(np.maximum(line.hertz[during], 1) / note["hertz"])
    apart = np.abs((cents + 600) % 1200 - 600)
    return bool(
        during.any()
        and np.mean(line.voiced[during] & (apart < SAME_CENTS)) >= SAME_HALF
    )


def notes_in(wave: np.ndarray, others: list[np.ndarray]) -> list[dict[str, float]]:
    line = line_of(wave.mean(0))
    if line.voiced.sum() * STEP_S < LEAST_LINE_S:
        return []
    lines = [line_of(other.mean(0)) for other in others if np.abs(other).max() > 0]
    return [
        {
            **{part: round(value, 3) for part, value in note.items()},
            "shared": any(own_pitch(note, other) for other in lines),
        }
        for note in notes_held(wave)
    ]


def followed(song: str, what: str, files: dict[str, str]) -> dict:
    waves = {stem: read(DATA / file).double().numpy() for stem, file in files.items()}
    wave = waves[what]
    others = [
        other
        for stem, other in waves.items()
        if stem != what and what == "instrumental"
    ]
    long, notes = PIECE_S * RATE, []
    for begin in range(0, wave.shape[1] - RATE, long):
        piece = wave[:, begin : begin + long]
        if np.abs(piece).max() > 0:
            beside = [other[:, begin : begin + long] for other in others]
            notes += [
                {**note, "at": round(begin / RATE + note["at"], 2)}
                for note in notes_in(piece, beside)
            ]
    loud = power(read(DATA / files[what]), RATE)
    return {
        "song": song,
        "what": what,
        "sounds": int((loud > SOUNDING * loud.max()).sum()),
        "notes": [
            [
                note["at"],
                note["seconds"],
                round(note["hertz"], 1),
                note["strays"],
                note["shared"],
            ]
            for note in notes
        ],
    }
