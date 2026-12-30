from __future__ import annotations

from math import comb

import numpy as np

SURE = 0.95
CLOSED_AT, HOLE_AT = (0.2, 1 / 3)
FAULT = 0.1
HEIGHTS = (
    (0, "under 147 Hz, D3"),
    (147, "147 to 262, D3 to C4"),
    (262, "262 to 349, C4 to F4"),
    (349, "349 to 523, F4 to C5"),
    (523, "over 523 Hz, C5"),
)


def at_most(tested: int, faulty: int, sure: float = SURE) -> float:
    if faulty >= tested:
        return 1.0
    low, high = (faulty / max(tested, 1), 1.0)
    for _ in range(50):
        chance = (low + high) / 2
        seen = sum(
            comb(tested, k) * chance**k * (1 - chance) ** (tested - k)
            for k in range(faulty + 1)
        )
        low, high = (chance, high) if seen > 1 - sure else (low, chance)
    return high


def state(tested: int, faulty: int) -> str:
    if not tested:
        return "not looked at"
    if faulty / tested >= HOLE_AT:
        return "**hole**"
    return "closed" if round(at_most(tested, faulty), 3) <= CLOSED_AT else "thin"


def judged(people: dict[str, float]) -> tuple[int, int]:
    return (len(people), sum(value > FAULT for value in people.values()))


def percent(value: float | None) -> str:
    return "-" if value is None else f"{100 * value:.0f}%"


def mean(values) -> float | None:
    values = list(values)
    return float(np.mean(values)) if values else None


def step_of(value: float, steps: tuple) -> str:
    return [name for least, name in steps if value >= least][-1]


def table(head: list[str], rows: list[list]) -> str:
    return "\n".join(
        [
            "| " + " | ".join(head) + " |",
            "|" + " --- |" * len(head),
            *("| " + " | ".join(map(str, row)) + " |" for row in rows),
        ]
    )


def cell(people: dict[str, float]) -> list[str]:
    tested, faulty = judged(people)
    return [
        f"{faulty} of {tested}" if tested else "-",
        percent(mean(people.values())),
        percent(at_most(tested, faulty)) if tested else "-",
        state(tested, faulty),
    ]


def named(whole: str, without: dict[str, str]) -> str:
    alone = [band for band, rest in without.items() if whole == state(1, 1) != rest]
    return f"fails over {' and '.join(alone)}" if alone else whole
