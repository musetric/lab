from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np

SEVERAL = 3

AXES = ("singer", "player", "style", "instrument")


def traits_of(
    songs: list[dict], outlook: dict, kinds: dict
) -> dict[str, dict[str, set[str]]]:
    styles = {
        recording["song"]: {recording["style"]}
        for recording in outlook["recordings"]
        if "song" in recording and "style" in recording
    }
    instruments = {song["song"]: set(song["band"]) for song in kinds["songs"]}
    return {
        "singer": {
            song["song"]: set(song["heard"]["voices"]) or {song["singer"]}
            for song in songs
        },
        "player": {song["song"]: set(song["heard"]["band"]) for song in songs},
        "style": styles,
        "instrument": instruments,
    }


def counted(
    parts: dict[str, list[str]], of: dict[str, set[str]]
) -> dict[str, list[int]]:
    held = [
        Counter(name for song in songs for name in of.get(song, ()))
        for songs in parts.values()
    ]
    return {
        name: [count[name] for count in held] for name in sorted(set().union(*held))
    }


def one_sided(
    parts: dict[str, list[str]],
    traits: dict[str, dict[str, set[str]]],
    several: int = SEVERAL,
) -> list[tuple[str, str, list[int]]]:
    return [
        (axis, name, counts)
        for axis in AXES
        for name, counts in sorted(
            counted(parts, traits.get(axis, {})).items(),
            key=lambda row: (-max(row[1]), row[0]),
        )
        if max(counts) >= several and counts.count(0) == len(counts) - 1
    ]


COUNTED = ("songs", "minutes", "harmony", "backing")

TRIES = 4000

MORE_UNEVEN = 0.01

HEARD_AXES = ("style", "instrument")


def counts_of(song: dict) -> np.ndarray:
    stems = song["stems"]
    return np.array(
        [
            1,
            max(stem.get("sounds") or 0 for stem in stems.values()) / 60,
            "double_harmony" in stems,
            "backing" in stems,
        ],
        dtype=float,
    )


def missing_somewhere(
    parts: list[list[str]], traits: dict[str, dict[str, set[str]]]
) -> list[str]:
    named = {str(number): part for number, part in enumerate(parts)}
    return [
        name
        for axis in HEARD_AXES
        for name, counts in counted(named, traits.get(axis, {})).items()
        if sum(counts) > 1 and 0 in counts
    ]


def by_singer(songs: list[dict]) -> dict[str, np.ndarray]:
    if len({row["song"] for row in songs}) != len(songs):
        raise ValueError("Expected distinct song IDs")
    if any(
        not isinstance(row.get("singer"), str) or not row["singer"].strip()
        for row in songs
    ):
        raise ValueError("Expected a singer for each song")
    singers = defaultdict(list)
    for song in songs:
        singers[song["singer"]].append(song)
    held = {
        singer: np.sum([counts_of(song) for song in theirs], axis=0)
        for singer, theirs in singers.items()
    }
    if any(not np.isfinite(row).all() or row.min() < 0 for row in held.values()):
        raise ValueError("Expected finite nonnegative durations")
    return held


def drawn(  # noqa: PLR0913
    songs: list[dict],
    parts: int,
    of_each: int,
    seed: int,
    tries: int = TRIES,
    traits: dict[str, dict[str, set[str]]] | None = None,
) -> list[list[str]]:
    if not songs or not 1 <= of_each < parts or tries < 1:
        raise ValueError(
            "Expected songs, at least two folds and a positive trial count"
        )
    held, draw = by_singer(songs), np.random.default_rng(seed)

    def named(picked: dict[str, np.ndarray]) -> list[list[str]]:
        return [
            [song["song"] for song in songs if part in picked[song["singer"]]]
            for part in range(parts)
        ]

    whole = np.maximum(sum(held.values()) * of_each / parts, 1e-09)
    best = float("inf")
    candidates: dict[int, tuple[float, dict[str, np.ndarray]]] = {}
    for _ in range(tries):
        order = sorted(
            held, key=lambda singer: -held[singer][0] * draw.uniform(0.5, 1.5)
        )
        loads, picked = (np.zeros((parts, len(COUNTED))), {})
        for singer in order:
            wanted = (((loads + held[singer]) / whole) ** 2).sum(1) + draw.uniform(
                0, 0.05, parts
            )
            picked[singer] = np.argsort(wanted)[:of_each]
            loads[picked[singer]] += held[singer]
        uneven = float(np.square(loads / whole - 1).sum())
        best = min(best, uneven)
        if uneven <= best + MORE_UNEVEN:
            missing = len(missing_somewhere(named(picked), traits)) if traits else 0
            if missing not in candidates or uneven < candidates[missing][0]:
                candidates[missing] = uneven, picked
    score = min(
        missing
        for missing, (uneven, _) in candidates.items()
        if uneven <= best + MORE_UNEVEN
    )
    return named(candidates[score][1])
