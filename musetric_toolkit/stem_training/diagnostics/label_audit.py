from __future__ import annotations

from itertools import cycle

import numpy as np
import torch

from musetric_toolkit.stem_training.song_unet import RATE, STEMS

HALF = RATE // 2

CHUNK = 60

TINY = 1e-12

LEAD, SECOND, BAND = ((0, 1), (2, 3), (4,))

VOICES = LEAD + SECOND

SILENT, PLAYS, SOUNDS, BESIDE = (0.0001, 0.03, 0.01, 0.01)

FOUND_DB, WRONG, EFFECT_DB = (-30.0, 0.5, -25.0)

RISES_DB = 10

AGREE = 0.5
MINIMUM_SHARE_OF_INTERVAL = 0.5

GAP = 2

LEAST = {
    "voice in the band": 2,
    "voice goes to the band": 2,
    "lead and second change places": 4,
}

COUNTED = {
    "voice in the band": 4.0,
    "voice goes to the band": 4.0,
    "lead and second change places": 8.0,
}

IN_BAND, TO_BAND, SWAPPED, WET = (*LEAST, "effect on a dry lead")

TURNS = (IN_BAND, TO_BAND, IN_BAND, SWAPPED, IN_BAND, WET)


@torch.no_grad()
def products(true: torch.Tensor, found: torch.Tensor) -> np.ndarray:
    if (
        found.shape != true.shape
        or true.shape[:-1] != (len(STEMS), 2)
        or true.shape[-1] < HALF
    ):
        raise ValueError(
            "Expected aligned five-stem stereo tensors of at least 0.5 seconds"
        )
    return _gram([*true, *found], torch.promote_types(true.dtype, found.dtype))


@torch.no_grad()
def likeness(strange: list[torch.Tensor]) -> np.ndarray:
    if (
        not strange
        or strange[0].shape[-1] < HALF
        or any(
            one.shape != strange[0].shape or one.shape[:-1] != (2,) for one in strange
        )
    ):
        raise ValueError("Expected aligned stereo estimates of at least 0.5 seconds")
    return _gram(strange, torch.float32)


def _gram(strange: list[torch.Tensor], dtype: torch.dtype) -> np.ndarray:
    halves, parts = (strange[0].shape[1] // HALF, [])
    for start in range(0, halves, CHUNK):
        part = torch.stack(
            [
                one[:, start * HALF : min(start + CHUNK, halves) * HALF]
                for one in strange
            ]
        ).to(dtype)
        part = part.unflatten(2, (-1, HALF)).permute(2, 0, 1, 3).flatten(2)
        parts.append((part @ part.transpose(1, 2) / part.shape[2]).float().cpu())
    return torch.cat(parts).numpy()


def said(names: tuple[int, ...], true: bool) -> np.ndarray:
    row = np.zeros(2 * len(STEMS))
    row[[index + (0 if true else len(STEMS)) for index in names]] = 1
    return row


def between(look: np.ndarray, one: np.ndarray, other: np.ndarray) -> np.ndarray:
    return np.einsum("i,...ij,j->...", one, look, other)


def power(look: np.ndarray, names: tuple[int, ...], true: bool = True) -> np.ndarray:
    row = said(names, true)
    return np.maximum(between(look, row, row), 0)


def gone_to(
    look: np.ndarray, voice: tuple[int, ...], place: tuple[int, ...]
) -> np.ndarray:
    too_much = said(place, False) - said(place, True)
    return between(look, too_much, said(voice, True)) / np.maximum(
        power(look, voice), TINY
    )


def level(ratio: np.ndarray) -> np.ndarray:
    return 10 * np.log10(np.maximum(ratio, TINY))


def runs(steady: np.ndarray, least: int) -> list[tuple[int, int]]:
    joined: list[tuple[int, int]] = []
    for at in np.flatnonzero(steady):
        if joined and at - joined[-1][1] <= GAP:
            joined[-1] = (joined[-1][0], int(at) + 1)
        else:
            joined.append((int(at), int(at) + 1))
    return [(start, end) for start, end in joined if steady[start:end].sum() >= least]


def judged(  # noqa: PLR0913
    kind: str,
    wrong: np.ndarray,
    share: np.ndarray,
    start: int,
    end: int,
    names: list[str],
    judges: list[str],
    comparison: str | None = None,
) -> dict:
    strong = level(share[:, start:end].mean(1))
    against = wrong[:, start:end].mean(1) >= MINIMUM_SHARE_OF_INTERVAL
    sit = [names.index(judge) for judge in judges]
    middle = float(np.median(strong[sit]))
    late = names.index(comparison) if comparison is not None else None
    return {
        "kind": kind,
        "from": start / 2,
        "to": end / 2,
        "strong_db": round(middle, 1),
        "score": round(
            middle + 10 * np.log10(min((end - start) / 2, COUNTED.get(kind, 0.5))), 2
        ),
        "against": int(against[sit].sum()),
        "judges": len(judges),
        "by_weights": {
            name: round(float(db)) for name, db in zip(names, strong, strict=True)
        },
        "fades": late is not None and not against[late],
    }


def rows_of(  # noqa: PLR0913
    kind: str,
    wrong: np.ndarray,
    share: np.ndarray,
    names: list[str],
    judges: list[str],
    comparison: str | None = None,
    **more,
) -> list[dict]:
    agreed = wrong[[names.index(judge) for judge in judges]].mean(0) >= AGREE
    return [
        {**judged(kind, wrong, share, start, end, names, judges, comparison), **more}
        for start, end in runs(agreed, LEAST[kind])
    ]


def band_alone(truth: np.ndarray) -> tuple[np.ndarray, float, np.ndarray]:
    mixture = power(truth, VOICES + BAND)
    heard = mixture[mixture > 0].mean() if (mixture > 0).any() else 1.0
    return (
        mixture,
        heard,
        (power(truth, VOICES) < SILENT * heard) & (power(truth, BAND) > PLAYS * heard),
    )


def moved_places(
    taught: np.ndarray, higher: np.ndarray, others: np.ndarray
) -> tuple[list[dict], dict[str, int]]:
    taught, higher, others = (
        one.astype(np.float64) for one in (taught, higher, others)
    )
    mixture, _, alone = band_alone(taught)
    as_taught, as_moved, by_others = (
        level(power(look, VOICES, False) / np.maximum(mixture, TINY))
        for look in (taught, higher, others)
    )
    rises, falls = (
        alone & (one > FOUND_DB) & (one - other > RISES_DB)
        for one, other in ((as_moved, as_taught), (as_taught, as_moved))
    )
    rows = []
    for start, end in runs(rises, LEAST[IN_BAND]):
        at_taught, at_moved = (
            float(level((10 ** (one[start:end] / 10)).mean()))
            for one in (as_taught, as_moved)
        )
        rows.append(
            {
                "from": start / 2,
                "to": end / 2,
                "taught_db": round(at_taught, 1),
                "higher_db": round(at_moved, 1),
                "score": round(
                    at_moved + 10 * np.log10(min((end - start) / 2, COUNTED[IN_BAND])),
                    2,
                ),
                "judges_that_hear": int(
                    (
                        (by_others[:, start:end] > FOUND_DB).mean(1)
                        >= MINIMUM_SHARE_OF_INTERVAL
                    ).sum()
                ),
            }
        )
    return (
        rows,
        {
            "band_alone": int(alone.sum()),
            "rises": int(rises.sum()),
            "falls": int(falls.sum()),
            "heard_as_taught": int((alone & (as_taught > FOUND_DB)).sum()),
        },
    )


def places_of(
    song: dict,
    looks: dict[str, np.ndarray],
    judges: list[str],
    comparison: str | None = None,
) -> list[dict]:
    if not judges or len(set(judges)) != len(judges) or not set(judges) <= looks.keys():
        raise ValueError("The panel must name distinct available predictions")
    if comparison is not None and (comparison not in looks or comparison in judges):
        raise ValueError("The comparison model must be separate from the panel")
    who = (list(looks), judges, comparison)
    look = np.stack(list(looks.values())).astype(np.float64)
    n = len(STEMS)
    if not look.size or look.shape[2:] != (2 * n, 2 * n) or not np.isfinite(look).all():
        raise ValueError("Expected finite half-second product matrices")
    if not np.allclose(look[:, :, :n, :n], look[0, :, :n, :n]):
        raise ValueError("All estimates must use the same reference stems")
    heap, truth = ("voices" in song["stems"], look[0])
    mixture, heard, alone = band_alone(truth)
    beside = np.maximum(mixture, TINY)
    false = power(look, VOICES, False) / beside
    rows = rows_of(IN_BAND, alone & (level(false) > FOUND_DB), false, *who)

    def sounds(voice: tuple[int, ...]) -> np.ndarray:
        own = power(truth, voice)
        return own > np.maximum(SOUNDS * heard, BESIDE * mixture)

    asked = (
        {"voices": VOICES} if heap else {"lead": LEAD, "harmony": (2,), "backing": (3,)}
    )
    for name, voice in asked.items():
        lost = gone_to(look, voice, BAND)
        rows += rows_of(
            TO_BAND,
            sounds(voice) & (lost > WRONG),
            np.clip(lost, 0, 1) * power(truth, voice) / beside,
            *who,
            voice=name,
        )
    if not heap:
        sides = [
            (sounds(own), gone_to(look, own, other), power(truth, own))
            for own, other in ((LEAD, SECOND), (SECOND, LEAD))
        ]
        wrong = np.logical_or(*(there for there, _, _ in sides)) & np.logical_and(
            *(~there | (share > WRONG) for there, share, _ in sides)
        )
        moved = sum((np.clip(share, 0, 1) * own for _, share, own in sides)) / beside
        rows += rows_of(SWAPPED, wrong, moved, *who)
    if labelled_dry(song):
        rows += wet_row(look, *who)
    return [{"song": song["song"], **row} for row in rows]


def labelled_dry(song: dict) -> bool:
    return (
        bool(song.get("dry"))
        and (not song.get("rooms"))
        and ("dry_lead" in song["stems"])
    )


def wet_row(
    look: np.ndarray, names: list[str], judges: list[str], comparison: str | None = None
) -> list[dict]:
    found = power(look, (1,), False).sum(1) / np.maximum(
        power(look, LEAD, False).sum(1), TINY
    )
    share = np.repeat(found[:, None], look.shape[1], 1)
    row = judged(
        WET,
        level(share) > EFFECT_DB,
        share,
        0,
        look.shape[1],
        names,
        judges,
        comparison,
    )
    return [row] if row["against"] >= AGREE * len(judges) else []


def in_turns(rows: list[dict]) -> list[dict]:
    if any(row["kind"] not in TURNS for row in rows):
        raise ValueError("Unknown review category")
    waiting = {
        kind: sorted(
            (row for row in rows if row["kind"] == kind), key=lambda row: -row["score"]
        )
        for kind in dict.fromkeys(TURNS)
    }
    listed = []
    for kind in cycle(TURNS):
        if len(listed) == len(rows):
            return listed
        if waiting[kind]:
            listed.append(waiting[kind].pop(0))


def number_among(row: dict, rows: list[dict]) -> int:
    return next(
        (place for place, other in enumerate(in_turns([*rows, row]), 1) if other is row)
    )


def laid_places(look: np.ndarray, plants: list[dict]) -> tuple[list[float], int, int]:
    mixture, _, _ = band_alone(look)
    said_so = level(power(look, VOICES, False) / np.maximum(mixture, TINY))
    laid = np.zeros(len(said_so), dtype=bool)
    heard = []
    for plant in plants:
        there = slice(int(2 * plant["from"]), int(2 * plant["to"]))
        laid[there] = True
        heard.append(float((said_so[there] > FOUND_DB).mean()))
    _, _, alone = band_alone(look)
    clean = alone & ~laid
    return (heard, int((clean & (said_so > FOUND_DB)).sum()), int(clean.sum()))
