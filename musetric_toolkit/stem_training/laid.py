# ruff: noqa: PLR2004
from __future__ import annotations

import math

import numpy as np
import torch
from torch.nn import functional

from musetric_toolkit.stem_training.examples import FULL, decibels, turned
from musetric_toolkit.stem_training.song_unet import RATE

FRAME_S = 0.05
SUNG_DB, ANY_DB = (-30.0, -45.0)
JOINED_S, LEAST_SUNG_S = (0.3, 0.5)
AWAY_S, LEAST_PAUSE_S = (2.0, 1.0)
KINDS = (("through", 0.64), ("edge", 0.18), ("alone", 0.18))
UNDER_DB = {"through": (0.0, 6.0), "edge": (0.0, 18.0), "alone": (0.0, 24.0)}
OVER, OVER_DB = (1 / 3, (0.0, 6.0))
INSIDE_S, OUTSIDE_S, HELD_S, HELD_FROM_S = ((0.3, 2.0), (0.6, 4.0), 0.6, (-0.5, 0.2))
ALONE_S, SOUNDS_S, TRIES = ((1.0, 6.0), 4.0, 8)
FADES_S = (0.02, 0.5)
MOVED = (2.0, 5.0)
MOST_RAISED_DB = 20.0
MARGIN = RATE // 10


def sung_level(voice: torch.Tensor) -> float:
    power = functional.avg_pool1d(voice.square().mean(0, keepdim=True), RATE // 10)[0]
    return float(power[power >= power.max() * decibels(-50)].mean().sqrt())


def stretches(
    voices: torch.Tensor, loud: float, db: float
) -> list[tuple[float, float]]:
    frame = round(FRAME_S * RATE)
    power = functional.avg_pool1d(voices.float().square().mean(1), frame).amax(0)
    sounds = torch.nonzero(power > loud**2 * 10 ** (db / 10)).flatten().tolist()
    found: list[list[int]] = []
    for at in sounds:
        if found and (at - found[-1][1]) * FRAME_S <= JOINED_S:
            found[-1][1] = at + 1
        else:
            found.append([at, at + 1])
    return [(begin * FRAME_S, end * FRAME_S) for begin, end in found]


def edges_of(
    sung: list[tuple[float, float]], length: float
) -> list[tuple[float, bool]]:
    sung = [(begin, end) for begin, end in sung if end - begin >= LEAST_SUNG_S]
    ends = [
        (end, True)
        for (_, end), after in zip(
            sung, [begin for begin, _ in sung[1:]] + [math.inf], strict=False
        )
        if after - end >= OUTSIDE_S[0] and end + OUTSIDE_S[0] <= length
    ]
    begins = [
        (begin, False)
        for (begin, _), before in zip(
            sung, [-math.inf] + [end for _, end in sung], strict=False
        )
        if begin - before >= OUTSIDE_S[0] and begin >= OUTSIDE_S[0]
    ]
    return sorted(ends + begins)


def pauses_of(
    heard: list[tuple[float, float]], before: float, length: float, after: float
) -> list[tuple[float, float]]:
    begins = [-math.inf if before == 0 else -AWAY_S] + [end for _, end in heard]
    ends = [begin for begin, _ in heard] + [math.inf if after == 0 else length + AWAY_S]
    free = [
        (max(0.0, begin + AWAY_S), min(length, end - AWAY_S))
        for begin, end in zip(begins, ends, strict=False)
    ]
    return [(begin, end) for begin, end in free if end - begin >= LEAST_PAUSE_S]


def one_of(draw: np.random.Generator, among: list):
    return among[int(draw.integers(len(among)))]


def point_in(
    draw: np.random.Generator, passages: list[list[float]]
) -> tuple[list[float], float]:
    long = np.array([end - begin for begin, end in passages])
    passage = passages[int(draw.choice(len(passages), p=long / long.sum()))]
    return (passage, float(draw.uniform(*passage)))


def drawn_piece(  # noqa: PLR0913
    draw: np.random.Generator,
    tracks: list[dict],
    edges: list[tuple[float, bool]],
    pauses: list[tuple[float, float]],
    length: float,
    moved: float,
) -> dict:
    pick, kinds = (draw.random(), np.cumsum([share for _, share in KINDS]))
    kind = KINDS[min(int(np.searchsorted(kinds, pick, "right")), len(KINDS) - 1)][0]
    holding = [track for track in tracks if track["held"] or track.get("spots")]
    if kind == "alone" and (not pauses):
        kind = "edge"
    if kind == "edge" and (not (edges and holding)):
        kind = "alone" if pauses else "through"
    track = one_of(draw, holding if kind == "edge" else tracks)
    spot = one_of(draw, track["spots"]) if track.get("spots") else None
    semitones = (
        float(draw.uniform(*MOVED)) * (1 if draw.random() < 0.5 else -1)
        if draw.random() < moved
        else 0.0
    )
    semitones = spot[2] if spot else semitones
    faster, begin, end = (2 ** (semitones / 12), 0.0, length)
    over = (
        draw.uniform(*OVER_DB)
        if kind == "through" and draw.random() < OVER
        else -draw.uniform(*UNDER_DB[kind])
    )
    if kind == "through":
        most = -1.0
        for _ in range(TRIES):
            _, point = point_in(draw, track["sounds"])
            there = point - draw.uniform(0, length) * faster
            sounds = (
                sum(
                    (
                        max(0.0, min(there + length * faster, last) - max(there, first))
                        for first, last in track["sounds"]
                    )
                )
                / faster
            )
            if sounds > most:
                at, most = (there, sounds)
            if most >= SOUNDS_S:
                break
    elif kind == "edge":
        (edge, after), held = (
            one_of(draw, edges),
            float(draw.uniform(*spot[:2]) if spot else one_of(draw, track["held"])),
        )
        inside, outside, late = (
            draw.uniform(*INSIDE_S),
            draw.uniform(*OUTSIDE_S),
            draw.uniform(*HELD_FROM_S),
        )
        long = HELD_S / faster
        stands = edge + late if after else edge - late - long
        begin, end = (
            (edge - inside, edge + outside)
            if after
            else (edge - outside, edge + inside)
        )
        begin, end = (
            max(0.0, min(begin, stands)),
            min(length, max(end, stands + long)),
        )
        at = held - (stands - begin) * faster
    else:
        first, last = one_of(draw, pauses)
        long = min(draw.uniform(*ALONE_S), last - first)
        begin = draw.uniform(first, max(first, last - long))
        end, (passage, _) = (begin + long, point_in(draw, track["sounds"]))
        at = (
            draw.uniform(*spot[:2]) - draw.uniform(0, long) * faster
            if spot
            else draw.uniform(passage[0], max(passage[0], passage[1] - long * faster))
        )
    fades = (
        [0.0, 0.0]
        if kind == "through"
        else [
            round(float(some), 3) for some in np.exp(draw.uniform(*np.log(FADES_S), 2))
        ]
    )
    return {
        "kind": kind,
        "track": track["name"],
        "at_s": round(float(at), 3),
        "semitones": round(semitones, 2),
        "begin_s": round(float(begin), 3),
        "end_s": round(float(end), 3),
        "fades_s": fades,
        "over_db": round(float(over), 1),
    }


def piece_of(
    wave: torch.Tensor, row: dict, window: int, device: torch.device
) -> torch.Tensor:
    begin, end = (round(row["begin_s"] * RATE), min(round(row["end_s"] * RATE), window))
    long, faster = (end - begin, 2 ** (row["semitones"] / 12))
    margin = math.ceil(MARGIN * faster)
    first, last = (
        round(row["at_s"] * RATE) - margin,
        round(row["at_s"] * RATE) + math.ceil((long + MARGIN) * faster) + margin,
    )
    cut = (
        wave[:, max(0, first) : max(0, last)].to(device, non_blocking=True).float()
        / FULL
    )
    cut = functional.pad(
        cut, (max(0, -first), max(0, last - first - max(0, -first) - cut.shape[1]))
    )
    read = turned(cut, row["semitones"])
    read = read[:, round(margin * read.shape[1] / cut.shape[1]) :][:, :long]
    for fade, side in zip(row["fades_s"], (1, -1), strict=False):
        if size := min(round(fade * RATE), long):
            rise = functional.pad(
                torch.sin(
                    torch.linspace(0, math.pi / 2, size, device=read.device)
                ).square(),
                (0, long - size),
                value=1.0,
            )
            read = read * (rise if side == 1 else rise.flip(0))
    return functional.pad(read, (begin, window - begin - read.shape[1]))


def as_loud(piece: torch.Tensor, loud: float, over_db: float) -> float:
    theirs = sung_level(piece)
    return (
        min(loud / theirs * decibels(over_db), decibels(MOST_RAISED_DB))
        if theirs > 0 and math.isfinite(theirs)
        else 0.0
    )
