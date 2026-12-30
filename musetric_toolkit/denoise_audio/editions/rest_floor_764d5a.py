# ruff: noqa: PLR0913, PLR2004
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from musetric_toolkit.denoise_audio import gates, noise_floor, tensors
from musetric_toolkit.denoise_audio.cells import smooth_in_time
from musetric_toolkit.denoise_audio.editions.cells_764d5a import even
from musetric_toolkit.denoise_audio.editions.rooms_764d5a import Turned as rooms_Turned
from musetric_toolkit.denoise_audio.editions.rooms_764d5a import (
    rooms_heard as rooms_rooms_heard,
)
from musetric_toolkit.denoise_audio.rest_floor import (
    GAP_ALONE_S,
    GAP_EVEN_DB,
    GAP_INSIDE,
    GAP_OCTAVE,
    GAP_TELLS_HZ,
    GAP_WITHIN_DB,
    GAPS_APART_S,
    GAPS_AT_LEAST,
    KNOWN_LEAST,
    OVER_THE_QUIETEST_DB,
    QUIET_APART_S,
    QUIET_AROUND_S,
    QUIET_HZ,
    QUIET_S,
    SILENT_DB,
    gates_that_hold,
    noise_in_the_rests,
    quiet_levels,
    room_grown_louder,
    rows_a_second,
    with_the_fade,
)
from musetric_toolkit.denoise_audio.tensors import array, fade, tensor


@tensors.carries("audio", "floors")
def not_from_breaths(
    audio: torch.Tensor,
    floors: torch.Tensor,
    known: np.ndarray,
    rate: int,
    takes: tuple[tuple[float, float], ...] = (),
) -> tuple[torch.Tensor, np.ndarray, float]:
    level, step, hertz = (
        quiet_levels(audio, rate),
        4 / QUIET_S,
        np.arange(noise_floor.BINS) * rate / noise_floor.SIZE,
    )
    made, told, high = (floors.clone(), known.copy(), 0.0)
    power, higher = (noise_floor.power_of(audio), fade(hertz, *GAP_TELLS_HZ))
    heard = smooth_in_time(level.mean(1) < SILENT_DB, 11) < 0.001
    learned = 10 * np.log10(
        np.stack(
            [
                array(floors[:, low:upper].mean(1))
                for low, upper in (np.searchsorted(hertz, band) for band in QUIET_HZ)
            ],
            1,
        )
        + 1e-20
    )
    for node in np.flatnonzero(known):
        begins, ends = next(
            ((begins, ends) for begins, ends in takes if begins <= node < ends),
            (0, len(known)),
        )
        around = slice(
            round(max(node - QUIET_AROUND_S, begins) * step),
            round(min(node + QUIET_AROUND_S, ends) * step) + 1,
        )
        places = np.flatnonzero(heard[around]) + around.start
        if not len(places):
            continue
        first = places[level[places].mean(1).argmin()]
        near = slice(max(0, first - 4000), first + 4000)
        begin, end = next(
            (run[0] + near.start, run[1] + near.start)
            for run in noise_floor.runs_of(
                heard[near] & (level[near] <= level[first] + GAP_EVEN_DB).all(1)
            )
            if run[0] <= first - near.start < run[1]
        )
        alone = end - begin >= GAP_ALONE_S * step
        away = places[np.abs(places - first) >= QUIET_APART_S * step]
        if not alone and (not len(away)):
            continue
        quietest = (
            np.median(level[begin:end], 0)
            if alone
            else np.maximum(level[first], level[away[level[away].mean(1).argmin()]])
        )
        over = float((learned[node] - quietest).max())
        high = max(high, over)
        if over <= OVER_THE_QUIETEST_DB:
            continue
        gaps = places[(level[places] < quietest + GAP_WITHIN_DB).all(1)]
        apart = 1 + int((np.diff(gaps) > GAPS_APART_S * step).sum()) if len(gaps) else 0
        tells = alone or apart >= GAPS_AT_LEAST
        if alone:
            gaps = np.arange(begin, end)[
                GAP_INSIDE : max(GAP_INSIDE + 1, end - begin - GAP_INSIDE)
            ]
        frames = np.unique(
            np.clip(
                np.round((gaps / step + QUIET_S / 2) * rate / noise_floor.HOP).astype(
                    int
                ),
                0,
                len(power) - 1,
            )
        )
        if not tells:
            made[node] = floors[node] * 10 ** ((OVER_THE_QUIETEST_DB - over) / 10)
        else:
            read = power[tensor(frames)].mean(0)
            if alone:
                read = (
                    higher * even(read[None], hertz, GAP_OCTAVE)[0]
                    + (1 - higher) * floors[node]
                )
            made[node] = torch.minimum(read, floors[node]).clamp(min=noise_floor.TINY)
    return (made, told, round(high, 1))


@dataclass(frozen=True)
class Floor:
    floors: torch.Tensor
    known: np.ndarray
    shutting: list[gates.Gate]
    over_the_quietest_db: float
    takes: list[dict]
    turned: rooms_Turned | None = None
    heard: dict | None = None


def floor_of(
    given: np.ndarray,
    audio: torch.Tensor,
    rate: int,
    sings: bool,
    rests_beside: list[np.ndarray] | None = None,
    told_noise: tuple[np.ndarray, int, np.ndarray] | None = None,
) -> Floor:
    found = noise_floor.noise_of(given, rate, sings=sings, only_the_floor=True)
    floors, known = noise_in_the_rests(
        noise_floor.power_of(audio), tensor(found.floor), found.known, rate
    )
    shutting = (
        gates_that_hold(audio, rate, gates.gates_of(given, rate)) if sings else []
    )
    over, heard = (0.0, None)
    if told_noise is not None:
        floors, known = rows_a_second(*told_noise, len(floors), rate)
    elif rests_beside is not None:
        inside = noise_floor.SIZE // noise_floor.HOP // 2
        alone = torch.cat(
            [
                noise_floor.power_of(tensor(np.asarray(rest, np.float32)))[
                    inside : -inside - 1
                ]
                for rest in rests_beside
            ]
        )
        floors, known = (
            alone.mean(0).clamp(min=noise_floor.TINY)[None].repeat(len(floors), 1),
            np.ones_like(known),
        )
    elif not shutting:
        floors, known, over = not_from_breaths(
            audio,
            floors,
            known,
            rate,
            tuple((take["from"], take["to"]) for take in found.told["takes"]),
        )
        floors, known = (
            room_grown_louder(audio, floors, known, rate),
            known & (known.mean() >= KNOWN_LEAST),
        )
        floors, known = with_the_fade(audio, floors, known, rate)
        heard = rooms_rooms_heard(given, rate, array(floors), known) if sings else None
        if heard:
            floors, known = (tensor(heard.floors), heard.known)
    return Floor(
        floors,
        known,
        shutting,
        over,
        found.told["takes"],
        heard.turned if heard else None,
        heard.told if heard else None,
    )
