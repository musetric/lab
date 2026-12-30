# ruff: noqa: PLR0913, PLR2004
import itertools
from dataclasses import dataclass

import numpy as np
import torch

from musetric_toolkit.denoise_audio import gates, noise_floor, rooms, straight, tensors
from musetric_toolkit.denoise_audio.cells import (
    CHUNK,
    DIES_FRAMES,
    HOP,
    REST_EDGES_HZ,
    ROOM_AROUND_S,
    ROOM_LEAST_S,
    SHUT_TIMES,
    at_rest,
    blocks_of,
    decibels,
    dying_tones_out,
    even,
    falls_in_every_rest,
    levels_in,
    lowest_partial,
    over_the_floor,
    pieces_of,
    second_of_frames,
    smooth_in_time,
)
from musetric_toolkit.denoise_audio.tensors import array, boxed, fade, padded, tensor

MIDDLE_TO_MEAN, REST_ROUNDS, REST_NEAR_S, MOST_OVER_FLOOR, CLIPPED_AT = (
    1.8,
    4,
    ((8.0, 1.5), (16.0, 1.5), (32.0, 1.5), (1e5, 1.5), (1e5, 0.5)),
    5.0,
    8.0,
)
ROOM_HZ, ROOM_LOW_HZ, ROOM_SMOOTH_S = (
    ((150, 300), (300, 600), (600, 1200), (1200, 2400), (2400, 4800), (4800, 9600)),
    (40, 150),
    0.05,
)
ROOM_MOST_DB, ROOM_ALIKE_DB, ROOM_STILL_DB, ROOM_FROM_DB, ROOM_SURE_DB = (
    6.5,
    3.5,
    1.4,
    1.5,
    1.0,
)
MEAN_OVER_LOG_DB = 2.5
ROOM_SIDE_S = 1.5
QUIET_HZ, QUIET_S, QUIET_AROUND_S, QUIET_APART_S = (
    ((150.0, 600.0), (600.0, 2000.0), (2000.0, 6000.0), (6000.0, 12000.0)),
    0.04,
    15.0,
    2.0,
)
GAP_EVEN_DB, GAP_ALONE_S, GAP_INSIDE, GAP_OCTAVE, GAP_TELLS_HZ = (
    6.0,
    0.12,
    3,
    1 / 6,
    (110.0, 200.0),
)
KNOWN_LEAST = 0.05
FADE_FALLS_DB, FADE_LEAST_S, FADE_ALIKE_DB = 4.0, 3, 6.0
OVER_THE_QUIETEST_DB, GAP_WITHIN_DB, GAPS_AT_LEAST, GAPS_APART_S = 7.0, 3.0, 3, 0.3
(
    HERE_S,
    HERE_QUANTILE,
    HERE_OVER_DB,
    HERE_RUN,
    HERE_RUNS,
    HERE_APART_S,
    HERE_AGREES_DB,
    HERE_LEAST_S,
    HERE_LOUD,
) = (12.0, 0.04, 3.0, 5, 3, 1.0, 2.0, 0.5, 0.95)
HERE_HIGHEST_DB, SILENT_DB, HERE_UNDER_LOUD_DB = 9.0, -125.0, 15.0
NODES_AT_ONCE = 32
GATED_REST_S, GATED_LEAST, HEARD_AT_LEAST = 0.4, 1 / 3, 2e-6


def mean_of_rests(
    power: torch.Tensor, floors: torch.Tensor, rest: np.ndarray, rate: int
) -> torch.Tensor:
    step, made, hertz, blocks = (
        rate / noise_floor.HOP,
        floors.clone(),
        np.arange(noise_floor.BINS) * rate / noise_floor.SIZE,
        blocks_of(np.flatnonzero(rest > 0.5)),
    )
    falls, chosen = (
        falls_in_every_rest(
            levels_in(power, blocks), blocks[:, 0], DIES_FRAMES * noise_floor.HOP / rate
        ),
        {},
    )
    for node in range(len(floors)):
        for near, least in REST_NEAR_S:
            around = slice(
                max(0, round((node - near) * step)), round((node + near) * step) + 1
            )
            frames = np.flatnonzero(rest[around] > 0.5) + around.start
            if len(frames) >= least * step:
                chosen[node] = frames
                break
    for first in range(0, len(chosen), NODES_AT_ONCE):
        nodes = list(chosen)[first : first + NODES_AT_ONCE]
        means = torch.stack(
            [
                torch.minimum(
                    power[tensor(chosen[node])], CLIPPED_AT * floors[node]
                ).mean(0)
                for node in nodes
            ]
        )
        made[tensor(np.array(nodes))] = dying_tones_out(
            power, [chosen[node] for node in nodes], means, hertz, falls
        )
    return made


def rests_that_agree(level: np.ndarray, apart: int) -> np.ndarray:
    total = level.mean(1)
    marks, heard = np.zeros(len(level), bool), total > SILENT_DB
    if not heard.any():
        return marks
    low = total < min(
        np.quantile(total[heard], HERE_QUANTILE) + HERE_OVER_DB,
        np.quantile(total[heard], HERE_LOUD) - HERE_UNDER_LOUD_DB,
    )
    runs = [
        (first, last)
        for first, last in noise_floor.runs_of(low & heard)
        if last - first >= HERE_RUN
    ]
    if not runs:
        return marks
    means = np.stack([level[first:last].mean(0) for first, last in runs])
    away = np.sqrt(np.square(means - np.median(means, 0)).mean(1))
    kept = [run for run, off in zip(runs, away, strict=False) if off <= HERE_AGREES_DB]
    places, last_place = 0, -apart
    for first, last in kept:
        marks[first:last] = True
        if first - last_place >= apart:
            places, last_place = places + 1, last
    return marks if places >= HERE_RUNS else np.zeros(len(level), bool)


def noise_here(
    power: torch.Tensor, floors: torch.Tensor, known: np.ndarray, rate: int
) -> tuple[torch.Tensor, np.ndarray]:
    step, made, told = rate / noise_floor.HOP, floors * MIDDLE_TO_MEAN, known.copy()
    edges = np.round(np.r_[60, REST_EDGES_HZ] * noise_floor.SIZE / rate).astype(int)

    def in_ranges(rows):
        return torch.stack(
            [rows[..., low:high].mean(-1) for low, high in itertools.pairwise(edges)],
            -1,
        )

    level, before = 10 * np.log10(array(boxed(in_ranges(power), 3, 0)) + 1e-20), array(
        in_ranges(made)
    )
    for node in range(len(floors)):
        around = slice(
            max(0, round((node - HERE_S) * step)), round((node + HERE_S) * step) + 1
        )
        frames = (
            np.flatnonzero(rests_that_agree(level[around], round(HERE_APART_S * step)))
            + around.start
        )
        if len(frames) < HERE_LEAST_S * step:
            continue
        mean = power[tensor(frames)].mean(0)
        if (
            known[node]
            and not 0
            < np.mean(
                10 * np.log10(array(in_ranges(mean)) / np.maximum(before[node], 1e-20))
            )
            < HERE_HIGHEST_DB
        ):
            continue
        made[node], told[node] = mean, True
    return made.clamp(min=noise_floor.TINY), told


@tensors.carries("power", "floors")
def noise_in_the_rests(
    power: torch.Tensor, floors: torch.Tensor, known: np.ndarray, rate: int
) -> tuple[torch.Tensor, np.ndarray]:
    second = second_of_frames(len(power), rate, len(known))
    first, known = noise_here(power, floors, known, rate)
    found = first
    heard = (
        smooth_in_time(
            over_the_floor(power, first, second, rate) <= SHUT_TIMES,
            2 * (noise_floor.SIZE // noise_floor.HOP) + 1,
        )
        < 1e-3
    )
    for _ in range(REST_ROUNDS):
        rest = (
            at_rest(over_the_floor(power, found, second, rate)) * known[second] * heard
        )
        found = torch.minimum(
            mean_of_rests(power, found, rest, rate).clamp(min=noise_floor.TINY),
            first * MOST_OVER_FLOOR,
        )
    return found, known


def quiet_levels(audio: torch.Tensor, rate: int) -> np.ndarray:
    size, hop = round(QUIET_S * rate), round(QUIET_S * rate / 4)
    shape, hertz, count = (
        np.hanning(size),
        np.arange(size // 2 + 1) * rate / size,
        max(0, (len(audio) - size) // hop + 1),
    )
    if not count:
        return np.zeros((0, len(QUIET_HZ)))
    edges, scale = [np.searchsorted(hertz, band) for band in QUIET_HZ], 2 / (
        noise_floor.SIZE * np.square(shape).sum()
    ) / audio.shape[1]
    frames, rows, shape = (
        audio.unfold(0, size, hop),
        [],
        tensor(shape.astype(np.float32)),
    )
    for first in range(0, count, CHUNK * 8):
        power = (
            tensors.energy(
                torch.fft.rfft(frames[first : first + CHUNK * 8] * shape, dim=2)
            )
            * scale
        )
        rows.append(torch.stack([power[:, low:high].mean(1) for low, high in edges], 1))
    return 10 * np.log10(array(torch.cat(rows)).astype(np.float64) + 1e-20)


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
    made, told, high = floors.clone(), known.copy(), 0.0
    power, higher = noise_floor.power_of(audio), fade(hertz, *GAP_TELLS_HZ)
    heard = smooth_in_time(level.mean(1) < SILENT_DB, 11) < 1e-3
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
        if not alone and not len(away):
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
    return made, told, round(high, 1)


def quietest_of_seconds(
    audio: torch.Tensor, floors: torch.Tensor, rate: int
) -> np.ndarray:
    level, step, hertz = (
        quiet_levels(audio, rate),
        round(4 / QUIET_S),
        np.arange(noise_floor.BINS) * rate / noise_floor.SIZE,
    )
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
    made = np.full((len(floors), len(QUIET_HZ)), np.nan)
    for node in range(len(floors)):
        here = level[node * step : (node + 1) * step]
        here = here[here.mean(1) >= SILENT_DB]
        if len(here):
            made[node] = here[here.mean(1).argmin()] - learned[node]
    return made


@tensors.carries("audio", "floors")
def with_the_fade(
    audio: torch.Tensor, floors: torch.Tensor, known: np.ndarray, rate: int
) -> tuple[torch.Tensor, np.ndarray]:
    apart = quietest_of_seconds(audio, floors, rate)
    falls = np.where(np.isnan(apart[:, 0]), np.inf, apart.mean(1))
    low = np.flatnonzero(falls < -FADE_FALLS_DB)
    sounding = np.flatnonzero(np.isfinite(falls))
    if not len(low) or low[-1] != sounding[-1]:
        return floors, known
    gaps = np.flatnonzero(np.diff(low) > 2)
    faded = low[gaps[-1] + 1 :] if len(gaps) else low
    nodes = np.arange(faded[0], faded[-1] + 1)
    if len(nodes) < FADE_LEAST_S:
        return floors, known
    known, floors = known.copy(), floors.clone()
    if np.ptp(apart[faded], axis=1).max() > FADE_ALIKE_DB:
        known[nodes] = False
    else:
        floors[tensor(nodes)] *= tensor(
            (10 ** (np.interp(nodes, faded, falls[faded]) / 10)).astype(np.float32)
        )[:, None]
    return floors, known


def over_in_ranges(
    audio: torch.Tensor,
    power: torch.Tensor,
    floors: torch.Tensor,
    known: np.ndarray,
    rate: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    hertz, seconds = (
        np.arange(noise_floor.BINS) * rate / noise_floor.SIZE,
        np.arange(len(power)) * noise_floor.HOP / rate,
    )
    ratio = decibels(
        power
        / floors.clamp(min=noise_floor.TINY)[
            tensor(second_of_frames(len(power), rate, len(floors)))
        ],
        1e-6,
    )
    level = torch.stack(
        [
            ratio[:, low:high].mean(1) + MEAN_OVER_LOG_DB
            for low, high in (np.searchsorted(hertz, band) for band in ROOM_HZ)
        ],
        1,
    )
    smooth = array(
        boxed(level, 2 * round(ROOM_SMOOTH_S * rate / noise_floor.HOP) + 1, 0)
    )
    partial = lowest_partial(audio, rate)
    unsung = np.isinf(
        partial[
            np.minimum(
                np.round(seconds * rate / straight.HOP).astype(int), len(partial) - 1
            )
        ]
    )
    return (
        array(level),
        smooth,
        (smooth < ROOM_MOST_DB).all(1)
        & known[second_of_frames(len(power), rate, len(known))]
        & unsung,
    )


@tensors.carries("audio", "floors")
def room_grown_louder(
    audio: torch.Tensor, floors: torch.Tensor, known: np.ndarray, rate: int
) -> torch.Tensor:
    power, hertz = (
        noise_floor.power_of(audio),
        np.arange(noise_floor.BINS) * rate / noise_floor.SIZE,
    )
    seconds = np.arange(len(power)) * noise_floor.HOP / rate
    level, smooth, calm = over_in_ranges(audio, power, floors, known, rate)
    low = slice(*np.searchsorted(hertz, ROOM_LOW_HZ))
    lows = array(
        power[:, low].sum(1)
        / floors[:, low]
        .clamp(min=noise_floor.TINY)
        .sum(1)[tensor(second_of_frames(len(power), rate, len(floors)))]
    )
    rests = []
    for first, last in pieces_of(calm, rate):
        here = np.median(level[first:last], 0)
        if (
            (last - first) * noise_floor.HOP / rate < ROOM_LEAST_S
            or np.ptp(here) > ROOM_ALIKE_DB
            or smooth[first:last].std(0).mean() > ROOM_STILL_DB
        ):
            continue
        rests.append(
            (
                seconds[first],
                seconds[last - 1],
                np.clip(
                    np.r_[10 * np.log10(max(1.0, lows[first:last].mean())), here],
                    0,
                    ROOM_MOST_DB,
                ),
            )
        )
    louder_by, middles = np.zeros((len(floors), noise_floor.BINS)), np.log(
        [np.sqrt(low * high) for low, high in (ROOM_LOW_HZ, *ROOM_HZ)]
    )
    for node in range(len(floors)):
        near = [
            (max(0.0, first - node, node - last), over)
            for first, last, over in rests
            if max(first - node, node - last) < ROOM_AROUND_S[0]
        ]
        lowest = (
            np.min([over for _, over in near], axis=0)
            if near
            else np.zeros(1 + len(ROOM_HZ))
        )
        for side in (
            [
                one
                for one in rests
                if node - ROOM_AROUND_S[0] < one[1] and one[0] <= node
            ],
            [
                one
                for one in rests
                if one[1] >= node and one[0] < node + ROOM_AROUND_S[0]
            ],
        ):
            if sum(last - first for first, last, _ in side) >= ROOM_SIDE_S:
                lowest = np.maximum(lowest, np.min([over for *_, over in side], axis=0))
        if np.median(lowest[1:]) < ROOM_FROM_DB:
            continue
        louder = (lowest + ROOM_SURE_DB) * np.exp(
            -((min(away for away, _ in near) / ROOM_AROUND_S[1]) ** 2)
        )
        louder_by[node] = np.interp(np.log(np.maximum(hertz, 1)), middles, louder)
    return floors * tensor((10 ** (louder_by / 10)).astype(np.float32))


def gates_that_hold(
    audio: torch.Tensor, rate: int, found: list[gates.Gate]
) -> list[gates.Gate]:
    if not found or max(gate.falls_db for gate in found) >= gates.ALONE_FALLS_DB:
        return found
    power = noise_floor.power_of(audio)
    opened = (
        torch.stack([gates.open_floor(power, gate, rate) for gate in found])
        .mean(0)
        .clamp(min=noise_floor.TINY)
    )
    sounds = array(
        padded(audio.abs().amax(1), 0, -len(audio) % HOP, 0, "zero")
        .reshape(-1, HOP)
        .amax(1)
        > HEARD_AT_LEAST
    )
    under = (
        array(gates.shut_at(audio, opened, rate)[::HOP] > 0.5)[: len(sounds)] & sounds
    )
    rests = [
        first * HOP / rate
        for first, last in noise_floor.runs_of(under)
        if (last - first) * HOP / rate > GATED_REST_S
    ]
    through = sum(
        min((abs(gate.shuts_s - begins) for gate in found), default=np.inf)
        < GATED_REST_S
        for begins in rests
    )
    return found if through >= GATED_LEAST * len(rests) else []


def rows_a_second(
    cells: np.ndarray, step: int, known: np.ndarray, seconds: int, rate: int
) -> tuple[torch.Tensor, np.ndarray]:
    if cells.shape[0] != noise_floor.BINS:
        raise ValueError(
            f"the told noise has {cells.shape[0]} bins and not {noise_floor.BINS}"
        )
    summed, places = (
        np.pad(np.cumsum(cells, 1, dtype=np.float64), ((0, 0), (1, 0))),
        np.arange(seconds + 1) - 0.5,
    )
    edges = np.clip(np.round(places * rate / step).astype(int), 0, cells.shape[1])
    first, last = np.minimum(edges[:-1], cells.shape[1] - 1), np.minimum(
        np.maximum(edges[1:], edges[:-1] + 1), cells.shape[1]
    )
    rows = (
        (summed[:, last] - summed[:, first]) / (last - first) * (2 / noise_floor.SIZE)
    )
    known = np.asarray(known, bool)[np.minimum(np.arange(seconds), len(known) - 1)]
    return (
        tensor(
            np.where(
                known[:, None], np.maximum(rows.T, noise_floor.TINY), noise_floor.TINY
            ).astype(np.float32)
        ),
        known,
    )


@dataclass(frozen=True)
class Floor:
    floors: torch.Tensor
    known: np.ndarray
    shutting: list[gates.Gate]
    over_the_quietest_db: float
    takes: list[dict]
    turned: rooms.Turned | None = None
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
    over, heard = 0.0, None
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
        floors, known = alone.mean(0).clamp(min=noise_floor.TINY)[None].repeat(
            len(floors), 1
        ), np.ones_like(known)
    elif not shutting:
        floors, known, over = not_from_breaths(
            audio,
            floors,
            known,
            rate,
            tuple((take["from"], take["to"]) for take in found.told["takes"]),
        )
        floors, known = room_grown_louder(audio, floors, known, rate), known & (
            known.mean() >= KNOWN_LEAST
        )
        floors, known = with_the_fade(audio, floors, known, rate)
        heard = rooms.rooms_heard(given, rate, array(floors), known) if sings else None
        if heard:
            floors, known = tensor(heard.floors), heard.known
    return Floor(
        floors,
        known,
        shutting,
        over,
        found.told["takes"],
        heard.turned if heard else None,
        heard.told if heard else None,
    )
