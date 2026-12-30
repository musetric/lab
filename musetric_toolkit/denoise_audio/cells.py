import itertools
import math
from functools import lru_cache

import numpy as np
import torch

from musetric_toolkit.denoise_audio import noise_floor as nf
from musetric_toolkit.denoise_audio import straight, tensors
from musetric_toolkit.denoise_audio.pick import nth_lowest
from musetric_toolkit.denoise_audio.tensors import array, boxed, fade, padded, tensor

HOP, SHORT = 512, 512
TOPS_HZ = 8000.0, 11000.0
EVEN_HZ = 43.0
CHUNK = 1200
REST_TIMES, REST_FADES, REST_FRAMES, MIDDLE_OF_FRAMES, STANDS_OUT_TIMES = (
    2.0,
    1.4,
    3,
    9,
    6.0,
)
REST_EDGES_HZ, LOUDEST_BANDS = 200 * 2 ** (np.arange(8) * 0.76), 3
BREATH_HZ, BREATH_FRAMES, BREATH_TIMES = (
    ((1400.0, 2800.0), (2000.0, 4000.0), (2800.0, 5600.0), (4700.0, 13500.0)),
    5,
    1.25,
)
SHUT_TIMES = 0.1
DIES_FRAMES, DIES_BLOCKS, DIES_QUANTILE, DIES_OUT, DIES_BINS, DIES_TIMES, DIES_HZ = (
    8,
    4,
    0.25,
    -0.6745,
    24,
    (1.5, 3.0),
    ((70.0, 90.0), (8000.0, 10000.0)),
)
FALLS_LEAST_BLOCKS, FALLS_DB_A_SECOND, FALLS_SURELY = 6, (1.5, 3.0), (3.0, 5.0)
SEEN_IN_A_FRAME, DIES_BESIDE, DIES_OVER_SIDES = 2.2, (3, 9), 1.3
SOUNDING_DB = (-50.0, -40.0)
SUNG_NEAR_S, SUNG_FADE_S = 0.1, 0.1
ROOM_LEAST_S, ROOM_AROUND_S = 0.2, (4.0, 1.5)
CALM_PIECE_S = 1.0


def decibels(values: torch.Tensor, least: float = 1e-9) -> torch.Tensor:
    return 10 * values.clamp(min=least).log10()


def middle_of_frames(values: np.ndarray, count: int) -> np.ndarray:
    return np.median(
        np.lib.stride_tricks.sliding_window_view(
            np.pad(values, count // 2, mode="edge"), count
        ),
        -1,
    )


@lru_cache(None)
def spans_of(
    begins: float, step: float, count: int, octave: float, top_hz: float | None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    hertz = begins + np.arange(count) * step
    half = hertz * (2 ** (octave / 2) - 1)
    if top_hz:
        half += (top_hz / 2 - half) * np.clip(
            (hertz - TOPS_HZ[0]) / (TOPS_HZ[1] - TOPS_HZ[0]), 0, 1
        )
    half = np.maximum(half, max(EVEN_HZ, step))
    first = np.clip(
        np.floor(np.round((hertz - half - begins) / step, 9)).astype(int), 0, None
    )
    last = np.clip(
        np.ceil(np.round((hertz + half - begins) / step, 9)).astype(int) + 1,
        None,
        count,
    )
    return tensor(first), tensor(last), tensor((last - first).astype(np.float64))


def even(
    values: torch.Tensor, hertz: np.ndarray, octave: float, top_hz: float | None = None
) -> torch.Tensor:
    first, last, count = spans_of(
        float(hertz[0]), float(hertz[1] - hertz[0]), len(hertz), octave, top_hz
    )
    summed = padded(values.to(torch.float64).cumsum(1), 1, 0, 1, "zero")
    return ((summed[:, last] - summed[:, first]) / count).to(torch.float32)


def over_time(values: np.ndarray, kind: type = np.float32) -> torch.Tensor:
    return tensor(np.asarray(values).astype(kind))[:, None]


def faded(values: np.ndarray | float, first: float, last: float) -> np.ndarray:
    return np.sin(np.pi / 2 * np.clip((values - first) / (last - first), 0, 1)) ** 2


def smooth_in_time(values: np.ndarray, count: int) -> np.ndarray:
    return array(boxed(over_time(values), count, 0))[:, 0]


def over_the_floor(
    power: torch.Tensor, floors: torch.Tensor, second: np.ndarray, rate: int
) -> np.ndarray:
    edges, second = np.round(REST_EDGES_HZ * nf.SIZE / rate).astype(int), tensor(second)
    narrow = [
        (low, min(high, nf.BINS))
        for low, high in itertools.pairwise(edges)
        if low < nf.BINS
    ]
    wide = [
        tuple(min(round(hertz * nf.SIZE / rate), nf.BINS) for hertz in band)
        for band in BREATH_HZ
    ]

    def over(bands):
        return torch.stack(
            [
                power[:, low:high].sum(1) / floors[:, low:high].sum(1)[second]
                for low, high in bands
            ],
            1,
        )

    breath = boxed(over(wide), BREATH_FRAMES, 0).amax(1)
    loudest = boxed(
        over(narrow).sort(1).values[:, -LOUDEST_BANDS:].mean(1)[:, None], REST_FRAMES, 0
    )[:, 0]
    return array(torch.maximum(loudest, BREATH_TIMES * breath))


def at_rest(over: np.ndarray) -> np.ndarray:
    def least(values, times):
        return np.clip((times * REST_FADES - values) / (times * (REST_FADES - 1)), 0, 1)

    return np.minimum(
        least(middle_of_frames(over, MIDDLE_OF_FRAMES), REST_TIMES),
        least(over, STANDS_OUT_TIMES),
    )


def second_of_frames(count: int, rate: int, seconds: int) -> np.ndarray:
    return np.minimum(
        np.round(np.arange(count) * nf.HOP / rate).astype(int), seconds - 1
    )


def blocks_of(frames: np.ndarray) -> np.ndarray:
    runs = np.split(frames, np.flatnonzero(np.diff(frames) != 1) + 1)
    return np.array(
        [
            (number, run[first], min(DIES_FRAMES, len(run) - first))
            for number, run in enumerate(runs)
            for first in range(0, len(run) - DIES_FRAMES // 2, DIES_FRAMES)
        ],
        int,
    ).reshape(-1, 3)


def levels_in(power: torch.Tensor, blocks: np.ndarray) -> torch.Tensor:
    starts, long, summed = (
        tensor(blocks[:, -2]),
        tensor(blocks[:, -1])[:, None],
        torch.zeros((len(blocks), power.shape[1]), device=power.device),
    )
    for one in range(DIES_FRAMES):
        summed += power[(starts + one).clamp(max=len(power) - 1)] * (one < long)
    return boxed(summed / long, 3, 1)


def summed_by(values: torch.Tensor, into: np.ndarray, count: int) -> torch.Tensor:
    return torch.zeros(
        (count, values.shape[1]), dtype=values.dtype, device=values.device
    ).index_add_(0, tensor(into), values)


def falls_in_rests(
    level: torch.Tensor,
    of_node: np.ndarray,
    of_run: np.ndarray,
    seconds: float,
    nodes: int,
) -> torch.Tensor:
    if not len(level):
        return torch.zeros((nodes, level.shape[1]), device=level.device)
    _, run, counts = np.unique(
        np.stack([of_node, of_run]), axis=1, return_inverse=True, return_counts=True
    )
    run, at = run.ravel(), np.arange(len(level)) * seconds
    at = at - (np.bincount(run, at) / counts)[run]
    reach, free = (
        np.bincount(of_node, np.square(at), nodes),
        np.bincount(of_node, minlength=nodes)
        - np.bincount(of_node[np.unique(run, return_index=True)[1]], minlength=nodes)
        - 1,
    )
    told = (free >= FALLS_LEAST_BLOCKS) & (reach > 0)
    values, node, at = (
        10 * level.clamp(min=nf.TINY).to(torch.float64).log10(),
        tensor(of_node),
        tensor(at)[:, None],
    )
    values = (
        values
        - (
            summed_by(values, run, len(counts))
            / tensor(counts.astype(np.float64))[:, None]
        )[tensor(run)]
    )
    reach, free = (
        tensor(np.where(told, one, 1).astype(np.float64))[:, None]
        for one in (reach, free)
    )
    slope = summed_by(at * values, of_node, nodes) / reach
    unsure = (
        summed_by((values - at * slope[node]).square(), of_node, nodes) / free / reach
    ).sqrt()
    return (
        fade(-slope, *FALLS_DB_A_SECOND)
        * fade(-slope / unsure.clamp(min=1e-9), *FALLS_SURELY)
        * over_time(told)
    )


def falls_in_every_rest(
    level: torch.Tensor, of_run: np.ndarray, seconds: float
) -> torch.Tensor:
    return falls_in_rests(level, np.zeros(len(level), int), of_run, seconds, 1)[0]


def median_beside(values: torch.Tensor, first: int, last: int) -> torch.Tensor:
    wide, places = (
        padded(values, last, last, 1, "reflect"),
        np.r_[-last : -first + 1, first : last + 1],
    )
    return tensors.median(
        torch.stack(
            [wide[:, last + place : last + place + values.shape[1]] for place in places]
        )
    )


def dying_tones_out(
    power: torch.Tensor,
    sets: list[np.ndarray],
    means: torch.Tensor,
    hertz: np.ndarray,
    falls: torch.Tensor | float,
) -> torch.Tensor:
    blocks = [blocks_of(frames) for frames in sets]
    kept = [at for at, one in enumerate(blocks) if len(one) >= DIES_BLOCKS]
    if not kept:
        return means
    counts = np.array([len(blocks[at]) for at in kept])
    of_node, inside = np.repeat(np.arange(len(kept)), counts), np.concatenate(
        [np.arange(count) for count in counts]
    )
    together = np.concatenate([blocks[at] for at in kept])
    level, mean = levels_in(power, together), means[tensor(np.array(kept))]
    spread = 2 / (9 * SEEN_IN_A_FRAME * DIES_FRAMES / 2)
    ordered = torch.full(
        (len(kept), int(counts.max()), level.shape[1]), torch.inf, device=level.device
    )
    ordered[tensor(of_node), tensor(inside)] = level
    ordered, node, place = (
        ordered.sort(1).values,
        torch.arange(len(kept), device=level.device),
        DIES_QUANTILE * (counts - 1),
    )
    low = place.astype(int)
    lower, upper = (
        ordered[node, tensor(low)],
        ordered[node, tensor(np.minimum(low + 1, counts - 1))],
    )
    calm = (lower + (upper - lower) * over_time(place - low)) / (
        1 - spread + DIES_OUT * np.sqrt(spread)
    ) ** 3
    over = (
        summed_by(level, of_node, len(kept))
        / over_time(counts)
        / calm.clamp(min=nf.TINY)
    )
    usual = nth_lowest(
        padded(over, DIES_BINS, DIES_BINS, 1, "reflect"),
        2 * DIES_BINS + 1,
        DIES_BINS,
        1,
    ).clamp(min=1)
    dies = (
        ((over / usual).clamp(min=1) / DIES_TIMES[0]).log()
        / math.log(DIES_TIMES[1] / DIES_TIMES[0])
    ).clamp(0, 1)
    sides = median_beside(mean, *DIES_BESIDE)
    without = (
        torch.minimum(calm * usual, DIES_OVER_SIDES * sides) / mean.clamp(min=nf.TINY)
    ).clamp(max=1) ** dies
    fall = falls_in_rests(
        level,
        of_node,
        together[:, 0],
        DIES_FRAMES * nf.HOP / nf.SIZE / hertz[1],
        len(kept),
    )
    fall = (
        torch.maximum(fall, falls)
        if isinstance(falls, torch.Tensor)
        else fall.clamp(min=falls)
    )
    without = (
        without
        * (DIES_OVER_SIDES * sides / (mean * without).clamp(min=nf.TINY)).clamp(max=1)
        ** fall
    )
    made = means.clone()
    made[tensor(np.array(kept))] = mean * without ** (
        fade(hertz, *DIES_HZ[0]) * (1 - fade(hertz, *DIES_HZ[1]))
    )
    return made


def pieces_of(calm: np.ndarray, rate: int) -> list[tuple[int, int]]:
    whole = CALM_PIECE_S * rate / nf.HOP
    edges = [
        np.round(
            np.linspace(first, last, max(1, round((last - first) / whole)) + 1)
        ).astype(int)
        for first, last in nf.runs_of(calm)
    ]
    return [
        (int(first), int(last))
        for one in edges
        for first, last in itertools.pairwise(one)
    ]


@tensors.carries("taken", "audio")
def sounding(
    taken: torch.Tensor,
    audio: torch.Tensor,
    rate: int,
    sounds_db: tuple[float, float] = SOUNDING_DB,
) -> torch.Tensor:
    block = SHORT // 2 * max(1, round(rate / 48000))

    def power(wave):
        return (
            padded(wave, 0, -len(wave) % block, 0, "zero")
            .square()
            .sum(1)
            .reshape(-1, block)
            .sum(1)
        )

    share = fade(
        10
        * (
            power(audio - taken).clamp(min=nf.TINY * 1e-6)
            / power(audio).clamp(min=nf.TINY)
        ).log10(),
        *sounds_db,
    )
    return tensors.interp(
        tensors.along(len(audio)),
        (tensors.along(len(share)) + 0.5) * block,
        boxed(share[:, None], 3, 0)[:, 0],
    ).to(torch.float32)


def lowest_partial(audio: torch.Tensor, rate: int) -> np.ndarray:
    pitch, sure = array(straight.sung(audio.mean(1), rate))
    near = round((SUNG_NEAR_S + SUNG_FADE_S / 2) * rate / straight.HOP)
    return np.lib.stride_tricks.sliding_window_view(
        np.pad(np.where(sure, pitch, np.inf), near, constant_values=np.inf),
        2 * near + 1,
    ).min(1)


def mirrored(wave: torch.Tensor, edge: int) -> torch.Tensor:
    return padded(wave, edge, edge, 0, "reflect")


def second_of(at: np.ndarray, rate: int, count: int) -> np.ndarray:
    return np.minimum(np.round(at / rate).astype(int), count - 1)


def between_places(
    at: np.ndarray, places: np.ndarray
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    right = np.clip(np.searchsorted(places, at, "right"), 1, len(places) - 1)
    share = np.clip(
        (at - places[right - 1]) / (places[right] - places[right - 1]), 0, 1
    )
    return tensor(right - 1), tensor(right), tensor(share.astype(np.float32))


def rows_at(at: np.ndarray, places: np.ndarray, rows: torch.Tensor) -> torch.Tensor:
    left, right, share = between_places(at, places)
    return rows[..., left] + share * (rows[..., right] - rows[..., left])


def floor_rows(floors: torch.Tensor, hertz: np.ndarray, rate: int) -> torch.Tensor:
    return rows_at(hertz, np.arange(nf.BINS) * rate / nf.SIZE, floors).clamp(
        min=nf.TINY
    )
