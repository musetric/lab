# ruff: noqa: C901, PLR0913, PLR2004
from dataclasses import dataclass

import numpy as np
import torch

from musetric_toolkit.denoise_audio import noise_floor, straight, tensors
from musetric_toolkit.denoise_audio.tensors import array, boxed, fade, tensor

STEP_OCTAVE, WIDE_OCTAVE = 1 / 6, 1 / 3
LOOK_HIGH, LOOK_LOW, LOOK_DEEP = (
    (1024, 300.0, 1.0),
    (2048, 125.0, 3.5),
    (4096, 45.0, 3.5),
)
LOOK_S, SLOW_S, SLOW_HZ, SHUT_S = 0.015, (0.25, 0.1), (1000.0, 4000.0), 0.012
ROOM_TIMES, SOUND_TIMES, STANDS_TIMES, LEAST_TIMES = 1.18, 1.45, 1.45, 0.6
MOST_FOR, COST, TOGETHER = 6.0, 9.0, 3
SOFT_ROOM, SOFT_TIMES, SOFT_COST = 1.05, 1.18, 3.0
BODY_S, BODY_OCTAVES = 0.25, 1.5
ENDS_S, ENDS_FROM = (0.06, 0.03), (0.55, 0.95)
DIPS_DB, DIPS_BANDS = (0.7, 1.5), 7
WEAK_S, WEAK_DB, LOUDEST_DB, SURE_DB, EDGE_BANDS = 0.06, 9.0, 12.0, (1.0, 2.4), 5
FALLS_S, FALLS_DB, RISES_DB, FALLEN_DB = 0.3, (4.0, 10.0), (1.0, 3.0), (3.0, 6.0)
RINGS_DB_S, RINGS_TO = 300.0, 0.06
CALM_TIMES, CALM_LOOK_S, CALM_NEAR_S, CALM_ENOUGH_S, USUAL_MOST = (
    1.25,
    0.12,
    (3.0, 20.0),
    0.5,
    2.2,
)


@dataclass(frozen=True)
class Sounds:
    hop: int
    bands_hz: np.ndarray
    opened: torch.Tensor
    gain: torch.Tensor
    over_db: torch.Tensor

    def at(
        self, values: torch.Tensor, places: np.ndarray, hertz: np.ndarray
    ) -> torch.Tensor:
        when, where = np.clip(places / self.hop, 0, len(values) - 1.001), np.interp(
            np.log2(np.maximum(hertz, 1.0)),
            np.log2(self.bands_hz),
            np.arange(len(self.bands_hz)),
        )
        row, column = np.floor(when).astype(int), np.minimum(
            np.floor(where).astype(int), len(self.bands_hz) - 2
        )
        later, higher = (
            tensor((when - row).astype(np.float32))[:, None],
            tensor((where - column).astype(np.float32))[None],
        )
        in_time = torch.lerp(values[tensor(row)], values[tensor(row + 1)], later)
        return torch.lerp(
            in_time[:, tensor(column)], in_time[:, tensor(column + 1)], higher
        )


def bands_of(
    rate: int, size: int, from_hz: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    middle = 2 ** np.arange(
        np.log2(from_hz), np.log2(rate / 2) - WIDE_OCTAVE / 2, STEP_OCTAVE
    )
    first = np.maximum(
        np.floor(middle * 2 ** (-WIDE_OCTAVE / 2) * size / rate).astype(int), 1
    )
    last = np.minimum(
        np.maximum(
            np.ceil(middle * 2 ** (WIDE_OCTAVE / 2) * size / rate).astype(int),
            first + 2,
        ),
        size // 2 + 1,
    )
    return middle, first, last


def in_bands(power: torch.Tensor, first: np.ndarray, last: np.ndarray) -> torch.Tensor:
    summed = tensors.padded(power.to(torch.float64).cumsum(1), 1, 0, 1, "zero")
    return (summed[:, tensor(last)] - summed[:, tensor(first)]).to(torch.float32)


def best_way(speaks_for: np.ndarray, cost: float) -> np.ndarray:
    shut, opened = np.zeros(speaks_for.shape[1]), np.zeros(speaks_for.shape[1])
    from_open, from_shut = np.zeros(speaks_for.shape, bool), np.zeros(
        speaks_for.shape, bool
    )
    for at, gain in enumerate(speaks_for):
        from_open[at], from_shut[at] = opened - cost > shut, shut - cost > opened
        shut, opened = (
            np.maximum(shut, opened - cost),
            np.maximum(opened, shut - cost) + gain,
        )
    state, way = opened > shut, np.zeros(speaks_for.shape, bool)
    for at in range(len(way) - 1, -1, -1):
        way[at] = state
        state = state ^ np.where(state, from_shut[at], from_open[at])
    return way


def grown(seeds: torch.Tensor, allowed: torch.Tensor, step_s: float) -> torch.Tensor:
    def largest(state, when, where):
        return torch.nn.functional.max_pool2d(
            state[None, None], (2 * when + 1, 2 * where + 1), 1, (when, where)
        )[0, 0]

    state = seeds.to(torch.float32)
    held = torch.maximum(
        allowed.to(torch.float32)
        * largest(state, round(BODY_S / step_s), round(BODY_OCTAVES / STEP_OCTAVE)),
        state,
    )
    for _ in range(round(BODY_S / step_s) + round(BODY_OCTAVES / STEP_OCTAVE)):
        state = torch.minimum(largest(state, 1, 1), held)
    return state > 0.5


def usual_in_rests(over: torch.Tensor, rest: np.ndarray, step_s: float) -> torch.Tensor:
    quiet = (
        boxed(over.clamp(max=4), 2 * round(CALM_LOOK_S / step_s / 2) + 1, 0)
        .median(1)
        .values
        < CALM_TIMES
    )
    calm = tensor(rest.astype(np.float32))[:, None] * quiet[:, None]
    usual = torch.zeros_like(over)
    for near_s in CALM_NEAR_S[::-1]:
        reach = 2 * round(near_s / step_s) + 1
        weight = boxed(calm, reach, 0)
        found = boxed(calm * over.clamp(min=1e-3).log(), reach, 0) / weight.clamp(
            min=1e-9
        )
        usual = torch.lerp(
            usual, found, (weight * 2 * near_s / CALM_ENOUGH_S).clamp(0, 1)
        )
    return usual.exp().clamp(1, USUAL_MOST)


def rung_out(gain: torch.Tensor, step_s: float) -> torch.Tensor:
    made, back = gain, 1
    while back * step_s < 0.4:
        made = torch.maximum(
            made,
            torch.nn.functional.pad(made[: max(0, len(made) - back)], (0, 0, back, 0))[
                : len(made)
            ]
            * 10 ** (-RINGS_DB_S * back * step_s / 20),
        )
        back *= 2
    return made


def whole_sounds(
    audio: torch.Tensor,
    floors: torch.Tensor,
    rest: np.ndarray,
    rest_hop: int,
    rate: int,
    look: tuple[int, float, float] = LOOK_HIGH,
    sung: np.ndarray | None = None,
) -> Sounds:
    size, from_hz, trust = look[0] * max(1, round(rate / 48000)), *look[1:]
    hop, edge, shape = size // 4, size // 2, tensors.root_hann(size)
    sound = torch.nn.functional.pad(
        audio.to(torch.float32).T, (size + edge, size + edge)
    ).T
    count = len(audio) // hop + 1
    middle, first, last = bands_of(rate, size, from_hz)
    hertz = np.arange(size // 2 + 1) * rate / size
    scale = 2 / (noise_floor.SIZE * float(shape.square().sum()) * audio.shape[1])
    power = []
    for begin in range(0, count, 4096):
        end = min(count, begin + 4096)
        piece = sound[begin * hop + size : (end - 1) * hop + 2 * size]
        cells = torch.fft.rfft(piece.unfold(0, size, hop) * shape, dim=2)
        power.append(
            in_bands(
                (cells.real.square() + cells.imag.square()).sum(1) * scale, first, last
            )
        )
    power = torch.cat(power)
    rows = floors[
        :,
        tensor(
            np.clip(
                np.round(hertz * noise_floor.SIZE / rate).astype(int),
                0,
                floors.shape[1] - 1,
            )
        ),
    ]
    room = in_bands(rows, first, last)[
        tensor(
            np.clip(
                np.round(np.arange(count) * hop / rate).astype(int), 0, len(floors) - 1
            )
        )
    ]
    step_s = hop / rate

    def odd(seconds):
        return 2 * round(seconds / step_s / 2) + 1

    over = boxed(power / room.clamp(min=noise_floor.TINY), odd(LOOK_S), 0)
    resting = (
        rest[
            np.minimum(
                np.round(np.arange(count) * hop / rest_hop).astype(int), len(rest) - 1
            )
        ]
        > 0.5
    )
    over = over / usual_in_rests(over, resting, step_s)
    cells = tensor(((last - first) * rate / size * step_s * trust).astype(np.float32))

    def told(level):
        return -(level.log() + over / level)

    def against(sound, room):
        return cells * (
            told(over.clamp(min=sound)) - told(over.clamp(LEAST_TIMES, room))
        )

    def way_of(sound, room, cost):
        return best_way(
            array(
                boxed(against(sound, room).clamp(max=MOST_FOR), 2 * TOGETHER + 1, 1)
            ).astype(np.float64),
            cost,
        )

    way, soft = way_of(SOUND_TIMES, ROOM_TIMES, COST), way_of(
        SOFT_TIMES, SOFT_ROOM, SOFT_COST
    )
    beside = array(boxed(over, 2 * TOGETHER + 1, 1))
    summed = np.concatenate(
        [np.zeros((1, beside.shape[1])), beside.cumsum(0, dtype=np.float64)]
    )
    for band in range(way.shape[1]):
        turns = np.flatnonzero(np.diff(np.r_[0, way[:, band].astype(int), 0]))
        for begin, end in zip(turns[::2], turns[1::2], strict=False):
            if summed[end, band] - summed[begin, band] < STANDS_TIMES * (end - begin):
                way[begin:end, band] = False
    opened = grown(tensor(way), tensor(soft), step_s)
    weak = (
        opened & (boxed(boxed(over, odd(WEAK_S), 0), 3, 1) < 10 ** (WEAK_DB / 10))
    ).to(torch.float32) + 1e-6
    levels, sounds = [], opened.to(torch.float32)
    for slow_s, ends_s in zip(SLOW_S, ENDS_S, strict=False):

        def spread(values, within_s):
            return boxed(boxed(boxed(values, odd(within_s), 0), odd(within_s), 0), 3, 1)

        long, short = (
            spread(over.clamp(max=10 ** (LOUDEST_DB / 10)) * weak, within_s)
            / spread(weak, within_s)
            for within_s in (slow_s, ends_s)
        )
        inside, stands = fade(
            boxed(boxed(sounds, odd(slow_s), 0), odd(slow_s), 0), *ENDS_FROM
        ), fade(10 * boxed(short, DIPS_BANDS, 1).clamp(min=1e-6).log10(), *DIPS_DB)
        levels.append(torch.lerp(short, long, torch.minimum(inside, stands)))
    level = torch.lerp(*levels, fade(np.log2(middle), *np.log2(SLOW_HZ)))
    level_db, past = 10 * level.clamp(min=1e-6).log10(), round(FALLS_S / step_s)

    def highest(values):
        return torch.nn.functional.max_pool1d(
            torch.nn.functional.pad(values.T, (past, 0), value=-60.0), past + 1, 1
        ).T

    falls = fade(highest(level_db) - level_db, *FALLS_DB) * (
        1 - fade(level_db + highest(-level_db), *RISES_DB)
    )
    falls = (
        falls
        * highest(
            tensor(
                sung[
                    np.minimum(np.arange(count) * hop // straight.HOP, len(sung) - 1)
                ].astype(np.float32)
            )[:, None]
        ).clamp(min=0)
        if sung is not None
        else falls * 0
    )
    least, whole = (
        still + (fallen - still) * falls
        for still, fallen in zip(SURE_DB, FALLEN_DB, strict=False)
    )
    share = (1 - 1 / level.clamp(min=1)) * ((level_db - least) / (whole - least)).clamp(
        0, 1
    )
    opened = boxed(boxed(opened.to(torch.float32), odd(2 * SHUT_S), 0), EDGE_BANDS, 1)
    gain = rung_out(share * opened, step_s)
    return Sounds(
        hop,
        middle,
        torch.maximum(opened, (gain / RINGS_TO).clamp(max=1) * (opened < 1)),
        gain,
        10 * boxed(over, 3, 0).clamp(min=1e-6).log10(),
    )
