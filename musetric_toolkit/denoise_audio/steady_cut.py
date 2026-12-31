# ruff: noqa: PLR0913, PLR0915, PLR2004
import itertools
import math
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import torch
from torch.nn.functional import max_pool1d

from musetric_toolkit.denoise_audio import (
    gates,
    noise_floor,
    standing_lines,
    straight,
    tensors,
)
from musetric_toolkit.denoise_audio.cells import (
    CHUNK,
    EVEN_HZ,
    HOP,
    LOUDEST_BANDS,
    REST_EDGES_HZ,
    ROOM_AROUND_S,
    ROOM_LEAST_S,
    SHORT,
    SHUT_TIMES,
    SUNG_FADE_S,
    SUNG_NEAR_S,
    at_rest,
    decibels,
    dying_tones_out,
    even,
    faded,
    falls_in_every_rest,
    floor_rows,
    lowest_partial,
    mirrored,
    over_the_floor,
    over_time,
    pieces_of,
    rows_at,
    second_of,
    second_of_frames,
    smooth_in_time,
    sounding,
)
from musetric_toolkit.denoise_audio.edges import quiet_edges
from musetric_toolkit.denoise_audio.lone_lips import without_lone_lips
from musetric_toolkit.denoise_audio.moved_lines import HOP as MOVED_HOP
from musetric_toolkit.denoise_audio.moved_lines import SIZE as MOVED_SIZE
from musetric_toolkit.denoise_audio.moved_lines import Moved, moved_lines
from musetric_toolkit.denoise_audio.pick import nth_lowest
from musetric_toolkit.denoise_audio.rest_floor import (
    floor_of,
    over_in_ranges,
)
from musetric_toolkit.denoise_audio.tensors import array, boxed, fade, padded, tensor
from musetric_toolkit.denoise_audio.whole_sounds import LOOK_DEEP, Sounds, whole_sounds

FINE, LOW, LONG, CHANGE_HZ, TONES_TO_HZ = (
    4096,
    8192,
    16384,
    (260.0, 340.0),
    (12000.0, 14000.0),
)
JOIN, JOIN_HOP, JOIN_FRAMES, JOIN_SHARPER, OVER_IS_WORSE, SHORT_BEHIND_DB = (
    1024,
    256,
    7,
    1.5,
    3.0,
    1.5,
)
RUMBLE_HZ, RUMBLE_BAND_HZ, RUMBLE_FRAMES, RUMBLE_TIMES = (
    (52.0, 68.0),
    (15.0, 50.0),
    5,
    20.0,
)
STAYS_IN_REST, STAYS_FROM_HZ, RINGS_FRAMES, RINGS_STEP, RINGS_MOVES, SUNG_TIMES = (
    (21, 6.0),
    (70.0, 90.0),
    81,
    8,
    5,
    50.0,
)
LINE_TIMES, LINE_WHOLE_TIMES, LINE_FRAMES, LINE_BESIDE_HZ = (
    (2.5, 5.0),
    4.0,
    9,
    (30.0, 90.0),
)
FINE_BEHIND_DB, LOW_JOIN_HZ, NOT_IN_LOWS_DB = 1.5, (90.0, 180.0), 40.0
PAD = 60
SWAY_S, SWAY_ENOUGH_S, SWAY_QUANTILE, SWAY_LEAST_DB, SWAY_UNKNOWN_DB, SWAY_FADE_DB = (
    0.15,
    2.0,
    0.95,
    3.0,
    4.0,
    2.5,
)
DEEP_LOW_HZ, DEEP_BODY_HZ, DEEP_UNDER, DEEP_LOUD, DEEP_NOBODYS_HZ = (
    (40.0, 170.0),
    (300.0, 4000.0),
    (3.0, 8.0),
    (16.0, 40.0),
    (90.0, 150.0),
)
DEEP_IN, DEEP_FROM_HZ, DEEP_TO_HZ, DEEP_HELD_HZ, DEEP_HELD, DEEP_S, DEEP_MISSING = (
    4096,
    (40.0, 60.0),
    (150.0, 190.0),
    (200.0, 600.0),
    (0.3, 0.6),
    0.1,
    (0.1, 0.4),
)
GAPS_IN, GAPS_HZ, WEAK_TO_DB = 1024, (400.0, 700.0), (5.0, 8.0)
(
    AT_MOST_IN,
    AT_MOST_HZ,
    AT_MOST_TIMES,
    AT_MOST_S,
    AT_MOST_NEAR_S,
    AT_MOST_LEAST_S,
    AT_MOST_IN_RESTS,
    AT_MOST_SOUNDS,
    AT_MOST_FROM_HZ,
    AT_MOST_CLOSE_S,
    AT_MOST_ON_LINES,
) = (
    8192,
    (1500.0, 2500.0),
    (1.0, 1.3),
    (0.8, 0.2),
    8.0,
    (0.4, 1.0),
    2.0,
    0.1,
    (200.0, 300.0),
    (0.5, 1.5),
    (1.0, 1.15),
)
AT_MOST_OCTAVE, AT_MOST_LEAST_HZ = 1 / 4, 20.0
BARE_TO_HZ, BARE_TO_RATE, BARE_REACH = 17500.0, 0.47, range(-3, 4)
WAS_THERE_IN, WAS_THERE_OCTAVE, WAS_THERE_LEAST_HZ, WAS_THERE_TIMES = (
    (1024, 256, 1024),
    1 / 3,
    150.0,
    1.26,
)
WAS_THERE_FROM_HZ, WAS_SILENT_TIMES = (300.0, 600.0), (4.0, 10.0)
BARE_IN, BARE_FROM_HZ, BARE_BESIDE, BARE_TIMES, BARE_OWN, BARE_WITHIN_HZ = (
    (4096, 2048, 1024, 512),
    900.0,
    (4, 14),
    1.0,
    (2.0, 5.0),
    (8.0, 16.0),
)
PATH_LEAVES, PATH_HOLDS_S = 0.02, 0.15
BARE_STANDS_DB, BARE_TOGETHER, BARE_LOUDER, BARE_LONG, BARE_ALONE, BARE_MOST = (
    6.0,
    (0.35, 0.55),
    10.0,
    2048,
    (2.0, 5.0),
    1.4,
)
BARE_LOBE, BARE_MOST_ALONE, BARE_ROOM = 2, 4.0, 1.0
BARE_DEEPER_HZ, BARE_DEEPER = 180.0, (30.0, 100.0)
ROOM_WHOLE_DB, CLEAR_BREATH_DB = (0.8, 3.0), (4.0, 6.0)
LIFT_IN, LIFT_HZ, LIFT_LOWS_HZ, LIFT_FROM_DB, LIFT_CALM_DB, LIFT_S, LIFT_LEAST_S = (
    2048,
    (220.0, 17000.0),
    (180.0, 240.0),
    (3.0, 6.0),
    (1.0, 3.0),
    (1.0, 20.0),
    (0.15, 0.6),
)
LIFT_RESTS, LIFT_MOST, LIFT_ROUNDS = (0.5, 1.0), 2.5, 2
ALLOWED, PEAK_TIMES, PEAK_TIMES_LOW, LOW_HZ = 2.0, 14.0, 40.0, 200.0
LOWEST_SUNG, SUNG_AT_LEAST = 0.03, 0.1
TONE_HZ, BETWEEN_TIMES, CELL_TIMES = 65.0, 2.2, 2.4
CELL_ALLOWED, BY_CELL_FROM, HIGH_TONES_HZ, PATCH_AT_MOST = (
    1.9,
    (3.0, 8.0),
    (1000.0, 1500.0),
    1.4,
)
EVEN_OCTAVE, EVEN_FRAMES, EVEN_TIMES, EVEN_FROM_HZ, EVEN_FROM_LOWEST = (
    0.4,
    5,
    1.12,
    (70.0, 100.0),
    (0.6, 0.8),
)
SLOW_REACH, SLOW_QUANTILE, SLOW_OUT, SLOW_TIMES, SLOW_LEAST = (
    60,
    0.2,
    -0.8416,
    0.9,
    0.25,
)
NOT_SUDDEN_DB, SUDDEN_REACH, SUDDEN_WIDE = 30.0, 13, 3
BETWEEN_AT_LEAST, RAISED_AT_MOST, NOISE_AT_LEAST = 0.9, 2.0, 0.8
NEAR_OCTAVE, PATCH_OCTAVE = 1 / 6, 1 / 3
LEFT_LEAST, LEFT_TIMES = (0.04, 0.3), (1.1, 2.2)
SUDDEN_FRAMES, SUDDEN_TIMES, SUDDEN_QUANTILE = 13, 5.0, 0.3
HOLDS_IN, HOLDS_FROM, HOLDS_CHUNK = (2048, 8192), (30.0, 300.0), 400
(
    TONES_IN,
    TONES_ROUNDS,
    TONES_FRAMES,
    TONES_BESIDE_HZ,
    TONES_STAND_OUT,
    TONES_FROM,
    TONES_FROM_BIN,
) = ((1024, 2048, 4096, 8192), 2, 9, 180.0, (3.0, 8.0), (10.0, 100.0), (4.0, 8.0))
LOUDER_IN, LOUDER_ROUNDS, LOUDER_CELLS, LOUDER_TIMES = (
    (8192, 16384),
    2,
    (3, 3),
    (1.1, 1.6),
)
EVENLY_IN = (
    (8192, (0.0, 1.0), (600.0, 900.0), 7),
    (4096, (600.0, 900.0), (3500.0, 5000.0), 7),
    (2048, (3500.0, 5000.0), (1e6, 2e6), 9),
)
SEEN_BESIDE_HZ, SEEN_FRAMES, SEEN_QUANTILE, SEEN_TO_MEAN, SEEN_FLOOR = (
    90.0,
    7,
    0.4,
    0.88,
    0.3,
)
SEEN_DB, SEEN_OVER_DB, SEEN_ALONE_DB, SEEN_BEFORE_S, SEEN_AROUND = (
    (5.0, 9.0),
    (3.0, 6.0),
    5.0,
    0.7,
    (1, 3),
)
EVENLY_OCTAVE, EVENLY_WIDE, EVENLY_NEAR = 1 / 3, 1.0, (2.0, 5.0)
EVENLY_TO_DB, EVENLY_SHARE_OCTAVE, UNSUNG_TO_DB, TURNS_HZ = (
    (7.0, 11.0),
    2 / 3,
    (16.0, 22.0),
    (100.0, 200.0, 1500.0),
)
HUM_STANDS_DB, HUM_SEEN_DB, HUM_SWELLS_DB, HUM_BINS, UNDER_THE_NOTE = (
    (5.0, 9.0),
    (4.0, 8.0),
    (12.0, 16.0),
    5,
    (0.7, 0.85),
)
HUM_UNDER_NOTE_TIMES, HUM_ALONE_DB = 2.0, (12.0, 18.0)
EVENLY_TOP_HZ = 1500.0
EVENLY_CHANCE, EVENLY_CHANCE_IN_REST, EVENLY_CHANCE_IN_LOWS, EVENLY_LOWS_HZ = (
    0.12,
    0.4,
    3.0,
    (150.0, 350.0),
)
THROUGH_S, THROUGH_QUANTILE, THROUGH_STANDS_DB, THROUGH_NOTE, THROUGH_NEAR_HZ = (
    4.0,
    0.3,
    (3.0, 6.0),
    (0.7, 0.85),
    8.0,
)
THROUGH_LASTS, THROUGH_FALLS_DB = 4, (-20.0, -12.0)
(
    THROUGH_REST,
    THROUGH_RESTS,
    WHINE_NOW_DB,
    WHINE_NEAR_DB,
    WHINE_TIMES,
    THROUGH_OWN,
    THROUGH_OWN_SHARE,
    THROUGH_UNDER,
    THROUGH_OVER,
) = (30.0, 3, (8.0, 11.0), (8.0, 16.0), 4.0, (1.0, 4.0), 0.3, (4.0, 30.0), (1.5, 2.5))
ALWAYS_TIMES, ALWAYS_SHARE, ALWAYS_TOLD = 5.0, (0.85, 0.95), (6.0, 10.0)
WHINE_HZ, WHINE_NEAR_HZ, WHINE_LEAST, VOICE_TONES_IN = (
    (300.0, 3500.0),
    9.0,
    4,
    (2048, 4096),
)
KNOCK_AWAY, KNOCK_MOST, KNOCK_TIMES, KNOCK_UNDER = (6, 15), 1.4, (2.0, 4.0), 8192
CLICK_IN = (
    (2048, (50.0, 70.0), (200.0, 300.0), (1.6, 2.0), (6.0, 9.0)),
    (2048, (200.0, 300.0), (900.0, 1300.0), (0.7, 1.0), (4.0, 6.0)),
    (512, (700.0, 1100.0), (1e6, 2e6), (1.3, 1.9), (3.5, 5.0)),
)
KNOCKS_HZ, KNOCKS_TO_HZ, ABOVE_KNOCKS_DB = (170.0, 230.0), 300.0, (-12.0, -6.0)
CLICK_AWAY, CLICK_OCTAVE, CLICK_TIMES, CLICK_FRAMES = (4, 20), 1.0, (1.4, 2.0), 5
CLEAR_OVER = (0.0, 1.5)
(
    SURGE_S,
    SURGE_NEAR_S,
    SURGE_LEAST_S,
    SURGE_LEAST,
    SURGE_QUANTILE,
    SURGE_MOST,
    SURGE_FADE,
) = (0.35, 20.0, 0.25, 0.1, 0.9, 5.0, 1.5)
BODY_HEARD_HZ = (
    (150, 300),
    (300, 600),
    (600, 1200),
    (1200, 2400),
    (2400, 4800),
    (4800, 9600),
    (9600, 16000),
)
BODY_WEIGHS, HIGH_BODY = np.array((1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0)), np.array(
    (0.0, 0.0, 0.0, 2.0, 2.0, 2.0, 2.0)
)
FROM_THE_PITCH, NOTE_NEAR_S = (0.6, 0.8), 0.25
ISLAND_OPEN, ISLAND_S, ISLAND_CLEAR, LOWS_CLEAR, LOWS_RISE = (
    0.2,
    0.15,
    (1.65, 1.9),
    (3.0, 4.0),
    (4.5, 5.5),
)
STROKE_REACH, LOWS_STROKES = 2, 4.0
LOWS_IN_HZ, LOWS_PART_HZ, LOWS_AT_THE_PARTIAL = (
    ((-10, 60), (60, 90), (90, 120), (120, 150)),
    7.0,
    0.9,
)
(
    ONLY_ROOM_HZ,
    ONLY_ROOM_SURE,
    ONLY_ROOM_FADE,
    ONLY_ROOM_QUANTILE,
    ONLY_ROOM_BETWEEN_S,
    ONLY_ROOM_EDGE_S,
    ONLY_ROOM_LOWS_HZ,
) = (
    (
        (30, 60),
        (60, 150),
        (150, 300),
        (300, 600),
        (600, 1200),
        (1200, 2400),
        (2400, 4800),
        (4800, 9600),
        (9600, 16000),
    ),
    3.0,
    1.3,
    0.9,
    0.25,
    0.05,
    (150.0, 250.0),
)
SHORT_ALONE, LOWS_IN_BODY = (2.0, 3.0), (2.0, 2.8)
SURGE_TIMES, SURGE_TO_HZ, BODY_S, BODY_LASTS_S, BODY_ALONE, BODY_OCTAVES = (
    (2.0, 3.0),
    (9000.0, 12000.0),
    0.1,
    0.3,
    6.0,
    (1.5, 2.3),
)
CLEAR_OF_ROOM, BODY_CLEAR, BODY_HZ = (1.5, 2.0), (2.5, 4.0), (200.0, 400.0)
WHINE_ITSELF_DB = (9.0, 18.0)
SHORT_CLEAR, SHORT_TIMES, SHORT_OCTAVES, SHORT_HZ = (
    (4.0, 8.0),
    (1.5, 3.0),
    (2, 4, 8, 16),
    (350.0, 700.0),
)
CLEAR_QUANTILE, CLEAR_FRAMES, CLEAR_TIMES, FAINT_TIMES, EVENLY_CHANCE_ALONE = (
    0.95,
    9,
    (2.3, 3.0),
    (1.25, 1.6),
    1.0,
)
ON_A_PARTIAL, PARTIALS_TOLD = 0.15, 12
(
    DRIFTS_LEAST_S,
    DRIFTS_SHARE,
    DRIFTS_AROUND_S,
    DRIFTS_EVEN_DB,
    DRIFTS_MOST_DB,
    DRIFTS_BESIDE,
    DRIFTS_REFUSE,
    PASSED_BY_DB,
) = ((0.7, 1.1), (0.45, 0.7), 1.5, 4.0, 21.0, 16, 3, (5.0, 9.0))
KNOWN_FADES_S = 0.5
CELLS_ENOUGH = (25.0, 60.0)
DEEP_HZ, DEEP_TIMES, FAR_TIMES = (110.0, 170.0), 5.0, 20.0
BANDS_HZ = 25 * 2 ** (np.arange(60) / 6)


@dataclass(frozen=True)
class Look:
    hop: int
    box: int
    tones: tuple[tuple[int, float], ...]
    near_frames: int
    patch_frames: int
    seen_between: bool = True
    tone_power: float = 1.0
    tones_high: tuple[tuple[int, float], ...] = ()
    rings_times: float = 2.0


LOOKS = {
    SHORT: Look(128, 3, (), 5, 9, False),
    FINE: Look(512, 3, ((3, 6.0), (9, 4.0), (21, 3.0)), 9, 17),
    LOW: Look(512, 3, ((3, 9.0),), 9, 17),
    LONG: Look(2048, 1, ((1, 10.0), (3, 6.0)), 3, 5, True, 0.7, ((7, 2.7),), 3.0),
}
PIECES, OVER_AT_MOST = 4, 1e20


@lru_cache(None)
def window_of(size: int) -> torch.Tensor:
    at = 2 * np.pi * np.arange(size) / size
    return tensor(
        (
            0.35875
            - 0.48829 * np.cos(at)
            + 0.14128 * np.cos(2 * at)
            - 0.01168 * np.cos(3 * at)
        ).astype(np.float32)
    )


def logged(values: torch.Tensor, least: float = 1e-9) -> torch.Tensor:
    return values.clamp(min=least).log()


def fade_logs(
    values: torch.Tensor, bounds: tuple[float, float], least: float = 1e-9
) -> torch.Tensor:
    return fade(logged(values, least), math.log(bounds[0]), math.log(bounds[1]))


def held_to(
    bound: torch.Tensor | float, level: torch.Tensor, least: float = 1e-12
) -> torch.Tensor:
    return (bound / level.clamp(min=least)).sqrt().clamp(max=1)


def spectra(
    wave: torch.Tensor, first: int, last: int, size: int, hop: int
) -> torch.Tensor:
    return tensors.spectra(wave, first, last, size, hop, window_of(size))


def lowest_near(values: torch.Tensor, reach: int) -> torch.Tensor:
    return nth_lowest(
        padded(values, reach, reach, 1, "reflect"), 2 * reach + 1, reach // 2, 1
    )


def middle_beside(values: torch.Tensor, reach: int) -> torch.Tensor:
    return nth_lowest(
        padded(values, reach, reach, 1, "reflect"), 2 * reach + 1, reach, 1
    )


def quantile_in_time(values: torch.Tensor, reach: int, share: float) -> torch.Tensor:
    return nth_lowest(
        padded(values, reach, reach, 0), 2 * reach + 1, round(share * 2 * reach), 0
    )


def left_least(level: torch.Tensor) -> torch.Tensor:
    grown = (
        (level.clamp(min=1e-9) / LEFT_TIMES[0]).log()
        / math.log(LEFT_TIMES[1] / LEFT_TIMES[0])
    ).clamp(0, 1)
    return LEFT_LEAST[0] * (LEFT_LEAST[1] / LEFT_LEAST[0]) ** grown


def stands_in_tone(
    ratio: torch.Tensor, reach: int, tones: tuple[tuple[int, float], ...]
) -> torch.Tensor:
    share = torch.ones_like(ratio)
    for frames, times in tones:
        near = boxed(boxed(ratio, frames, 0), 3, 1)
        share = torch.minimum(
            share,
            times
            * lowest_near(near, reach).clamp(min=NOISE_AT_LEAST)
            / near.clamp(min=1e-12),
        )
    return share


@tensors.carries("ratio")
def rings_on(
    ratio: torch.Tensor, reach: int, frames: int, step: int, times: float
) -> torch.Tensor:
    side = max(1, frames // (2 * step))
    level = boxed(ratio, step + 1, 0)[::step]
    around = nth_lowest(padded(level, side, side, 0), side + 1, side // 2, 0)
    near = boxed(torch.minimum(around[:-side], around[side:]), 3, 1)
    share = (
        times
        * lowest_near(near, reach).clamp(min=NOISE_AT_LEAST)
        / near.clamp(min=1e-12)
    ).clamp(max=1) ** 2
    sung, faint, wide = boxed(level, 3, 1) > SUNG_TIMES, share < 1, RINGS_MOVES // 2

    def goes(
        sung: torch.Tensor, faint: torch.Tensor, since: torch.Tensor
    ) -> torch.Tensor:
        return torch.maximum(
            sung, faint * max_pool1d(since[:, None], 2 * wide + 1, 1, wide)[:, 0]
        )

    since = tensors.walked(
        (sung.to(torch.float32)[None], faint.to(torch.float32)[None]),
        level.new_zeros((1, level.shape[1])),
        goes,
    )[0]
    share = torch.where(since > 0, share, 1)
    at = np.minimum(np.arange(len(ratio)) / step, len(share) - 1)
    first = np.minimum(at.astype(int), len(share) - 1)
    after, part = tensor(np.minimum(first + 1, len(share) - 1)), over_time(at - first)
    first = tensor(first)
    return (1 - part) * share[first] + part * share[after]


def stands_in_time(bands: torch.Tensor) -> torch.Tensor:
    usual = quantile_in_time(bands, SUDDEN_FRAMES, SUDDEN_QUANTILE)
    heard = (
        bands[:, tensor((BANDS_HZ > 200) & (BANDS_HZ < 8000))]
        .sort(1)
        .values[:, -12:]
        .mean(1)[:, None]
    )
    jumps = heard / quantile_in_time(heard, SUDDEN_FRAMES, SUDDEN_QUANTILE).clamp(
        min=1e-9
    )
    sudden = (jumps.clamp(min=1e-9) / SUDDEN_TIMES).log2().clamp(0, 1)
    return (SUDDEN_TIMES / 2 * usual.clamp(min=1) / bands.clamp(min=1e-9)).clamp(
        max=1
    ) ** sudden


def line_share(
    ratio: torch.Tensor,
    floor: torch.Tensor,
    hertz: np.ndarray,
    frames: int,
    bins: torch.Tensor,
) -> torch.Tensor:
    first, last = (
        max(1, round(reach / (hertz[1] - hertz[0]))) for reach in LINE_BESIDE_HZ
    )
    wide = padded(floor, last, last, 1, "reflect")
    places = np.r_[-last : -first + 1, first : last + 1]
    beside = tensors.median(
        torch.stack([wide[:, last + int(place) + bins] for place in places])
    )
    ratio, floor = ratio[:, bins], floor[:, bins]
    line = fade_logs(floor / beside.clamp(min=noise_floor.TINY), LINE_TIMES)
    return (
        line
        * held_to(LINE_WHOLE_TIMES, boxed(ratio, frames, 0))
        * held_to(LINE_WHOLE_TIMES, ratio)
    )


def rumble_share(
    ratio: torch.Tensor, floor: torch.Tensor, real_hz: torch.Tensor
) -> torch.Tensor:
    under = ((real_hz >= RUMBLE_BAND_HZ[0]) & (real_hz <= RUMBLE_BAND_HZ[1])).to(
        torch.float32
    )
    bins = under.sum(1)
    level = torch.minimum(
        (ratio * under).sum(1) / bins.clamp(min=1),
        (ratio * floor * under).sum(1)
        / (floor * under).sum(1).clamp(min=noise_floor.TINY),
    )
    return (bins > 0)[:, None] * (
        RUMBLE_TIMES / boxed(level[:, None], RUMBLE_FRAMES, 0).clamp(min=1e-12)
    ).clamp(max=1)


@tensors.carries("power", "floor", "rest", "bands", "real_hz", "hums")
def share_taken(
    power: torch.Tensor,
    floor: torch.Tensor,
    rest: torch.Tensor,
    hertz: np.ndarray,
    bands: torch.Tensor,
    look: Look,
    real_hz: torch.Tensor,
    hums: torch.Tensor | None,
) -> torch.Tensor:
    ratio, rest = power / floor, rest.reshape(-1, 1)
    near = torch.maximum(boxed(boxed(ratio, look.box, 0), 3, 1), ratio)
    reach = max(3, round(TONE_HZ / (hertz[1] - hertz[0])))
    tone = stands_in_tone(ratio, reach, look.tones)
    if look.tones_high:
        high = fade(real_hz, *HIGH_TONES_HZ)
        tone = (1 - high) * tone + high * torch.minimum(
            tone, stands_in_tone(ratio, reach, look.tones_high)
        )
    tone = tone**look.tone_power
    between = (
        torch.minimum(
            ratio, BETWEEN_TIMES * lowest_near(near, reach).clamp(min=NOISE_AT_LEAST)
        )
        if look.seen_between
        else ratio
    ) * floor
    floor_near, floor_patch = even(floor, hertz, NEAR_OCTAVE), even(
        floor, hertz, PATCH_OCTAVE
    )
    level = boxed(even(between, hertz, NEAR_OCTAVE), look.near_frames, 0) / floor_near
    patch = (
        boxed(even(between, hertz, PATCH_OCTAVE), look.patch_frames, 0) / floor_patch
    )
    del between
    now, calm = rows_at(hertz, BANDS_HZ, bands), (
        rows_at(hertz, BANDS_HZ, stands_in_time(bands)) if look.hop == HOP else 1
    )
    least = 1 - left_least(patch)
    under = tone * torch.minimum(
        least,
        torch.minimum(
            ALLOWED / level.clamp(min=1e-12), CELL_TIMES / near.clamp(min=1e-12)
        ).sqrt(),
    )
    clear = (tone > BETWEEN_AT_LEAST).to(torch.float32)
    held = boxed(
        even(under.square() * ratio * clear, hertz, NEAR_OCTAVE), look.near_frames, 0
    ) / boxed(even(clear, hertz, NEAR_OCTAVE), look.near_frames, 0).clamp(min=0.05)
    under = torch.minimum(
        under * (1 / held.clamp(min=1e-9)).clamp(1, RAISED_AT_MOST).sqrt(), least
    )
    by_cell = fade_logs(patch, BY_CELL_FROM)
    under = (1 - by_cell) * under + by_cell * tone * held_to(CELL_ALLOWED, ratio)
    taken = (
        boxed(
            even(under.square() * ratio * floor, hertz, PATCH_OCTAVE),
            look.patch_frames,
            0,
        )
        / floor_patch
    )
    under = under * held_to(PATCH_AT_MOST, taken, 1e-9)
    del held, clear, by_cell, taken, patch, least, floor_near, floor_patch
    low = (
        (FAR_TIMES / torch.maximum(near, now).clamp(min=1e-12)).clamp(max=1)
        * tone
        * held_to(DEEP_TIMES, level)
    )
    deep = 1 - fade(real_hz, *DEEP_HZ)
    whole = held_to(torch.where(real_hz < LOW_HZ, PEAK_TIMES_LOW, PEAK_TIMES), near)
    if look.seen_between:
        sounds_on = stands_in_tone(
            ratio,
            reach,
            ((max(1, STAYS_IN_REST[0] * HOP // look.hop), STAYS_IN_REST[1]),),
        )
        sounds_on = torch.minimum(
            sounds_on,
            rings_on(
                ratio,
                reach,
                RINGS_FRAMES * HOP // look.hop,
                max(1, RINGS_STEP * HOP // look.hop),
                look.rings_times,
            ),
        )
        whole = whole * (1 - fade(real_hz, *STAYS_FROM_HZ) * (1 - sounds_on))
    share = calm * (
        rest * whole
        + (1 - rest) * (deep * torch.maximum(low, under) + (1 - deep) * under)
    )
    if look.seen_between and hums is not None:
        bins = (hums > 0).any(0).nonzero()[:, 0]
        share[:, bins] = torch.maximum(
            share[:, bins],
            hums[:, bins]
            * line_share(
                ratio, floor, hertz, max(1, LINE_FRAMES * HOP // look.hop), bins
            ),
        )
    return torch.maximum(
        share, (1 - fade(real_hz, *RUMBLE_HZ)) * rumble_share(ratio, floor, real_hz)
    )


@tensors.carries("power", "floor")
def in_bands(
    power: torch.Tensor, floor: torch.Tensor, hertz: np.ndarray
) -> torch.Tensor:
    pick = tensor(np.clip(np.round(BANDS_HZ / hertz[1]).astype(int), 0, len(hertz) - 1))
    return (
        even(power, hertz, PATCH_OCTAVE)[:, pick]
        / even(floor, hertz, PATCH_OCTAVE)[:, pick]
    )


def floors_along(
    floors: torch.Tensor,
    hertz: np.ndarray,
    rate: int,
    seconds: np.ndarray,
    speed: np.ndarray | None = None,
) -> torch.Tensor:
    row = np.minimum(np.round(seconds).astype(int), len(floors) - 1)
    if speed is None or np.ptp(speed) == 0:
        rows, back = np.unique(row, return_inverse=True)
        return rows_at(
            hertz,
            np.arange(noise_floor.BINS) * rate / noise_floor.SIZE,
            floors[tensor(rows)],
        )[tensor(back)]
    speed = over_time(speed, np.float64)
    at = (
        tensor(np.asarray(hertz, np.float64)) * speed * noise_floor.SIZE / rate
    ).clamp(max=noise_floor.BINS - 1)
    left = at.long().clamp(max=noise_floor.BINS - 2)
    share, floors = (at - left).to(torch.float32), floors[tensor(row)]
    lower, upper = floors.gather(1, left), floors.gather(1, left + 1)
    return (lower + share * (upper - lower)) * speed.to(torch.float32)


def sung_at(sure: np.ndarray, length: int, rate: int) -> torch.Tensor:
    near, wide = (
        max(1, round(seconds * rate / straight.HOP))
        for seconds in (SUNG_NEAR_S + SUNG_FADE_S / 2, SUNG_FADE_S / 2)
    )
    reached = np.convolve(sure, np.ones(2 * near + 1), "same") > 0.5
    return tensors.interp(
        tensors.along(length),
        tensors.along(len(sure), straight.HOP),
        boxed(over_time(reached), 2 * wide + 1, 0)[:, 0],
    )[:, None].to(torch.float32)


@tensors.carries("audio", "floors", "way")
def taken_from(
    audio: torch.Tensor,
    floors: torch.Tensor,
    known: np.ndarray,
    rest: np.ndarray,
    rate: int,
    size: int,
    part: np.ndarray,
    way: torch.Tensor | None = None,
    to_hz: tuple[float, float] | None = None,
    named: tuple[standing_lines.Line, ...] = (),
    wanted: np.ndarray | None = None,
) -> torch.Tensor:
    look = LOOKS[size]
    hop, hertz, shape, channels = (
        look.hop,
        np.arange(size // 2 + 1) * rate / size,
        window_of(size),
        audio.shape[1],
    )
    count = len(audio) // hop + 1
    part = array(part)
    kept = np.flatnonzero(part)
    bins = slice(max(0, kept[0] - 30), kept[-1] + 31)
    out, weight = torch.zeros(
        (len(audio) + 2 * size, channels), dtype=torch.float32, device=audio.device
    ), torch.zeros((len(audio) + 2 * size, 1), dtype=torch.float32, device=audio.device)
    place, speed = np.arange(count) * hop / rate, None
    if way is not None:
        sung_at = array(
            tensors.interp(tensors.along(count, hop), way, tensors.along(len(way)))
        )
        place = sung_at / rate
        first = np.clip(sung_at.astype(int), 0, len(way) - 3)
        steps = [array(way[tensor(first + one)]) for one in range(3)]
        share = np.clip(sung_at - first, 0, 1)
        speed = array(
            boxed(
                over_time(
                    (1 - share) * (steps[1] - steps[0]) + share * (steps[2] - steps[1]),
                    np.float64,
                ),
                2 * (size // hop // 2) + 1,
                0,
            )
        )[:, 0]
    rest = np.interp(place * rate / HOP, np.arange(len(rest)), rest)
    allowed = known[np.minimum(np.round(place).astype(int), len(known) - 1)]
    scale = 2 / (noise_floor.SIZE * float(shape.square().sum()) * channels)
    part, hums_by_voice = tensor(part[bins].astype(np.float32)), any(
        line.under_voice for line in named
    )
    chunk = max(PAD, CHUNK * HOP * (FINE + HOP) // (hop * (size + hop))) * PIECES
    for first in range(0, count, chunk):
        last = min(first + chunk, count)
        if (
            wanted is not None
            and not wanted[
                max(0, round(place[first] * rate) - size) : round(
                    place[last - 1] * rate
                )
                + size
            ].any()
        ):
            continue
        begin, end = max(0, first - PAD), min(count, last + PAD)
        found = spectra(audio, begin, end, size, hop)
        power = tensors.energy(found) * scale
        fast = None if speed is None else speed[begin:end]
        floor = floors_along(floors, hertz, rate, place[begin:end], fast).clamp(
            min=noise_floor.TINY
        )
        bands = in_bands(power, floor, hertz)
        real_hz = tensor(hertz[bins].astype(np.float32)) * (
            torch.ones((end - begin, 1), device=audio.device)
            if fast is None
            else over_time(fast)
        )
        hums = around_hums(real_hz, named) if hums_by_voice else None
        share = (
            share_taken(
                power[:, bins],
                floor[:, bins],
                over_time(rest[begin:end]),
                hertz[bins],
                bands,
                look,
                real_hz,
                hums,
            )
            * part
            * over_time(allowed[begin:end])
        )
        if to_hz:
            share = share * (1 - fade(real_hz, *to_hz))
        cut = torch.zeros(
            (last - first, channels, len(hertz)),
            dtype=torch.complex64,
            device=audio.device,
        )
        inside = slice(first - begin, last - begin)
        cut[:, :, bins] = found[inside][:, :, bins] * share[inside][:, None]
        tensors.laid(out, tensors.back(cut, size, shape), first, hop)
        tensors.laid(weight, shape.square().expand(last - first, 1, size), first, hop)
    return (out / weight.clamp(min=1e-6))[size : size + len(audio)]


def around_hums(
    hertz: torch.Tensor, named: tuple[standing_lines.Line, ...]
) -> torch.Tensor:
    away = torch.stack(
        [(hertz - line.hertz).abs() for line in named if line.under_voice]
    ).amin(0)
    return (
        (standing_lines.HUM_HZ[1] - away)
        / (standing_lines.HUM_HZ[1] - standing_lines.HUM_HZ[0])
    ).clamp(0, 1)


def sudden_at(
    audio: torch.Tensor, floors: torch.Tensor, rate: int, count: int
) -> np.ndarray:
    hertz, shape, rows = (
        np.arange(JOIN // 2 + 1) * rate / JOIN,
        tensor(np.hanning(JOIN + 1)[:-1].astype(np.float32)),
        [],
    )
    edges = np.round(REST_EDGES_HZ / hertz[1]).astype(int)
    scale = 2 / (noise_floor.SIZE * float(shape.square().sum()) * audio.shape[1])
    for first in range(0, count, CHUNK * 8):
        last = min(first + CHUNK * 8, count)
        power = (
            tensors.energy(tensors.spectra(audio, first, last, JOIN, JOIN_HOP, shape))
            * scale
        )
        floor = floors_along(
            floors, hertz, rate, np.arange(first, last) * JOIN_HOP / rate
        ).clamp(min=noise_floor.TINY)
        rows.append(
            torch.stack(
                [
                    power[:, low:high].sum(1) / floor[:, low:high].sum(1)
                    for low, high in itertools.pairwise(edges)
                ],
                1,
            )
        )
    heard = torch.cat(rows).sort(1).values[:, -LOUDEST_BANDS:].mean(1)[:, None] + 1
    jumps = (
        heard / quantile_in_time(heard, SUDDEN_REACH, SUDDEN_QUANTILE) / SUDDEN_TIMES
    ).log2()
    return array(
        boxed(tensors.highest_near(jumps.clamp(0, 1), SUDDEN_WIDE, 0, "edge"), 3, 0)
    )[:, 0]


def low_by_chance(hertz: np.ndarray, rate: int) -> np.ndarray:
    wide = 2 * np.maximum(hertz * (2 ** (EVEN_OCTAVE / 2) - 1), EVEN_HZ)
    free = 2 / (9 * 2 * wide * (EVEN_FRAMES + 1) * JOIN_HOP / rate)
    return np.maximum(1 - free + SLOW_OUT * np.sqrt(free), 0.3) ** 3


def lowest_note(audio: torch.Tensor, rate: int) -> float:
    pitch, sure = array(straight.sung(audio.mean(1), rate))
    return (
        float(np.quantile(pitch[sure], LOWEST_SUNG))
        if sure.mean() > SUNG_AT_LEAST
        else 0.0
    )


@tensors.carries("power", "floor", "rest", "hums")
def not_with_the_voice(
    power: torch.Tensor,
    floor: torch.Tensor,
    rest: torch.Tensor,
    hertz: np.ndarray,
    rate: int,
    hums: torch.Tensor | None = None,
    lowest_hz: float = 0.0,
) -> torch.Tensor:
    level = boxed(even(power, hertz, EVEN_OCTAVE), EVEN_FRAMES, 0) / even(
        floor, hertz, EVEN_OCTAVE
    )
    pick = np.unique(
        np.clip(np.round(BANDS_HZ / hertz[1]).astype(int), 0, len(hertz) - 1)
    )
    slow = rows_at(
        hertz,
        hertz[pick],
        quantile_in_time(level[:, tensor(pick)], SLOW_REACH, SLOW_QUANTILE),
    )
    most = (
        (SLOW_TIMES * slow / tensor(low_by_chance(hertz, rate).astype(np.float32)))
        .clamp(min=SLOW_LEAST)
        .clamp(max=EVEN_TIMES)
    )
    held = boxed(held_to(most, level, 1e-9), 3, 0)
    from_hz = [
        max(least, part * lowest_hz)
        for least, part in zip(EVEN_FROM_HZ, EVEN_FROM_LOWEST, strict=False)
    ]
    free = 1 - fade(hertz, *from_hz)
    free = torch.maximum(
        rest.reshape(-1, 1),
        (
            free
            if hums is None
            else torch.maximum(torch.as_tensor(hums, device=free.device), free)
        ),
    )
    return free + (1 - free) * held


def joined(
    takens: list[torch.Tensor],
    behind_db: list[torch.Tensor],
    floors: torch.Tensor,
    rate: int,
    rest: np.ndarray | None = None,
    named: tuple[standing_lines.Line, ...] = (),
    lowest_hz: float = 0.0,
) -> torch.Tensor:
    hertz, shape, count = (
        np.arange(JOIN // 2 + 1) * rate / JOIN,
        tensors.root_hann(JOIN),
        len(takens[0]) // JOIN_HOP + 1,
    )
    out, channels = (
        torch.zeros(
            (len(takens[0]) + 2 * JOIN, takens[0].shape[1]), device=takens[0].device
        ),
        takens[0].shape[1],
    )
    pick = np.unique(
        np.clip(np.round(BANDS_HZ / hertz[1]).astype(int), 0, len(hertz) - 1)
    )
    picked, energy = tensor(pick), float(shape.square().sum())
    scale = 2 / (noise_floor.SIZE * energy * channels)
    hums = (
        around_hums(tensor(hertz.astype(np.float32)), named)
        if any(line.under_voice for line in named)
        else None
    )
    for first in range(0, count, CHUNK * PIECES):
        last = min(first + CHUNK * PIECES, count)
        begin, end = max(0, first - PAD), min(count, last + PAD)
        found = [
            tensors.spectra(taken, begin, end, JOIN, JOIN_HOP, shape)
            for taken in takens
        ]
        floor = floors_along(
            floors, hertz, rate, np.arange(begin, end) * JOIN_HOP / rate
        ).clamp(min=noise_floor.TINY)
        usual, scores = even(floor, hertz, PATCH_OCTAVE)[:, picked], []
        for one, behind in zip(found, behind_db, strict=False):
            over = decibels(
                boxed(
                    even(tensors.energy(one) * scale, hertz, PATCH_OCTAVE)[:, picked],
                    JOIN_FRAMES,
                    0,
                )
                / usual,
                1e-4,
            )
            scores.append(
                torch.where(over < 1, over, 1 - OVER_IS_WORSE * (over - 1))
                - behind[begin:end]
            )
        scores = torch.stack(scores)
        weights = (JOIN_SHARPER * (scores - scores.amax(0))).exp()
        weights = boxed(weights / weights.sum(0), 3, 1)
        cut = sum(
            one * rows_at(hertz, hertz[pick], weight)[:, None]
            for one, weight in zip(found, weights, strict=False)
        )
        if rest is not None:
            calm = over_time(
                np.interp(
                    np.arange(begin, end) * JOIN_HOP / HOP, np.arange(len(rest)), rest
                )
            )
            cut = (
                cut
                * not_with_the_voice(
                    tensors.energy(cut) * scale,
                    floor,
                    calm,
                    hertz,
                    rate,
                    hums,
                    lowest_hz,
                )[:, None]
            )
        tensors.laid(
            out,
            tensors.back(cut[first - begin : last - begin], JOIN, shape),
            first,
            JOIN_HOP,
        )
    return out[JOIN : JOIN + len(takens[0])] * (JOIN_HOP / energy)


@tensors.carries("audio", "floors", "found")
def takens_of(
    audio: torch.Tensor,
    floors: torch.Tensor,
    known: np.ndarray,
    rest: np.ndarray,
    rate: int,
    found: tuple[torch.Tensor, torch.Tensor, np.ndarray] | None,
    named: tuple[standing_lines.Line, ...] = (),
) -> dict[int, torch.Tensor]:
    def parts(size):
        return np.arange(size // 2 + 1) * rate / size

    def rises(size, bounds):
        return faded(parts(size), *bounds)

    def plain(size, part, way=None, to_hz=None, wave=audio, wanted=None):
        return taken_from(
            wave, floors, known, rest, rate, size, part, way, to_hz, named, wanted
        )

    low, high = 1 - rises(LOW, CHANGE_HZ), rises(FINE, CHANGE_HZ)
    if found is None:
        fine = plain(LOW, low) + plain(FINE, high)
        return {FINE: fine, SHORT: plain(SHORT, np.ones(SHORT // 2 + 1))}
    even_pitch, way, sure = found
    sung, top = sung_at(array(sure), len(audio), rate), plain(
        FINE, rises(FINE, TONES_TO_HZ)
    )
    here, away = array(sung[:, 0] > 0), array(sung[:, 0] < 1)
    fine = plain(LOW, low, way, None, even_pitch, here) + plain(
        FINE, high, way, TONES_TO_HZ, even_pitch, here
    )
    long = plain(LONG, np.ones(LONG // 2 + 1), way, TONES_TO_HZ, even_pitch, here)
    fine = sung * straight.as_sung(fine, way) + (1 - sung) * (
        plain(LOW, low, wanted=away) + plain(FINE, high, to_hz=TONES_TO_HZ, wanted=away)
    )
    long = sung * straight.as_sung(long, way) + (1 - sung) * plain(
        LONG, np.ones(LONG // 2 + 1), to_hz=TONES_TO_HZ, wanted=away
    )
    return {
        LONG: long + top,
        FINE: fine + top,
        SHORT: plain(SHORT, np.ones(SHORT // 2 + 1)),
    }


def behind_by(
    audio: torch.Tensor, sizes: list[int], floors: torch.Tensor, rate: int
) -> list[torch.Tensor]:
    sudden = over_time(sudden_at(audio, floors, rate, len(audio) // JOIN_HOP + 1))
    hertz = np.arange(JOIN // 2 + 1) * rate / JOIN
    in_lows = 1 - fade(
        hertz[
            np.unique(
                np.clip(np.round(BANDS_HZ / hertz[1]).astype(int), 0, len(hertz) - 1)
            )
        ],
        *LOW_JOIN_HZ,
    )
    behind = {
        SHORT: SHORT_BEHIND_DB
        + NOT_SUDDEN_DB * (1 - sudden)
        + NOT_IN_LOWS_DB * in_lows,
        LONG: 0 * (sudden + in_lows),
        FINE: (FINE_BEHIND_DB if LONG in sizes else 0) * (1 - in_lows + 0 * sudden),
    }
    return [behind[size] for size in sizes]


def bands_over(
    power: torch.Tensor, floor: torch.Tensor, edges: list[tuple[int, int]]
) -> torch.Tensor:
    return torch.stack(
        [power[:, low:high].sum(1) / floor[:, low:high].sum(1) for low, high in edges],
        1,
    )


@tensors.carries("power", "floors", "audio")
def rests_of(
    power: torch.Tensor,
    floors: torch.Tensor,
    known: np.ndarray,
    audio: torch.Tensor,
    rate: int,
) -> tuple[np.ndarray, float]:
    second = second_of_frames(len(power), rate, len(known))
    steady = (
        1
        - lines_of_the_noise(
            floors, np.arange(noise_floor.BINS) * rate / noise_floor.SIZE
        )
        + 1e-3
    )
    over = over_the_floor(power * steady[tensor(second)], floors * steady, second, rate)
    rest = np.interp(
        np.arange(len(audio) // HOP + 1) * HOP / noise_floor.HOP,
        np.arange(len(power)),
        at_rest(over),
    )
    return rest, round(
        float((known[second] & (over < SHUT_TIMES)).sum() * noise_floor.HOP / rate), 1
    )


@tensors.carries("power", "mean", "falls")
def without_dying_tones(
    power: torch.Tensor,
    frames: np.ndarray,
    mean: torch.Tensor,
    hertz: np.ndarray,
    falls: torch.Tensor | float = 0.0,
) -> torch.Tensor:
    return dying_tones_out(power, [frames], mean[None], hertz, falls)[0]


def drifting(
    power: torch.Tensor,
    floors: torch.Tensor,
    parts: list[tuple[int, int]],
    hertz: np.ndarray,
    rate: int,
) -> torch.Tensor:
    parts = [
        (first, last)
        for first, last in parts
        if (last - first) * noise_floor.HOP / rate >= ROOM_LEAST_S
    ]
    if not parts:
        return floors.clone()
    halves = torch.stack(
        [
            torch.stack(
                [
                    power[first : (first + last) // 2].mean(0),
                    power[(first + last) // 2 : last].mean(0),
                ]
            )
            for first, last in parts
        ]
    )
    level = halves.mean(1)
    stands = fade(
        10 * (level / beside_of(level, hertz).clamp(min=noise_floor.TINY)).log10(),
        *HUM_STANDS_DB,
    )
    even_db = decibels(boxed(halves, 3, 2), noise_floor.TINY).diff(dim=1)[:, 0].abs()
    goes_on_at = wider(stands * (even_db < DRIFTS_EVEN_DB), 3)
    begins, ends = (
        np.array(one) * noise_floor.HOP / rate for one in zip(*parts, strict=False)
    )
    long, lines, over, logs = (
        ends - begins,
        torch.zeros_like(floors),
        torch.ones_like(floors),
        logged(level, noise_floor.TINY),
    )
    for node in range(len(floors)):
        away = np.maximum(0, np.maximum(begins - node, node - ends))
        here = np.flatnonzero(away < 2 * DRIFTS_AROUND_S)
        if not len(here):
            continue
        near, inside, seen = (
            long[here] * np.exp(-((away[here] / DRIFTS_AROUND_S) ** 2)),
            slice(int(here[0]), int(here[-1]) + 1),
            here - here[0],
        )
        some, weights = goes_on_at[inside][tensor(seen)], lambda values: tensor(
            np.asarray(values, np.float32)
        )
        lines[node] = fade(weights(near / near.sum()) @ some, *DRIFTS_SHARE) * fade(
            weights(long[here]) @ some, *DRIFTS_LEAST_S
        )
        close = (
            near * np.exp(-((away[here] / ROOM_AROUND_S[1]) ** 2) / 2)
            + 1e-9 * near
            + 1e-30
        )
        over[node] = (
            (weights(close / close.sum()) @ logs[inside][tensor(seen)]).exp()
            / floors[node]
        ).clamp(min=1)
    most = tensors.highest_near(
        tensors.highest_near(over * (lines > 0), DRIFTS_REFUSE, 0), DRIFTS_BESIDE, 1
    )
    return floors * (lines * (decibels(most, 1) < DRIFTS_MOST_DB) * over.log()).exp()


@tensors.carries("audio", "floors")
def lines_that_drift(
    audio: torch.Tensor, floors: torch.Tensor, known: np.ndarray, rate: int
) -> torch.Tensor:
    power, hertz = (
        noise_floor.power_of(audio),
        np.arange(noise_floor.BINS) * rate / noise_floor.SIZE,
    )
    calm = over_in_ranges(audio, power, floors, known, rate)[2]
    lower, higher = (
        drifting(power, floors, parts, hertz, rate)
        for parts in (noise_floor.runs_of(calm), pieces_of(calm, rate))
    )
    return torch.where(tensor(hertz < WHINE_HZ[0]), lower, higher)


def turned_down(
    taken: torch.Tensor,
    audio: torch.Tensor,
    floors: torch.Tensor,
    rate: int,
    size: int,
    how: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
) -> torch.Tensor:
    edge, length = min(size, len(audio) - 1), len(audio)
    audio, taken = mirrored(audio, edge), mirrored(taken, edge)
    hop, hertz, shape, count = (
        size // 8,
        np.arange(size // 2 + 1) * rate / size,
        tensors.root_hann(size),
        len(audio) // (size // 8) + 1,
    )
    energy, rows = float(shape.square().sum()), floor_rows(floors, hertz, rate)
    scale, out = 2 / (noise_floor.SIZE * energy * audio.shape[1]), torch.zeros(
        (len(audio) + 2 * size, audio.shape[1]), device=audio.device
    )
    for first in range(0, count, HOLDS_CHUNK * PIECES):
        last = min(first + HOLDS_CHUNK * PIECES, count)
        heard, cut = (
            tensors.spectra(wave, first, last, size, hop, shape)
            for wave in (audio, taken)
        )
        floor = rows[
            tensor(
                second_of(
                    np.clip(np.arange(first, last) * hop - edge, 0, length - 1),
                    rate,
                    len(floors),
                )
            )
        ]
        over, stands = (tensors.energy(one) * scale / floor for one in (heard, cut))
        tensors.laid(
            out,
            tensors.back(cut * how(boxed(over, 3, 1), stands)[:, None], size, shape),
            first,
            hop,
        )
    return out[size + edge : size + edge + length] * (hop / energy)


@tensors.carries("taken", "audio", "floors")
def held_in_longer_windows(
    taken: torch.Tensor, audio: torch.Tensor, floors: torch.Tensor, rate: int
) -> torch.Tensor:
    def at_the_floor(over: torch.Tensor, stands: torch.Tensor) -> torch.Tensor:
        return 1 - fade_logs(over, HOLDS_FROM) * (1 - held_to(1, stands, 1e-9))

    for size in HOLDS_IN:
        taken = turned_down(taken, audio, floors, rate, size, at_the_floor)
    return taken


@tensors.carries("taken", "audio", "floors")
def tones_as_beside(
    taken: torch.Tensor,
    audio: torch.Tensor,
    floors: torch.Tensor,
    rate: int,
    sizes: tuple[int, ...] = TONES_IN * TONES_ROUNDS,
) -> torch.Tensor:
    for size in sizes:
        reach = max(3, round(TONES_BESIDE_HZ * size / rate))

        def as_beside(
            over: torch.Tensor, stands: torch.Tensor, reach: int = reach
        ) -> torch.Tensor:
            loud = fade(np.arange(over.shape[1]), *TONES_FROM_BIN) * fade_logs(
                over, TONES_FROM
            )
            tone = loud * fade_logs(
                over / middle_beside(over, reach).clamp(min=1e-9), TONES_STAND_OUT
            )
            heavy = tone + 1e-6

            def usual(values):
                return boxed(values * heavy, TONES_FRAMES, 1) / boxed(
                    heavy, TONES_FRAMES, 1
                )

            most = usual(middle_beside(stands, reach) / math.log(2)).clamp(max=1)
            return 1 - tone * (1 - held_to(most, usual(stands), 1e-9))

        taken = turned_down(taken, audio, floors, rate, size, as_beside)
    return taken


@tensors.carries("taken", "audio")
def never_louder(taken: torch.Tensor, audio: torch.Tensor, rate: int) -> torch.Tensor:
    given, sounds = taken, sounding(taken, audio, rate)[:, None]

    def mean(values):
        return boxed(boxed(values, LOUDER_CELLS[0], 1), LOUDER_CELLS[1], 0)

    for size in [
        size * max(1, round(rate / 48000)) for size in LOUDER_IN * LOUDER_ROUNDS
    ]:
        edge = min(size, len(audio) - 1)
        whole_sound, whole_cut = mirrored(audio, edge), mirrored(taken, edge)
        hop, shape, count = (
            size // 8,
            tensors.root_hann(size),
            len(whole_sound) // (size // 8) + 1,
        )
        out, energy = torch.zeros(
            (len(whole_sound) + 2 * size, audio.shape[1]), device=audio.device
        ), float(shape.square().sum())
        for first in range(0, count, HOLDS_CHUNK * PIECES):
            last, near = min(first + HOLDS_CHUNK * PIECES, count), LOUDER_CELLS[1]
            begin = max(0, first - near)
            heard, cut = (
                tensors.spectra(wave, begin, min(count, last + near), size, hop, shape)
                for wave in (whole_sound, whole_cut)
            )
            whole, noise, clean = (
                mean(tensors.energy(one)).clamp(min=noise_floor.TINY * 1e-6)
                for one in (heard, cut, heard - cut)
            )
            share = (
                mean((cut.real * heard.real + cut.imag * heard.imag).sum(1)) / whole
            ).clamp(0, 1)
            much = fade(
                (torch.maximum(noise, clean) / whole).log(), *np.log(LOUDER_TIMES)
            )
            inside = slice(first - begin, last - begin)
            made = cut[inside] + much[inside][:, None] * (
                share[inside][:, None] * heard[inside] - cut[inside]
            )
            tensors.laid(out, tensors.back(made, size, shape), first, hop)
        taken = out[size + edge : size + edge + len(audio)] * (hop / energy)
    return given + sounds * (taken - given)


def held(
    taken: torch.Tensor, audio: torch.Tensor, floors: torch.Tensor, rate: int
) -> torch.Tensor:
    return tones_as_beside(
        held_in_longer_windows(taken, audio, floors, rate), audio, floors, rate
    )


def goes_on(
    seen: torch.Tensor, sounds: torch.Tensor, begun: torch.Tensor | None = None
) -> torch.Tensor:
    def goes(
        seen: torch.Tensor, sounds: torch.Tensor, last: torch.Tensor
    ) -> torch.Tensor:
        return seen * torch.maximum(sounds, max_pool1d(last[:, None], 3, 1, 1)[:, 0])

    starts = seen.new_zeros((2, seen.shape[1]))
    if begun is not None:
        starts[0] = begun
    forth, back = tensors.walked(
        tuple(torch.stack([one, one.flip(0)]) for one in (seen, sounds)), starts, goes
    )
    return torch.maximum(forth, back.flip(0))


def beside_in_time(
    values: torch.Tensor, away: tuple[int, int] = KNOCK_AWAY
) -> torch.Tensor:
    first, last = away
    middle = nth_lowest(
        padded(values, last, last, 0), last - first, (last - first) // 2, 0
    )
    return torch.maximum(
        middle[: len(values)], middle[last + first + 1 :][: len(values)]
    )


@tensors.carries("taken", "sounds")
def without_clicks(
    taken: torch.Tensor,
    rate: int,
    sounds: torch.Tensor | float = 1.0,
    above: torch.Tensor | None = None,
) -> torch.Tensor:
    given = taken
    for width, from_hz, to_hz, wide, strong in CLICK_IN:
        size = width * max(1, round(rate / 48000))
        edge, length = min(size, len(taken) - 1), len(taken)
        whole = mirrored(taken, edge)
        hop, hertz, shape, count, near = (
            size // 4,
            np.arange(size // 2 + 1) * rate / size,
            tensors.root_hann(size),
            len(whole) // (size // 4) + 1,
            CLICK_AWAY[1] + 1,
        )
        here, half, energy = (
            fade(hertz, *from_hz) * (1 - fade(hertz, *to_hz)),
            hertz[1] / 2,
            float(shape.square().sum()),
        )
        octaves = tensor(
            np.where(
                (array(here) > 0.5) & (hertz < TONES_TO_HZ[0]),
                np.log2((hertz + half) / np.maximum(hertz - half, half)),
                0,
            ).astype(np.float32)
        )
        out = torch.zeros((len(whole) + 2 * size, taken.shape[1]), device=taken.device)
        for first in range(0, count, HOLDS_CHUNK * PIECES * 4):
            last, begin = min(first + HOLDS_CHUNK * PIECES * 4, count), max(
                0, first - near
            )
            parts = tensors.spectra(
                whole, begin, min(count, last + near), size, hop, shape
            )
            level = even(tensors.energy(parts), hertz, CLICK_OCTAVE).clamp(
                min=noise_floor.TINY
            )
            times = level / beside_in_time(level, CLICK_AWAY).clamp(
                min=noise_floor.TINY
            )
            click = fade(
                (times > CLICK_TIMES[1]).to(torch.float32) @ octaves, *wide
            ) * fade((times * (octaves > 0)).amax(1), *strong)
            click = tensors.highest_near(click[:, None], CLICK_FRAMES // 2, 0)
            keeps = 1 - click * here * fade(times, *CLICK_TIMES) * (
                1 - 1 / times.clamp(min=1).sqrt()
            )
            tensors.laid(
                out,
                tensors.back(
                    (parts * keeps[:, None])[first - begin : last - begin], size, shape
                ),
                first,
                hop,
            )
        made = out[size + edge : size + edge + length] * (hop / energy)
        taken = (
            made
            if above is None or to_hz[1] > KNOCKS_TO_HZ
            else taken + above * (made - taken)
        )
    return given + sounds * (taken - given)


@tensors.carries("taken", "audio")
def sounding_above(taken: torch.Tensor, audio: torch.Tensor, rate: int) -> torch.Tensor:
    return sounding(
        over_the_knocks(taken, rate),
        over_the_knocks(audio, rate),
        rate,
        ABOVE_KNOCKS_DB,
    )[:, None]


@tensors.carries("wave")
def over_the_knocks(wave: torch.Tensor, rate: int) -> torch.Tensor:
    length = 2 ** int(np.ceil(np.log2(len(wave) + rate)))
    lows = 1 - fade(np.arange(length // 2 + 1) * rate / length, *KNOCKS_HZ)
    return (
        wave
        - torch.fft.irfft(
            torch.fft.rfft(wave.to(torch.float32).T, length) * lows, length
        )[:, : len(wave)].T
    )


def beside_of(values: torch.Tensor, hertz: np.ndarray) -> torch.Tensor:
    reach = max(5, round(SEEN_BESIDE_HZ / hertz[1]))
    return nth_lowest(
        padded(values, reach, reach, 1, "reflect"),
        2 * reach + 1,
        int(SEEN_QUANTILE * 2 * reach),
        1,
    )


def wider(values: torch.Tensor, bins: int = HUM_BINS) -> torch.Tensor:
    return tensors.highest_near(values, bins // 2, 1)


def lines_of_the_noise(rows: torch.Tensor, hertz: np.ndarray) -> torch.Tensor:
    return wider(
        fade(
            10 * (rows / beside_of(rows, hertz).clamp(min=noise_floor.TINY)).log10(),
            *HUM_STANDS_DB,
        )
    )


def lines_seen(
    over: torch.Tensor,
    hertz: np.ndarray,
    sounds: torch.Tensor,
    calm: torch.Tensor,
    begun: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    level = boxed(boxed(over, 3, 1), SEEN_FRAMES, 0)
    beside = beside_of(level, hertz) / SEEN_TO_MEAN
    level = decibels(level)
    stands, loud = level - decibels(beside, SEEN_FLOOR), fade(level, *SEEN_OVER_DB)
    goes, alone = (
        goes_on(fade(stands, *SEEN_DB) * loud, sounds, begun),
        fade(stands - SEEN_ALONE_DB, *SEEN_DB) * loud,
    )
    made = []
    for initial in (
        torch.maximum(goes, alone * (1 - calm)),
        torch.maximum(goes, alone),
    ):
        seen = initial
        for reach, axis in zip(SEEN_AROUND, (0, 1), strict=False):
            seen = tensors.highest_near(seen, reach, axis)
        made.append(seen)
    return made[0], made[1], goes


def octaves_at(
    audio: torch.Tensor, floors: torch.Tensor, rate: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    power, hertz = (
        noise_floor.power_of(audio),
        np.arange(noise_floor.BINS) * rate / noise_floor.SIZE,
    )
    at = np.arange(len(power)) * noise_floor.HOP / rate
    floor = floors[tensor(np.minimum(at.astype(int), len(floors) - 1))].clamp(
        min=noise_floor.TINY
    )
    edges = [
        np.searchsorted(hertz, (low, high))
        for low, high in BODY_HEARD_HZ
        if low < 0.8 * rate / 2
    ]
    over = torch.stack(
        [
            power[:, first:last].sum(1) / floor[:, first:last].sum(1)
            for first, last in edges
        ],
        1,
    )
    return (
        array(boxed(over, 2 * round(BODY_S * rate / noise_floor.HOP / 2) + 1, 0)),
        at,
        array(power.sum(1) > SURGE_LEAST * floor.sum(1)),
    )


def without_notes(rest: np.ndarray, lowest: np.ndarray, rate: int) -> np.ndarray:
    near = round(NOTE_NEAR_S * rate / straight.HOP)
    pitched = np.lib.stride_tricks.sliding_window_view(
        np.pad(np.isfinite(lowest), near, mode="edge"), 2 * near + 1
    ).any(1)
    return (
        rest
        * ~pitched[
            np.minimum(
                np.round(np.arange(len(rest)) * HOP / straight.HOP).astype(int),
                len(pitched) - 1,
            )
        ]
    )


def octaves_in_rests(
    audio: torch.Tensor, floors: torch.Tensor, rest: np.ndarray, rate: int
) -> np.ndarray:
    over, at, noisy = octaves_at(audio, floors, rate)
    calm = (
        smooth_in_time(
            np.interp(at * rate / HOP, np.arange(len(rest)), rest) * noisy,
            2 * round(BODY_S * rate / noise_floor.HOP / 2) + 1,
        )
        > 0.95
    )
    made = np.zeros((len(floors), over.shape[1]))
    for second in range(len(floors)):
        near = over[calm & (np.abs(at - second - 0.5) < SURGE_NEAR_S)]
        if len(near) * noise_floor.HOP / rate > SURGE_LEAST_S:
            made[second] = np.maximum(np.quantile(near, SURGE_QUANTILE, axis=0), 1)
    return made


def bodies_at(
    audio: torch.Tensor, floors: torch.Tensor, rest: np.ndarray, rate: int
) -> np.ndarray:
    over, at, _ = octaves_at(audio, floors, rate)
    usual = octaves_in_rests(audio, floors, rest, rate)[
        np.minimum(at.astype(int), len(floors) - 1)
    ]
    stands = np.maximum(
        np.log2(
            np.maximum(np.maximum(over, 1e-9) / np.where(usual > 0, usual, np.inf), 1.0)
        ),
        0,
    )
    made, higher = (
        stands @ BODY_WEIGHS[: stands.shape[1]],
        stands @ HIGH_BODY[: stands.shape[1]],
    )
    lasts = 2 * round(BODY_LASTS_S * rate / noise_floor.HOP / 2) + 1
    around = np.median(
        np.lib.stride_tricks.sliding_window_view(
            np.pad(made, lasts // 2, mode="edge"), lasts
        ),
        1,
    )
    return array(
        fade(
            np.maximum(
                np.where(made > BODY_ALONE, made, np.minimum(made, around)), higher
            ),
            *BODY_OCTAVES,
        )
    )


def surges_in_rests(
    audio: torch.Tensor, floors: torch.Tensor, rest: np.ndarray, rate: int
) -> torch.Tensor:
    hertz = np.arange(noise_floor.BINS) * rate / noise_floor.SIZE
    lows = hertz[: int(np.searchsorted(hertz, SURGE_TO_HZ[1]))]
    power = noise_floor.power_of(audio)[:, : len(lows)]
    at, wide = (
        np.arange(len(power)) * noise_floor.HOP / rate,
        2 * round(SURGE_S * rate / noise_floor.HOP / 2) + 1,
    )
    second = tensor(np.minimum(at.astype(int), len(floors) - 1))
    floor = floors[:, : len(lows)].clamp(min=noise_floor.TINY)
    over = (
        boxed(even(power, lows, EVENLY_WIDE, EVENLY_TOP_HZ), wide, 0)
        / even(floor, lows, EVENLY_WIDE, EVENLY_TOP_HZ)[second]
    )
    noisy = array(power.sum(1) > SURGE_LEAST * floor.sum(1)[second])
    calm, made = smooth_in_time(
        np.interp(at * rate / HOP, np.arange(len(rest)), rest) * noisy, wide
    ) > 0.95, torch.zeros((len(floors), len(lows)), device=audio.device)
    known: dict[tuple[int, int, int], torch.Tensor] = {}
    for one in range(len(floors)):
        near = np.flatnonzero(calm & (np.abs(at - one - 0.5) < SURGE_NEAR_S))
        if len(near) * noise_floor.HOP / rate > SURGE_LEAST_S:
            key = int(near[0]), int(near[-1]), len(near)
            if key not in known:
                known[key] = tensors.quantile(over[tensor(near)], SURGE_QUANTILE)
            made[one] = known[key]
    return made


@tensors.carries("taken", "audio", "floors")
def evenly(
    taken: torch.Tensor,
    audio: torch.Tensor,
    floors: torch.Tensor,
    known: np.ndarray,
    rest: np.ndarray,
    lowest: np.ndarray,
    rate: int,
    sings: bool = True,
    named: tuple[standing_lines.Line, ...] = (),
    weak: Sounds | None = None,
) -> torch.Tensor:
    quiet = without_notes(rest, lowest, rate)
    below, surges = None, (
        surges_in_rests(audio, floors, quiet, rate)
        if sings
        else torch.zeros((len(floors), 2), device=audio.device)
    )
    bodies = bodies_at(audio, floors, quiet, rate) if sings else np.zeros(2)
    for width, from_hz, to_hz, frames in EVENLY_IN:
        size = width * max(1, round(rate / 48000))
        edge, length = min(size, len(audio) - 1), len(audio)
        whole_sound, whole_cut = (mirrored(wave, edge) for wave in (audio, taken))
        hop, hertz, shape, count = (
            size // 8,
            np.arange(size // 2 + 1) * rate / size,
            tensors.root_hann(size),
            len(whole_sound) // (size // 8) + 1,
        )
        energy, real_hz = float(shape.square().sum()), tensor(hertz.astype(np.float32))
        scale, out, before = (
            2 / (noise_floor.SIZE * energy * audio.shape[1]),
            torch.zeros(
                (len(whole_sound) + 2 * size, audio.shape[1]), device=audio.device
            ),
            max(PAD, round(SEEN_BEFORE_S * rate / hop)),
        )
        here, begun, clear_so_far = (
            fade(hertz, *from_hz) * (1 - fade(hertz, *to_hz)),
            None,
            None,
        )
        inside_here = tensor(np.flatnonzero(array(here) > 0.5))
        over_the_border, sounded = (
            1 - fade(np.log2(np.maximum(hertz, 1) / np.mean(from_hz)), *CLEAR_OVER),
            [],
        )
        whines = tensor(
            whines_at(
                floors, rate, named, hertz, max(THROUGH_NEAR_HZ, 1.5 * hertz[1])
            ).astype(np.float32)
        )
        lows, turns = 1 - fade(hertz, *EVENLY_LOWS_HZ), fade(
            hertz, *TURNS_HZ[:2]
        ) * fade(rate / 2 - hertz, 0, TURNS_HZ[2])
        chance = 1 + EVENLY_CHANCE_IN_LOWS * lows
        roomy = rows_at(
            hertz, np.arange(surges.shape[1]) * rate / noise_floor.SIZE, surges
        )
        surging = (
            ((SURGE_TIMES[1] + (SURGE_TIMES[0] - SURGE_TIMES[1]) * lows) * roomy).clamp(
                max=SURGE_MOST
            )
            - 1
        ) * (1 - fade(hertz, *SURGE_TO_HZ))
        sure = fade(
            np.minimum(hertz, 4500.0)
            * (2 ** (EVENLY_OCTAVE / 2) - 1)
            * 2
            / hertz[1]
            * frames
            / 3,
            *CELLS_ENOUGH,
        ) * float(sings)
        higher = [
            tensor(
                np.minimum(
                    np.round(np.arange(len(hertz)) * octave).astype(int),
                    int(SURGE_TO_HZ[1] / hertz[1]),
                )
            )
            for octave in SHORT_OCTAVES
        ]
        rows = floor_rows(floors, hertz, rate)
        hum_rows, beside_rows = lines_of_the_noise(rows, hertz), beside_of(rows, hertz)
        heavy_rows, wide_rows = even(rows, hertz, EVENLY_OCTAVE, EVENLY_TOP_HZ), boxed(
            rows, HUM_BINS, 1
        )
        for first in range(0, count, HOLDS_CHUNK * PIECES):
            last = min(first + HOLDS_CHUNK * PIECES, count)
            begin, end = max(0, first - before), min(count, last + before)
            heard, cut = (
                tensors.spectra(wave, begin, end, size, hop, shape)
                for wave in (whole_sound, whole_cut)
            )
            at = np.clip(np.arange(begin, end) * hop - edge, 0, length - 1)
            calm = over_time(np.interp(at / HOP, np.arange(len(rest)), rest))
            told = over_time(known[second_of(at, rate, len(known))])
            partial = over_time(
                lowest[
                    np.minimum(np.round(at / straight.HOP).astype(int), len(lowest) - 1)
                ]
            )
            pitched, second = partial.isfinite(), tensor(
                second_of(at, rate, len(floors))
            )
            power, floor = tensors.energy(heard) * scale, rows[second]
            heavy = (
                boxed(even(power, hertz, EVENLY_OCTAVE, EVENLY_TOP_HZ), 3, 0)
                / heavy_rows[second]
            )
            sounds = torch.maximum(
                fade(decibels(heavy), *EVENLY_TO_DB),
                pitched.to(torch.float32) if sings else 1 - calm,
            )
            hum = hum_rows[second] * told
            swells = boxed(boxed(power, HUM_BINS, 1), 3, 0) / wide_rows[second]
            line = boxed(boxed(power, 3, 1), 3, 0)
            beside_line = beside_of(line, hertz)
            stands = (
                10
                * (
                    line.clamp(min=noise_floor.TINY)
                    / beside_line.clamp(min=noise_floor.TINY)
                ).log10()
            )
            alone, stands = (
                wider(boxed(fade(stands, *seen_db), 3, 0))
                for seen_db in (HUM_ALONE_DB, HUM_SEEN_DB)
            )
            swells_db, tone = decibels(swells), real_hz / partial
            over_note, passes = fade(tone, *UNDER_THE_NOTE), fade(
                swells_db, *PASSED_BY_DB
            )
            goes = (
                hum
                * stands
                * (
                    (1 - fade(swells_db, *HUM_SWELLS_DB)) * (1 - over_note)
                    + (1 - passes) * over_note
                )
            )
            level = held_to(beside_rows[second] / SEEN_TO_MEAN, floor, 0)
            cut = cut * (1 - hum * over_note * passes * (1 - level))[:, None]
            seen, found, goes_so_far = lines_seen(
                power / floor, hertz, sounds, calm, begun
            )
            begun = goes_so_far[max(0, last - before - 1 - begin)].clone()
            del stands, over_note, passes, level, goes_so_far, heavy
            sung = (tone > 1 - ON_A_PARTIAL) & (
                ((tone - tone.round()).abs() < ON_A_PARTIAL) | (tone > PARTIALS_TOLD)
            )
            whining = whines * ~sung * (1 - fade(swells_db, *WHINE_ITSELF_DB))
            seen = seen * (1 - goes) * (1 - whining)
            clear = (1 - found) * (1 - hum) + 1e-3
            parts = [
                (
                    even(power * clear, hertz, octave, EVENLY_TOP_HZ),
                    even(floor * clear, hertz, octave, EVENLY_TOP_HZ),
                    wide,
                )
                for octave, wide in ((EVENLY_OCTAVE, frames), (EVENLY_WIDE, 3 * frames))
            ]
            del tone, sung, swells_db, clear, sounds
            moment = (parts[1][0] / parts[1][1]).clamp(max=OVER_AT_MOST)
            sides = beside_in_time(moment).clamp(min=1e-9)
            told_apart = size < KNOCK_UNDER * max(1, round(rate / 48000))
            knock = (
                fade(moment / sides, KNOCK_MOST, KNOCK_TIMES[0])
                if told_apart
                else torch.zeros_like(moment)
            )
            calmer = torch.where(knock > 0, sides, 0) if told_apart else knock
            over, far = (
                (
                    boxed(heard_in * (1 - knock) + calmer * floor_in * knock, wide, 0)
                    / boxed(floor_in, wide, 0)
                ).clamp(max=OVER_AT_MOST)
                for heard_in, floor_in, wide in parts
            )
            inside_body = over_time(
                np.interp(at / noise_floor.HOP, np.arange(len(bodies)), bodies)
            )
            del parts, knock, calmer
            quick, hour = boxed(moment, 3, 0), tensor(
                np.minimum((at / rate).astype(int), len(floors) - 1)
            )
            usual, surge = roomy[hour], surging[hour]
            clear_of_room = quick / usual.clamp(min=1)
            least_of = torch.minimum(over, far)
            over = far + (over - far) * torch.maximum(
                fade(least_of, *EVENLY_NEAR), sure
            )
            octaves = [clear_of_room[:, one] for one in higher]
            in_three = torch.maximum(torch.maximum(octaves[0], octaves[1]), octaves[2])
            short = (
                (1 - fade(hertz, *SHORT_HZ))
                * torch.maximum(
                    fade(torch.maximum(in_three, octaves[3]), *SHORT_CLEAR),
                    fade(clear_of_room, *SHORT_ALONE),
                )
                * fade(quick / sides, *SHORT_TIMES)
            )
            body = fade(hertz, *BODY_HZ) * torch.maximum(
                inside_body, fade(in_three, *BODY_CLEAR)
            )
            clear_breath = inside_body * fade(decibels(far), *CLEAR_BREATH_DB)
            del octaves, in_three, clear_of_room, far
            short = torch.maximum(short, body)
            surge = surge * (1 - body)
            least_of = torch.minimum(least_of, quick)
            like_the_room = (
                (
                    1
                    - (
                        (least_of / (1 + surge).clamp(min=1) - 1) / (SURGE_FADE - 1)
                    ).clamp(0, 1)
                )
                * (surge > 0)
                * (1 - short)
            )
            over = over + (least_of - over) * like_the_room
            del short, least_of
            usual, among = usual[:, inside_here], over[:, inside_here]
            loudest = tensors.quantile(among, CLEAR_QUANTILE, 1)[:, None]
            stands_clear = tensors.quantile(
                among / usual.clamp(min=1), CLEAR_QUANTILE, 1
            )[:, None]
            loudest = torch.where(
                usual.amin(1)[:, None] > 0,
                CLEAR_TIMES[0]
                + (stands_clear - CLEAR_OF_ROOM[0])
                * (CLEAR_TIMES[1] - CLEAR_TIMES[0])
                / (CLEAR_OF_ROOM[1] - CLEAR_OF_ROOM[0]),
                loudest,
            )
            lasts = nth_lowest(
                padded(loudest, CLEAR_FRAMES // 2, CLEAR_FRAMES // 2, 0),
                CLEAR_FRAMES,
                CLEAR_FRAMES // 2,
                0,
            )
            surely = torch.maximum(fade(lasts, *CLEAR_TIMES), pitched)
            sounded.append(
                np.stack([at, array(surely[:, 0])])[:, first - begin : last - begin]
            )
            starts = (
                torch.maximum(
                    surely, over_time(np.interp(at, *below)) * over_the_border
                )
                if below is not None
                else surely
            )
            clearly = goes_on(
                torch.maximum(fade(over, *FAINT_TIMES), surely), starts, clear_so_far
            )
            clear_so_far = clearly[max(0, last - before - 1 - begin)].clone()
            unsure = torch.maximum(
                (EVENLY_CHANCE + EVENLY_CHANCE_IN_REST * calm) * chance,
                EVENLY_CHANCE_ALONE * (1 - torch.maximum(clearly, body)),
            )
            unsure = torch.maximum(unsure, surge * like_the_room)
            del clearly, body, surge, like_the_room, among
            if told_apart:
                over = over + (torch.maximum(over, quick) - over) * fade(
                    moment / sides, *KNOCK_TIMES
                )
            del moment, sides, quick
            soft = 1 - fade(decibels(over), *EVENLY_TO_DB)
            over = (over - 1 - unsure * (1 - clear_breath)).clamp(
                min=0
            ) * torch.maximum(fade(decibels(over), *ROOM_WHOLE_DB), clear_breath)
            sound = over / (1 + over)
            unsung = boxed((~pitched).to(torch.float32), 5, 0)
            soft = (
                soft
                + (1 - fade(decibels(over + 1), *UNSUNG_TO_DB) - soft) * unsung * turns
            )
            weigh = soft + 1e-3
            del over, unsure
            heavy = even(weigh, hertz, EVENLY_OCTAVE / 2, EVENLY_TOP_HZ / 2)
            for _ in range(2):
                sound = (
                    even(sound * weigh, hertz, EVENLY_OCTAVE / 2, EVENLY_TOP_HZ / 2)
                    / heavy
                )
            sound = boxed(sound, 3, 0).clamp(0, 1)
            if weak is not None:
                clear_of_it = fade(weak.at(weak.over_db, at, hertz), *WEAK_TO_DB)
                of_the_whole = weak.at(weak.gain, at, hertz)
                sound = torch.lerp(
                    sound,
                    torch.lerp(of_the_whole, sound, clear_of_it),
                    fade(hertz, *GAPS_HZ),
                )
            share = torch.complex(
                1 - sound, -turns * (1 - found) * (sound * (1 - sound)).sqrt()
            )
            share = 1 - (1 - share) * (
                1
                - whining
                * (1 - held_to(beside_line / SEEN_TO_MEAN, line, noise_floor.TINY))
            )
            held_low = torch.where(
                pitched, held_to(HUM_UNDER_NOTE_TIMES, swells, 1e-9), 1
            )
            share = share * (1 - goes) + goes * (held_low + (1 - held_low) * alone)
            whole = (here * told * (1 - seen) * torch.maximum(soft, goes))[:, None]
            inside = slice(first - begin, last - begin)
            made = (1 - whole[inside]) * cut[inside] + whole[inside] * share[inside][
                :, None
            ] * heard[inside]
            tensors.laid(out, tensors.back(made, size, shape), first, hop)
        taken, below = out[size + edge : size + edge + length] * (
            hop / energy
        ), np.concatenate(sounded, 1)
    return taken


def moments_at(
    audio: torch.Tensor, floors: torch.Tensor, rate: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    size = 4 * SHORT * max(1, round(rate / 48000))
    hop, hertz, shape = (
        size // 4,
        np.arange(size // 2 + 1) * rate / size,
        tensors.root_hann(size),
    )
    count, scale, rows = (
        len(audio) // hop + 1,
        2 / (noise_floor.SIZE * float(shape.square().sum()) * audio.shape[1]),
        floor_rows(floors, hertz, rate),
    )
    edges = [
        np.searchsorted(hertz, (low, high))
        for low, high in ONLY_ROOM_HZ
        if low < 0.8 * rate / 2
    ]
    at, over, noisy = np.arange(count) * hop, [], []
    for first in range(0, count, CHUNK * PIECES):
        last = min(first + CHUNK * PIECES, count)
        power, floor = (
            tensors.energy(tensors.spectra(audio, first, last, size, hop, shape))
            * scale,
            rows[tensor(second_of(at[first:last], rate, len(floors)))],
        )
        over.append(
            torch.stack(
                [
                    power[:, low:high].sum(1) / floor[:, low:high].sum(1)
                    for low, high in edges
                ],
                1,
            )
        )
        noisy.append(power.sum(1) > SURGE_LEAST * floor.sum(1))
    return (
        array(boxed(torch.cat(over), 3, 0)),
        at,
        array(torch.cat(noisy)),
        np.array([last - first for first, last in edges]),
    )


def most_in_rests(
    over: np.ndarray,
    calm: np.ndarray,
    at: np.ndarray,
    seconds: int,
    rate: int,
    sure: np.ndarray | float,
    strokes: float = np.inf,
) -> np.ndarray:
    made = np.zeros((seconds, over.shape[1]))
    for second in range(seconds):
        near = over[calm & (np.abs(at / rate - second - 0.5) < SURGE_NEAR_S)]
        if len(near) * at[1] / rate > SURGE_LEAST_S:
            usual = np.maximum(np.quantile(near, ONLY_ROOM_QUANTILE, axis=0), 1) * sure
            made[second] = np.maximum(
                usual, np.minimum(np.quantile(near, 0.99, axis=0), strokes * usual)
            )
    return made


def calm_moments(at: np.ndarray, noisy: np.ndarray, rest: np.ndarray) -> np.ndarray:
    return (
        smooth_in_time(
            (np.interp(at / HOP, np.arange(len(rest)), rest) > 0.95) & noisy, 9
        )
        > 0.99
    )


def between(kept: np.ndarray, reach: int) -> np.ndarray:
    around = np.lib.stride_tricks.sliding_window_view(
        np.pad(kept, reach), reach + 1
    ).max(1)
    return np.minimum(around[: len(kept)], around[reach:])


def rings_out(
    opened: np.ndarray, pitched: np.ndarray, stands: np.ndarray
) -> np.ndarray:
    made, before = opened.copy(), 0.0
    for one in range(len(opened)):
        before = 1.0 if pitched[one] else min(before, stands[one])
        made[one] = max(opened[one], min(before, stands[one]))
    return made


def without_islands(
    kept: np.ndarray, stands: np.ndarray, sung: np.ndarray, step_s: float
) -> np.ndarray:
    kept, edges = kept.copy(), np.flatnonzero(
        np.diff(np.r_[0, (kept > ISLAND_OPEN).astype(int), 0])
    )
    for first, last in zip(edges[::2], edges[1::2], strict=False):
        if (last - first) * step_s < ISLAND_S and not sung[first:last].any():
            kept[first:last] *= faded(stands[first:last].max(), *ISLAND_CLEAR)
    return kept


@tensors.carries("wave", "audio", "floors")
def lows_by_themselves(
    wave: torch.Tensor,
    audio: torch.Tensor,
    floors: torch.Tensor,
    calm: np.ndarray,
    stroke: np.ndarray,
    pitch: np.ndarray,
    hop: int,
    rate: int,
) -> torch.Tensor:
    length, at = (
        2 ** int(np.ceil(np.log2(len(wave) + rate))),
        np.arange(len(calm)) * hop,
    )
    bins = int((LOWS_IN_HZ[-1][1] + LOWS_PART_HZ) * length / rate) + 2
    kept, whole = (torch.fft.rfft(one.T, length)[:, :bins] for one in (wave, audio))
    hertz, out, told = np.arange(bins) * rate / length, wave.clone(), array(floors)
    places, moments = tensors.along(len(wave)), tensor(at.astype(np.float64))

    def along(door):
        return tensors.interp(places, moments, boxed(over_time(door), 3, 0)[:, 0]).to(
            torch.float32
        )[:, None]

    passes, second = along(stroke), np.minimum(at // rate, len(floors) - 1)
    for low, high in LOWS_IN_HZ:
        inside = faded(hertz, low - LOWS_PART_HZ, low + LOWS_PART_HZ) - faded(
            hertz, high - LOWS_PART_HZ, high + LOWS_PART_HZ
        )
        left, heard = (
            torch.fft.irfft(
                torch.nn.functional.pad(
                    spectrum * tensor(inside.astype(np.float32)),
                    (0, length // 2 + 1 - bins),
                ),
                length,
            )[:, : len(wave)].T
            for spectrum in (kept, whole)
        )
        summed = torch.nn.functional.pad(
            heard.to(torch.float64).square().sum(1), (hop + 1, hop)
        ).cumsum(0)
        level = array((summed[2 * hop :] - summed[: -2 * hop])[::hop][: len(at)])
        level = level / np.maximum(
            np.interp(
                np.arange(noise_floor.BINS) * rate / noise_floor.SIZE,
                hertz,
                inside,
                right=0,
            )
            @ told[second].T,
            noise_floor.TINY,
        )
        level /= max(np.median(level[calm]), 1e-9) if calm.any() else 1
        most = most_in_rests(
            level[:, None],
            calm,
            at,
            len(floors),
            rate,
            1 + ONLY_ROOM_SURE / np.sqrt(8 * hop * (high - max(low, 0)) / rate),
            LOWS_STROKES,
        )[:, 0]
        if not most.any():
            continue
        stands = (
            level
            / np.interp(np.arange(len(most)), np.flatnonzero(most), most[most > 0])[
                second
            ]
        )
        holds = (low - LOWS_PART_HZ < pitch * (2 - LOWS_AT_THE_PARTIAL)) & (
            high + LOWS_PART_HZ > LOWS_AT_THE_PARTIAL * pitch
        )
        opens = faded(stands, *LOWS_CLEAR)
        door = along(
            np.where(
                holds,
                1,
                rings_out(
                    opens, holds | (opens >= 1), faded(stands, 1, ONLY_ROOM_FADE)
                ),
            )
        )
        out += (
            heard * passes * (1 - along(1 / np.sqrt(np.maximum(level, 1))))
            + left * door * (1 - passes)
            - left
        )
    return out


@tensors.carries("taken", "audio", "floors")
def only_the_room(
    taken: torch.Tensor,
    audio: torch.Tensor,
    floors: torch.Tensor,
    rest: np.ndarray,
    lowest: np.ndarray,
    rate: int,
) -> torch.Tensor:
    size, exact = 4 * SHORT * max(1, round(rate / 48000)), audio.to(torch.float64)
    hop, hertz, shape = (
        size // 4,
        np.arange(size // 2 + 1) * rate / size,
        tensor(np.sqrt(np.hanning(size + 1)[:-1])),
    )
    over, at, noisy, bins = moments_at(audio, floors, rate)
    rest, pitch = (
        without_notes(rest, lowest, rate),
        lowest[
            np.minimum(
                np.round(np.arange(len(over)) * hop / straight.HOP).astype(int),
                len(lowest) - 1,
            )
        ],
    )
    count, calm = len(at), calm_moments(at, noisy, rest)
    limits = most_in_rests(
        over, calm, at, len(floors), rate, 1 + ONLY_ROOM_SURE / np.sqrt(2 * bins)
    )[np.minimum(at // rate, len(floors) - 1)]
    stands = np.where(limits > 0, over / np.maximum(limits, 1e-9), np.inf)
    sung = sung_itself(lowest, rate)[
        np.minimum(np.round(at / straight.HOP).astype(int), len(lowest) - 1)
    ]
    clear = faded(stands, 1, ONLY_ROOM_FADE)
    kept, reach = np.where(sung, 1, clear[:, 2:].max(1)), round(
        ONLY_ROOM_BETWEEN_S * rate / hop
    )
    rises = (
        over[:, :3]
        / np.maximum(array(beside_in_time(tensor(over[:, :3]), CLICK_AWAY)), 1e-9)
    ).min(1)
    lows = clear[:, :2].max(1)
    stroke = np.lib.stride_tricks.sliding_window_view(
        np.pad(lows * faded(rises, *LOWS_RISE), STROKE_REACH, mode="edge"),
        2 * STROKE_REACH + 1,
    ).max(1)
    bodies = np.interp(
        at / noise_floor.HOP,
        np.arange(len(audio) // noise_floor.HOP + 1),
        bodies_at(audio, floors, rest, rate)[: len(audio) // noise_floor.HOP + 1],
    )
    edge = round(ONLY_ROOM_EDGE_S * rate / hop)
    inner = np.lib.stride_tricks.sliding_window_view(
        np.pad(bodies, edge, mode="edge"), 2 * edge + 1
    ).min(1)
    kept = without_islands(
        np.maximum(kept, between(kept, reach) * inner), stands[:, 1:], sung, hop / rate
    )
    kept = smooth_in_time(kept, 3)
    upper, left = fade(hertz, *ONLY_ROOM_LOWS_HZ), mirrored(
        lows_by_themselves(
            exact - taken, audio, floors, calm, stroke, pitch, hop, rate
        ),
        size,
    )
    out, whole, energy = (
        torch.zeros(
            (len(left) + 2 * size, audio.shape[1]),
            dtype=torch.float64,
            device=audio.device,
        ),
        len(left) // hop + 1,
        float(shape.square().sum()),
    )
    for first in range(0, whole, CHUNK * PIECES):
        last = min(first + CHUNK * PIECES, whole)
        near = np.clip(np.arange(first, last) - size // hop, 0, count - 1)
        gain = torch.maximum(
            over_time(kept[near]),
            over_time(np.maximum(lows, stroke)[near]) * (1 - upper),
        )
        tensors.laid(
            out,
            tensors.back(
                tensors.spectra(left, first, last, size, hop, shape) * gain[:, None],
                size,
                shape,
            ),
            first,
            hop,
        )
    return (exact - out[2 * size : 2 * size + len(audio)] * (hop / energy)).to(
        torch.float32
    )


@tensors.carries("floors")
def whine_of(
    floors: torch.Tensor, rate: int, named: tuple[standing_lines.Line, ...] = ()
) -> float:
    hertz = np.arange(noise_floor.BINS) * rate / noise_floor.SIZE
    stands = array(lines_of_the_noise(floors, hertz).amax(0)) > 0.5
    middles = np.array(
        [hertz[first:last].mean() for first, last in noise_floor.runs_of(stands)]
        + [line.hertz for line in named]
    )
    best, whine = WHINE_LEAST - 1, 0.0
    for lowest in middles[(middles > WHINE_HZ[0]) & (middles < WHINE_HZ[1])]:
        for base in np.linspace(lowest - hertz[1], lowest + hertz[1], 21):
            times = np.round(middles / base)
            fits = (times >= 1) & (np.abs(middles - times * base) < WHINE_NEAR_HZ)
            if len(np.unique(times[fits])) > best:
                best, whine = len(np.unique(times[fits])), float(
                    np.median(middles[fits & (times > 1)] / times[fits & (times > 1)])
                )
    return whine


def whines_at(
    floors: torch.Tensor,
    rate: int,
    named: tuple[standing_lines.Line, ...],
    hertz: np.ndarray,
    near_hz: float,
) -> np.ndarray:
    whine, near = whine_of(floors, rate, named), np.zeros(len(hertz), bool)
    if whine:
        near |= np.abs(hertz - np.maximum(1, np.round(hertz / whine)) * whine) < near_hz
    for one in named:
        near |= (np.abs(hertz - one.hertz) < near_hz) & (not one.under_voice)
    return near


@tensors.carries("taken", "audio", "floors", "waves")
def lines_through_the_notes(
    taken: torch.Tensor,
    audio: torch.Tensor,
    floors: torch.Tensor,
    known: np.ndarray,
    rest: np.ndarray,
    lowest: np.ndarray,
    rate: int,
    named: tuple[standing_lines.Line, ...] = (),
    waves: torch.Tensor | None = None,
) -> torch.Tensor:
    size = LONG * max(1, round(rate / 48000))
    edge, length = min(size, len(audio) - 1), len(audio)
    whole_sound, whole_cut = mirrored(audio, edge), mirrored(taken, edge)
    hop, hertz, shape, count = (
        size // 8,
        np.arange(size // 2 + 1) * rate / size,
        tensors.root_hann(size),
        len(whole_sound) // (size // 8) + 1,
    )
    energy, real_hz = float(shape.square().sum()), tensor(hertz.astype(np.float32))
    with_waves = (
        whole_sound if waves is None or not named else mirrored(audio + waves, edge)
    )

    def longer(wave):
        return padded(wave, size // 2, size, 0, "zero").unfold(0, size, hop)

    def power_at(frames, wave=whole_sound):
        return (
            torch.cat(
                [
                    tensors.energy(
                        torch.fft.rfft(
                            longer(wave)[tensor(frames[first : first + 128])] * shape,
                            dim=2,
                        )
                    )
                    for first in range(0, len(frames), 128)
                ]
            )
            if len(frames)
            else torch.zeros((0, len(hertz)), device=audio.device)
        )

    as_a_tone = size * energy * audio.shape[1] / 2
    usual = power_at(np.arange(0, count, 8))
    reach = min(max(2, round(THROUGH_S * rate / hop / 8)), len(usual) - 1)
    wholly = (
        smooth_in_time(
            np.interp(
                (np.arange(count * 4) * hop / 4 - edge) / HOP,
                np.arange(len(rest)),
                rest,
            )
            > 0.9,
            4 * size // hop + 1,
        )[::4]
        > 0.99
    )
    wholly &= np.abs(np.arange(count) * hop - edge - length / 2) <= (length - size) / 2
    in_rests, told_by, before_waves, always = (
        torch.zeros_like(usual),
        torch.zeros((len(usual), 1), device=audio.device),
        torch.zeros_like(usual),
        torch.zeros_like(usual),
    )
    used = np.flatnonzero(wholly)[::2]
    moments, places = power_at(used), np.minimum(
        np.round(used / 8).astype(int), len(usual) - 1
    )
    levels, heard_at = boxed(moments, HUM_BINS, 1), np.flatnonzero(
        array(moments.sum(1) > as_a_tone * 1e-13)
    )
    if len(heard_at):
        some, into = moments[tensor(heard_at)], tensor(places[heard_at])
        near = torch.maximum(torch.maximum(some.roll(1, 1), some), some.roll(-1, 1))
        in_rests.index_add_(0, into, some.to(in_rests.dtype))
        always.index_add_(
            0, into, (near > ALWAYS_TIMES * beside_of(some, hertz)).to(always.dtype)
        )
        before_waves.index_add_(
            0,
            into,
            (
                some
                if with_waves is whole_sound
                else power_at(used[heard_at], with_waves)
            ).to(before_waves.dtype),
        )
        told_by.index_add_(0, into, torch.ones((len(heard_at), 1), device=audio.device))
    wide = 2 * THROUGH_RESTS * reach + 1
    told_near = boxed(told_by, wide, 0)
    always = fade(
        boxed(always, wide, 0) / told_near.clamp(min=1e-9), *ALWAYS_SHARE
    ) * fade(told_near * min(wide, len(usual)), *ALWAYS_TOLD)
    if len(used):
        always = wider(
            always
            * (
                1
                - falls_in_every_rest(
                    levels, np.cumsum(np.r_[0, np.diff(used) > 2]), 2 * hop / rate
                )
            )
        )
    usually, lines = torch.zeros_like(usual), np.flatnonzero(array(always.amax(0) > 0))
    if len(used) and lines.size:
        picked = tensor(lines)
        moments, whole_lines = moments[:, picked], levels[:, picked]
        for step in np.flatnonzero(array(always.amax(1) > 0)):
            close = tensor(np.flatnonzero(np.abs(places - step) <= wide // 2))
            near = whole_lines[close]
            usually[int(step), picked] = moments[close].mean(0) * (
                tensors.median(near) / near.mean(0).clamp(min=1e-30)
            ).clamp(max=1)
    in_rests, before_waves = (
        (boxed(one, wide, 0) + 1e-3 * one.mean(0))
        / (told_near + 1e-3 * told_by.mean() + 1e-9)
        for one in (in_rests, before_waves)
    )
    usual = quantile_in_time(usual, reach, THROUGH_QUANTILE)
    stands = (
        10 * (usual.clamp(min=1e-30) / beside_of(usual, hertz).clamp(min=1e-30)).log10()
    )
    alone, stands = (
        wider(fade(stands, *seen_db)) for seen_db in (HUM_ALONE_DB, THROUGH_STANDS_DB)
    )
    beside_in_rests = beside_of(in_rests, hertz)
    steady = wider(
        fade(
            10 * (in_rests.clamp(min=1e-30) / beside_in_rests.clamp(min=1e-30)).log10(),
            *THROUGH_STANDS_DB,
        )
    )
    note, whines = lowest_note(audio, rate), tensor(
        whines_at(floors, rate, named, hertz, THROUGH_NEAR_HZ).astype(np.float32)
    )
    waves_own = np.zeros(len(hertz))
    for one in named:
        waves_own = np.maximum(
            waves_own,
            (np.abs(hertz - one.hertz) < THROUGH_NEAR_HZ)
            * (not one.under_voice)
            * one.power
            * as_a_tone,
        )
    waves_own = tensor(waves_own.astype(np.float32))
    rows = rows_at(hertz, np.arange(noise_floor.BINS) * rate / noise_floor.SIZE, floors)
    line_rows = lines_of_the_noise(rows, hertz)
    out = torch.zeros(
        (len(whole_sound) + 2 * size, audio.shape[1]), device=audio.device
    )
    for first in range(0, count, HOLDS_CHUNK * PIECES // 2):
        last = min(first + HOLDS_CHUNK * PIECES // 2, count)
        begin, end = max(0, first - THROUGH_LASTS), min(count, last + THROUGH_LASTS)
        heard, cut = (
            tensors.spectra(wave, begin, end, size, hop, shape)
            for wave in (whole_sound, whole_cut)
        )
        at = np.clip(np.arange(begin, end) * hop - edge, 0, length - 1)
        partial = over_time(
            lowest[np.minimum(np.round(at / straight.HOP).astype(int), len(lowest) - 1)]
        )
        told, second = over_time(known[second_of(at, rate, len(known))]), tensor(
            second_of(at, rate, len(floors))
        )
        near = tensor(
            np.minimum(np.round(np.arange(begin, end) / 8).astype(int), len(usual) - 1)
        )
        calm, sung = (
            over_time(np.interp(at / HOP, np.arange(len(rest)), rest)),
            partial.isfinite(),
        )
        whole = tensors.energy(heard).clamp(min=1e-30)
        beside, usual_near, steady_near = (
            beside_of(whole, hertz).clamp(min=1e-30),
            usual[near],
            steady[near],
        )
        now = wider(fade(10 * (whole / beside).log10(), *WHINE_NOW_DB))
        nearly = 1 - fade(
            10 * (beside / beside_in_rests[near].clamp(min=1e-30)).log10(),
            *WHINE_NEAR_DB,
        )
        voiced = tensors.highest_near(sung.to(torch.float32), 1, 0)
        free = torch.maximum(calm, (1 - voiced) * whines * nearly)
        by_rests = always[near] * steady_near * told
        line = (
            torch.maximum(
                line_rows[second] * torch.maximum(stands[near], calm),
                whines * torch.maximum(steady_near, now * free),
            )
            * told
        )
        over_note = fade(
            real_hz / torch.where(sung, partial, note).clamp(min=1), *THROUGH_NOTE
        )
        tone, straight_on = (
            rows[second] * as_a_tone,
            in_rests[near] * steady_near * whines,
        )
        own = (
            THROUGH_OWN_SHARE
            * waves_own
            * (1 - fade(whole / waves_own.clamp(min=1e-30), *THROUGH_OWN))
        )
        by_waves = fade(waves_own / tone, 1, 3)
        line = torch.maximum(line, by_waves * told)
        itself = 1 - fade(
            10
            * (
                whole
                / torch.maximum(before_waves[near], in_rests[near]).clamp(min=1e-30)
            ).log10(),
            *WHINE_ITSELF_DB,
        )
        here = (
            torch.maximum(
                (1 + itself) * waves_own,
                (1 + (WHINE_TIMES - 1) * itself) * before_waves[near] * whines,
            )
            * now
            * free
        )
        here = torch.maximum(
            torch.maximum(torch.maximum(calm, now * free) * tone * THROUGH_REST, here),
            (1 + 3 * itself) * straight_on,
        )
        most = torch.minimum(THROUGH_UNDER[0] * usual_near, THROUGH_UNDER[1] * tone)
        least = torch.maximum(
            torch.minimum(THROUGH_OVER[0] * usual_near, THROUGH_OVER[1] * tone),
            torch.maximum(THROUGH_OVER[0] * straight_on, own),
        )
        here, most, least = (held_to(bound, whole, 0) for bound in (here, most, least))
        already, by_rests = (tensors.energy(cut) / whole).sqrt(), by_rests * (
            1 - torch.maximum(line * whines, by_waves)
        )
        under = torch.maximum(already, least + (most - least) * alone[near])
        over = torch.where(
            sung, least, torch.where(whines > 0, torch.maximum(least, already), already)
        )
        under, over = (
            one + (torch.maximum(already, here) - one) * free for one in (under, over)
        )
        share, usual_here = under + (over - under) * over_note, held_to(
            usually[near], whole, 0
        )
        at_most = torch.maximum(already, usual_here)
        share, line = share + (
            at_most + (usual_here - at_most) * over_note * sung * (1 - free) - share
        ) * by_rests, torch.maximum(line, by_rests)
        lasts = (
            tensors.lowest(
                padded(beside, THROUGH_LASTS, THROUGH_LASTS, 0),
                2 * THROUGH_LASTS + 1,
                0,
            )
            / beside
        )
        less, more = (share / already.clamp(min=1e-9)).clamp(max=1), (
            share - already
        ).clamp(min=0) * fade(decibels(lasts), *THROUGH_FALLS_DB)
        made = cut + line[:, None] * ((less - 1)[:, None] * cut + more[:, None] * heard)
        tensors.laid(
            out,
            tensors.back(made[first - begin : last - begin], size, shape),
            first,
            hop,
        )
    return out[size + edge : size + edge + length] * (hop / energy)


@tensors.carries("taken", "audio", "floors")
def as_loud_as_in_the_rests(
    taken: torch.Tensor,
    audio: torch.Tensor,
    floors: torch.Tensor,
    known: np.ndarray,
    rate: int,
) -> torch.Tensor:
    size = LIFT_IN * max(1, round(rate / 48000))
    edge, length = min(size, len(audio) - 1), len(audio)
    whole_sound, whole_cut = mirrored(audio, edge), mirrored(taken, edge)
    hop, hertz, shape, count = (
        size // 4,
        np.arange(size // 2 + 1) * rate / size,
        tensors.root_hann(size),
        len(whole_sound) // (size // 4) + 1,
    )
    energy = float(shape.square().sum())
    scale, rows = 2 / (noise_floor.SIZE * energy * audio.shape[1]), floor_rows(
        floors, hertz, rate
    )
    middles = LIFT_HZ[0] * 2 ** np.arange(
        0, np.log2(min(LIFT_HZ[1], rate / 2 / 2 ** (1 / 6)) / LIFT_HZ[0]), 1 / 6
    )
    bands = [
        (
            int(np.ceil(middle / 2 ** (1 / 6) / hertz[1])),
            int(middle * 2 ** (1 / 6) / hertz[1]) + 1,
        )
        for middle in middles
    ]

    def inside(power):
        return torch.stack([power[:, low:high].mean(1) for low, high in bands], 1)

    seconds = second_of(
        np.clip(np.arange(count) * hop - edge, 0, length - 1), rate, len(floors)
    )
    heard, stands = [], []
    for first in range(0, count, HOLDS_CHUNK * PIECES):
        last = min(first + HOLDS_CHUNK * PIECES, count)
        sound, cut = (
            inside(
                tensors.energy(tensors.spectra(wave, first, last, size, hop, shape))
                * scale
            )
            for wave in (whole_sound, whole_cut)
        )
        heard.append(sound)
        stands.append(cut)
    floor = inside(rows)[tensor(seconds)] * over_time(known[seconds])
    heard, stands = torch.cat(heard), torch.cat(stands)
    over = decibels(boxed(heard, 3, 0) / floor.clamp(min=noise_floor.TINY))
    told = over_time(known[seconds] > 0.5) * (heard > noise_floor.TINY)
    loud, calm = (
        fade(over, *LIFT_FROM_DB) * told,
        (1 - fade(over, *LIFT_CALM_DB)) * told,
    )
    near, wide = (2 * round(reach * rate / hop / 2) + 1 for reach in LIFT_S)

    def share(weight, frames):
        return boxed(weight * stands, frames, 0) / boxed(
            weight * floor, frames, 0
        ).clamp(min=noise_floor.TINY)

    def enough(weight, frames, least):
        return fade(boxed(weight, frames, 0) * frames * hop / rate, least / 3, least)

    in_rests = 1 + (share(calm, wide).clamp(*LIFT_RESTS) - 1) * enough(
        calm, wide, LIFT_LEAST_S[1]
    )
    lift = (in_rests / share(loud, near).clamp(min=1e-3)).clamp(1, LIFT_MOST).sqrt()
    lift = 1 + (lift - 1) * enough(loud, near, LIFT_LEAST_S[0]) * boxed(loud, 3, 0)
    out = torch.zeros(
        (len(whole_sound) + 2 * size, audio.shape[1]), device=audio.device
    )
    places = np.interp(
        np.log2(np.maximum(hertz, 1)), np.log2(middles), np.arange(len(middles))
    )
    under, shares = tensor(np.minimum(places.astype(int), len(middles) - 2)), tensor(
        (places - np.minimum(places.astype(int), len(middles) - 2)).astype(np.float32)
    )
    lows = fade(hertz, *LIFT_LOWS_HZ)
    for first in range(0, count, HOLDS_CHUNK * PIECES):
        last = min(first + HOLDS_CHUNK * PIECES, count)
        gain = (
            lift[first:last, under] * (1 - shares)
            + lift[first:last, under + 1] * shares
        )
        cut = tensors.spectra(whole_cut, first, last, size, hop, shape)
        tensors.laid(
            out,
            tensors.back(cut * ((gain - 1) * lows)[:, None], size, shape),
            first,
            hop,
        )
    return taken + out[size + edge : size + edge + length] * (hop / energy)


@tensors.carries("taken", "audio", "floors")
def no_louder_than_the_rests(
    taken: torch.Tensor,
    audio: torch.Tensor,
    floors: torch.Tensor,
    rest: np.ndarray,
    lowest: np.ndarray,
    rate: int,
    waves: torch.Tensor | None = None,
) -> torch.Tensor:
    size = AT_MOST_IN * max(1, round(rate / 48000))
    edge, length = min(size, len(audio) - 1), len(audio)
    cut = mirrored(taken if waves is None else taken + waves, edge)
    hop, hertz, shape, count = (
        size // 8,
        np.arange(size // 2 + 1) * rate / size,
        tensors.root_hann(size),
        len(cut) // (size // 8) + 1,
    )
    energy, at = float(shape.square().sum()), np.clip(
        np.arange(count) * hop - edge, 0, length - 1
    )
    calm = np.interp(at / HOP, np.arange(len(rest)), rest)
    wholly = (
        np.lib.stride_tricks.sliding_window_view(np.pad(calm, 4, mode="edge"), 9).min(1)
        > 0.9
    )
    wholly &= np.abs(np.arange(count) * hop - edge - length / 2) <= (length - size) / 2
    used = np.flatnonzero(wholly)
    rows, second = floor_rows(floors, hertz, rate).to(torch.float32), second_of(
        at, rate, len(floors)
    )
    scale = 2 / (noise_floor.SIZE * energy * audio.shape[1])
    level = torch.cat(
        [
            tensors.energy(
                tensors.spectra(
                    cut,
                    first,
                    min(first + HOLDS_CHUNK * PIECES, count),
                    size,
                    hop,
                    shape,
                )
            )
            * scale
            for first in range(0, count, HOLDS_CHUNK * PIECES)
        ]
    )
    if len(used):
        used = used[
            array(
                level[tensor(used)].sum(1)
                > AT_MOST_SOUNDS * rows[tensor(second[used])].sum(1)
            )
        ]
    told = float(
        np.clip(
            (len(used) * hop / rate - AT_MOST_LEAST_S[0])
            / (AT_MOST_LEAST_S[1] - AT_MOST_LEAST_S[0]),
            0,
            1,
        )
    )
    if not told:
        return taken
    in_rests, seconds = (
        level[tensor(used)] / rows[tensor(second[used])],
        np.arange(len(floors)) + 0.5,
    )
    in_rests = torch.minimum(
        in_rests, AT_MOST_IN_RESTS / math.log(2) * tensors.median(in_rests)
    )
    near = tensor(
        np.exp(-np.abs(seconds[:, None] - at[used] / rate) / AT_MOST_NEAR_S).astype(
            np.float32
        )
        + 1e-6
    )
    usual, close = near @ in_rests / near.sum(1, keepdim=True), fade(
        near.sum(1, keepdim=True) * hop / rate, *AT_MOST_CLOSE_S
    )
    usual = (
        close * torch.maximum(usual, boxed(usual, 3, 1))
        + (1 - close) * usual.clamp(min=1)
    ) * rows
    here, sounds = tensor(
        (
            told
            * (
                1
                - np.clip(
                    (hertz - AT_MOST_HZ[0]) / (AT_MOST_HZ[1] - AT_MOST_HZ[0]), 0, 1
                )
            )
        ).astype(np.float32)
    ), over_time(1 - calm)
    gone = torch.zeros_like(level)
    of_lines, evened = lines_of_the_noise(rows, hertz), lambda values: tensors.even(
        values, tensor(hertz.astype(np.float32)), AT_MOST_OCTAVE, AT_MOST_LEAST_HZ
    )
    usual = evened(usual) * (1 - of_lines) + usual * of_lines
    level = (
        evened(level) * (1 - of_lines[tensor(second)])
        + level * of_lines[tensor(second)]
    )
    for times, on_lines, seconds in zip(
        AT_MOST_TIMES, AT_MOST_ON_LINES, AT_MOST_S, strict=False
    ):
        most = held_to(
            ((times + (on_lines - times) * of_lines) * usual)[tensor(second)],
            boxed(level, 2 * round(seconds * rate / hop / 2) + 1, 0),
            noise_floor.TINY * 1e-6,
        )
        gone = torch.maximum(gone, 1 - most)
    partial = over_time(
        lowest[np.minimum(np.round(at / straight.HOP).astype(int), len(lowest) - 1)]
    )
    of_a_note = partial.isfinite() * fade(
        tensor(hertz.astype(np.float32))
        / torch.where(partial.isfinite(), partial, 1).clamp(min=1),
        *THROUGH_NOTE,
    )
    sounds = sounds * torch.maximum(
        of_a_note, fade(tensor(hertz.astype(np.float32)), *AT_MOST_FROM_HZ)
    )
    gone, out = gone * here * sounds, torch.zeros(
        (len(cut) + 2 * size, audio.shape[1]), device=audio.device
    )
    for first in range(0, count, HOLDS_CHUNK * PIECES):
        last = min(first + HOLDS_CHUNK * PIECES, count)
        tensors.laid(
            out,
            tensors.back(
                tensors.spectra(cut, first, last, size, hop, shape)
                * gone[first:last, None],
                size,
                shape,
            ),
            first,
            hop,
        )
    return taken - out[size + edge : size + edge + length] * (hop / energy)


@tensors.carries("taken", "audio")
def whole_where_nothing_sounds(
    taken: torch.Tensor, audio: torch.Tensor, weak: Sounds, known: np.ndarray, rate: int
) -> torch.Tensor:
    size = GAPS_IN * max(1, round(rate / 48000))
    edge, length = min(size, len(audio) - 1), len(audio)
    voice = mirrored(audio - taken, edge)
    hop, hertz, shape, count = (
        size // 8,
        np.arange(size // 2 + 1) * rate / size,
        tensors.root_hann(size),
        len(voice) // (size // 8) + 1,
    )
    places, here = np.clip(np.arange(count) * hop - edge, 0, length - 1), fade(
        hertz, *GAPS_HZ
    )
    seen, out = over_time(known[second_of(places, rate, len(known))]), torch.zeros(
        (len(voice) + 2 * size, audio.shape[1]), device=audio.device
    )
    for first in range(0, count, HOLDS_CHUNK * PIECES * 4):
        last = min(first + HOLDS_CHUNK * PIECES * 4, count)
        gone = (
            (1 - weak.at(weak.opened, places[first:last], hertz))
            * here
            * seen[first:last]
        )
        tensors.laid(
            out,
            tensors.back(
                tensors.spectra(voice, first, last, size, hop, shape) * gone[:, None],
                size,
                shape,
            ),
            first,
            hop,
        )
    return taken + out[size + edge : size + edge + length] * (
        hop / float(shape.square().sum())
    )


def sung_itself(lowest: np.ndarray, rate: int) -> np.ndarray:
    near = round((SUNG_NEAR_S + SUNG_FADE_S / 2) * rate / straight.HOP)
    return np.lib.stride_tricks.sliding_window_view(
        np.pad(np.isfinite(lowest), near, mode="edge"), 2 * near + 1
    ).all(1)


def over_the_sway(deep: Sounds, rest: np.ndarray, rate: int) -> torch.Tensor:
    wide = 2 * round(SWAY_S * rate / deep.hop / 2) + 1
    level = 10 * boxed(10 ** (deep.over_db / 10), wide, 0).log10()
    resting = tensor(
        (
            rest[
                np.minimum(
                    np.round(np.arange(len(level)) * deep.hop / HOP).astype(int),
                    len(rest) - 1,
                )
            ]
            > 0.5
        ).astype(np.float32)
    )
    calm = level[boxed(resting[:, None], wide, 0)[:, 0] > 0.99]
    known = len(calm) * deep.hop / rate >= SWAY_ENOUGH_S
    sways = (
        standing_lines.quantile(calm, SWAY_QUANTILE, 0).clamp(min=SWAY_LEAST_DB)
        if known
        else torch.full_like(level[0], SWAY_UNKNOWN_DB)
    )
    return ((level - sways) / SWAY_FADE_DB).clamp(0, 1)


@tensors.carries("taken", "audio")
def low_end_of_a_sound(
    taken: torch.Tensor,
    audio: torch.Tensor,
    deep: Sounds,
    known: np.ndarray,
    sung: np.ndarray,
    rest: np.ndarray,
    rate: int,
) -> torch.Tensor:
    size = DEEP_IN * max(1, round(rate / 48000))
    edge, length = min(size, len(audio) - 1), len(audio)
    heard, voice = (
        mirrored(wave.to(torch.float32), edge) for wave in (audio, audio - taken)
    )
    hop, hertz, shape, count = (
        size // 8,
        np.arange(size // 2 + 1) * rate / size,
        tensors.root_hann(size),
        len(voice) // (size // 8) + 1,
    )
    places = np.clip(np.arange(count) * hop - edge, 0, length - 1)
    here = fade(hertz, *DEEP_FROM_HZ) * (1 - fade(hertz, *DEEP_TO_HZ))
    above, low, body = (
        tensor((hertz >= begin) & (hertz <= end))
        for begin, end in (DEEP_HELD_HZ, DEEP_LOW_HZ, DEEP_BODY_HZ)
    )
    loud = fade(
        deep.at(
            boxed(
                10 ** (deep.over_db / 10),
                2 * round(SWAY_S * rate / deep.hop / 2) + 1,
                0,
            ),
            places,
            hertz,
        )[:, low].mean(1),
        *DEEP_LOUD,
    )
    under_hz = 1 - fade(hertz, *DEEP_NOBODYS_HZ)
    unsung = 1 - sung[np.minimum(places // straight.HOP, len(sung) - 1)]
    seen, out = over_time(
        known[second_of(places, rate, len(known))]
        * smooth_in_time(unsung.astype(np.float64), 5)
    ), torch.zeros((len(voice) + 2 * size, audio.shape[1]), device=audio.device)
    wide, sure = 2 * round(DEEP_S * rate / hop / 2) + 1, deep.gain * over_the_sway(
        deep, rest, rate
    )
    for first in range(0, count, HOLDS_CHUNK * PIECES):
        last = min(first + HOLDS_CHUNK * PIECES, count)
        begin, end = max(0, first - wide), min(count, last + wide)
        sound, left = (
            tensors.spectra(wave, begin, end, size, hop, shape)
            for wave in (heard, voice)
        )
        share = deep.at(sure, places[begin:end], hertz)
        heard_there, left_there = (
            boxed(tensors.energy(cells), wide, 0) for cells in (sound, left)
        )
        held = fade(
            left_there[:, above].sum(1)
            / heard_there[:, above].sum(1).clamp(min=noise_floor.TINY),
            *DEEP_HELD,
        )[:, None]
        under = fade(
            left_there[:, body].sum(1)
            / heard_there[:, low].sum(1).clamp(min=noise_floor.TINY),
            *DEEP_UNDER,
        )
        nobodys = (1 - torch.maximum(under, loud[begin:end])[:, None]) * under_hz
        whole, stays = (
            tensors.even(cells, tensor(hertz), 1 / 6, 30.0)
            for cells in (heard_there, left_there)
        )
        missing = 1 - fade(
            stays / (share * whole).clamp(min=noise_floor.TINY), *DEEP_MISSING
        )
        gain = share * missing * here * held * (1 - nobodys) * seen[begin:end]
        inside = slice(first - begin, last - begin)
        turned = torch.complex(gain, (gain * (1 - gain)).clamp(min=0).sqrt())
        tensors.laid(
            out,
            tensors.back(
                (sound * turned[:, None] - left * (nobodys * seen[begin:end])[:, None])[
                    inside
                ],
                size,
                shape,
            ),
            first,
            hop,
        )
    return taken - out[size + edge : size + edge + length] * (
        hop / float(shape.square().sum())
    )


@tensors.carries("audio", "floors", "drifts", "waves")
def cut_by_floor(
    audio: torch.Tensor,
    floors: torch.Tensor,
    known: np.ndarray,
    rate: int,
    named: tuple[standing_lines.Line, ...] = (),
    sings: bool = True,
    drifts: torch.Tensor | float = 1.0,
    waves: torch.Tensor | None = None,
) -> tuple[torch.Tensor, float]:
    exact, audio, drifted = audio, audio.to(torch.float32), floors * drifts
    rest, shut = rests_of(noise_floor.power_of(audio), drifted, known, audio, rate)
    found = straight.evened(exact, rate)
    if found is not None:
        found = found[0].to(torch.float32), *found[1:]
    takens = takens_of(audio, floors, known, rest, rate, found, named)
    taken = joined(
        list(takens.values()),
        behind_by(audio, list(takens), floors, rate),
        floors,
        rate,
        rest,
        named,
        lowest_note(exact, rate),
    )
    del takens, found
    taken = (
        tones_as_beside(taken, audio, floors, rate, VOICE_TONES_IN)
        if sings
        else held(taken, audio, floors, rate)
    )
    lowest = lowest_partial(exact, rate)
    sung = sung_itself(lowest, rate)
    weak = whole_sounds(audio, drifted, rest, HOP, rate, sung=sung) if sings else None
    taken = evenly(taken, audio, drifted, known, rest, lowest, rate, sings, named, weak)
    taken = lines_through_the_notes(
        taken, audio, drifted, known, rest, lowest, rate, named, waves
    )
    if sings:
        taken = only_the_room(taken, audio, drifted, rest, lowest, rate)
        for _ in range(LIFT_ROUNDS):
            taken = as_loud_as_in_the_rests(taken, audio, drifted, known, rate)
            taken = no_louder_than_the_rests(
                taken, audio, drifted, rest, lowest, rate, waves
            )
        taken = whole_where_nothing_sounds(taken, audio, weak, known, rate)
        taken = low_end_of_a_sound(
            taken,
            audio,
            whole_sounds(audio, drifted, rest, HOP, rate, LOOK_DEEP),
            known,
            sung,
            rest,
            rate,
        )
    return noise_floor.as_written(taken, audio), shut


def cut_through_gates(
    audio: torch.Tensor,
    floors: torch.Tensor,
    known: np.ndarray,
    rate: int,
    found: list[gates.Gate],
    named: tuple[standing_lines.Line, ...] = (),
    sings: bool = True,
    drifts: torch.Tensor | float = 1.0,
    waves: torch.Tensor | None = None,
    turned: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, float]:
    if turned:
        between, opening = turned
        noise, shut = torch.zeros_like(audio), []
        for at, state in enumerate(between):
            cut, shut_s = cut_by_floor(
                audio, state, known, rate, named, sings, drifts, waves
            )
            noise += (1 - (opening - at).abs()).clamp(min=0) * cut
            shut.append(shut_s)
        return noise_floor.as_written(noise, audio), shut[0]
    noise, shut = cut_by_floor(audio, floors, known, rate, named, sings, drifts, waves)
    if not found:
        return noise, shut
    power = noise_floor.power_of(audio)
    opened = torch.stack([gates.open_floor(power, gate, rate) for gate in found]).clamp(
        min=noise_floor.TINY
    )
    nearest = np.abs(
        np.arange(len(floors))[:, None] - np.array([gate.shuts_s for gate in found])
    ).argmin(1)
    closed = tensor(gates.shut_at(audio, opened.mean(0), rate)).to(torch.float32)[
        :, None
    ]
    under, _ = cut_by_floor(
        audio,
        opened[tensor(nearest)],
        np.ones_like(known),
        rate,
        named,
        sings,
        waves=waves,
    )
    return noise_floor.as_written(closed * noise + (1 - closed) * under, audio), shut


def known_at(length: int, known: np.ndarray, rate: int) -> torch.Tensor:
    count, half = length // HOP + 2, round(KNOWN_FADES_S / 2 * rate / HOP)
    shut = 1 - over_time(known[second_of(np.arange(count) * HOP, rate, len(known))])
    open_at = 1 - boxed(tensors.highest_near(shut, half, 0), 2 * half + 1, 0)[:, 0]
    return tensors.interp(tensors.along(length), tensors.along(count, HOP), open_at)[
        :, None
    ].to(torch.float32)


def without_what_stays(
    floors: torch.Tensor, rate: int, stays_hz: tuple[tuple[float, float], ...]
) -> torch.Tensor:
    hertz, made = np.arange(noise_floor.BINS) * rate / noise_floor.SIZE, floors.clone()
    for low, high in stays_hz:
        inside = (hertz > low) & (hertz < high)
        made[:, tensor(inside)] = rows_at(
            hertz[inside],
            hertz[~inside],
            logged(made[:, tensor(~inside)], noise_floor.TINY),
        ).exp()
    return made


def lines_first(
    audio: torch.Tensor,
    floors: torch.Tensor,
    known: np.ndarray,
    rate: int,
    sings: bool = True,
    stays_hz: tuple[tuple[float, float], ...] = (),
    named_hz: tuple[float, ...] = (),
) -> tuple[torch.Tensor, torch.Tensor, list[standing_lines.Line], dict | None]:
    by_name, told = standing_lines.lines_by_name(audio, rate, named_hz)
    audio = audio - by_name
    power, floors = noise_floor.power_of(audio), without_what_stays(
        floors, rate, stays_hz
    )
    heard = lines_that_drift(audio, floors, known, rate)
    over = over_the_floor(
        power, heard, second_of_frames(len(power), rate, len(known)), rate
    )
    rest = rests_of(power, heard, known, audio, rate)[0]
    at = np.minimum(
        np.round(np.arange(len(rest)) * HOP / noise_floor.HOP).astype(int),
        len(power) - 1,
    )
    rest = (
        rest
        * (over[at] > SHUT_TIMES)
        * known[second_of(np.arange(len(rest)) * HOP, rate, len(known))]
    )
    rest, lowest = tensor(rest), lowest_note(audio, rate)
    moved = (
        None if stays_hz or not sings else moved_lines(audio, rest, HOP, rate, lowest)
    )
    if moved is not None:
        audio, by_name = audio - moved.wave, by_name + moved.wave
    lines, named = standing_lines.standing_lines(
        audio, rest, HOP, rate, lowest, stays_hz
    )
    if named:
        floors = standing_lines.floors_without(
            floors, audio, lines, named, rest, HOP, rate
        ).to(torch.float32)
    return by_name + lines, floors, told + named, moved


def stretches_of(seconds: np.ndarray, most: float) -> list[list[float]]:
    turns = np.flatnonzero(np.diff(np.r_[False, seconds, False].astype(int)))
    return [
        [float(begins), round(min(float(ends), most), 2)]
        for begins, ends in zip(turns[::2], turns[1::2], strict=False)
    ]


def steady_cut(
    audio: np.ndarray,
    rate: int,
    sings: bool = True,
    stays_hz: tuple[tuple[float, float], ...] = (),
    named_hz: tuple[float, ...] = (),
    rests_beside: np.ndarray | list[np.ndarray] | None = None,
    borders_s: tuple[float, ...] = (),
    rests_s: tuple[tuple[float, ...], ...] = (),
    lines_alone_s: tuple[float, ...] = (),
    told_noise: tuple[np.ndarray, int, np.ndarray] | None = None,
) -> tuple[np.ndarray, dict]:
    by_hand = bool(
        borders_s or rests_s or rests_beside is not None or told_noise is not None
    )
    if told_noise is not None and borders_s:
        raise ValueError("a noise told from outside is for a recording without borders")
    begins, ends = (
        (0, len(audio))
        if by_hand
        else quiet_edges(np.asarray(audio, np.float64).reshape(len(audio), -1), rate)
    )
    places = [begins, *(round(border * rate) for border in sorted(borders_s)), ends]
    with torch.inference_mode():
        parts = []
        for first, last in itertools.pairwise(places):
            own = [
                audio[round(begins * rate) : round(ends * rate)]
                * 10 ** (sum(gain_db) / 20)
                for begins, ends, place, *gain_db in (
                    (*rest, rest[0])[:3] + tuple(rest[3:]) for rest in rests_s
                )
                if first <= place * rate < last
            ]
            beside = own or (
                [rests_beside] if isinstance(rests_beside, np.ndarray) else rests_beside
            )
            noise, told = cut_whole(
                audio[first:last],
                rate,
                sings,
                stays_hz,
                named_hz,
                beside,
                any(first <= place * rate < last for place in lines_alone_s),
                told_noise,
            )
            parts.append(
                (
                    noise,
                    told
                    | {
                        "floor_not_known_s": [
                            [round(moment + first / rate, 2) for moment in one]
                            for one in told["floor_not_known_s"]
                        ]
                    },
                )
            )
    if len(parts) == 1:
        noise, told = parts[0]
        return (
            (noise, told)
            if ends - begins == len(audio)
            else (
                np.pad(noise, ((begins, len(audio) - ends), (0, 0))),
                told | {"edges_s": [round(begins / rate, 3), round(ends / rate, 3)]},
            )
        )
    told = {
        "seconds": round(len(audio) / rate, 1),
        "floor_known_s": sum(told["floor_known_s"] for _, told in parts),
        "floor_not_known_s": [
            one for _, told in parts for one in told["floor_not_known_s"]
        ],
        "borders_s": list(borders_s),
        "parts": [told for _, told in parts],
    }
    return np.concatenate([noise for noise, _ in parts]), told


def path_near(
    moved: Moved, middles: np.ndarray, at: np.ndarray, rate: int
) -> tuple[np.ndarray, np.ndarray]:
    path, off = (
        np.array(values, np.float64) for values in (moved.factor, moved.within)
    )
    factor, within, step_s = (
        path.copy(),
        off.copy(),
        (middles[1] - middles[0]) / rate if len(middles) > 1 else 1.0,
    )
    for steps in range(1, int(PATH_HOLDS_S / step_s) + 1):
        for here, there in (
            (slice(steps, None), slice(None, -steps)),
            (slice(None, -steps), slice(steps, None)),
        ):
            held = within[there] + steps * step_s * PATH_LEAVES
            closer = held < off[here]
            path[here], off[here] = np.where(
                closer, factor[there], path[here]
            ), np.where(closer, held, off[here])
    return np.interp(at, middles, path), np.interp(at, middles, off)


def times_a_line(loudest: torch.Tensor, power: torch.Tensor) -> torch.Tensor:
    return torch.where(power > 0, loudest / power, math.inf)


def lines_as_beside(
    noise: torch.Tensor,
    audio: torch.Tensor,
    named: list[standing_lines.Line],
    moved: Moved | None,
    rate: int,
) -> torch.Tensor:
    lines = [(one.hertz, one.power, False) for one in named if not one.under_voice] + [
        (one.hertz, one.power, True) for one in (moved.lines if moved else [])
    ]
    lines = [
        one
        for one in lines
        if BARE_FROM_HZ < one[0] < min(BARE_TO_HZ, BARE_TO_RATE * rate)
    ]
    if not lines:
        return noise
    for size in BARE_IN:
        noise = brought_down(
            noise, audio, lines, moved, size * max(1, round(rate / 48000)), rate
        )
    return noise


def brought_down(
    noise: torch.Tensor,
    audio: torch.Tensor,
    lines: list[tuple[float, float, bool]],
    moved: Moved | None,
    size: int,
    rate: int,
) -> torch.Tensor:
    edge, length = min(size, len(audio) - 1), len(audio)
    sound, voice = (
        mirrored(wave.to(torch.float32), edge) for wave in (audio, audio - noise)
    )
    hop, shape, count, short = (
        size // 8,
        tensors.root_hann(size),
        len(sound) // (size // 8) + 1,
        size < BARE_LONG * max(1, round(rate / 48000)),
    )
    energy = float(shape.square().sum())
    as_a_tone, at = size * energy * audio.shape[1] / 2, np.clip(
        np.arange(count) * hop - edge, 0, length - 1
    )
    middles = (
        np.arange(len(moved.factor)) * MOVED_HOP + MOVED_SIZE // 2
        if moved
        else np.zeros(1)
    )
    path, off = (
        path_near(moved, middles, at, rate)
        if moved
        else (np.ones(count), np.zeros(count))
    )
    hertz, power, moves = (np.array(values) for values in zip(*lines, strict=False))
    places = np.where(moves[None], path[:, None], 1.0) * hertz[None] * size / rate
    sure = tensor(
        np.where(
            moves[None],
            1
            - np.clip(
                (off[:, None] * hertz[None] - BARE_WITHIN_HZ[0])
                / (BARE_WITHIN_HZ[1] - BARE_WITHIN_HZ[0]),
                0,
                1,
            ),
            1.0,
        ).astype(np.float32)
    )
    middle, power = tensor(np.round(places).astype(np.int64)), tensor(
        (power * as_a_tone).astype(np.float32)
    )
    moving = tensor(moves.astype(np.float32))
    aside = tensor(
        np.r_[
            -BARE_BESIDE[1] : -BARE_BESIDE[0] + 1, BARE_BESIDE[0] : BARE_BESIDE[1] + 1
        ]
    )
    out = torch.zeros((len(sound) + 2 * size, audio.shape[1]), device=audio.device)
    for first in range(0, count, HOLDS_CHUNK * PIECES):
        last = min(first + HOLDS_CHUNK * PIECES, count)
        heard, left = (
            tensors.spectra(wave, first, last, size, hop, shape)
            for wave in (sound, voice)
        )
        whole, stays, own = (
            tensors.energy(heard),
            tensors.energy(left),
            middle[first:last],
        )
        reach = whole.shape[1] - 1

        def around(
            values: torch.Tensor, own: torch.Tensor = own, reach: int = reach
        ) -> torch.Tensor:
            return tensors.median(
                values.gather(1, (own[:, :, None] + aside).clamp(0, reach).flatten(1))
                .reshape(-1, len(aside))
                .T
            ).reshape(own.shape) / math.log(2)

        beside = around(stays)
        loudest = torch.stack(
            [whole.gather(1, (own + step).clamp(0, reach)) for step in BARE_REACH]
        ).amax(0)
        summed = torch.nn.functional.pad(whole.cumsum(1, dtype=torch.float64), (1, 0))

        def between(
            low: torch.Tensor,
            high: torch.Tensor,
            summed: torch.Tensor = summed,
            reach: int = reach,
        ) -> torch.Tensor:
            return (
                summed.gather(1, (high + 1).clamp(0, reach + 1))
                - summed.gather(1, low.clamp(0, reach + 1))
            ).to(torch.float32)

        lobe = between(own - BARE_LOBE, own + BARE_LOBE)
        octave = between(
            torch.minimum((own / math.sqrt(2)).round().long(), own - BARE_LOBE - 2),
            torch.maximum((own * math.sqrt(2)).round().long(), own + BARE_LOBE + 2),
        )
        alone = fade(
            lobe / (octave - lobe).clamp(min=noise_floor.TINY * 1e-6), *BARE_ALONE
        )
        deeper = between(
            torch.full_like(own, math.ceil(BARE_DEEPER_HZ * size / rate)),
            torch.minimum((own / math.sqrt(2)).round().long(), own - BARE_LOBE - 2),
        )
        in_a_gap = alone * (
            1 - fade(deeper / lobe.clamp(min=noise_floor.TINY * 1e-6), *BARE_DEEPER)
        )
        ours = sure[first:last] * (1 - fade(times_a_line(loudest, power), *BARE_OWN))
        if moves.any():
            stand = (
                (loudest > 10 ** (BARE_STANDS_DB / 10) * around(whole))
                .to(torch.float32)[:, tensor(np.flatnonzero(moves))]
                .mean(1)[:, None]
            )
            together = (
                fade(stand, *BARE_TOGETHER)
                * (1 - fade(times_a_line(loudest, power), BARE_LOUDER, 2 * BARE_LOUDER))
                * tensor(moves.astype(np.float32))
            )
            ours = torch.maximum(ours, together)
        if short:
            ours = ours * alone
        reached = [(own + step).clamp(0, reach) for step in BARE_REACH]
        shares = [
            ours
            * (
                1
                - held_to(
                    BARE_TIMES * beside, stays.gather(1, cells), noise_floor.TINY * 1e-6
                )
            )
            for cells in reached
        ]
        taken = heard - left
        lies, more = (
            sum(parts).sqrt()
            for parts in (
                [tensors.energy(taken).gather(1, cells) for cells in reached],
                [
                    stays.gather(1, cells) * share.square()
                    for cells, share in zip(reached, shares, strict=False)
                ],
            )
        )
        most = (
            torch.lerp(
                BARE_MOST * (1 - moving / 2).expand_as(alone),
                torch.full_like(alone, BARE_MOST_ALONE),
                torch.where(moving > 0, in_a_gap, alone),
            )
            * power
        ).sqrt()
        within = (
            (most - lies).clamp(min=0) / more.clamp(min=noise_floor.TINY * 1e-3)
        ).clamp(max=1)
        room = BARE_ROOM * len(reached) * around(tensors.energy(taken))
        given = (
            1 - (most.square() + room).sqrt() / lies.clamp(min=noise_floor.TINY * 1e-3)
        ).clamp(min=0) * moving
        gone, back = torch.zeros_like(whole), torch.zeros_like(whole)
        for cells, share in zip(reached, shares, strict=False):
            gone.scatter_reduce_(1, cells, share * within, "amax")
            back.scatter_reduce_(1, cells, given, "amax")
        tensors.laid(
            out,
            tensors.back(left * gone[:, None] - taken * back[:, None], size, shape),
            first,
            hop,
        )
    return noise + (out[size + edge : size + edge + length] * (hop / energy)).to(
        noise.dtype
    )


@tensors.carries("noise", "audio")
def nothing_that_was_not_there(
    noise: torch.Tensor, audio: torch.Tensor, rate: int
) -> torch.Tensor:
    length = len(audio)
    for size in [size * max(1, round(rate / 48000)) for size in WAS_THERE_IN]:
        edge = min(size, length - 1)
        sound, voice = (
            mirrored(wave.to(torch.float32), edge) for wave in (audio, audio - noise)
        )
        hop, hertz, shape, count = (
            size // 8,
            np.arange(size // 2 + 1) * rate / size,
            tensors.root_hann(size),
            len(sound) // (size // 8) + 1,
        )
        energy, out = float(shape.square().sum()), torch.zeros(
            (len(sound) + 2 * size, audio.shape[1]), device=audio.device
        )
        for first in range(0, count, HOLDS_CHUNK * PIECES * 4):
            last = min(first + HOLDS_CHUNK * PIECES * 4, count)
            heard, left = (
                tensors.spectra(wave, first, last, size, hop, shape)
                for wave in (sound, voice)
            )
            whole, stays = (
                tensors.even(
                    tensors.energy(cells),
                    tensor(hertz),
                    WAS_THERE_OCTAVE,
                    WAS_THERE_LEAST_HZ,
                )
                for cells in (heard, left)
            )
            silent = fade(
                tensors.energy(left).sum(1)
                / tensors.energy(heard).sum(1).clamp(min=noise_floor.TINY),
                *WAS_SILENT_TIMES,
            )[:, None]
            gone = (
                1 - held_to(WAS_THERE_TIMES * whole, stays, noise_floor.TINY * 1e-6)
            ) * torch.maximum(silent, fade(hertz, *WAS_THERE_FROM_HZ))
            tensors.laid(
                out, tensors.back(left * gone[:, None], size, shape), first, hop
            )
        noise = noise + (out[size + edge : size + edge + length] * (hop / energy)).to(
            noise.dtype
        )
    return noise


def cut_whole(
    given: np.ndarray,
    rate: int,
    sings: bool,
    stays_hz: tuple[tuple[float, float], ...],
    named_hz: tuple[float, ...],
    rests_beside: list[np.ndarray] | None,
    lines_alone: bool = False,
    told_noise: tuple[np.ndarray, int, np.ndarray] | None = None,
) -> tuple[np.ndarray, dict]:
    given = np.asarray(given, np.float64)
    given = given[:, None] if given.ndim == 1 else given
    exact = tensor(given)
    audio = exact.to(torch.float32)
    read = floor_of(given, audio, rate, sings, rests_beside, told_noise)
    floors, known, shutting = read.floors, read.known, read.shutting
    lines, floors, named, moved = lines_first(
        exact, floors, known, rate, sings, stays_hz, named_hz
    )
    noise, shut = lines, 0.0
    if not lines_alone:
        without, waves = exact - lines, lines.to(torch.float32)
        drifts = (
            without_what_stays(
                lines_that_drift(without, floors, known, rate) / floors, rate, stays_hz
            )
            if moved
            else 1.0
        )
        turned = (
            (
                tensor(read.turned.floors) * floors / read.floors,
                tensor(read.turned.opening).to(torch.float32)[:, None],
            )
            if read.turned
            else None
        )
        noise, shut = cut_through_gates(
            without,
            floors,
            known,
            rate,
            shutting,
            tuple(named),
            sings,
            drifts,
            waves,
            turned,
        )
        noise = never_louder(noise + waves, audio, rate)
        sounds = sounding(noise, audio, rate)[:, None] if sings else 1.0
        rested = without_clicks(
            noise - waves,
            rate,
            sounds,
            sounding_above(noise, audio, rate) if sings else None,
        )
        noise = lines + (
            without_lone_lips(rested, floors, rate, sounds) if sings else rested
        )
        if known.any() and not known.all() and not shutting:
            noise = lines + (noise - lines) * known_at(len(noise), known, rate)
        noise = lines_as_beside(noise, exact, named, moved, rate)
    noise = nothing_that_was_not_there(noise, exact, rate)
    noise = array(noise_floor.as_written(noise, exact))
    if not np.isfinite(noise).all():
        raise ValueError("the cut holds values that are no numbers")
    told = {
        "seconds": round(len(audio) / rate, 1),
        "floor_known_s": int(known.sum()),
        "floor_not_known_s": stretches_of(~np.asarray(known, bool), len(audio) / rate),
        "rests_shut_s": shut,
        "floor_over_the_quietest_db": read.over_the_quietest_db,
        "takes": read.takes,
        "lines_hz": [line.hertz for line in named],
        "moved": moved and moved.told,
        "gate_shuts_s": [gate.shuts_s for gate in shutting],
        "rooms": read.heard,
    }
    return noise, told
