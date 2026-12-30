# ruff: noqa: PLR0913, PLR0915, PLR2004
from __future__ import annotations

import itertools
import math
from functools import lru_cache
from typing import TYPE_CHECKING

import numpy as np
import torch
from torch.nn.functional import max_pool1d

from musetric_toolkit.denoise_audio import gates, noise_floor, standing_lines, straight
from musetric_toolkit.denoise_audio.editions import card_d8325a as card
from musetric_toolkit.denoise_audio.editions.card_d8325a import (
    array,
    boxed,
    fade,
    padded,
    tensor,
)
from musetric_toolkit.denoise_audio.editions.gates_d8325a import (
    gates_of as gates_gates_of,
)
from musetric_toolkit.denoise_audio.editions.gates_d8325a import (
    open_floor as gates_open_floor,
)
from musetric_toolkit.denoise_audio.editions.gates_d8325a import (
    shut_at as gates_shut_at,
)
from musetric_toolkit.denoise_audio.editions.noise_floor_d8325a import (
    as_written as nf_as_written,
)
from musetric_toolkit.denoise_audio.editions.noise_floor_d8325a import (
    noise_of as nf_noise_of,
)
from musetric_toolkit.denoise_audio.editions.noise_floor_d8325a import (
    power_of as nf_power_of,
)
from musetric_toolkit.denoise_audio.editions.pick_d8325a import nth_lowest
from musetric_toolkit.denoise_audio.editions.standing_lines_d8325a import (
    floors_without as sl_floors_without,
)
from musetric_toolkit.denoise_audio.editions.standing_lines_d8325a import (
    lines_by_name as sl_lines_by_name,
)
from musetric_toolkit.denoise_audio.editions.standing_lines_d8325a import (
    standing_lines as sl_standing_lines,
)
from musetric_toolkit.denoise_audio.editions.steady_cut_0cc5de import second_of
from musetric_toolkit.denoise_audio.editions.steady_cut_333c28 import (
    BREATH_FRAMES,
    BREATH_HZ,
    BREATH_TIMES,
    CHANGE_HZ,
    CHUNK,
    CLIPPED_AT,
    DIES_BESIDE,
    DIES_BINS,
    DIES_BLOCKS,
    DIES_FRAMES,
    DIES_HZ,
    DIES_OUT,
    DIES_OVER_SIDES,
    DIES_QUANTILE,
    DIES_TIMES,
    EVEN_HZ,
    FALLS_DB_A_SECOND,
    FALLS_LEAST_BLOCKS,
    FALLS_SURELY,
    FINE,
    GAP_ALONE_S,
    GAP_EVEN_DB,
    GAP_INSIDE,
    GAP_OCTAVE,
    GAP_TELLS_HZ,
    GAP_WITHIN_DB,
    GAPS_APART_S,
    GAPS_AT_LEAST,
    GATED_LEAST,
    GATED_REST_S,
    HEARD_AT_LEAST,
    HERE_APART_S,
    HERE_HIGHEST_DB,
    HERE_LEAST_S,
    HERE_S,
    HOP,
    KNOWN_LEAST,
    LONG,
    LOOKS,
    LOUDER_CELLS,
    LOUDER_IN,
    LOUDER_ROUNDS,
    LOUDER_TIMES,
    LOUDEST_BANDS,
    LOW,
    LOWEST_SUNG,
    MEAN_OVER_LOG_DB,
    MIDDLE_TO_MEAN,
    MOST_OVER_FLOOR,
    NODES_AT_ONCE,
    OVER_AT_MOST,
    OVER_THE_QUIETEST_DB,
    PAD,
    PIECES,
    QUIET_APART_S,
    QUIET_AROUND_S,
    QUIET_HZ,
    QUIET_S,
    REST_EDGES_HZ,
    REST_FRAMES,
    REST_NEAR_S,
    REST_ROUNDS,
    ROOM_ALIKE_DB,
    ROOM_AROUND_S,
    ROOM_FROM_DB,
    ROOM_HZ,
    ROOM_LEAST_S,
    ROOM_LOW_HZ,
    ROOM_MOST_DB,
    ROOM_SIDE_S,
    ROOM_SMOOTH_S,
    ROOM_STILL_DB,
    ROOM_SURE_DB,
    RUMBLE_BAND_HZ,
    RUMBLE_FRAMES,
    RUMBLE_HZ,
    RUMBLE_TIMES,
    SEEN_IN_A_FRAME,
    SHORT,
    SHUT_TIMES,
    SILENT_DB,
    SOUNDING_DB,
    SUNG_AT_LEAST,
    SUNG_FADE_S,
    SUNG_NEAR_S,
    TONES_TO_HZ,
    WHINE_ITSELF_DB,
    at_rest,
    blocks_of,
    decibels,
    faded,
    low_by_chance,
    pieces_of,
    rests_that_agree,
    second_of_frames,
    without_islands,
    without_notes,
)
from musetric_toolkit.denoise_audio.editions.steady_cut_764d5a import (
    LOWS_CLEAR,
    LOWS_RISE,
)
from musetric_toolkit.denoise_audio.editions.straight_d8325a import (
    as_sung as straight_as_sung,
)
from musetric_toolkit.denoise_audio.editions.straight_d8325a import (
    evened as straight_evened,
)
from musetric_toolkit.denoise_audio.editions.straight_d8325a import (
    sung as straight_sung,
)
from musetric_toolkit.denoise_audio.steady_cut import (
    ALLOWED,
    ALWAYS_SHARE,
    ALWAYS_TIMES,
    ALWAYS_TOLD,
    BANDS_HZ,
    BETWEEN_AT_LEAST,
    BETWEEN_TIMES,
    BODY_ALONE,
    BODY_CLEAR,
    BODY_HEARD_HZ,
    BODY_HZ,
    BODY_LASTS_S,
    BODY_OCTAVES,
    BODY_S,
    BODY_WEIGHS,
    BY_CELL_FROM,
    CELL_ALLOWED,
    CELL_TIMES,
    CLEAR_FRAMES,
    CLEAR_OF_ROOM,
    CLEAR_OVER,
    CLEAR_QUANTILE,
    CLEAR_TIMES,
    CLICK_AWAY,
    CLICK_FRAMES,
    CLICK_IN,
    CLICK_OCTAVE,
    CLICK_TIMES,
    DEEP_HZ,
    DEEP_TIMES,
    DRIFTS_AROUND_S,
    DRIFTS_BESIDE,
    DRIFTS_EVEN_DB,
    DRIFTS_LEAST_S,
    DRIFTS_MOST_DB,
    DRIFTS_REFUSE,
    DRIFTS_SHARE,
    EVEN_FRAMES,
    EVEN_FROM_HZ,
    EVEN_FROM_LOWEST,
    EVEN_OCTAVE,
    EVEN_TIMES,
    EVENLY_CHANCE,
    EVENLY_CHANCE_ALONE,
    EVENLY_CHANCE_IN_LOWS,
    EVENLY_CHANCE_IN_REST,
    EVENLY_IN,
    EVENLY_LOWS_HZ,
    EVENLY_NEAR,
    EVENLY_OCTAVE,
    EVENLY_SHARE_OCTAVE,
    EVENLY_TO_DB,
    EVENLY_WIDE,
    FAINT_TIMES,
    FAR_TIMES,
    FINE_BEHIND_DB,
    HIGH_BODY,
    HIGH_TONES_HZ,
    HOLDS_CHUNK,
    HOLDS_FROM,
    HOLDS_IN,
    HUM_ALONE_DB,
    HUM_BINS,
    HUM_SEEN_DB,
    HUM_STANDS_DB,
    HUM_SWELLS_DB,
    HUM_UNDER_NOTE_TIMES,
    JOIN,
    JOIN_FRAMES,
    JOIN_HOP,
    JOIN_SHARPER,
    KNOCK_AWAY,
    KNOCK_MOST,
    KNOCK_TIMES,
    KNOCK_UNDER,
    LINE_BESIDE_HZ,
    LINE_FRAMES,
    LINE_TIMES,
    LINE_WHOLE_TIMES,
    LOW_HZ,
    LOW_JOIN_HZ,
    LOWS_AT_THE_PARTIAL,
    LOWS_IN_BODY,
    LOWS_IN_HZ,
    LOWS_PART_HZ,
    LOWS_STROKES,
    NEAR_OCTAVE,
    NOISE_AT_LEAST,
    NOT_IN_LOWS_DB,
    NOT_SUDDEN_DB,
    ON_A_PARTIAL,
    ONLY_ROOM_BETWEEN_S,
    ONLY_ROOM_EDGE_S,
    ONLY_ROOM_FADE,
    ONLY_ROOM_HZ,
    ONLY_ROOM_LOWS_HZ,
    ONLY_ROOM_SURE,
    OVER_IS_WORSE,
    PARTIALS_TOLD,
    PASSED_BY_DB,
    PATCH_AT_MOST,
    PATCH_OCTAVE,
    PEAK_TIMES,
    PEAK_TIMES_LOW,
    RAISED_AT_MOST,
    RINGS_FRAMES,
    RINGS_MOVES,
    RINGS_STEP,
    SEEN_ALONE_DB,
    SEEN_AROUND,
    SEEN_BEFORE_S,
    SEEN_BESIDE_HZ,
    SEEN_DB,
    SEEN_FLOOR,
    SEEN_FRAMES,
    SEEN_OVER_DB,
    SEEN_QUANTILE,
    SEEN_TO_MEAN,
    SHORT_ALONE,
    SHORT_BEHIND_DB,
    SHORT_CLEAR,
    SHORT_HZ,
    SHORT_OCTAVES,
    SHORT_TIMES,
    SLOW_LEAST,
    SLOW_QUANTILE,
    SLOW_REACH,
    SLOW_TIMES,
    STAYS_FROM_HZ,
    STAYS_IN_REST,
    STROKE_REACH,
    SUDDEN_FRAMES,
    SUDDEN_QUANTILE,
    SUDDEN_REACH,
    SUDDEN_TIMES,
    SUDDEN_WIDE,
    SUNG_TIMES,
    SURGE_FADE,
    SURGE_LEAST,
    SURGE_LEAST_S,
    SURGE_MOST,
    SURGE_NEAR_S,
    SURGE_QUANTILE,
    SURGE_S,
    SURGE_TIMES,
    SURGE_TO_HZ,
    THROUGH_FALLS_DB,
    THROUGH_LASTS,
    THROUGH_NEAR_HZ,
    THROUGH_NOTE,
    THROUGH_OVER,
    THROUGH_OWN,
    THROUGH_OWN_SHARE,
    THROUGH_QUANTILE,
    THROUGH_REST,
    THROUGH_RESTS,
    THROUGH_S,
    THROUGH_STANDS_DB,
    THROUGH_UNDER,
    TONE_HZ,
    TONES_BESIDE_HZ,
    TONES_FRAMES,
    TONES_FROM,
    TONES_FROM_BIN,
    TONES_IN,
    TONES_ROUNDS,
    TONES_STAND_OUT,
    TURNS_HZ,
    UNDER_THE_NOTE,
    UNSUNG_TO_DB,
    VOICE_TONES_IN,
    WHINE_HZ,
    WHINE_LEAST,
    WHINE_NEAR_DB,
    WHINE_NEAR_HZ,
    WHINE_NOW_DB,
    WHINE_TIMES,
    Look,
    around_hums,
    between,
    held_to,
    left_least,
    logged,
    most_in_rests,
    rings_out,
)

if TYPE_CHECKING:
    from collections.abc import Callable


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


def fade_logs(
    values: torch.Tensor, bounds: tuple[float, float], least: float = 1e-09
) -> torch.Tensor:
    return fade(logged(values, least), math.log(bounds[0]), math.log(bounds[1]))


def spectra(
    wave: torch.Tensor, first: int, last: int, size: int, hop: int
) -> torch.Tensor:
    return card.spectra(wave, first, last, size, hop, window_of(size))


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


@lru_cache(None)
def spans_of(
    begins: float, step: float, count: int, octave: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    hertz = begins + np.arange(count) * step
    half = np.maximum(hertz * (2 ** (octave / 2) - 1), max(EVEN_HZ, step))
    first = np.clip(
        np.floor(np.round((hertz - half - begins) / step, 9)).astype(int), 0, None
    )
    last = np.clip(
        np.ceil(np.round((hertz + half - begins) / step, 9)).astype(int) + 1,
        None,
        count,
    )
    return (tensor(first), tensor(last), tensor((last - first).astype(np.float64)))


def even(values: torch.Tensor, hertz: np.ndarray, octave: float) -> torch.Tensor:
    first, last, count = spans_of(
        float(hertz[0]), float(hertz[1] - hertz[0]), len(hertz), octave
    )
    summed = padded(values.to(torch.float64).cumsum(1), 1, 0, 1, "zero")
    return ((summed[:, last] - summed[:, first]) / count).to(torch.float32)


def between_places(
    at: np.ndarray, places: np.ndarray
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    right = np.clip(np.searchsorted(places, at, "right"), 1, len(places) - 1)
    share = np.clip(
        (at - places[right - 1]) / (places[right] - places[right - 1]), 0, 1
    )
    return (tensor(right - 1), tensor(right), tensor(share.astype(np.float32)))


def rows_at(at: np.ndarray, places: np.ndarray, rows: torch.Tensor) -> torch.Tensor:
    left, right, share = between_places(at, places)
    return rows[..., left] + share * (rows[..., right] - rows[..., left])


def over_time(values: np.ndarray, kind: type = np.float32) -> torch.Tensor:
    return tensor(np.asarray(values).astype(kind))[:, None]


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


@card.carries("ratio")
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
    sung, faint, wide = (boxed(level, 3, 1) > SUNG_TIMES, share < 1, RINGS_MOVES // 2)

    def goes(
        sung: torch.Tensor, faint: torch.Tensor, since: torch.Tensor
    ) -> torch.Tensor:
        return torch.maximum(
            sung, faint * max_pool1d(since[:, None], 2 * wide + 1, 1, wide)[:, 0]
        )

    since = card.walked(
        (sung.to(torch.float32)[None], faint.to(torch.float32)[None]),
        level.new_zeros((1, level.shape[1])),
        goes,
    )[0]
    share = torch.where(since > 0, share, 1)
    at = np.minimum(np.arange(len(ratio)) / step, len(share) - 1)
    first = np.minimum(at.astype(int), len(share) - 1)
    after, part = (tensor(np.minimum(first + 1, len(share) - 1)), over_time(at - first))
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
        min=1e-09
    )
    sudden = (jumps.clamp(min=1e-09) / SUDDEN_TIMES).log2().clamp(0, 1)
    return (SUDDEN_TIMES / 2 * usual.clamp(min=1) / bands.clamp(min=1e-09)).clamp(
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
    beside = card.median(
        torch.stack([wide[:, last + int(place) + bins] for place in places])
    )
    ratio, floor = (ratio[:, bins], floor[:, bins])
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


@card.carries("power", "floor", "rest", "bands", "real_hz", "hums")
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
    ratio, rest = (power / floor, rest.reshape(-1, 1))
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
    floor_near, floor_patch = (
        even(floor, hertz, NEAR_OCTAVE),
        even(floor, hertz, PATCH_OCTAVE),
    )
    level = boxed(even(between, hertz, NEAR_OCTAVE), look.near_frames, 0) / floor_near
    patch = (
        boxed(even(between, hertz, PATCH_OCTAVE), look.patch_frames, 0) / floor_patch
    )
    del between
    now, calm = (
        rows_at(hertz, BANDS_HZ, bands),
        rows_at(hertz, BANDS_HZ, stands_in_time(bands)) if look.hop == HOP else 1,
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
        under * (1 / held.clamp(min=1e-09)).clamp(1, RAISED_AT_MOST).sqrt(), least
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
    under = under * held_to(PATCH_AT_MOST, taken, 1e-09)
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


@card.carries("power", "floor")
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
    share, floors = ((at - left).to(torch.float32), floors[tensor(row)])
    lower, upper = (floors.gather(1, left), floors.gather(1, left + 1))
    return (lower + share * (upper - lower)) * speed.to(torch.float32)


def sung_at(sure: np.ndarray, length: int, rate: int) -> torch.Tensor:
    near, wide = (
        max(1, round(seconds * rate / straight.HOP))
        for seconds in (SUNG_NEAR_S + SUNG_FADE_S / 2, SUNG_FADE_S / 2)
    )
    reached = np.convolve(sure, np.ones(2 * near + 1), "same") > 0.5
    return card.interp(
        card.along(length),
        card.along(len(sure), straight.HOP),
        boxed(over_time(reached), 2 * wide + 1, 0)[:, 0],
    )[:, None].to(torch.float32)


@card.carries("audio", "floors", "way")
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
    out, weight = (
        torch.zeros(
            (len(audio) + 2 * size, channels), dtype=torch.float32, device=audio.device
        ),
        torch.zeros(
            (len(audio) + 2 * size, 1), dtype=torch.float32, device=audio.device
        ),
    )
    place, speed = (np.arange(count) * hop / rate, None)
    if way is not None:
        sung_at = array(card.interp(card.along(count, hop), way, card.along(len(way))))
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
    part, hums_by_voice = (
        tensor(part[bins].astype(np.float32)),
        any(line.under_voice for line in named),
    )
    chunk = max(PAD, CHUNK * HOP * (FINE + HOP) // (hop * (size + hop))) * PIECES
    for first in range(0, count, chunk):
        last = min(first + chunk, count)
        if wanted is not None and (
            not wanted[
                max(0, round(place[first] * rate) - size) : round(
                    place[last - 1] * rate
                )
                + size
            ].any()
        ):
            continue
        begin, end = (max(0, first - PAD), min(count, last + PAD))
        found = spectra(audio, begin, end, size, hop)
        power = card.energy(found) * scale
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
        card.laid(out, card.back(cut, size, shape), first, hop)
        card.laid(weight, shape.square().expand(last - first, 1, size), first, hop)
    return (out / weight.clamp(min=1e-06))[size : size + len(audio)]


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
            card.energy(card.spectra(audio, first, last, JOIN, JOIN_HOP, shape)) * scale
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
        boxed(card.highest_near(jumps.clamp(0, 1), SUDDEN_WIDE, 0, "edge"), 3, 0)
    )[:, 0]


def lowest_note(audio: torch.Tensor, rate: int) -> float:
    pitch, sure = array(straight_sung(audio.mean(1), rate))
    return (
        float(np.quantile(pitch[sure], LOWEST_SUNG))
        if sure.mean() > SUNG_AT_LEAST
        else 0.0
    )


@card.carries("power", "floor", "rest", "hums")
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
    held = boxed(held_to(most, level, 1e-09), 3, 0)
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
        card.root_hann(JOIN),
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
    picked, energy = (tensor(pick), float(shape.square().sum()))
    scale = 2 / (noise_floor.SIZE * energy * channels)
    hums = (
        around_hums(tensor(hertz.astype(np.float32)), named)
        if any(line.under_voice for line in named)
        else None
    )
    for first in range(0, count, CHUNK * PIECES):
        last = min(first + CHUNK * PIECES, count)
        begin, end = (max(0, first - PAD), min(count, last + PAD))
        found = [
            card.spectra(taken, begin, end, JOIN, JOIN_HOP, shape) for taken in takens
        ]
        floor = floors_along(
            floors, hertz, rate, np.arange(begin, end) * JOIN_HOP / rate
        ).clamp(min=noise_floor.TINY)
        usual, scores = (even(floor, hertz, PATCH_OCTAVE)[:, picked], [])
        for one, behind in zip(found, behind_db, strict=False):
            over = decibels(
                boxed(
                    even(card.energy(one) * scale, hertz, PATCH_OCTAVE)[:, picked],
                    JOIN_FRAMES,
                    0,
                )
                / usual,
                0.0001,
            )
            scores.append(
                torch.where(over < 1, over, 1 - OVER_IS_WORSE * (over - 1))
                - behind[begin:end]
            )
        scores = torch.stack(scores)
        weights = (JOIN_SHARPER * (scores - scores.amax(0))).exp()
        weights = boxed(weights / weights.sum(0), 3, 1)
        cut = sum(
            (
                one * rows_at(hertz, hertz[pick], weight)[:, None]
                for one, weight in zip(found, weights, strict=False)
            )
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
                    card.energy(cut) * scale, floor, calm, hertz, rate, hums, lowest_hz
                )[:, None]
            )
        card.laid(
            out,
            card.back(cut[first - begin : last - begin], JOIN, shape),
            first,
            JOIN_HOP,
        )
    return out[JOIN : JOIN + len(takens[0])] * (JOIN_HOP / energy)


@card.carries("audio", "floors", "found")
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

    low, high = (1 - rises(LOW, CHANGE_HZ), rises(FINE, CHANGE_HZ))
    if found is None:
        fine = plain(LOW, low) + plain(FINE, high)
        return {FINE: fine, SHORT: plain(SHORT, np.ones(SHORT // 2 + 1))}
    even_pitch, way, sure = found
    sung, top = (
        sung_at(array(sure), len(audio), rate),
        plain(FINE, rises(FINE, TONES_TO_HZ)),
    )
    here, away = (array(sung[:, 0] > 0), array(sung[:, 0] < 1))
    fine = plain(LOW, low, way, None, even_pitch, here) + plain(
        FINE, high, way, TONES_TO_HZ, even_pitch, here
    )
    long = plain(LONG, np.ones(LONG // 2 + 1), way, TONES_TO_HZ, even_pitch, here)
    fine = sung * straight_as_sung(fine, way) + (1 - sung) * (
        plain(LOW, low, wanted=away) + plain(FINE, high, to_hz=TONES_TO_HZ, wanted=away)
    )
    long = sung * straight_as_sung(long, way) + (1 - sung) * plain(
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


def smooth_in_time(values: np.ndarray, count: int) -> np.ndarray:
    return array(boxed(over_time(values), count, 0))[:, 0]


def over_the_floor(
    power: torch.Tensor, floors: torch.Tensor, second: np.ndarray, rate: int
) -> np.ndarray:
    edges, second = (
        np.round(REST_EDGES_HZ * noise_floor.SIZE / rate).astype(int),
        tensor(second),
    )
    narrow = [
        (low, min(high, noise_floor.BINS))
        for low, high in itertools.pairwise(edges)
        if low < noise_floor.BINS
    ]
    wide = [
        tuple(
            min(round(hertz * noise_floor.SIZE / rate), noise_floor.BINS)
            for hertz in band
        )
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


@card.carries("power", "floors", "audio")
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
        + 0.001
    )
    over = over_the_floor(power * steady[tensor(second)], floors * steady, second, rate)
    rest = np.interp(
        np.arange(len(audio) // HOP + 1) * HOP / noise_floor.HOP,
        np.arange(len(power)),
        at_rest(over),
    )
    return (
        rest,
        round(
            float((known[second] & (over < SHUT_TIMES)).sum() * noise_floor.HOP / rate),
            1,
        ),
    )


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
    run, at = (run.ravel(), np.arange(len(level)) * seconds)
    at = at - (np.bincount(run, at) / counts)[run]
    reach, free = (
        np.bincount(of_node, np.square(at), nodes),
        np.bincount(of_node, minlength=nodes)
        - np.bincount(of_node[np.unique(run, return_index=True)[1]], minlength=nodes)
        - 1,
    )
    told = (free >= FALLS_LEAST_BLOCKS) & (reach > 0)
    values, node, at = (
        10 * level.clamp(min=noise_floor.TINY).to(torch.float64).log10(),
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
        * fade(-slope / unsure.clamp(min=1e-09), *FALLS_SURELY)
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
    return card.median(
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
    of_node, inside = (
        np.repeat(np.arange(len(kept)), counts),
        np.concatenate([np.arange(count) for count in counts]),
    )
    together = np.concatenate([blocks[at] for at in kept])
    level, mean = (levels_in(power, together), means[tensor(np.array(kept))])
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
        / calm.clamp(min=noise_floor.TINY)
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
        torch.minimum(calm * usual, DIES_OVER_SIDES * sides)
        / mean.clamp(min=noise_floor.TINY)
    ).clamp(max=1) ** dies
    fall = falls_in_rests(
        level,
        of_node,
        together[:, 0],
        DIES_FRAMES * noise_floor.HOP / noise_floor.SIZE / hertz[1],
        len(kept),
    )
    fall = (
        torch.maximum(fall, falls)
        if isinstance(falls, torch.Tensor)
        else fall.clamp(min=falls)
    )
    without = (
        without
        * (
            DIES_OVER_SIDES * sides / (mean * without).clamp(min=noise_floor.TINY)
        ).clamp(max=1)
        ** fall
    )
    made = means.clone()
    made[tensor(np.array(kept))] = mean * without ** (
        fade(hertz, *DIES_HZ[0]) * (1 - fade(hertz, *DIES_HZ[1]))
    )
    return made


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


def noise_here(
    power: torch.Tensor, floors: torch.Tensor, known: np.ndarray, rate: int
) -> tuple[torch.Tensor, np.ndarray]:
    step, made, told = (rate / noise_floor.HOP, floors * MIDDLE_TO_MEAN, known.copy())
    edges = np.round(np.r_[60, REST_EDGES_HZ] * noise_floor.SIZE / rate).astype(int)

    def in_ranges(rows):
        return torch.stack(
            [rows[..., low:high].mean(-1) for low, high in itertools.pairwise(edges)],
            -1,
        )

    level, before = (
        10 * np.log10(array(boxed(in_ranges(power), 3, 0)) + 1e-20),
        array(in_ranges(made)),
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
        if known[node] and (
            not 0
            < np.mean(
                10 * np.log10(array(in_ranges(mean)) / np.maximum(before[node], 1e-20))
            )
            < HERE_HIGHEST_DB
        ):
            continue
        made[node], told[node] = (mean, True)
    return (made.clamp(min=noise_floor.TINY), told)


@card.carries("power", "floors")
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
        < 0.001
    )
    for _ in range(REST_ROUNDS):
        rest = (
            at_rest(over_the_floor(power, found, second, rate)) * known[second] * heard
        )
        found = torch.minimum(
            mean_of_rests(power, found, rest, rate).clamp(min=noise_floor.TINY),
            first * MOST_OVER_FLOOR,
        )
    return (found, known)


def quiet_levels(audio: torch.Tensor, rate: int) -> np.ndarray:
    size, hop = (round(QUIET_S * rate), round(QUIET_S * rate / 4))
    shape, hertz, count = (
        np.hanning(size),
        np.arange(size // 2 + 1) * rate / size,
        max(0, (len(audio) - size) // hop + 1),
    )
    if not count:
        return np.zeros((0, len(QUIET_HZ)))
    edges, scale = (
        [np.searchsorted(hertz, band) for band in QUIET_HZ],
        2 / (noise_floor.SIZE * np.square(shape).sum()) / audio.shape[1],
    )
    frames, rows, shape = (
        audio.unfold(0, size, hop),
        [],
        tensor(shape.astype(np.float32)),
    )
    for first in range(0, count, CHUNK * 8):
        power = (
            card.energy(
                torch.fft.rfft(frames[first : first + CHUNK * 8] * shape, dim=2)
            )
            * scale
        )
        rows.append(torch.stack([power[:, low:high].mean(1) for low, high in edges], 1))
    return 10 * np.log10(array(torch.cat(rows)).astype(np.float64) + 1e-20)


@card.carries("audio", "floors")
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
    power, higher = (nf_power_of(audio), fade(hertz, *GAP_TELLS_HZ))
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
        1e-06,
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
        some, weights = (
            goes_on_at[inside][tensor(seen)],
            lambda values: tensor(np.asarray(values, np.float32)),
        )
        lines[node] = fade(weights(near / near.sum()) @ some, *DRIFTS_SHARE) * fade(
            weights(long[here]) @ some, *DRIFTS_LEAST_S
        )
        close = (
            near * np.exp(-((away[here] / ROOM_AROUND_S[1]) ** 2) / 2)
            + 1e-09 * near
            + 1e-30
        )
        over[node] = (
            (weights(close / close.sum()) @ logs[inside][tensor(seen)]).exp()
            / floors[node]
        ).clamp(min=1)
    most = card.highest_near(
        card.highest_near(over * (lines > 0), DRIFTS_REFUSE, 0), DRIFTS_BESIDE, 1
    )
    return floors * (lines * (decibels(most, 1) < DRIFTS_MOST_DB) * over.log()).exp()


@card.carries("audio", "floors")
def lines_that_drift(
    audio: torch.Tensor, floors: torch.Tensor, known: np.ndarray, rate: int
) -> torch.Tensor:
    power, hertz = (
        nf_power_of(audio),
        np.arange(noise_floor.BINS) * rate / noise_floor.SIZE,
    )
    calm = over_in_ranges(audio, power, floors, known, rate)[2]
    lower, higher = (
        drifting(power, floors, parts, hertz, rate)
        for parts in (noise_floor.runs_of(calm), pieces_of(calm, rate))
    )
    return torch.where(tensor(hertz < WHINE_HZ[0]), lower, higher)


@card.carries("audio", "floors")
def room_grown_louder(
    audio: torch.Tensor, floors: torch.Tensor, known: np.ndarray, rate: int
) -> torch.Tensor:
    power, hertz = (
        nf_power_of(audio),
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
                    np.r_[10 * np.log10(lows[first:last].mean()), here], 0, ROOM_MOST_DB
                ),
            )
        )
    louder_by, middles = (
        np.zeros((len(floors), noise_floor.BINS)),
        np.log([np.sqrt(low * high) for low, high in (ROOM_LOW_HZ, *ROOM_HZ)]),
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
            if sum((last - first for first, last, _ in side)) >= ROOM_SIDE_S:
                lowest = np.maximum(lowest, np.min([over for *_, over in side], axis=0))
        if np.median(lowest[1:]) < ROOM_FROM_DB:
            continue
        louder = (lowest + ROOM_SURE_DB) * np.exp(
            -((min((away for away, _ in near)) / ROOM_AROUND_S[1]) ** 2)
        )
        louder_by[node] = np.interp(np.log(np.maximum(hertz, 1)), middles, louder)
    return floors * tensor((10 ** (louder_by / 10)).astype(np.float32))


def mirrored(wave: torch.Tensor, edge: int) -> torch.Tensor:
    return padded(wave, edge, edge, 0, "reflect")


def floor_rows(floors: torch.Tensor, hertz: np.ndarray, rate: int) -> torch.Tensor:
    return rows_at(
        hertz, np.arange(noise_floor.BINS) * rate / noise_floor.SIZE, floors
    ).clamp(min=noise_floor.TINY)


def turned_down(
    taken: torch.Tensor,
    audio: torch.Tensor,
    floors: torch.Tensor,
    rate: int,
    size: int,
    how: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
) -> torch.Tensor:
    edge, length = (min(size, len(audio) - 1), len(audio))
    audio, taken = (mirrored(audio, edge), mirrored(taken, edge))
    hop, hertz, shape, count = (
        size // 8,
        np.arange(size // 2 + 1) * rate / size,
        card.root_hann(size),
        len(audio) // (size // 8) + 1,
    )
    energy, rows = (float(shape.square().sum()), floor_rows(floors, hertz, rate))
    scale, out = (
        2 / (noise_floor.SIZE * energy * audio.shape[1]),
        torch.zeros((len(audio) + 2 * size, audio.shape[1]), device=audio.device),
    )
    for first in range(0, count, HOLDS_CHUNK * PIECES):
        last = min(first + HOLDS_CHUNK * PIECES, count)
        heard, cut = (
            card.spectra(wave, first, last, size, hop, shape) for wave in (audio, taken)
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
        over, stands = (card.energy(one) * scale / floor for one in (heard, cut))
        card.laid(
            out,
            card.back(cut * how(boxed(over, 3, 1), stands)[:, None], size, shape),
            first,
            hop,
        )
    return out[size + edge : size + edge + length] * (hop / energy)


@card.carries("taken", "audio", "floors")
def held_in_longer_windows(
    taken: torch.Tensor, audio: torch.Tensor, floors: torch.Tensor, rate: int
) -> torch.Tensor:

    def at_the_floor(over: torch.Tensor, stands: torch.Tensor) -> torch.Tensor:
        return 1 - fade_logs(over, HOLDS_FROM) * (1 - held_to(1, stands, 1e-09))

    for size in HOLDS_IN:
        taken = turned_down(taken, audio, floors, rate, size, at_the_floor)
    return taken


@card.carries("taken", "audio", "floors")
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
                over / middle_beside(over, reach).clamp(min=1e-09), TONES_STAND_OUT
            )
            heavy = tone + 1e-06

            def usual(values):
                return boxed(values * heavy, TONES_FRAMES, 1) / boxed(
                    heavy, TONES_FRAMES, 1
                )

            most = usual(middle_beside(stands, reach) / math.log(2)).clamp(max=1)
            return 1 - tone * (1 - held_to(most, usual(stands), 1e-09))

        taken = turned_down(taken, audio, floors, rate, size, as_beside)
    return taken


@card.carries("taken", "audio")
def sounding(taken: torch.Tensor, audio: torch.Tensor, rate: int) -> torch.Tensor:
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
            power(audio - taken).clamp(min=noise_floor.TINY * 1e-06)
            / power(audio).clamp(min=noise_floor.TINY)
        ).log10(),
        *SOUNDING_DB,
    )
    return card.interp(
        card.along(len(audio)),
        (card.along(len(share)) + 0.5) * block,
        boxed(share[:, None], 3, 0)[:, 0],
    ).to(torch.float32)


@card.carries("taken", "audio")
def never_louder(taken: torch.Tensor, audio: torch.Tensor, rate: int) -> torch.Tensor:
    given, sounds = (taken, sounding(taken, audio, rate)[:, None])

    def mean(values):
        return boxed(boxed(values, LOUDER_CELLS[0], 1), LOUDER_CELLS[1], 0)

    for size in [
        size * max(1, round(rate / 48000)) for size in LOUDER_IN * LOUDER_ROUNDS
    ]:
        edge = min(size, len(audio) - 1)
        whole_sound, whole_cut = (mirrored(audio, edge), mirrored(taken, edge))
        hop, shape, count = (
            size // 8,
            card.root_hann(size),
            len(whole_sound) // (size // 8) + 1,
        )
        out, energy = (
            torch.zeros(
                (len(whole_sound) + 2 * size, audio.shape[1]), device=audio.device
            ),
            float(shape.square().sum()),
        )
        for first in range(0, count, HOLDS_CHUNK * PIECES):
            last, near = (min(first + HOLDS_CHUNK * PIECES, count), LOUDER_CELLS[1])
            begin = max(0, first - near)
            heard, cut = (
                card.spectra(wave, begin, min(count, last + near), size, hop, shape)
                for wave in (whole_sound, whole_cut)
            )
            whole, noise, clean = (
                mean(card.energy(one)).clamp(min=noise_floor.TINY * 1e-06)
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
            card.laid(out, card.back(made, size, shape), first, hop)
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
    forth, back = card.walked(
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


@card.carries("taken", "sounds")
def without_clicks(
    taken: torch.Tensor, rate: int, sounds: torch.Tensor | float = 1.0
) -> torch.Tensor:
    given = taken
    for nominal_size, from_hz, to_hz, wide, strong in CLICK_IN:
        size = nominal_size * max(1, round(rate / 48000))
        edge, length = (min(size, len(taken) - 1), len(taken))
        whole = mirrored(taken, edge)
        hop, hertz, shape, count, near = (
            size // 4,
            np.arange(size // 2 + 1) * rate / size,
            card.root_hann(size),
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
            last, begin = (
                min(first + HOLDS_CHUNK * PIECES * 4, count),
                max(0, first - near),
            )
            parts = card.spectra(
                whole, begin, min(count, last + near), size, hop, shape
            )
            level = even(card.energy(parts), hertz, CLICK_OCTAVE).clamp(
                min=noise_floor.TINY
            )
            times = level / beside_in_time(level, CLICK_AWAY).clamp(
                min=noise_floor.TINY
            )
            click = fade(
                (times > CLICK_TIMES[1]).to(torch.float32) @ octaves, *wide
            ) * fade((times * (octaves > 0)).amax(1), *strong)
            click = card.highest_near(click[:, None], CLICK_FRAMES // 2, 0)
            keeps = 1 - click * here * fade(times, *CLICK_TIMES) * (
                1 - 1 / times.clamp(min=1).sqrt()
            )
            card.laid(
                out,
                card.back(
                    (parts * keeps[:, None])[first - begin : last - begin], size, shape
                ),
                first,
                hop,
            )
        taken = out[size + edge : size + edge + length] * (hop / energy)
    return given + sounds * (taken - given)


def beside_of(values: torch.Tensor, hertz: np.ndarray) -> torch.Tensor:
    reach = max(5, round(SEEN_BESIDE_HZ / hertz[1]))
    return nth_lowest(
        padded(values, reach, reach, 1, "reflect"),
        2 * reach + 1,
        int(SEEN_QUANTILE * 2 * reach),
        1,
    )


def wider(values: torch.Tensor, bins: int = HUM_BINS) -> torch.Tensor:
    return card.highest_near(values, bins // 2, 1)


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
    stands, loud = (level - decibels(beside, SEEN_FLOOR), fade(level, *SEEN_OVER_DB))
    goes, alone = (
        goes_on(fade(stands, *SEEN_DB) * loud, sounds, begun),
        fade(stands - SEEN_ALONE_DB, *SEEN_DB) * loud,
    )
    made = []
    for raw in (torch.maximum(goes, alone * (1 - calm)), torch.maximum(goes, alone)):
        seen = raw
        for reach, axis in zip(SEEN_AROUND, (0, 1), strict=False):
            seen = card.highest_near(seen, reach, axis)
        made.append(seen)
    return (made[0], made[1], goes)


def lowest_partial(audio: torch.Tensor, rate: int) -> np.ndarray:
    pitch, sure = array(straight_sung(audio.mean(1), rate))
    near = round((SUNG_NEAR_S + SUNG_FADE_S / 2) * rate / straight.HOP)
    return np.lib.stride_tricks.sliding_window_view(
        np.pad(np.where(sure, pitch, np.inf), near, constant_values=np.inf),
        2 * near + 1,
    ).min(1)


def octaves_at(
    audio: torch.Tensor, floors: torch.Tensor, rate: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    power, hertz = (
        nf_power_of(audio),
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
        np.log2(np.maximum(over, 1e-09) / np.where(usual > 0, usual, np.inf)), 0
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
    power = nf_power_of(audio)[:, : len(lows)]
    at, wide = (
        np.arange(len(power)) * noise_floor.HOP / rate,
        2 * round(SURGE_S * rate / noise_floor.HOP / 2) + 1,
    )
    second = tensor(np.minimum(at.astype(int), len(floors) - 1))
    floor = floors[:, : len(lows)].clamp(min=noise_floor.TINY)
    over = (
        boxed(even(power, lows, EVENLY_WIDE), wide, 0)
        / even(floor, lows, EVENLY_WIDE)[second]
    )
    noisy = array(power.sum(1) > SURGE_LEAST * floor.sum(1)[second])
    calm, made = (
        smooth_in_time(
            np.interp(at * rate / HOP, np.arange(len(rest)), rest) * noisy, wide
        )
        > 0.95,
        torch.zeros((len(floors), len(lows)), device=audio.device),
    )
    known: dict[tuple[int, int, int], torch.Tensor] = {}
    for one in range(len(floors)):
        near = np.flatnonzero(calm & (np.abs(at - one - 0.5) < SURGE_NEAR_S))
        if len(near) * noise_floor.HOP / rate > SURGE_LEAST_S:
            key = (int(near[0]), int(near[-1]), len(near))
            if key not in known:
                known[key] = card.quantile(over[tensor(near)], SURGE_QUANTILE)
            made[one] = known[key]
    return made


@card.carries("taken", "audio", "floors")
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
) -> torch.Tensor:
    quiet = without_notes(rest, lowest, rate)
    below, surges = (
        None,
        (
            surges_in_rests(audio, floors, quiet, rate)
            if sings
            else torch.zeros((len(floors), 2), device=audio.device)
        ),
    )
    bodies = bodies_at(audio, floors, quiet, rate) if sings else np.zeros(2)
    for nominal_size, from_hz, to_hz, frames in EVENLY_IN:
        size = nominal_size * max(1, round(rate / 48000))
        edge, length = (min(size, len(audio) - 1), len(audio))
        whole_sound, whole_cut = (mirrored(wave, edge) for wave in (audio, taken))
        hop, hertz, shape, count = (
            size // 8,
            np.arange(size // 2 + 1) * rate / size,
            card.root_hann(size),
            len(whole_sound) // (size // 8) + 1,
        )
        energy, real_hz = (
            float(shape.square().sum()),
            tensor(hertz.astype(np.float32)),
        )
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
        lows, turns = (
            1 - fade(hertz, *EVENLY_LOWS_HZ),
            fade(hertz, *TURNS_HZ[:2]) * fade(rate / 2 - hertz, 0, TURNS_HZ[2]),
        )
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
        hum_rows, beside_rows = (
            lines_of_the_noise(rows, hertz),
            beside_of(rows, hertz),
        )
        heavy_rows, wide_rows = (
            even(rows, hertz, EVENLY_OCTAVE),
            boxed(rows, HUM_BINS, 1),
        )
        for first in range(0, count, HOLDS_CHUNK * PIECES):
            last = min(first + HOLDS_CHUNK * PIECES, count)
            begin, end = (max(0, first - before), min(count, last + before))
            heard, cut = (
                card.spectra(wave, begin, end, size, hop, shape)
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
            pitched, second = (
                partial.isfinite(),
                tensor(second_of(at, rate, len(floors))),
            )
            power, floor = (card.energy(heard) * scale, rows[second])
            heavy = boxed(even(power, hertz, EVENLY_OCTAVE), 3, 0) / heavy_rows[second]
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
            swells_db, tone = (decibels(swells), real_hz / partial)
            over_note, passes = (
                fade(tone, *UNDER_THE_NOTE),
                fade(swells_db, *PASSED_BY_DB),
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
            clear = (1 - found) * (1 - hum) + 0.001
            parts = [
                (
                    even(power * clear, hertz, octave),
                    even(floor * clear, hertz, octave),
                    wide,
                )
                for octave, wide in ((EVENLY_OCTAVE, frames), (EVENLY_WIDE, 3 * frames))
            ]
            del tone, sung, swells_db, clear, sounds
            moment = (parts[1][0] / parts[1][1]).clamp(max=OVER_AT_MOST)
            sides = beside_in_time(moment).clamp(min=1e-09)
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
            shorter = (
                boxed(
                    parts[1][0] * (1 - knock) + calmer * parts[1][1] * knock, frames, 0
                )
                / boxed(parts[1][1], frames, 0)
            ).clamp(max=OVER_AT_MOST)
            del parts, knock, calmer
            quick, hour = (
                boxed(moment, 3, 0),
                tensor(np.minimum((at / rate).astype(int), len(floors) - 1)),
            )
            usual, surge = (roomy[hour], surging[hour])
            clear_of_room = quick / usual.clamp(min=1)
            far = far + (shorter - far) * inside_body * torch.maximum(
                fade(hertz, *BODY_HZ), fade(clear_of_room, *LOWS_IN_BODY)
            )
            del shorter
            least_of = torch.minimum(over, far)
            over = far + (over - far) * fade(least_of, *EVENLY_NEAR)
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
            over = over + (torch.maximum(over, quick) - over) * short
            del short, least_of
            usual, among = (usual[:, inside_here], over[:, inside_here])
            loudest = card.quantile(among, CLEAR_QUANTILE, 1)[:, None]
            stands_clear = card.quantile(among / usual.clamp(min=1), CLEAR_QUANTILE, 1)[
                :, None
            ]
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
            over = (over - 1 - unsure).clamp(min=0)
            sound = over / (1 + over)
            unsung = boxed((~pitched).to(torch.float32), 5, 0)
            soft = (
                soft
                + (1 - fade(decibels(over + 1), *UNSUNG_TO_DB) - soft) * unsung * turns
            )
            weigh = soft + 0.001
            del over, unsure
            heavy = even(weigh, hertz, EVENLY_SHARE_OCTAVE)
            for _ in range(2):
                sound = even(sound * weigh, hertz, EVENLY_SHARE_OCTAVE) / heavy
            sound = boxed(sound, 3, 0).clamp(0, 1)
            share = torch.complex(
                1 - sound, -turns * unsung * (1 - found) * (sound * (1 - sound)).sqrt()
            )
            share = 1 - (1 - share) * (
                1
                - whining
                * (1 - held_to(beside_line / SEEN_TO_MEAN, line, noise_floor.TINY))
            )
            held_low = torch.where(
                pitched, held_to(HUM_UNDER_NOTE_TIMES, swells, 1e-09), 1
            )
            share = share * (1 - goes) + goes * (held_low + (1 - held_low) * alone)
            whole = (here * told * (1 - seen) * torch.maximum(soft, goes))[:, None]
            inside = slice(first - begin, last - begin)
            made = (1 - whole[inside]) * cut[inside] + whole[inside] * share[inside][
                :, None
            ] * heard[inside]
            card.laid(out, card.back(made, size, shape), first, hop)
        taken, below = (
            out[size + edge : size + edge + length] * (hop / energy),
            np.concatenate(sounded, 1),
        )
    return taken


def moments_at(
    audio: torch.Tensor, floors: torch.Tensor, rate: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    size = 4 * SHORT * max(1, round(rate / 48000))
    hop, hertz, shape = (
        size // 4,
        np.arange(size // 2 + 1) * rate / size,
        card.root_hann(size),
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
    at, over, noisy = (np.arange(count) * hop, [], [])
    for first in range(0, count, CHUNK * PIECES):
        last = min(first + CHUNK * PIECES, count)
        power, floor = (
            card.energy(card.spectra(audio, first, last, size, hop, shape)) * scale,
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


def calm_moments(at: np.ndarray, noisy: np.ndarray, rest: np.ndarray) -> np.ndarray:
    return (
        smooth_in_time(
            (np.interp(at / HOP, np.arange(len(rest)), rest) > 0.95) & noisy, 9
        )
        > 0.99
    )


@card.carries("wave", "audio", "floors")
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
    hertz, out, told = (np.arange(bins) * rate / length, wave.clone(), array(floors))
    places, moments = (card.along(len(wave)), tensor(at.astype(np.float64)))

    def along(door):
        return card.interp(places, moments, boxed(over_time(door), 3, 0)[:, 0]).to(
            torch.float32
        )[:, None]

    passes, second = (along(stroke), np.minimum(at // rate, len(floors) - 1))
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
        level /= max(np.median(level[calm]), 1e-09) if calm.any() else 1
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


@card.carries("taken", "audio", "floors")
def only_the_room(
    taken: torch.Tensor,
    audio: torch.Tensor,
    floors: torch.Tensor,
    rest: np.ndarray,
    lowest: np.ndarray,
    rate: int,
) -> torch.Tensor:
    size, exact = (4 * SHORT * max(1, round(rate / 48000)), audio.to(torch.float64))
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
    count, calm = (len(at), calm_moments(at, noisy, rest))
    limits = most_in_rests(
        over, calm, at, len(floors), rate, 1 + ONLY_ROOM_SURE / np.sqrt(2 * bins)
    )[np.minimum(at // rate, len(floors) - 1)]
    stands = np.where(limits > 0, over / np.maximum(limits, 1e-09), np.inf)
    near = round((SUNG_NEAR_S + SUNG_FADE_S / 2) * rate / straight.HOP)
    sung = np.lib.stride_tricks.sliding_window_view(
        np.pad(np.isfinite(lowest), near, mode="edge"), 2 * near + 1
    ).all(1)[np.minimum(np.round(at / straight.HOP).astype(int), len(lowest) - 1)]
    clear = faded(stands, 1, ONLY_ROOM_FADE)
    kept, reach = (
        np.where(sung, 1, clear[:, 2:].max(1)),
        round(ONLY_ROOM_BETWEEN_S * rate / hop),
    )
    rises = (
        over[:, :3]
        / np.maximum(array(beside_in_time(tensor(over[:, :3]), CLICK_AWAY)), 1e-09)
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
    upper, left = (
        fade(hertz, *ONLY_ROOM_LOWS_HZ),
        mirrored(
            lows_by_themselves(
                exact - taken, audio, floors, calm, stroke, pitch, hop, rate
            ),
            size,
        ),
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
        card.laid(
            out,
            card.back(
                card.spectra(left, first, last, size, hop, shape) * gain[:, None],
                size,
                shape,
            ),
            first,
            hop,
        )
    return (exact - out[2 * size : 2 * size + len(audio)] * (hop / energy)).to(
        torch.float32
    )


@card.carries("floors")
def whine_of(
    floors: torch.Tensor, rate: int, named: tuple[standing_lines.Line, ...] = ()
) -> float:
    hertz = np.arange(noise_floor.BINS) * rate / noise_floor.SIZE
    stands = array(lines_of_the_noise(floors, hertz).amax(0)) > 0.5
    middles = np.array(
        [hertz[first:last].mean() for first, last in noise_floor.runs_of(stands)]
        + [line.hertz for line in named]
    )
    best, whine = (WHINE_LEAST - 1, 0.0)
    for lowest in middles[(middles > WHINE_HZ[0]) & (middles < WHINE_HZ[1])]:
        for base in np.linspace(lowest - hertz[1], lowest + hertz[1], 21):
            times = np.round(middles / base)
            fits = (times >= 1) & (np.abs(middles - times * base) < WHINE_NEAR_HZ)
            if len(np.unique(times[fits])) > best:
                best, whine = (
                    len(np.unique(times[fits])),
                    float(
                        np.median(
                            middles[fits & (times > 1)] / times[fits & (times > 1)]
                        )
                    ),
                )
    return whine


def whines_at(
    floors: torch.Tensor,
    rate: int,
    named: tuple[standing_lines.Line, ...],
    hertz: np.ndarray,
    near_hz: float,
) -> np.ndarray:
    whine, near = (whine_of(floors, rate, named), np.zeros(len(hertz), bool))
    if whine:
        near |= np.abs(hertz - np.maximum(1, np.round(hertz / whine)) * whine) < near_hz
    for one in named:
        near |= (np.abs(hertz - one.hertz) < near_hz) & (not one.under_voice)
    return near


@card.carries("taken", "audio", "floors", "waves")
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
    edge, length = (min(size, len(audio) - 1), len(audio))
    whole_sound, whole_cut = (mirrored(audio, edge), mirrored(taken, edge))
    hop, hertz, shape, count = (
        size // 8,
        np.arange(size // 2 + 1) * rate / size,
        card.root_hann(size),
        len(whole_sound) // (size // 8) + 1,
    )
    energy, real_hz = (float(shape.square().sum()), tensor(hertz.astype(np.float32)))
    with_waves = (
        whole_sound if waves is None or not named else mirrored(audio + waves, edge)
    )

    def longer(wave):
        return padded(wave, size // 2, size, 0, "zero").unfold(0, size, hop)

    def power_at(frames, wave=whole_sound):
        return (
            torch.cat(
                [
                    card.energy(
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
    moments, places = (
        power_at(used),
        np.minimum(np.round(used / 8).astype(int), len(usual) - 1),
    )
    levels, heard_at = (
        boxed(moments, HUM_BINS, 1),
        np.flatnonzero(array(moments.sum(1) > as_a_tone * 1e-13)),
    )
    if len(heard_at):
        some, into = (moments[tensor(heard_at)], tensor(places[heard_at]))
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
        boxed(always, wide, 0) / told_near.clamp(min=1e-09), *ALWAYS_SHARE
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
    usually, lines = (
        torch.zeros_like(usual),
        np.flatnonzero(array(always.amax(0) > 0)),
    )
    if len(used) and lines.size:
        picked = tensor(lines)
        moments, whole_lines = (moments[:, picked], levels[:, picked])
        for step in np.flatnonzero(array(always.amax(1) > 0)):
            close = tensor(np.flatnonzero(np.abs(places - step) <= wide // 2))
            near = whole_lines[close]
            usually[int(step), picked] = moments[close].mean(0) * (
                card.median(near) / near.mean(0).clamp(min=1e-30)
            ).clamp(max=1)
    in_rests, before_waves = (
        (boxed(one, wide, 0) + 0.001 * one.mean(0))
        / (told_near + 0.001 * told_by.mean() + 1e-09)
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
    note, whines = (
        lowest_note(audio, rate),
        tensor(
            whines_at(floors, rate, named, hertz, THROUGH_NEAR_HZ).astype(np.float32)
        ),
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
        begin, end = (max(0, first - THROUGH_LASTS), min(count, last + THROUGH_LASTS))
        heard, cut = (
            card.spectra(wave, begin, end, size, hop, shape)
            for wave in (whole_sound, whole_cut)
        )
        at = np.clip(np.arange(begin, end) * hop - edge, 0, length - 1)
        partial = over_time(
            lowest[np.minimum(np.round(at / straight.HOP).astype(int), len(lowest) - 1)]
        )
        told, second = (
            over_time(known[second_of(at, rate, len(known))]),
            tensor(second_of(at, rate, len(floors))),
        )
        near = tensor(
            np.minimum(np.round(np.arange(begin, end) / 8).astype(int), len(usual) - 1)
        )
        calm, sung = (
            over_time(np.interp(at / HOP, np.arange(len(rest)), rest)),
            partial.isfinite(),
        )
        whole = card.energy(heard).clamp(min=1e-30)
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
        voiced = card.highest_near(sung.to(torch.float32), 1, 0)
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
        already, by_rests = (
            (card.energy(cut) / whole).sqrt(),
            by_rests * (1 - torch.maximum(line * whines, by_waves)),
        )
        under = torch.maximum(already, least + (most - least) * alone[near])
        over = torch.where(
            sung, least, torch.where(whines > 0, torch.maximum(least, already), already)
        )
        under, over = (
            one + (torch.maximum(already, here) - one) * free for one in (under, over)
        )
        share, usual_here = (
            under + (over - under) * over_note,
            held_to(usually[near], whole, 0),
        )
        at_most = torch.maximum(already, usual_here)
        share, line = (
            share
            + (at_most + (usual_here - at_most) * over_note * sung * (1 - free) - share)
            * by_rests,
            torch.maximum(line, by_rests),
        )
        lasts = (
            card.lowest(
                padded(beside, THROUGH_LASTS, THROUGH_LASTS, 0),
                2 * THROUGH_LASTS + 1,
                0,
            )
            / beside
        )
        less, more = (
            (share / already.clamp(min=1e-09)).clamp(max=1),
            (share - already).clamp(min=0) * fade(decibels(lasts), *THROUGH_FALLS_DB),
        )
        made = cut + line[:, None] * ((less - 1)[:, None] * cut + more[:, None] * heard)
        card.laid(
            out, card.back(made[first - begin : last - begin], size, shape), first, hop
        )
    return out[size + edge : size + edge + length] * (hop / energy)


@card.carries("audio", "floors", "drifts", "waves")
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
    exact, audio, drifted = (audio, audio.to(torch.float32), floors * drifts)
    rest, shut = rests_of(nf_power_of(audio), drifted, known, audio, rate)
    found = straight_evened(exact, rate)
    if found is not None:
        found = (found[0].to(torch.float32), *found[1:])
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
    taken = evenly(taken, audio, drifted, known, rest, lowest, rate, sings, named)
    taken = lines_through_the_notes(
        taken, audio, drifted, known, rest, lowest, rate, named, waves
    )
    if sings:
        taken = only_the_room(taken, audio, drifted, rest, lowest, rate)
    return (nf_as_written(taken, audio), shut)


def gates_that_hold(
    audio: torch.Tensor, rate: int, found: list[gates.Gate]
) -> list[gates.Gate]:
    if not found or max(gate.falls_db for gate in found) >= gates.ALONE_FALLS_DB:
        return found
    power = nf_power_of(audio)
    opened = (
        torch.stack([gates_open_floor(power, gate, rate) for gate in found])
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
        array(gates_shut_at(audio, opened, rate)[::HOP] > 0.5)[: len(sounds)] & sounds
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
) -> tuple[torch.Tensor, float]:
    noise, shut = cut_by_floor(audio, floors, known, rate, named, sings, drifts, waves)
    if not found:
        return (noise, shut)
    power = nf_power_of(audio)
    opened = torch.stack([gates_open_floor(power, gate, rate) for gate in found]).clamp(
        min=noise_floor.TINY
    )
    nearest = np.abs(
        np.arange(len(floors))[:, None] - np.array([gate.shuts_s for gate in found])
    ).argmin(1)
    closed = tensor(gates_shut_at(audio, opened.mean(0), rate)).to(torch.float32)[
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
    return (nf_as_written(closed * noise + (1 - closed) * under, audio), shut)


def without_what_stays(
    floors: torch.Tensor, rate: int, stays_hz: tuple[tuple[float, float], ...]
) -> torch.Tensor:
    hertz, made = (
        np.arange(noise_floor.BINS) * rate / noise_floor.SIZE,
        floors.clone(),
    )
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
    stays_hz: tuple[tuple[float, float], ...] = (),
    named_hz: tuple[float, ...] = (),
) -> tuple[torch.Tensor, torch.Tensor, list[standing_lines.Line]]:
    by_name, told = sl_lines_by_name(audio, rate, named_hz)
    audio = audio - by_name
    power, floors = (nf_power_of(audio), without_what_stays(floors, rate, stays_hz))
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
    lines, named = sl_standing_lines(
        audio, tensor(rest), HOP, rate, lowest_note(audio, rate), stays_hz
    )
    if named:
        floors = sl_floors_without(
            floors, audio, lines, named, tensor(rest), HOP, rate
        ).to(torch.float32)
    return (by_name + lines, floors, told + named)


def steady_cut(
    audio: np.ndarray,
    rate: int,
    sings: bool = True,
    stays_hz: tuple[tuple[float, float], ...] = (),
    named_hz: tuple[float, ...] = (),
    rests_beside: np.ndarray | None = None,
    borders_s: tuple[float, ...] = (),
    rests_s: tuple[tuple[float, ...], ...] = (),
    lines_alone_s: tuple[float, ...] = (),
) -> tuple[np.ndarray, dict]:
    places = [0, *(round(border * rate) for border in sorted(borders_s)), len(audio)]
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
            beside = own or (None if rests_beside is None else [rests_beside])
            parts.append(
                cut_whole(
                    audio[first:last],
                    rate,
                    sings,
                    stays_hz,
                    named_hz,
                    beside,
                    any(first <= place * rate < last for place in lines_alone_s),
                )
            )
    if len(parts) == 1:
        return parts[0]
    told = {
        "seconds": round(len(audio) / rate, 1),
        "floor_known_s": sum((told["floor_known_s"] for _, told in parts)),
        "borders_s": list(borders_s),
        "parts": [told for _, told in parts],
    }
    return (np.concatenate([noise for noise, _ in parts]), told)


def cut_whole(
    given: np.ndarray,
    rate: int,
    sings: bool,
    stays_hz: tuple[tuple[float, float], ...],
    named_hz: tuple[float, ...],
    rests_beside: list[np.ndarray] | None,
    lines_alone: bool = False,
) -> tuple[np.ndarray, dict]:
    given = np.asarray(given, np.float64)
    given = given[:, None] if given.ndim == 1 else given
    exact, found = (
        tensor(given),
        nf_noise_of(given, rate, sings=sings, only_the_floor=True),
    )
    audio = exact.to(torch.float32)
    floors, known = noise_in_the_rests(
        nf_power_of(audio), tensor(found.floor), found.known, rate
    )
    shutting = (
        gates_that_hold(audio, rate, gates_gates_of(given, rate)) if sings else []
    )
    over = 0.0
    if rests_beside is not None:
        inside = noise_floor.SIZE // noise_floor.HOP // 2
        alone = torch.cat(
            [
                nf_power_of(tensor(np.asarray(rest, np.float32)))[inside : -inside - 1]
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
    lines, floors, named = lines_first(exact, floors, known, rate, stays_hz, named_hz)
    noise, shut = (lines, 0.0)
    if not lines_alone:
        without, waves = (exact - lines, lines.to(torch.float32))
        drifts = without_what_stays(
            lines_that_drift(without, floors, known, rate) / floors, rate, stays_hz
        )
        noise, shut = cut_through_gates(
            without, floors, known, rate, shutting, tuple(named), sings, drifts, waves
        )
        noise = never_louder(noise + waves, audio, rate)
        noise = lines + without_clicks(
            noise - waves, rate, sounding(noise, audio, rate)[:, None] if sings else 1.0
        )
    noise = array(nf_as_written(noise, exact))
    if not np.isfinite(noise).all():
        raise ValueError("the cut holds values that are no numbers")
    told = {
        "seconds": round(len(audio) / rate, 1),
        "floor_known_s": int(known.sum()),
        "rests_shut_s": shut,
        "floor_over_the_quietest_db": over,
        "takes": found.told["takes"],
        "lines_hz": [line.hertz for line in named],
        "gate_shuts_s": [gate.shuts_s for gate in shutting],
    }
    return (noise, told)
