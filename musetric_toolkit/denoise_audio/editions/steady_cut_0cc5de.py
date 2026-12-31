# ruff: noqa: PLR0913, PLR0915, PLR2004
from __future__ import annotations

import itertools
import math
from typing import TYPE_CHECKING

import numpy as np
import torch

from musetric_toolkit.denoise_audio import (
    gates,
    noise_floor,
    standing_lines,
    straight,
    tensors,
)
from musetric_toolkit.denoise_audio.cells import (
    CHUNK,
    HOP,
    LOUDEST_BANDS,
    REST_EDGES_HZ,
    SHORT,
    SHUT_TIMES,
    SUNG_FADE_S,
    SUNG_NEAR_S,
    decibels,
    even,
    faded,
    falls_in_every_rest,
    lowest_partial,
    over_the_floor,
    over_time,
    second_of_frames,
    smooth_in_time,
)
from musetric_toolkit.denoise_audio.edges import quiet_edges
from musetric_toolkit.denoise_audio.editions.cells_0cc5de import sounding
from musetric_toolkit.denoise_audio.editions.rest_floor_0cc5de import floor_of
from musetric_toolkit.denoise_audio.moved_lines import HOP as MOVED_HOP
from musetric_toolkit.denoise_audio.moved_lines import SIZE as MOVED_SIZE
from musetric_toolkit.denoise_audio.moved_lines import Moved, moved_lines
from musetric_toolkit.denoise_audio.pick import nth_lowest
from musetric_toolkit.denoise_audio.steady_cut import (
    ALLOWED,
    ALWAYS_SHARE,
    ALWAYS_TIMES,
    ALWAYS_TOLD,
    AT_MOST_CLOSE_S,
    AT_MOST_FROM_HZ,
    AT_MOST_HZ,
    AT_MOST_IN,
    AT_MOST_IN_RESTS,
    AT_MOST_LEAST_HZ,
    AT_MOST_LEAST_S,
    AT_MOST_NEAR_S,
    AT_MOST_OCTAVE,
    AT_MOST_ON_LINES,
    AT_MOST_S,
    AT_MOST_SOUNDS,
    AT_MOST_TIMES,
    BANDS_HZ,
    BETWEEN_AT_LEAST,
    BETWEEN_TIMES,
    BODY_CLEAR,
    BODY_HZ,
    BY_CELL_FROM,
    CELL_ALLOWED,
    CELL_TIMES,
    CELLS_ENOUGH,
    CHANGE_HZ,
    CLEAR_BREATH_DB,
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
    EVENLY_TO_DB,
    EVENLY_TOP_HZ,
    EVENLY_WIDE,
    FAINT_TIMES,
    FAR_TIMES,
    FINE,
    FINE_BEHIND_DB,
    HIGH_TONES_HZ,
    HOLDS_CHUNK,
    HOLDS_FROM,
    HOLDS_IN,
    HUM_ALONE_DB,
    HUM_BINS,
    HUM_SEEN_DB,
    HUM_SWELLS_DB,
    HUM_UNDER_NOTE_TIMES,
    JOIN,
    JOIN_FRAMES,
    JOIN_HOP,
    JOIN_SHARPER,
    KNOCK_MOST,
    KNOCK_TIMES,
    KNOCK_UNDER,
    KNOWN_FADES_S,
    LIFT_CALM_DB,
    LIFT_FROM_DB,
    LIFT_HZ,
    LIFT_IN,
    LIFT_LEAST_S,
    LIFT_LOWS_HZ,
    LIFT_MOST,
    LIFT_RESTS,
    LIFT_ROUNDS,
    LIFT_S,
    LINE_FRAMES,
    LONG,
    LOOKS,
    LOUDER_CELLS,
    LOUDER_IN,
    LOUDER_ROUNDS,
    LOUDER_TIMES,
    LOW,
    LOW_HZ,
    LOW_JOIN_HZ,
    LOWS_RISE,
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
    OVER_AT_MOST,
    OVER_IS_WORSE,
    PAD,
    PARTIALS_TOLD,
    PASSED_BY_DB,
    PATCH_AT_MOST,
    PATCH_OCTAVE,
    PEAK_TIMES,
    PEAK_TIMES_LOW,
    PIECES,
    RAISED_AT_MOST,
    RINGS_FRAMES,
    RINGS_STEP,
    ROOM_WHOLE_DB,
    RUMBLE_HZ,
    SEEN_BEFORE_S,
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
    SUDDEN_QUANTILE,
    SUDDEN_REACH,
    SUDDEN_TIMES,
    SUDDEN_WIDE,
    SURGE_FADE,
    SURGE_LEAST,
    SURGE_MOST,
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
    TONES_TO_HZ,
    TURNS_HZ,
    UNDER_THE_NOTE,
    UNSUNG_TO_DB,
    VOICE_TONES_IN,
    WHINE_ITSELF_DB,
    WHINE_NEAR_DB,
    WHINE_NOW_DB,
    WHINE_TIMES,
    Look,
    around_hums,
    beside_in_time,
    beside_of,
    between,
    bodies_at,
    calm_moments,
    fade_logs,
    goes_on,
    held_to,
    in_bands,
    left_least,
    line_share,
    lines_of_the_noise,
    lines_seen,
    lines_that_drift,
    logged,
    low_by_chance,
    lowest_near,
    lowest_note,
    lows_by_themselves,
    middle_beside,
    most_in_rests,
    quantile_in_time,
    rests_of,
    rings_on,
    rumble_share,
    spectra,
    stands_in_time,
    stands_in_tone,
    sung_at,
    surges_in_rests,
    times_a_line,
    whines_at,
    wider,
    window_of,
    without_islands,
    without_notes,
)
from musetric_toolkit.denoise_audio.tensors import array, boxed, fade, padded, tensor

if TYPE_CHECKING:
    from collections.abc import Callable

GAPS_IN, GAPS_HZ, GAPS_OCTAVE, GAPS_FRAMES, GAPS_DB = (
    1024,
    (400.0, 700.0),
    1.0,
    5,
    (0.8, 2.0),
)

BARE_TO_HZ, BARE_TO_RATE = (17500.0, 0.47)

BARE_IN, BARE_FROM_HZ, BARE_BESIDE, BARE_TIMES, BARE_OWN, BARE_WITHIN_HZ = (
    4096,
    900.0,
    (4, 14),
    1.0,
    (2.0, 5.0),
    (8.0, 16.0),
)

BARE_STANDS_DB, BARE_TOGETHER, BARE_LOUDER = (6.0, (0.35, 0.55), 10.0)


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
            tensors.spectra(taken, begin, end, JOIN, JOIN_HOP, shape)
            for taken in takens
        ]
        floor = floors_along(
            floors, hertz, rate, np.arange(begin, end) * JOIN_HOP / rate
        ).clamp(min=noise_floor.TINY)
        usual, scores = (even(floor, hertz, PATCH_OCTAVE)[:, picked], [])
        for one, behind in zip(found, behind_db, strict=False):
            over = decibels(
                boxed(
                    even(tensors.energy(one) * scale, hertz, PATCH_OCTAVE)[:, picked],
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


def mirrored(wave: torch.Tensor, edge: int) -> torch.Tensor:
    return padded(wave, edge, edge, 0, "reflect")


def second_of(at: np.ndarray, rate: int, count: int) -> np.ndarray:
    return np.minimum(np.round(at / rate).astype(int), count - 1)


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
        tensors.root_hann(size),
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
        return 1 - fade_logs(over, HOLDS_FROM) * (1 - held_to(1, stands, 1e-09))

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


@tensors.carries("taken", "audio")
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
            tensors.root_hann(size),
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
                tensors.spectra(wave, begin, min(count, last + near), size, hop, shape)
                for wave in (whole_sound, whole_cut)
            )
            whole, noise, clean = (
                mean(tensors.energy(one)).clamp(min=noise_floor.TINY * 1e-06)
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


@tensors.carries("taken", "sounds")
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
            last, begin = (
                min(first + HOLDS_CHUNK * PIECES * 4, count),
                max(0, first - near),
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
        taken = out[size + edge : size + edge + length] * (hop / energy)
    return given + sounds * (taken - given)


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
            tensors.root_hann(size),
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
        hum_rows, beside_rows = (
            lines_of_the_noise(rows, hertz),
            beside_of(rows, hertz),
        )
        heavy_rows, wide_rows = (
            even(rows, hertz, EVENLY_OCTAVE, EVENLY_TOP_HZ),
            boxed(rows, HUM_BINS, 1),
        )
        for first in range(0, count, HOLDS_CHUNK * PIECES):
            last = min(first + HOLDS_CHUNK * PIECES, count)
            begin, end = (max(0, first - before), min(count, last + before))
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
            pitched, second = (
                partial.isfinite(),
                tensor(second_of(at, rate, len(floors))),
            )
            power, floor = (tensors.energy(heard) * scale, rows[second])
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
                    even(power * clear, hertz, octave, EVENLY_TOP_HZ),
                    even(floor * clear, hertz, octave, EVENLY_TOP_HZ),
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
            del parts, knock, calmer
            quick, hour = (
                boxed(moment, 3, 0),
                tensor(np.minimum((at / rate).astype(int), len(floors) - 1)),
            )
            usual, surge = (roomy[hour], surging[hour])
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
            usual, among = (usual[:, inside_here], over[:, inside_here])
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
            weigh = soft + 0.001
            del over, unsure
            heavy = even(weigh, hertz, EVENLY_OCTAVE / 2, EVENLY_TOP_HZ / 2)
            for _ in range(2):
                sound = (
                    even(sound * weigh, hertz, EVENLY_OCTAVE / 2, EVENLY_TOP_HZ / 2)
                    / heavy
                )
            sound = boxed(sound, 3, 0).clamp(0, 1)
            share = torch.complex(
                1 - sound, -turns * (1 - found) * (sound * (1 - sound)).sqrt()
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
            tensors.laid(out, tensors.back(made, size, shape), first, hop)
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
    at, over, noisy = (np.arange(count) * hop, [], [])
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


@tensors.carries("taken", "audio", "floors")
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
    edge, length = (min(size, len(audio) - 1), len(audio))
    whole_sound, whole_cut = (mirrored(audio, edge), mirrored(taken, edge))
    hop, hertz, shape, count = (
        size // 8,
        np.arange(size // 2 + 1) * rate / size,
        tensors.root_hann(size),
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
                tensors.median(near) / near.mean(0).clamp(min=1e-30)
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
            tensors.spectra(wave, begin, end, size, hop, shape)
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
        already, by_rests = (
            (tensors.energy(cut) / whole).sqrt(),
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
            tensors.lowest(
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
    edge, length = (min(size, len(audio) - 1), len(audio))
    whole_sound, whole_cut = (mirrored(audio, edge), mirrored(taken, edge))
    hop, hertz, shape, count = (
        size // 4,
        np.arange(size // 2 + 1) * rate / size,
        tensors.root_hann(size),
        len(whole_sound) // (size // 4) + 1,
    )
    energy = float(shape.square().sum())
    scale, rows = (
        2 / (noise_floor.SIZE * energy * audio.shape[1]),
        floor_rows(floors, hertz, rate),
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
    heard, stands = ([], [])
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
    heard, stands = (torch.cat(heard), torch.cat(stands))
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
    lift = (in_rests / share(loud, near).clamp(min=0.001)).clamp(1, LIFT_MOST).sqrt()
    lift = 1 + (lift - 1) * enough(loud, near, LIFT_LEAST_S[0]) * boxed(loud, 3, 0)
    out = torch.zeros(
        (len(whole_sound) + 2 * size, audio.shape[1]), device=audio.device
    )
    places = np.interp(
        np.log2(np.maximum(hertz, 1)), np.log2(middles), np.arange(len(middles))
    )
    under, shares = (
        tensor(np.minimum(places.astype(int), len(middles) - 2)),
        tensor(
            (places - np.minimum(places.astype(int), len(middles) - 2)).astype(
                np.float32
            )
        ),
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
    edge, length = (min(size, len(audio) - 1), len(audio))
    cut = mirrored(taken if waves is None else taken + waves, edge)
    hop, hertz, shape, count = (
        size // 8,
        np.arange(size // 2 + 1) * rate / size,
        tensors.root_hann(size),
        len(cut) // (size // 8) + 1,
    )
    energy, at = (
        float(shape.square().sum()),
        np.clip(np.arange(count) * hop - edge, 0, length - 1),
    )
    calm = np.interp(at / HOP, np.arange(len(rest)), rest)
    wholly = (
        np.lib.stride_tricks.sliding_window_view(np.pad(calm, 4, mode="edge"), 9).min(1)
        > 0.9
    )
    wholly &= np.abs(np.arange(count) * hop - edge - length / 2) <= (length - size) / 2
    used = np.flatnonzero(wholly)
    rows, second = (
        floor_rows(floors, hertz, rate).to(torch.float32),
        second_of(at, rate, len(floors)),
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
        + 1e-06
    )
    usual, close = (
        near @ in_rests / near.sum(1, keepdim=True),
        fade(near.sum(1, keepdim=True) * hop / rate, *AT_MOST_CLOSE_S),
    )
    usual = (
        close * torch.maximum(usual, boxed(usual, 3, 1))
        + (1 - close) * usual.clamp(min=1)
    ) * rows
    here, sounds = (
        tensor(
            (
                told
                * (
                    1
                    - np.clip(
                        (hertz - AT_MOST_HZ[0]) / (AT_MOST_HZ[1] - AT_MOST_HZ[0]), 0, 1
                    )
                )
            ).astype(np.float32)
        ),
        over_time(1 - calm),
    )
    gone = torch.zeros_like(level)
    of_lines, evened = (
        lines_of_the_noise(rows, hertz),
        lambda values: tensors.even(
            values, tensor(hertz.astype(np.float32)), AT_MOST_OCTAVE, AT_MOST_LEAST_HZ
        ),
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
            noise_floor.TINY * 1e-06,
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
    gone, out = (
        gone * here * sounds,
        torch.zeros((len(cut) + 2 * size, audio.shape[1]), device=audio.device),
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


@tensors.carries("taken", "audio", "floors")
def whole_in_short_gaps(
    taken: torch.Tensor,
    audio: torch.Tensor,
    floors: torch.Tensor,
    known: np.ndarray,
    rate: int,
) -> torch.Tensor:
    size = GAPS_IN * max(1, round(rate / 48000))
    edge, length = (min(size, len(audio) - 1), len(audio))
    whole_sound, voice = (mirrored(audio, edge), mirrored(audio - taken, edge))
    hop, hertz, shape, count = (
        size // 8,
        np.arange(size // 2 + 1) * rate / size,
        tensors.root_hann(size),
        len(whole_sound) // (size // 8) + 1,
    )
    energy, second = (
        float(shape.square().sum()),
        second_of(
            np.clip(np.arange(count) * hop - edge, 0, length - 1), rate, len(floors)
        ),
    )
    scale, rows, seen = (
        2 / (noise_floor.SIZE * energy * audio.shape[1]),
        floor_rows(floors, hertz, rate),
        over_time(known[second]),
    )
    here, near, out = (
        tensor(
            np.clip((hertz - GAPS_HZ[0]) / (GAPS_HZ[1] - GAPS_HZ[0]), 0, 1).astype(
                np.float32
            )
        ),
        2 * GAPS_FRAMES,
        torch.zeros((len(whole_sound) + 2 * size, audio.shape[1]), device=audio.device),
    )
    for first in range(0, count, HOLDS_CHUNK * PIECES * 4):
        last, begin = (
            min(first + HOLDS_CHUNK * PIECES * 4, count),
            max(0, first - near),
        )
        end = min(count, last + near)
        power = even(
            tensors.energy(tensors.spectra(whole_sound, begin, end, size, hop, shape))
            * scale,
            hertz,
            GAPS_OCTAVE,
        )
        over = decibels(
            boxed(power, 2 * GAPS_FRAMES + 1, 0)
            / even(rows, hertz, GAPS_OCTAVE)[tensor(second[begin:end])].clamp(
                min=noise_floor.TINY
            )
        )[first - begin : last - begin]
        gone = (1 - fade(over, *GAPS_DB)) * here * seen[first:last]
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
    return taken + out[size + edge : size + edge + length] * (hop / energy)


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
    exact, audio, drifted = (audio, audio.to(torch.float32), floors * drifts)
    rest, shut = rests_of(noise_floor.power_of(audio), drifted, known, audio, rate)
    found = straight.evened(exact, rate)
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
        for _ in range(LIFT_ROUNDS):
            taken = as_loud_as_in_the_rests(taken, audio, drifted, known, rate)
            taken = no_louder_than_the_rests(
                taken, audio, drifted, rest, lowest, rate, waves
            )
        taken = whole_in_short_gaps(taken, audio, drifted, known, rate)
    return (noise_floor.as_written(taken, audio), shut)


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
        noise, shut = (torch.zeros_like(audio), [])
        for at, state in enumerate(between):
            cut, shut_s = cut_by_floor(
                audio, state, known, rate, named, sings, drifts, waves
            )
            noise += (1 - (opening - at).abs()).clamp(min=0) * cut
            shut.append(shut_s)
        return (noise_floor.as_written(noise, audio), shut[0])
    noise, shut = cut_by_floor(audio, floors, known, rate, named, sings, drifts, waves)
    if not found:
        return (noise, shut)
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
    return (noise_floor.as_written(closed * noise + (1 - closed) * under, audio), shut)


def known_at(length: int, known: np.ndarray, rate: int) -> torch.Tensor:
    count, half = (length // HOP + 2, round(KNOWN_FADES_S / 2 * rate / HOP))
    shut = 1 - over_time(known[second_of(np.arange(count) * HOP, rate, len(known))])
    open_at = 1 - boxed(tensors.highest_near(shut, half, 0), 2 * half + 1, 0)[:, 0]
    return tensors.interp(tensors.along(length), tensors.along(count, HOP), open_at)[
        :, None
    ].to(torch.float32)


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
    sings: bool = True,
    stays_hz: tuple[tuple[float, float], ...] = (),
    named_hz: tuple[float, ...] = (),
) -> tuple[torch.Tensor, torch.Tensor, list[standing_lines.Line], dict | None]:
    by_name, told = standing_lines.lines_by_name(audio, rate, named_hz)
    audio = audio - by_name
    power, floors = (
        noise_floor.power_of(audio),
        without_what_stays(floors, rate, stays_hz),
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
    rest, lowest = (tensor(rest), lowest_note(audio, rate))
    moved = (
        None if stays_hz or not sings else moved_lines(audio, rest, HOP, rate, lowest)
    )
    if moved is not None:
        audio, by_name = (audio - moved.wave, by_name + moved.wave)
    lines, named = standing_lines.standing_lines(
        audio, rest, HOP, rate, lowest, stays_hz
    )
    if named:
        floors = standing_lines.floors_without(
            floors, audio, lines, named, rest, HOP, rate
        ).to(torch.float32)
    return (by_name + lines, floors, told + named, moved)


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
        borders_s or rests_s or rests_beside is not None or (told_noise is not None)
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
            parts.append(
                cut_whole(
                    audio[first:last],
                    rate,
                    sings,
                    stays_hz,
                    named_hz,
                    beside,
                    any(first <= place * rate < last for place in lines_alone_s),
                    told_noise,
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
        "floor_known_s": sum((told["floor_known_s"] for _, told in parts)),
        "borders_s": list(borders_s),
        "parts": [told for _, told in parts],
    }
    return (np.concatenate([noise for noise, _ in parts]), told)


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
    size = BARE_IN * max(1, round(rate / 48000))
    edge, length = (min(size, len(audio) - 1), len(audio))
    sound, voice = (
        mirrored(wave.to(torch.float32), edge) for wave in (audio, audio - noise)
    )
    hop, shape, count = (
        size // 8,
        tensors.root_hann(size),
        len(sound) // (size // 8) + 1,
    )
    energy = float(shape.square().sum())
    as_a_tone, at = (
        size * energy * audio.shape[1] / 2,
        np.clip(np.arange(count) * hop - edge, 0, length - 1),
    )
    middles = (
        np.arange(len(moved.factor)) * MOVED_HOP + MOVED_SIZE // 2
        if moved
        else np.zeros(1)
    )
    path, off = (
        (np.interp(at, middles, values) for values in (moved.factor, moved.within))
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
    middle, power = (
        tensor(np.round(places).astype(np.int64)),
        tensor((power * as_a_tone).astype(np.float32)),
    )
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

        def around(values, own=own, reach=reach):
            return tensors.median(
                values.gather(1, (own[:, :, None] + aside).clamp(0, reach).flatten(1))
                .reshape(-1, len(aside))
                .T
            ).reshape(own.shape) / math.log(2)

        beside = around(stays)
        loudest = torch.stack(
            [whole.gather(1, (own + step).clamp(0, reach)) for step in (-1, 0, 1)]
        ).amax(0)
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
        gone = torch.zeros_like(whole)
        for step in (-3, -2, -1, 0, 1, 2, 3):
            cells = (own + step).clamp(0, reach)
            most = held_to(
                BARE_TIMES * beside, stays.gather(1, cells), noise_floor.TINY * 1e-06
            )
            gone.scatter_reduce_(1, cells, ours * (1 - most), "amax")
        tensors.laid(out, tensors.back(left * gone[:, None], size, shape), first, hop)
    return noise + (out[size + edge : size + edge + length] * (hop / energy)).to(
        noise.dtype
    )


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
    floors, known, shutting = (read.floors, read.known, read.shutting)
    lines, floors, named, moved = lines_first(
        exact, floors, known, rate, sings, stays_hz, named_hz
    )
    noise, shut = (lines, 0.0)
    if not lines_alone:
        without, waves = (exact - lines, lines.to(torch.float32))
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
        noise = lines + without_clicks(
            noise - waves, rate, sounding(noise, audio, rate)[:, None] if sings else 1.0
        )
        if known.any() and (not known.all()) and (not shutting):
            noise = lines + (noise - lines) * known_at(len(noise), known, rate)
        noise = lines_as_beside(noise, exact, named, moved, rate)
    noise = array(noise_floor.as_written(noise, exact))
    if not np.isfinite(noise).all():
        raise ValueError("the cut holds values that are no numbers")
    told = {
        "seconds": round(len(audio) / rate, 1),
        "floor_known_s": int(known.sum()),
        "rests_shut_s": shut,
        "floor_over_the_quietest_db": read.over_the_quietest_db,
        "takes": read.takes,
        "lines_hz": [line.hertz for line in named],
        "moved": moved and moved.told,
        "gate_shuts_s": [gate.shuts_s for gate in shutting],
        "rooms": read.heard,
    }
    return (noise, told)
