# ruff: noqa: PLR0913, PLR0915, PLR2004
from __future__ import annotations

import itertools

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
    SHORT,
    SHUT_TIMES,
    SUNG_FADE_S,
    SUNG_NEAR_S,
    decibels,
    faded,
    lowest_partial,
    over_the_floor,
    over_time,
    second_of_frames,
    smooth_in_time,
)
from musetric_toolkit.denoise_audio.edges import quiet_edges
from musetric_toolkit.denoise_audio.editions.cells_0cc5de import sounding
from musetric_toolkit.denoise_audio.editions.cells_764d5a import even
from musetric_toolkit.denoise_audio.editions.moved_lines_764d5a import moved_lines
from musetric_toolkit.denoise_audio.editions.rest_floor_764d5a import floor_of
from musetric_toolkit.denoise_audio.editions.steady_cut_0cc5de import (
    behind_by,
    floor_rows,
    floors_along,
    held,
    known_at,
    lines_through_the_notes,
    mirrored,
    moments_at,
    never_louder,
    rows_at,
    second_of,
    tones_as_beside,
    without_what_stays,
)
from musetric_toolkit.denoise_audio.pick import nth_lowest
from musetric_toolkit.denoise_audio.steady_cut import (
    ALLOWED,
    BANDS_HZ,
    BETWEEN_AT_LEAST,
    BETWEEN_TIMES,
    BODY_CLEAR,
    BODY_HZ,
    BY_CELL_FROM,
    CELL_ALLOWED,
    CELL_TIMES,
    CHANGE_HZ,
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
    EVENLY_SHARE_OCTAVE,
    EVENLY_TO_DB,
    EVENLY_WIDE,
    FAINT_TIMES,
    FAR_TIMES,
    FINE,
    HIGH_TONES_HZ,
    HOLDS_CHUNK,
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
    LINE_FRAMES,
    LONG,
    LOOKS,
    LOW,
    LOW_HZ,
    LOWS_AT_THE_PARTIAL,
    LOWS_IN_BODY,
    LOWS_IN_HZ,
    LOWS_PART_HZ,
    LOWS_STROKES,
    NEAR_OCTAVE,
    NOISE_AT_LEAST,
    ON_A_PARTIAL,
    ONLY_ROOM_BETWEEN_S,
    ONLY_ROOM_EDGE_S,
    ONLY_ROOM_FADE,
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
    RUMBLE_HZ,
    SEEN_BEFORE_S,
    SEEN_TO_MEAN,
    SHORT_ALONE,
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
    SURGE_FADE,
    SURGE_LEAST,
    SURGE_LEAST_S,
    SURGE_MOST,
    SURGE_NEAR_S,
    SURGE_QUANTILE,
    SURGE_S,
    SURGE_TIMES,
    SURGE_TO_HZ,
    THROUGH_NEAR_HZ,
    TONE_HZ,
    TONES_TO_HZ,
    TURNS_HZ,
    UNDER_THE_NOTE,
    UNSUNG_TO_DB,
    VOICE_TONES_IN,
    WHINE_ITSELF_DB,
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
    left_least,
    line_share,
    lines_of_the_noise,
    lines_seen,
    lines_that_drift,
    low_by_chance,
    lowest_near,
    lowest_note,
    most_in_rests,
    quantile_in_time,
    rests_of,
    rings_on,
    rings_out,
    rumble_share,
    spectra,
    stands_in_time,
    stands_in_tone,
    sung_at,
    whines_at,
    wider,
    window_of,
    without_notes,
)
from musetric_toolkit.denoise_audio.tensors import array, boxed, fade, padded, tensor

ISLAND_OPEN, ISLAND_S, ISLAND_CLEAR, LOWS_CLEAR, LOWS_RISE = (
    0.05,
    0.15,
    (1.65, 1.9),
    (3.0, 4.0),
    (4.5, 5.5),
)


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


@tensors.carries("power", "floor")
def in_bands(
    power: torch.Tensor, floor: torch.Tensor, hertz: np.ndarray
) -> torch.Tensor:
    pick = tensor(np.clip(np.round(BANDS_HZ / hertz[1]).astype(int), 0, len(hertz) - 1))
    return (
        even(power, hertz, PATCH_OCTAVE)[:, pick]
        / even(floor, hertz, PATCH_OCTAVE)[:, pick]
    )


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
            tensors.laid(out, tensors.back(made, size, shape), first, hop)
        taken, below = (
            out[size + edge : size + edge + length] * (hop / energy),
            np.concatenate(sounded, 1),
        )
    return taken


def without_islands(
    kept: np.ndarray, stands: np.ndarray, sung: np.ndarray, step_s: float
) -> np.ndarray:
    kept, edges = (
        kept.copy(),
        np.flatnonzero(np.diff(np.r_[0, (kept > ISLAND_OPEN).astype(int), 0])),
    )
    for first, last in zip(edges[::2], edges[1::2], strict=False):
        if (last - first) * step_s < ISLAND_S and (not sung[first:last].any()):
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
    hertz, out, told = (np.arange(bins) * rate / length, wave.clone(), array(floors))
    places, moments = (tensors.along(len(wave)), tensor(at.astype(np.float64)))

    def along(door):
        return tensors.interp(places, moments, boxed(over_time(door), 3, 0)[:, 0]).to(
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
    noise, shut = cut_by_floor(audio, floors, known, rate, named, sings, drifts, waves)
    if turned:
        opened, closed = turned
        under, _ = cut_by_floor(audio, opened, known, rate, named, sings, drifts, waves)
        return (
            noise_floor.as_written(closed * noise + (1 - closed) * under, audio),
            shut,
        )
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
    return (
        by_name + lines,
        floors,
        told + named,
        None if moved is None else moved.told,
    )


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
        drifts = without_what_stays(
            lines_that_drift(without, floors, known, rate) / floors, rate, stays_hz
        )
        turned = (
            (
                tensor(read.turned.floors) * floors / read.floors,
                tensor(read.turned.closed).to(torch.float32)[:, None],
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
        "moved": moved,
        "gate_shuts_s": [gate.shuts_s for gate in shutting],
        "rooms": read.heard,
    }
    return (noise, told)
