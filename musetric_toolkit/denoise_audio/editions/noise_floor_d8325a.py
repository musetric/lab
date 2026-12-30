# ruff: noqa: PLR0913, PLR2004
from __future__ import annotations

import itertools

import numpy as np
import torch

from musetric_toolkit.denoise_audio.editions.card_d8325a import array as card_array
from musetric_toolkit.denoise_audio.editions.card_d8325a import boxed as card_boxed
from musetric_toolkit.denoise_audio.editions.card_d8325a import energy as card_energy
from musetric_toolkit.denoise_audio.editions.card_d8325a import (
    frames_at as card_frames_at,
)
from musetric_toolkit.denoise_audio.editions.card_d8325a import on_card as card_on_card
from musetric_toolkit.denoise_audio.editions.card_d8325a import padded as card_padded
from musetric_toolkit.denoise_audio.editions.card_d8325a import tensor as card_tensor
from musetric_toolkit.denoise_audio.noise_floor import (
    BINS,
    BLOCK,
    CELL,
    CHUNK,
    DEPTH_DB,
    EDGES_HZ,
    EMPTY_DB,
    FADE_FRAMES,
    FEW_CELLS,
    FEWEST,
    FULL_24,
    GROWS_DB,
    GROWS_FRAMES,
    GROWS_MEAN_DB,
    HELD_FRAMES,
    HOP,
    IN_FEW_CELLS,
    KEPT_POWER,
    LEAST_FRAMES,
    LEAST_RUN,
    LINE_DB,
    LINE_FRAMES,
    LINE_MOVES_DB,
    LINE_OVER_DB,
    LINE_SPREAD_DB,
    LINE_WIDTH,
    LINE_WINDOW_S,
    LINES_TO_HZ,
    LOCAL,
    LOCAL_BINS,
    LOCAL_S,
    LONG_RUN,
    LOUDER_DB,
    LOW_HZ,
    LOW_TIMES,
    LOW_TIMES_SUNG,
    MEAN_OVER_LOG_DB,
    MIDDLE_OVER_LOWEST_DB,
    MOST_TAKEN_DB,
    MOST_TAKEN_HZ,
    MOST_TAKEN_PATCH,
    NEAREST,
    NEAREST_S,
    OPEN_BAND_HZ,
    OPEN_FALLS_DB,
    OPEN_FEWEST,
    OPEN_FRAMES,
    OPEN_OVER_DB,
    OPEN_S,
    OPEN_SHARE,
    PAD,
    PATCHES,
    PRESSED_DB,
    QUANTILE,
    SCALE,
    SHUT_DB,
    SHUT_FRAMES,
    SILENT_SAMPLES,
    SIZE,
    SMOOTH_FRAMES,
    STILL_DB,
    STILL_SHARE,
    SUNG_FRAMES,
    SUNG_HZ,
    SUNG_LEAST,
    SUNG_TIMES,
    TINY,
    TONES,
    VALLEY,
    VOICE_FALLS_DB,
    WHOLE,
    WINDOW,
    Found,
    border,
    depths_at,
    frames_of,
    going_on,
    in_steps,
    loud_frames,
    lower_share,
    middle_of,
    on_both_sides,
    quiet_runs,
    runs_of,
    taken_by,
    takes_among,
    under_singing,
    under_the_lowest_tone,
)


@card_on_card
def power_of(audio: torch.Tensor) -> torch.Tensor:
    count, shape, rows = (
        frames_of(len(audio)),
        card_tensor(WINDOW).to(torch.float64),
        [],
    )
    for first in range(0, count, CHUNK * 4):
        frames = (
            card_frames_at(audio, first, min(first + CHUNK * 4, count), SIZE, HOP).to(
                torch.float64
            )
            * shape
        )
        rows.append(
            card_energy(torch.fft.rfft(frames, dim=2).to(torch.complex64))
            * (SCALE / audio.shape[1])
        )
    return torch.cat(rows)


@card_on_card
def boxed(values: torch.Tensor, count: int, axis: int) -> torch.Tensor:
    return card_boxed(values, count, axis)


@card_on_card
def whole_frames(audio: torch.Tensor, count: int) -> torch.Tensor:
    blocks = len(audio) // BLOCK
    live = (
        audio[: blocks * BLOCK]
        .to(torch.float64)
        .square()
        .mean(1)
        .reshape(-1, BLOCK)
        .mean(1)
        > 1e-13
    )
    dead = card_padded((~live).cumsum(0), 1, 0, 0, "zero")
    at = torch.arange(count, device=audio.device) * HOP // BLOCK
    first, last = (at - SIZE // 2 // BLOCK, at + SIZE // 2 // BLOCK)
    inside = (first >= 0) & (last <= blocks)
    return inside & (dead[last.clamp(0, blocks)] == dead[first.clamp(0, blocks)])


def in_bands(power: np.ndarray, rate: int) -> np.ndarray:
    hertz = np.arange(BINS) * rate / SIZE
    rows = [
        power[:, (hertz >= low) & (hertz < high)].mean(1)
        for low, high in itertools.pairwise(EDGES_HZ)
        if high < rate / 2
    ]
    return 10 * np.log10(boxed(np.stack(rows, 1), SMOOTH_FRAMES, 0) + 1e-20)


def smoothed(floors: torch.Tensor) -> torch.Tensor:
    raw = torch.log(floors.clamp(min=TINY))
    near = card_padded(raw, 4, 4, 1).unfold(1, 9, 1).sort(2).values[:, :, 2:7].mean(2)
    line = raw - near > LINE_DB * np.log(10) / 10
    wide = line | line.roll(1, 1) | line.roll(-1, 1)
    even = card_padded(torch.where(wide, near, raw), 2, 2, 1).unfold(1, 5, 1).mean(2)
    return torch.cat([raw[:, :4], torch.where(wide, raw, even)[:, 4:]], 1)


def grown(
    level: np.ndarray,
    whole: np.ndarray,
    runs: list[tuple[int, int]],
    first: int,
    last: int,
    middle: np.ndarray,
) -> np.ndarray:
    heard = middle > EMPTY_DB
    over = np.where(heard, level[first:last] - middle, 0)
    calm = boxed(over, GROWS_FRAMES, 0)
    calm = (
        whole[first:last]
        & (calm.max(1) < GROWS_DB)
        & (calm.sum(1) / max(1, heard.sum()) < GROWS_MEAN_DB)
    )
    kept = np.zeros(last - first, bool)
    for begin, end in runs:
        kept[max(0, begin - first) : max(0, end - first)] = True
    for begin, end in runs_of(calm):
        kept[begin:end] |= kept[begin:end].any()
    return first + np.flatnonzero(kept)


def quantile_floor(power: torch.Tensor, frames: np.ndarray) -> torch.Tensor:
    lowest = (
        power[card_tensor(frames)].kthvalue(int(QUANTILE * len(frames)) + 1, 0).values
    )
    return (lowest.to(torch.float64) / -np.log(1 - QUANTILE)).clamp(min=TINY)


def evened(log_ratio: torch.Tensor) -> torch.Tensor:
    half = LOCAL_BINS // 2
    wide = (
        card_padded(log_ratio, half, half, 1, "reflect")
        .unfold(1, LOCAL_BINS, 1)
        .sort(2)
        .values[:, :, half]
    )
    return card_padded(wide, 4, 4, 1).unfold(1, 9, 1).mean(2)


def floor_of_take(
    power: torch.Tensor, frames: np.ndarray, first: int, last: int, rate: int
) -> tuple[np.ndarray, torch.Tensor]:
    every, reach = (round(rate / HOP), NEAREST_S * rate / HOP)
    nodes = np.unique(np.r_[np.arange(first, last, every), last - 1])
    places, among = ([], {})
    for at in nodes:
        away = np.abs(frames - at)
        order = np.argsort(away, kind="stable")[:NEAREST]
        far = np.sort(frames[order[: max(FEWEST, int((away[order] <= reach).sum()))]])
        near = np.sort(frames[order[:LOCAL]])
        near = near[np.abs(near - at) <= LOCAL_S * rate / HOP + np.abs(near - at).min()]
        key = (far[0], far[-1], len(far), near[0], near[-1], len(near))
        places.append(among.setdefault(key, (len(among), far, near))[0])
    shapes = torch.stack([quantile_floor(power, far) for _, far, _ in among.values()])
    rows, local = (
        smoothed(shapes),
        [
            (row, near)
            for row, far, near in among.values()
            if LEAST_FRAMES <= len(near) < len(far)
        ],
    )
    if local:
        here = card_tensor(np.array([row for row, _ in local]))
        rows[here] += evened(
            torch.log(torch.stack([quantile_floor(power, near) for _, near in local]))
            - torch.log(shapes[here])
        )
    return (nodes, rows[card_tensor(np.array(places))].to(torch.float32))


def floor_at(nodes: np.ndarray, rows: torch.Tensor, at: np.ndarray) -> torch.Tensor:
    if len(nodes) == 1:
        return torch.exp(rows).repeat(len(at), 1)
    right = np.clip(np.searchsorted(nodes, at), 1, len(nodes) - 1)
    share = card_tensor(
        np.clip(
            (at - nodes[right - 1]) / np.maximum(nodes[right] - nodes[right - 1], 1),
            0,
            1,
        ).astype(np.float32)
    )[:, None]
    return torch.exp(
        rows[card_tensor(right - 1)] * (1 - share) + rows[card_tensor(right)] * share
    )


def steady_lines(power: np.ndarray, whole: np.ndarray, rate: int) -> list[dict]:
    hertz = np.arange(BINS) * rate / SIZE
    top, window = (
        int(np.searchsorted(hertz, LINES_TO_HZ)),
        round(LINE_WINDOW_S * rate / HOP),
    )
    if len(power) < window:
        return []
    held = 10 * np.log10(boxed(power[:, : top + 12], LINE_FRAMES, 0) + 1e-20)
    voice = 10 * np.log10(
        boxed(power[:, (hertz >= 200) & (hertz < 4000)].sum(1), 3, 0) + 1e-20
    )
    views, cut = (card_tensor(held[:, :top]).unfold(0, window, 1), window // 4)
    level, still = (
        np.empty((len(views), top), np.float32),
        np.empty((len(views), top), bool),
    )
    for first in range(0, len(views), CHUNK):
        some = views[first : first + CHUNK].sort(2).values
        level[first : first + CHUNK] = card_array(some[:, :, window // 2])
        still[first : first + CHUNK] = card_array(
            some[:, :, -1 - cut] - some[:, :, cut] < LINE_SPREAD_DB
        )
    still &= np.lib.stride_tricks.sliding_window_view(whole, window)[: len(views)].all(
        1
    )[:, None]
    found = []
    for line in np.flatnonzero(still.sum(0) >= 3):
        spans: list[list] = []
        for first, last in runs_of(still[:, line]):
            about = float(np.median(level[first:last, line]))
            if (
                spans
                and first - spans[-1][1] < 2 * window
                and (abs(about - spans[-1][2]) < 2)
                and whole[spans[-1][0] : last - 1 + window].all()
            ):
                spans[-1][1] = last
            else:
                spans.append([first, last, about])
        for first, last, about in spans:
            ends = last - 1 + window
            begins, stops = (
                first + cut + LINE_FRAMES // 2,
                ends - cut - LINE_FRAMES // 2,
            )
            fallen = begins + np.flatnonzero(
                voice[begins:stops]
                < np.quantile(voice[first:ends], 0.97) - VOICE_FALLS_DB
            )
            if line < 3 or len(fallen) < LINE_FRAMES:
                continue
            here = np.median(held[fallen], 0)
            beside = np.r_[
                here[max(0, line - 9) : max(0, line - 4)], here[line + 5 : line + 10]
            ]
            if (
                here[line] - np.median(beside) > LINE_OVER_DB
                and np.quantile(np.abs(held[fallen, line] - about), 0.95)
                < LINE_MOVES_DB
            ):
                near = np.median(
                    power[fallen, line - LINE_WIDTH : line + LINE_WIDTH + 1], 0
                )
                found.append(
                    {
                        "from": first,
                        "to": ends,
                        "bin": int(line),
                        "db": about,
                        "near": near,
                    }
                )
    return going_on(found, held, whole, rate)


def valley_of_patch(
    over: np.ndarray, frames: int, bins: int, scale: float
) -> np.ndarray:
    every = max(1, bins // 8)
    held = np.pad(
        boxed(over, frames, 0), ((0, 0), (bins // 2, bins // 2)), mode="reflect"
    )
    seen = np.lib.stride_tricks.sliding_window_view(held, bins, 1)[:, ::every]
    cut = round(VALLEY * (bins - 1))
    low = np.partition(seen, cut, axis=2)[:, :, cut]
    at = np.arange(over.shape[1]) / every
    left = np.minimum(at.astype(int), low.shape[1] - 1)
    right, share = (
        np.minimum(left + 1, low.shape[1] - 1),
        (at - left).astype(np.float32),
    )
    return (low[:, left] * (1 - share) + low[:, right] * share) / scale


def sung_moments(over: np.ndarray, rate: int) -> np.ndarray:
    hertz = np.arange(BINS) * rate / SIZE
    band = over[:, (hertz >= SUNG_HZ[0]) & (hertz < SUNG_HZ[1])]
    few = max(1, round(FEW_CELLS * band.shape[1]))
    whole = band.sum(1)
    highest = np.partition(band, band.shape[1] - few, axis=1)[:, -few:].sum(1)
    sung = np.zeros(len(over), bool)
    for first, last in runs_of(
        (highest > IN_FEW_CELLS * whole) & (whole > SUNG_TIMES * band.shape[1])
    ):
        sung[first:last] = last - first >= SUNG_LEAST
    return boxed(sung.astype(np.float32), SUNG_FRAMES, 0) > 0


def in_the_rests(over: np.ndarray, asked: np.ndarray) -> np.ndarray:
    most = np.where(over > CELL * asked, over, 1)
    for frames, line in TONES:
        tone = on_both_sides(boxed(over, frames, 0), frames)
        most = np.where(tone > line * asked, np.maximum(most, over), most)
    for frames, bins, scale, line, first, last in PATCHES:
        here = slice(first, last)
        reach = slice(max(0, first - bins), min(BINS, last + bins))
        valley = on_both_sides(
            valley_of_patch(over[:, reach], frames, bins, scale), frames
        )[:, first - reach.start :][:, : last - first]
        most[:, here] = np.where(
            valley > line * asked[:, here],
            np.maximum(most[:, here], np.maximum(valley, over[:, here])),
            most[:, here],
        )
    return most


def no_louder_than_the_noise(taken: np.ndarray, rate: int) -> np.ndarray:
    frames, bins = MOST_TAKEN_PATCH
    top = int(MOST_TAKEN_HZ[1] * SIZE / rate) + bins
    share = np.ones(taken.shape[1], np.float32)[None].repeat(len(taken), 0)
    near = boxed(boxed(taken[:, :top], frames, 0), bins, 1)
    held = np.sqrt(np.minimum(1, 10 ** (MOST_TAKEN_DB / 10) / np.maximum(near, 1e-09)))
    share[:, :top] = 1 - (1 - held) * lower_share(rate, MOST_TAKEN_HZ)[:top]
    return share


def gains_at(over: np.ndarray, depth: np.ndarray, rate: int) -> np.ndarray:
    low = lower_share(rate, LOW_HZ)[None]
    most, sung = (
        in_the_rests(over, 1 + (LOW_TIMES - 1) * low),
        sung_moments(over, rate),
    )
    for first, last in runs_of(sung):
        begin, end = (max(0, first - HELD_FRAMES), min(len(over), last + HELD_FRAMES))
        most[first:last] = under_singing(
            over[begin:end], 1 + (LOW_TIMES_SUNG - 1) * low
        )[first - begin : last - begin]
    sound = np.maximum(most - 1, 0)
    gain = np.maximum(depth, (sound / (1 + sound)) ** KEPT_POWER)
    return 1 - (1 - gain) * no_louder_than_the_noise(over * np.square(1 - gain), rate)


def with_lines(floor: torch.Tensor, lines: list[dict], begin: int, end: int) -> None:
    for line in lines:
        first, last = (max(begin, line["from"]), min(end, line["to"]))
        if first < last:
            here = floor[
                first - begin : last - begin,
                line["bin"] - LINE_WIDTH : line["bin"] + LINE_WIDTH + 1,
            ]
            here[:] = torch.maximum(here, card_tensor(line["near"]))


def low_level(power: np.ndarray, rate: int) -> np.ndarray:
    first, last = (int(hertz * SIZE / rate) for hertz in OPEN_BAND_HZ)
    return boxed(
        (10 * np.log10(power[:, first : max(first + 1, last)] + 1e-20)).mean(1), 3, 0
    )


def still_while_loud(
    power: np.ndarray, whole: np.ndarray, rate: int
) -> tuple[np.ndarray, np.ndarray]:
    frames, level = (loud_frames(power, whole, rate), low_level(power, rate))
    if len(frames) < OPEN_FEWEST:
        return (np.zeros(len(power), bool), level)
    nodes = np.arange(0, len(power), round(rate / HOP))
    near = [
        np.quantile(
            level[frames[np.argsort(np.abs(frames - at), kind="stable")[:OPEN_FRAMES]]],
            (OPEN_SHARE, STILL_SHARE),
        )
        for at in nodes
    ]
    lowest, higher = np.array(near)[
        np.minimum(
            np.round(np.arange(len(power)) * HOP / rate).astype(int), len(nodes) - 1
        )
    ].T
    return (higher - lowest < STILL_DB, lowest)


def telling_frames(
    power: np.ndarray,
    whole: np.ndarray,
    still: np.ndarray,
    lowest: np.ndarray,
    rate: int,
) -> np.ndarray:
    shut = still & (low_level(power, rate) < lowest - SHUT_DB)
    silent = np.zeros(len(whole), np.float32)
    for first, last in runs_of(~whole):
        silent[first:last] = last - first >= LEAST_RUN
    return (
        whole
        & (boxed(shut.astype(np.float32), SHUT_FRAMES, 0) == 0)
        & (boxed(silent, FADE_FRAMES, 0) == 0)
    )


def pressed_by(floor: torch.Tensor, lowest: np.ndarray, rate: int) -> torch.Tensor:
    first, last = (int(hertz * SIZE / rate) for hertz in OPEN_BAND_HZ)
    at_rest = (10 * torch.log10(floor[:, first : max(first + 1, last)] + 1e-20)).mean(
        1
    ) - MEAN_OVER_LOG_DB
    return 10 ** (
        (card_tensor(lowest) + MIDDLE_OVER_LOWEST_DB - at_rest).clamp(PRESSED_DB, 0)
        / 10
    )


def floors_of(
    power: np.ndarray,
    whole: np.ndarray,
    still: np.ndarray,
    lowest: np.ndarray,
    loud: np.ndarray,
    rate: int,
) -> list[dict]:
    level, telling = (
        in_bands(power, rate),
        telling_frames(power, whole, still, lowest, rate),
    )
    runs = quiet_runs(level, telling, ~(still & loud), rate)
    if not runs:
        return []
    rows = np.array([np.median(level[first:last], 0) for first, last in runs])
    rows = np.maximum(rows, EMPTY_DB)
    weights = np.array(
        [min(last - first, LONG_RUN) for first, last in runs], np.float64
    )
    spans = takes_among(rows, weights)
    middles = [
        middle_of(rows[first:last], weights[first:last]) for first, last in spans
    ]
    ends = [0]
    for at in range(1, len(spans)):
        ends.append(
            border(
                level,
                whole,
                runs[spans[at][0] - 1][1],
                runs[spans[at][0]][0],
                middles[at - 1],
                middles[at],
            )
        )
    ends.append(len(power))
    takes = []
    for at, (first, last) in enumerate(spans):
        among = [
            runs[index]
            for index in range(first, last)
            if (rows[index] - middles[at]).mean() < LOUDER_DB
        ]
        frames = (
            np.concatenate([np.arange(*run) for run in among])
            if among
            else np.empty(0, int)
        )
        known = len(frames) >= LEAST_FRAMES and (
            len(among) >= 2 or len(frames) >= LONG_RUN
        )
        if known:
            frames = grown(level, telling, among, ends[at], ends[at + 1], middles[at])
        takes.append(
            {
                "from": ends[at],
                "to": ends[at + 1],
                "known": bool(known),
                "runs": among,
                "frames": frames,
                "bands_db": middles[at],
            }
        )
    return takes


def open_floor(
    power: np.ndarray, whole: np.ndarray, still: np.ndarray, rate: int
) -> tuple[np.ndarray, torch.Tensor, torch.Tensor, slice] | None:
    frames = loud_frames(power, whole, rate)
    if len(frames) < OPEN_FEWEST:
        return None
    top, step = (under_the_lowest_tone(power, frames, rate), rate / HOP)
    nodes, rows, low = (
        np.unique(np.r_[np.arange(0, len(power), round(step)), len(power) - 1]),
        [],
        power[:, :top].copy(),
    )
    for at in nodes:
        near = frames[
            np.argsort(np.abs(frames - at), kind="stable")[
                : max(OPEN_FEWEST, int((np.abs(frames - at) <= OPEN_S * step).sum()))
            ]
        ]
        cut = int(OPEN_SHARE * len(near))
        rows.append(
            np.log(
                np.maximum(
                    still[at]
                    * np.partition(low[near], cut, axis=0)[cut]
                    / -np.log(1 - OPEN_SHARE),
                    TINY,
                )
            )
        )
    band = slice(
        int(OPEN_BAND_HZ[0] * SIZE / rate),
        max(
            int(OPEN_BAND_HZ[0] * SIZE / rate) + 1,
            min(top, int(OPEN_BAND_HZ[1] * SIZE / rate)),
        ),
    )
    return (
        nodes,
        card_tensor(np.array(rows, np.float32)),
        card_tensor(boxed(power[:, band].mean(1), 3, 0)),
        band,
    )


def comes_with_the_voice(
    floors: tuple[np.ndarray, torch.Tensor], opened: tuple, first: int, last: int
) -> tuple | None:
    nodes, rows, level, band = opened
    found = torch.log(
        floor_at(*floors, np.clip(nodes, first, last - 1))[:, band].mean(1)
    )
    louder = (
        torch.log(torch.exp(rows[:, band]).mean(1)) - found
        > OPEN_OVER_DB * np.log(10) / 10
    )
    louder &= card_tensor((nodes >= first) & (nodes < last))
    return (
        (nodes, torch.where(louder[:, None], rows, np.log(TINY)), level, band)
        if louder.any()
        else None
    )


def with_the_voice(floor: torch.Tensor, opened: tuple, first: int, last: int) -> None:
    nodes, rows, level, band = opened
    here, top = (floor_at(nodes, rows, np.arange(first, last)), rows.shape[1])
    is_open = level[first:last] > here[:, band].mean(1) * 10 ** (-OPEN_FALLS_DB / 10)
    floor[:, :top] = torch.where(
        is_open[:, None], torch.maximum(floor[:, :top], here), floor[:, :top]
    )


@card_on_card
def as_written(noise: torch.Tensor, audio: torch.Tensor) -> torch.Tensor:
    written = (noise * FULL_24).round() / FULL_24
    for first, last in runs_of(card_array(~(audio != 0).any(1))):
        if last - first >= SILENT_SAMPLES:
            written[first:last] = 0
    return written


@torch.inference_mode()
def noise_of(
    audio: np.ndarray,
    rate: int,
    depth_db: float = DEPTH_DB,
    sings: bool = True,
    only_the_floor: bool = False,
) -> Found:
    audio = np.asarray(audio, np.float64)
    if audio.ndim == 1:
        audio = audio[:, None]
    sound, depth = (card_tensor(audio), depths_at(rate, depth_db))
    heard = power_of(sound)
    power = card_array(heard)
    gains = np.full((0, BINS) if only_the_floor else power.shape, WHOLE, np.uint16)
    moments = np.minimum(
        np.round(np.arange(len(audio) // rate + 1) * rate / HOP).astype(int),
        len(power) - 1,
    )
    rows_at, known = (
        np.zeros((len(moments), BINS), np.float32),
        np.zeros(len(moments), bool),
    )
    whole = card_array(whole_frames(sound, len(power)))
    still, lowest = still_while_loud(power, whole, rate)
    loud = np.zeros(len(power), bool)
    loud[loud_frames(power, whole, rate)] = True
    takes = floors_of(power, whole, still, lowest, loud, rate)
    lines, opened = (
        (steady_lines(power, whole, rate), open_floor(power, whole, still, rate))
        if sings
        else ([], None)
    )
    told_of = takes or [
        {
            "from": 0,
            "to": len(power),
            "known": False,
            "runs": [],
            "frames": [],
            "bands_db": [],
        }
    ]
    for take in told_of:
        if take["to"] <= take["from"] or (not take["known"] and opened is None):
            continue
        nodes, rows = (
            floor_of_take(heard, take["frames"], take["from"], take["to"], rate)
            if take["known"]
            else (
                np.array([take["from"]]),
                torch.full((1, BINS), float(np.log(TINY)), device=heard.device),
            )
        )
        gated = (
            comes_with_the_voice((nodes, rows), opened, take["from"], take["to"])
            if opened
            else None
        )
        take["with_the_voice"] = gated is not None
        for first in range(take["from"], take["to"], CHUNK):
            last = min(first + CHUNK, take["to"])
            begin, end = (max(take["from"], first - PAD), min(take["to"], last + PAD))
            floor = floor_at(nodes, rows, np.arange(begin, end))
            pressed = still[begin:end] & loud[begin:end] & take["known"] & sings
            if pressed.any():
                quiet = card_tensor(np.flatnonzero(pressed))
                floor[quiet] *= pressed_by(
                    floor[quiet], lowest[begin:end][pressed], rate
                ).to(floor.dtype)[:, None]
            if gated:
                with_the_voice(floor, gated, begin, end)
            with_lines(floor, lines, begin, end)
            here = (moments >= first) & (moments < last)
            rows_at[here], known[here] = (
                card_array(floor[card_tensor(moments[here] - begin)]),
                take["known"],
            )
            if only_the_floor:
                continue
            gains[first:last] = in_steps(
                gains_at(
                    power[begin:end] / np.maximum(card_array(floor), TINY), depth, rate
                )[first - begin : last - begin]
            )
    noise = (
        audio[:0]
        if only_the_floor
        else np.stack(
            [taken_by(audio[:, channel], gains) for channel in range(audio.shape[1])], 1
        )
    )
    seconds = HOP / rate
    told = {
        "depth_db": depth_db,
        "under_the_lowest_tone_hz": (
            round(opened[1].shape[1] * rate / SIZE) if opened else None
        ),
        "takes": [
            {
                "from": round(take["from"] * seconds, 2),
                "to": round(take["to"] * seconds, 2),
                "known": take["known"],
                "with_the_voice": bool(take.get("with_the_voice")),
                "quiet_s": round(len(take["frames"]) * seconds, 2),
                "runs": len(take["runs"]),
                "bands_db": [round(float(level), 1) for level in take["bands_db"]],
            }
            for take in told_of
        ],
        "lines": [
            {
                "from": round(line["from"] * seconds, 2),
                "to": round(line["to"] * seconds, 2),
                "hertz": round(line["bin"] * rate / SIZE, 1),
                "db": round(line["db"], 1),
                "seen": "goes_on" not in line,
            }
            for line in lines
        ],
    }
    return Found(as_written(noise, audio), gains, told, rows_at, known)
