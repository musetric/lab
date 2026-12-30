# ruff: noqa: PLR0913, PLR2004
from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np
import torch

from musetric_toolkit.denoise_audio import tensors

SIZE, HOP, BLOCK = 4096, 1024, 256
WINDOW = np.hanning(SIZE + 1)[:-1].astype(np.float32)
SCALE = 2 / (SIZE * float(np.square(WINDOW).sum()))
BINS, CHUNK = SIZE // 2 + 1, 1500
WHOLE = 65535
FULL_24 = 2.0**23
DEPTH_DB = -20.0
SILENT_SAMPLES = 64

EDGES_HZ = 40 * 2 ** (np.arange(18) / 2)
EMPTY_DB, SMOOTH_FRAMES = -140.0, 5
BOTTOM_S, BOTTOM_SHARE, NODE_S = 8.0, 0.05, 1.0
OVER_BOTTOM_DB, BANDS_AT_BOTTOM, MEAN_OVER_BOTTOM_DB = 6.0, 0.85, 3.5
LEAST_RUN, SLOPE_DB = 4, 4.0
UNDER_LOUD_DB = 18.0
(
    DYING_HZ,
    DYING_BESIDE,
    DYING_STANDS,
    DYING_FALLS,
    DYING_LEAD_S,
    DYING_SHARE,
    HELD_NOTE_SHARE,
) = ((100.0, 5000.0), 8, 4.0, 10.0, 0.5, 0.1, 0.9)
GOING_PLACES, GOING_SHARE, GOING_AGREES_DB, PLACES_APART_S = 2, 0.5, 3.0, 2.0
ELSEWHERE_S, ELSEWHERE_FRAMES, ELSEWHERE_LEAST_S, ELSEWHERE_FALLS, ELSEWHERE_OPEN = (
    40.0,
    9,
    0.5,
    10.0,
    4.0,
)
TRUSTED_SHARE, TRUSTED_S = 0.5, 2.0

AGREE_DB, SPREAD_DB, MOST_COST, SPLIT_COST = 1.5, 2.0, 4.0, 60.0
LOUDER_DB, LEAST_FRAMES, LONG_RUN = 3.0, 12, 24
GROWS_DB, GROWS_MEAN_DB, GROWS_FRAMES = 9.0, 4.5, 3
NEAREST, NEAREST_S, FEWEST = 400, 25.0, 60
LOCAL, LOCAL_S, LOCAL_BINS = 60, 4.0, 25
LOW_HZ, LOW_TIMES, LOW_TIMES_SUNG = (120.0, 400.0), 2.0, 1.6
SUNG_HZ, SUNG_TIMES, SUNG_FRAMES, SUNG_LEAST = (120.0, 4000.0), 3.0, 3, 4
FEW_CELLS, IN_FEW_CELLS = 0.05, 0.5
DEEPER_HZ, DEEPER_DB = (110.0, 220.0), -10.0
QUANTILE, LINE_DB, TINY = 0.4, 3.0, 1e-16

LINES_TO_HZ, LINE_FRAMES, LINE_WINDOW_S, LINE_MOVES_DB, LINE_SPREAD_DB = (
    1000.0,
    9,
    0.8,
    3.0,
    2.0,
)
LINE_OVER_DB, VOICE_FALLS_DB, LINE_WIDTH = 6.0, 15.0, 2
GOES_ON_S, GOES_ON_AGREES_DB, GOES_ON_FALLS_DB, GOES_ON_SHARE, GOES_ON_TO_HZ = (
    10.0,
    3.0,
    3.0,
    0.05,
    150.0,
)
HUM_AT_LEAST_S, LINE_AT_LEAST_S, LINE_NEAR_S = 2.5, 8.0, 40.0

OPEN_UNDER_LOUD_DB, OPEN_SHARE, OPEN_S, OPEN_FEWEST = 30.0, 0.1, 8.0, 150
OPEN_OVER_DB, OPEN_FALLS_DB, OPEN_BAND_HZ = 12.0, 6.0, (40.0, 110.0)
LOWEST_TONE_DB, LOWEST_TONE_SHARE, UNDER_LOWEST_TONE, UNDER_TONE_HZ = (
    12.0,
    0.05,
    0.75,
    (60.0, 250.0),
)
STILL_SHARE, STILL_DB, SHUT_DB, SHUT_FRAMES, FADE_FRAMES, OPEN_FRAMES = (
    0.3,
    4.5,
    8.0,
    5,
    19,
    350,
)
MIDDLE_OVER_LOWEST_DB, MEAN_OVER_LOG_DB, PRESSED_DB = 2.0, 2.5, -15.0
SILENCE_IS_A_CUT = 100.0
RULE_SHARE = (
    (130, 1),
    (170, 0),
    (5250, 0),
    (5450, 1),
    (6200, 1),
    (6800, 0),
    (10000, 0),
    (11000, 1),
)
BOUND_DB, BOUND_FRAMES = 0.0, 5
MOST_TAKEN_DB, MOST_TAKEN_HZ, MOST_TAKEN_PATCH = 3.0, (150.0, 220.0), (9, 5)
CELL, CELL_SUNG = 9.0, 5.0
TONES = ((3, 5.5), (5, 4.2), (11, 2.8), (21, 2.2))
HELD_FRAMES, HELD_SHARE, HELD_SCALE, HELD_LINE = 9, 0.3, 0.369, 4.0
VALLEY = 0.25
PATCHES = (
    (1, 9, 0.414, 6.2, 0, 28),
    (3, 9, 0.576, 3.6, 0, 28),
    (1, 33, 0.322, 3.4, 24, BINS),
    (3, 33, 0.506, 2.2, 24, BINS),
    (5, 129, 0.581, 1.6, 64, BINS),
)
KEPT_POWER = 0.25
USUAL_DB, OVER_USUAL_DB, USUAL_PATCH = 6.0, 10.0, (9, 3)
USUAL_TO_HZ, BESIDE_THE_VOICE_S = 100.0, 0.3
PAD = 24


@dataclass
class Found:
    noise: np.ndarray
    gains: np.ndarray
    told: dict = field(default_factory=dict)
    floor: np.ndarray | None = None
    known: np.ndarray | None = None


def frames_of(length: int) -> int:
    return length // HOP + 1


def spectrum(wave: np.ndarray, first: int, last: int) -> np.ndarray:
    begin = first * HOP - SIZE // 2
    piece = wave[max(0, begin) : (last - 1) * HOP + SIZE // 2]
    piece = np.pad(piece, (max(0, -begin), 0))
    piece = np.pad(piece, (0, max(0, (last - first - 1) * HOP + SIZE - len(piece))))
    return np.fft.rfft(
        np.lib.stride_tricks.sliding_window_view(piece, SIZE)[::HOP] * WINDOW, axis=1
    ).astype(np.complex64)


@tensors.on_card
def power_of(audio: torch.Tensor) -> torch.Tensor:
    count, shape, rows = (
        frames_of(len(audio)),
        tensors.tensor(WINDOW).to(torch.float64),
        [],
    )
    for first in range(0, count, CHUNK * 4):
        frames = (
            tensors.frames_at(
                audio, first, min(first + CHUNK * 4, count), SIZE, HOP
            ).to(torch.float64)
            * shape
        )
        rows.append(
            tensors.energy(torch.fft.rfft(frames, dim=2).to(torch.complex64))
            * (SCALE / audio.shape[1])
        )
    return torch.cat(rows)


@tensors.on_card
def boxed(values: torch.Tensor, count: int, axis: int) -> torch.Tensor:
    return tensors.boxed(values, count, axis)


def runs_of(marks: np.ndarray) -> list[tuple[int, int]]:
    edges = np.flatnonzero(np.diff(np.r_[0, marks.astype(np.int8), 0]))
    return [
        (int(first), int(last))
        for first, last in zip(edges[::2], edges[1::2], strict=False)
    ]


@tensors.on_card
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
    dead = tensors.padded((~live).cumsum(0), 1, 0, 0, "zero")
    at = torch.arange(count, device=audio.device) * HOP // BLOCK
    first, last = at - SIZE // 2 // BLOCK, at + SIZE // 2 // BLOCK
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


def quiet_runs(
    level: np.ndarray, whole: np.ndarray, at_rest: np.ndarray, rate: int
) -> list[tuple[int, int]]:
    count, step = len(level), rate / HOP
    reach, every = round(BOTTOM_S * step), max(1, round(NODE_S * step))
    nodes, bottoms = [], []
    for at in range(0, count, every):
        near = slice(max(0, at - reach), at + reach + 1)
        among = level[near][whole[near] & at_rest[near]]
        if len(among) >= LEAST_RUN:
            nodes.append(at)
            bottoms.append(np.quantile(among, BOTTOM_SHARE, axis=0))
    if not nodes:
        return []
    bottom = np.array(bottoms)[
        np.abs(np.arange(count)[:, None] - np.array(nodes)).argmin(1)
    ]
    heard = bottom > EMPTY_DB
    over = np.where(heard, level - bottom, 0)
    least = np.maximum(heard.sum(1), 1)
    middle = 10 * np.log10((10 ** (level[:, 4:14] / 10)).sum(1) + 1e-20)
    loud = np.quantile(middle[whole], 0.95) if whole.any() else 0
    calm = (
        whole
        & (heard.sum(1) >= 4)
        & (((over < OVER_BOTTOM_DB) & heard).sum(1) >= BANDS_AT_BOTTOM * least)
        & (over.sum(1) / least < MEAN_OVER_BOTTOM_DB)
        & (middle < loud - UNDER_LOUD_DB)
    )
    kept = []
    for first, last in runs_of(calm):
        if last - first < LEAST_RUN:
            continue
        third = max(1, (last - first) // 3)
        slope = np.median(
            level[last - third : last] - level[first : first + third], 0
        ).mean()
        if last - first >= LONG_RUN or abs(slope) < SLOPE_DB:
            kept.append((first, last))
    return kept


def middle_near(rows: np.ndarray) -> np.ndarray:
    return np.median(
        np.lib.stride_tricks.sliding_window_view(
            np.pad(rows, ((0, 0), (DYING_BESIDE, DYING_BESIDE)), mode="edge"),
            2 * DYING_BESIDE + 1,
            1,
        ),
        2,
    )


def standing_out(rows: np.ndarray) -> np.ndarray:
    return rows > DYING_STANDS * middle_near(rows)


def goes_on_in(rows: np.ndarray, stands: np.ndarray, places: np.ndarray) -> np.ndarray:
    level = np.where(stands, 10 * np.log10(rows + 1e-30), np.nan)
    seen = np.array([stands[places == place].any(0) for place in np.unique(places)])
    often = seen.sum(0) >= max(GOING_PLACES, GOING_SHARE * len(seen))
    agree = np.zeros(rows.shape[1], bool)
    if often.any():
        agree[often] = (
            np.nanmedian(np.abs(level[:, often] - np.nanmedian(level[:, often], 0)), 0)
            < GOING_AGREES_DB
        )
    return often & agree


def without_dying_notes(
    power: np.ndarray, runs: list[tuple[int, int]], rate: int
) -> list[tuple[int, int]]:
    if not runs:
        return runs
    band, lead = slice(
        *np.searchsorted(np.arange(BINS) * rate / SIZE, DYING_HZ)
    ), round(DYING_LEAD_S * rate / HOP)
    rows = np.array([power[first:last, band].mean(0) for first, last in runs])
    places = np.cumsum(
        [0]
        + [
            begins - ends > PLACES_APART_S * rate / HOP
            for (_, ends), (begins, _) in itertools.pairwise(runs)
        ]
    )
    goes_on, kept, step = (
        goes_on_in(rows, standing_out(rows), places),
        [],
        ELSEWHERE_FRAMES // 2,
    )
    level = np.stack(
        [
            power[at : at + ELSEWHERE_FRAMES, band].mean(0)
            for at in range(0, max(1, len(power) - ELSEWHERE_FRAMES + 1), step)
        ]
    )
    beside, near = middle_near(level), round(ELSEWHERE_S * rate / HOP / step)
    for first, last in runs:
        before = power[max(0, first - lead) : max(1, first - 2), band]
        before = np.quantile(before, 0.75, axis=0)
        before = np.lib.stride_tricks.sliding_window_view(
            np.pad(before * standing_out(before[None])[0], 1, mode="edge"), 3
        ).max(1)
        for begin in range(first, last - LEAST_RUN + 1):
            row = power[begin:last, band].mean(0)
            around = slice(max(0, begin // step - near), begin // step + near)
            lower = (level[around] * ELSEWHERE_FALLS < row) & (
                beside[around] * ELSEWHERE_OPEN > middle_near(row[None])[0]
            )
            falls = lower.sum(0) * step * HOP / rate > ELSEWHERE_LEAST_S
            stands = standing_out(row[None])[0]
            held, dies = stands & falls & ~goes_on, stands & (
                before > DYING_FALLS * row
            ) & (falls | ~goes_on)
            if (
                row[dies].sum() <= DYING_SHARE * row.sum()
                and row[held].sum() <= HELD_NOTE_SHARE * row.sum()
            ):
                kept.append((begin, last))
                break
    return kept


def middle_of(rows: np.ndarray, weights: np.ndarray) -> np.ndarray:
    order = np.argsort(rows, axis=0)
    summed = np.cumsum(weights[order], 0)
    at = (summed < 0.4 * summed[-1]).sum(0)
    return np.take_along_axis(rows, np.take_along_axis(order, at[None], 0), 0)[0]


def cost_of(rows: np.ndarray, weights: np.ndarray) -> float:
    away = np.maximum(np.abs(rows - middle_of(rows, weights)) - AGREE_DB, 0) / SPREAD_DB
    return float((weights * np.minimum(np.square(away).mean(1), MOST_COST)).sum())


def takes_among(
    rows: np.ndarray, weights: np.ndarray, first: int = 0
) -> list[tuple[int, int]]:
    count = len(rows)
    if count >= 2:
        whole = cost_of(rows, weights)
        if whole > SPLIT_COST:
            gains = [
                whole
                - cost_of(rows[:at], weights[:at])
                - cost_of(rows[at:], weights[at:])
                for at in range(1, count)
            ]
            at = int(np.argmax(gains)) + 1
            if gains[at - 1] > SPLIT_COST:
                return takes_among(rows[:at], weights[:at], first) + takes_among(
                    rows[at:], weights[at:], first + at
                )
    return [(first, first + count)]


def border(
    level: np.ndarray,
    whole: np.ndarray,
    ends: int,
    begins: int,
    before: np.ndarray,
    after: np.ndarray,
) -> int:
    if begins <= ends:
        return begins
    silent = np.flatnonzero(~whole[ends:begins])
    differ = np.abs(before - after) > 3
    if not differ.any():
        return (
            ends + int(silent[len(silent) // 2])
            if len(silent)
            else (ends + begins) // 2
        )
    between = level[ends:begins][:, differ]
    old = np.minimum(np.abs(between - before[differ]), 10).mean(1)
    new = np.minimum(np.abs(between - after[differ]), 10).mean(1)
    wrong = np.r_[0, np.cumsum(old)] + np.r_[np.cumsum(new[::-1])[::-1], 0]
    if len(silent) and wrong[silent].min() < wrong.min() + SILENCE_IS_A_CUT:
        good = silent[wrong[silent] < wrong[silent].min() + 1]
        return ends + int(good[len(good) // 2])
    return ends + int(np.argmin(wrong))


def smoothed(floors: torch.Tensor) -> torch.Tensor:
    raw = torch.log(floors.clamp(min=TINY))
    near = (
        tensors.padded(raw, 4, 4, 1).unfold(1, 9, 1).sort(2).values[:, :, 2:7].mean(2)
    )
    line = raw - near > LINE_DB * np.log(10) / 10
    wide = line | line.roll(1, 1) | line.roll(-1, 1)
    even = tensors.padded(torch.where(wide, near, raw), 2, 2, 1).unfold(1, 5, 1).mean(2)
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
        power[tensors.tensor(frames)]
        .kthvalue(int(QUANTILE * len(frames)) + 1, 0)
        .values
    )
    return (lowest.to(torch.float64) / -np.log(1 - QUANTILE)).clamp(min=TINY)


def evened(log_ratio: torch.Tensor) -> torch.Tensor:
    half = LOCAL_BINS // 2
    wide = (
        tensors.padded(log_ratio, half, half, 1, "reflect")
        .unfold(1, LOCAL_BINS, 1)
        .sort(2)
        .values[:, :, half]
    )
    return tensors.padded(wide, 4, 4, 1).unfold(1, 9, 1).mean(2)


def floor_of_take(
    power: torch.Tensor, frames: np.ndarray, first: int, last: int, rate: int
) -> tuple[np.ndarray, torch.Tensor]:
    every, reach = round(rate / HOP), NEAREST_S * rate / HOP
    nodes = np.unique(np.r_[np.arange(first, last, every), last - 1])
    places, among = [], {}
    for at in nodes:
        away = np.abs(frames - at)
        order = np.argsort(away, kind="stable")[:NEAREST]
        far = np.sort(frames[order[: max(FEWEST, int((away[order] <= reach).sum()))]])
        near = np.sort(frames[order[:LOCAL]])
        near = near[np.abs(near - at) <= LOCAL_S * rate / HOP + np.abs(near - at).min()]
        key = far[0], far[-1], len(far), near[0], near[-1], len(near)
        places.append(among.setdefault(key, (len(among), far, near))[0])
    shapes = torch.stack([quantile_floor(power, far) for _, far, _ in among.values()])
    rows, local = smoothed(shapes), [
        (row, near)
        for row, far, near in among.values()
        if LEAST_FRAMES <= len(near) < len(far)
    ]
    if local:
        here = tensors.tensor(np.array([row for row, _ in local]))
        rows[here] += evened(
            torch.log(torch.stack([quantile_floor(power, near) for _, near in local]))
            - torch.log(shapes[here])
        )
    return nodes, rows[tensors.tensor(np.array(places))].to(torch.float32)


def floor_at(nodes: np.ndarray, rows: torch.Tensor, at: np.ndarray) -> torch.Tensor:
    if len(nodes) == 1:
        return torch.exp(rows).repeat(len(at), 1)
    right = np.clip(np.searchsorted(nodes, at), 1, len(nodes) - 1)
    share = tensors.tensor(
        np.clip(
            (at - nodes[right - 1]) / np.maximum(nodes[right] - nodes[right - 1], 1),
            0,
            1,
        ).astype(np.float32)
    )[:, None]
    return torch.exp(
        rows[tensors.tensor(right - 1)] * (1 - share)
        + rows[tensors.tensor(right)] * share
    )


def steady_lines(power: np.ndarray, whole: np.ndarray, rate: int) -> list[dict]:
    hertz = np.arange(BINS) * rate / SIZE
    top, window = int(np.searchsorted(hertz, LINES_TO_HZ)), round(
        LINE_WINDOW_S * rate / HOP
    )
    if len(power) < window:
        return []
    held = 10 * np.log10(boxed(power[:, : top + 12], LINE_FRAMES, 0) + 1e-20)
    voice = 10 * np.log10(
        boxed(power[:, (hertz >= 200) & (hertz < 4000)].sum(1), 3, 0) + 1e-20
    )
    views, cut = tensors.tensor(held[:, :top]).unfold(0, window, 1), window // 4
    level, still = np.empty((len(views), top), np.float32), np.empty(
        (len(views), top), bool
    )
    for first in range(0, len(views), CHUNK):
        some = views[first : first + CHUNK].sort(2).values
        level[first : first + CHUNK] = tensors.array(some[:, :, window // 2])
        still[first : first + CHUNK] = tensors.array(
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
                and abs(about - spans[-1][2]) < 2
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


def going_on(
    lines: list[dict], held: np.ndarray, whole: np.ndarray, rate: int
) -> list[dict]:
    most, between, top = GOES_ON_S * rate / HOP, [], GOES_ON_TO_HZ * SIZE / rate
    for line in lines:
        if line["bin"] > top:
            continue
        after = [
            other
            for other in lines
            if other["from"] >= line["to"]
            and other["from"] - line["to"] <= most
            and abs(other["bin"] - line["bin"]) <= 1
            and abs(other["db"] - line["db"]) < GOES_ON_AGREES_DB
        ]
        if not after:
            continue
        other = min(after, key=lambda one: one["from"])
        gap = slice(line["to"], other["from"])
        level = held[
            gap, min(line["bin"], other["bin"]) : max(line["bin"], other["bin"]) + 1
        ].max(1)
        if (
            len(level)
            and whole[gap].all()
            and np.quantile(level, GOES_ON_SHARE)
            > min(line["db"], other["db"]) - GOES_ON_FALLS_DB
        ):
            near = (
                np.maximum(line["near"], other["near"])
                if line["bin"] == other["bin"]
                else line["near"]
            )
            between.append(
                {
                    "from": gap.start,
                    "to": gap.stop,
                    "bin": line["bin"],
                    "db": line["db"],
                    "near": near,
                    "goes_on": True,
                }
            )
            if other["bin"] != line["bin"]:
                between.append(
                    {
                        **between[-1],
                        "bin": other["bin"],
                        "db": other["db"],
                        "near": other["near"],
                    }
                )
    return [
        line
        for line in lines + between
        if held_long_enough(line, lines + between, top, rate)
    ]


def held_long_enough(line: dict, lines: list[dict], top: float, rate: int) -> bool:
    near = LINE_NEAR_S * rate / HOP
    first, last = int(line["from"] - near), int(line["to"] + near)
    seen = np.zeros(last - first, bool)
    for other in lines:
        if (
            abs(other["bin"] - line["bin"]) <= 1
            and abs(other["db"] - line["db"]) < GOES_ON_AGREES_DB
        ):
            seen[max(0, other["from"] - first) : max(0, other["to"] - first)] = True
    return seen.sum() * HOP / rate >= (
        HUM_AT_LEAST_S if line["bin"] <= top else LINE_AT_LEAST_S
    )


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
    right, share = np.minimum(left + 1, low.shape[1] - 1), (at - left).astype(
        np.float32
    )
    return (low[:, left] * (1 - share) + low[:, right] * share) / scale


def lower_share(rate: int, bounds: tuple[float, float]) -> np.ndarray:
    return np.interp(
        np.log(np.maximum(np.arange(BINS), 1) * rate / SIZE), np.log(bounds), (1.0, 0.0)
    ).astype(np.float32)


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


def depths_at(rate: int, depth_db: float) -> np.ndarray:
    return 10 ** ((depth_db + DEEPER_DB * lower_share(rate, DEEPER_HZ)) / 20)


def on_both_sides(held: np.ndarray, frames: int) -> np.ndarray:
    by = frames // 2
    if not by or len(held) <= by:
        return held
    before, after = np.vstack([np.repeat(held[:1], by, 0), held[:-by]]), np.vstack(
        [held[by:], np.repeat(held[-1:], by, 0)]
    )
    return np.minimum(before, after)


def held_lines(over: np.ndarray) -> np.ndarray:
    half, cut = HELD_FRAMES // 2, round(HELD_SHARE * (HELD_FRAMES - 1))
    seen = np.lib.stride_tricks.sliding_window_view(
        np.pad(over, ((half, half), (0, 0)), mode="edge"), HELD_FRAMES, 0
    )
    return np.partition(seen, cut, axis=2)[:, :, cut] / HELD_SCALE


def under_singing(over: np.ndarray, asked: np.ndarray) -> np.ndarray:
    return np.where(
        (over > CELL_SUNG * asked) | (held_lines(over) > HELD_LINE * asked), over, 1
    )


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
    held = np.sqrt(np.minimum(1, 10 ** (MOST_TAKEN_DB / 10) / np.maximum(near, 1e-9)))
    share[:, :top] = 1 - (1 - held) * lower_share(rate, MOST_TAKEN_HZ)[:top]
    return share


def gains_at(over: np.ndarray, depth: np.ndarray, rate: int) -> np.ndarray:
    low = lower_share(rate, LOW_HZ)[None]
    most, sung = in_the_rests(over, 1 + (LOW_TIMES - 1) * low), sung_moments(over, rate)
    for first, last in runs_of(sung):
        begin, end = max(0, first - HELD_FRAMES), min(len(over), last + HELD_FRAMES)
        most[first:last] = under_singing(
            over[begin:end], 1 + (LOW_TIMES_SUNG - 1) * low
        )[first - begin : last - begin]
    sound = np.maximum(most - 1, 0)
    gain = np.maximum(depth, (sound / (1 + sound)) ** KEPT_POWER)
    return 1 - (1 - gain) * no_louder_than_the_noise(over * np.square(1 - gain), rate)


def with_lines(floor: torch.Tensor, lines: list[dict], begin: int, end: int) -> None:
    for line in lines:
        first, last = max(begin, line["from"]), min(end, line["to"])
        if first < last:
            here = floor[
                first - begin : last - begin,
                line["bin"] - LINE_WIDTH : line["bin"] + LINE_WIDTH + 1,
            ]
            here[:] = torch.maximum(here, tensors.tensor(line["near"]))


def in_steps(gain: np.ndarray) -> np.ndarray:
    return np.round(gain * WHOLE).astype(np.uint16)


def taken_by(wave: np.ndarray, gains: np.ndarray) -> np.ndarray:
    made, whole = np.zeros(len(wave) + 2 * SIZE, np.float64), float(
        np.square(WINDOW).sum() / HOP
    )
    for first in range(0, len(gains), CHUNK):
        some = gains[first : first + CHUNK]
        if (some == WHOLE).all():
            continue
        parts = np.fft.irfft(
            spectrum(wave, first, first + len(some))
            * ((WHOLE - some.astype(np.float32)) / WHOLE),
            SIZE,
            axis=1,
        )
        for at, part in enumerate(parts, first):
            made[at * HOP + SIZE // 2 : at * HOP + SIZE // 2 + SIZE] += part * WINDOW
    return made[SIZE : SIZE + len(wave)] / whole


def through(wave: np.ndarray, gains: np.ndarray) -> np.ndarray:
    return wave - np.stack(
        [taken_by(wave[:, channel], gains) for channel in range(wave.shape[1])], 1
    )


def too_deep(noise: np.ndarray, wave: np.ndarray, least: np.ndarray) -> np.ndarray:
    count = frames_of(len(wave))
    cells = np.zeros((count, BINS), bool)
    for first in range(0, count, CHUNK):
        last = min(first + CHUNK, count)
        source = spectrum(wave, first, last)
        cells[first:last] = np.abs(
            source - spectrum(noise, first, last)
        ) < least * np.abs(source)
    return cells


def given_back(
    noise: np.ndarray, wave: np.ndarray, cells: np.ndarray, least: np.ndarray
) -> np.ndarray:
    given, whole = np.zeros(len(wave) + 2 * SIZE, np.float64), float(
        np.square(WINDOW).sum() / HOP
    )
    for first in range(0, len(cells), CHUNK):
        some = cells[first : first + CHUNK]
        source = spectrum(wave, first, first + len(some))
        back = np.where(
            some,
            least * source - (source - spectrum(noise, first, first + len(some))),
            0,
        )
        for at, part in enumerate(np.fft.irfft(back, SIZE, axis=1), first):
            given[at * HOP + SIZE // 2 : at * HOP + SIZE // 2 + SIZE] += part * WINDOW
    return noise - given[SIZE : SIZE + len(wave)] / whole


def rule_and_network(rule: np.ndarray, network: np.ndarray, rate: int) -> np.ndarray:
    size = 2 ** int(np.ceil(np.log2(rule.shape[-1] + rate)))
    hertz, share = zip(*RULE_SHARE, strict=False)
    share = np.interp(
        np.log(np.maximum(np.fft.rfftfreq(size, 1 / rate), 1)), np.log(hertz), share
    )
    return np.fft.irfft(
        np.fft.rfft(rule, size) * share + np.fft.rfft(network, size) * (1 - share), size
    )[..., : rule.shape[-1]]


def in_thirds_of_an_octave(power: np.ndarray) -> np.ndarray:
    at = np.arange(BINS)
    first = np.clip(np.minimum(np.floor(at * 2 ** (-1 / 6)), at - 1), 0, None).astype(
        int
    )
    last = (
        np.minimum(np.maximum(np.ceil(at * 2 ** (1 / 6)), at + 1), BINS - 1).astype(int)
        + 1
    )
    summed = np.concatenate(
        [np.zeros((len(power), 1)), np.cumsum(power, 1, dtype=np.float64)], 1
    )
    return ((summed[:, last] - summed[:, first]) / (last - first)).astype(np.float32)


def bound_by_the_floor(noise: np.ndarray, found: Found, rate: int) -> np.ndarray:
    taken = boxed(in_thirds_of_an_octave(power_of(noise)), BOUND_FRAMES, 0)
    moments = np.minimum(
        np.round(np.arange(len(found.floor)) * rate / HOP), len(taken) - 1
    )
    at = np.interp(np.arange(len(taken)), moments, np.arange(len(moments)))
    floor, before = np.log(
        np.maximum(in_thirds_of_an_octave(found.floor), TINY)
    ), np.minimum(at.astype(int), max(0, len(moments) - 2))
    after, share = (
        np.minimum(before + 1, len(moments) - 1),
        (at - before).astype(np.float32)[:, None],
    )
    most = np.exp(floor[before] * (1 - share) + floor[after] * share) * 10 ** (
        BOUND_DB / 10
    )
    gain = np.sqrt(np.minimum(1, most / np.maximum(taken, TINY)))
    gain[~found.known[np.round(at).astype(int)]] = 1
    return in_steps(gain)


def not_too_deep(
    network: np.ndarray, parts: np.ndarray, rate: int, depth_db: float = DEPTH_DB
) -> np.ndarray:
    least, out = depths_at(rate, depth_db), np.empty(network.shape)
    for side in range(network.shape[1]):
        cells = too_deep(network[:, side].sum(0), parts[:, side].sum(0), least)
        for at in range(len(network)):
            out[at, side] = given_back(network[at, side], parts[at, side], cells, least)
    return out


def the_two_together(
    network: np.ndarray,
    rule: np.ndarray,
    parts: np.ndarray,
    found: Found,
    rate: int,
    depth_db: float = DEPTH_DB,
) -> np.ndarray:
    held = not_too_deep(network, parts, rate, depth_db)
    gains = bound_by_the_floor(held.sum(0).T, found, rate)
    return rule_and_network(
        rule, np.stack([through(part.T, gains).T for part in held]), rate
    )


def low_level(power: np.ndarray, rate: int) -> np.ndarray:
    first, last = (int(hertz * SIZE / rate) for hertz in OPEN_BAND_HZ)
    return boxed(
        (10 * np.log10(power[:, first : max(first + 1, last)] + 1e-20)).mean(1), 3, 0
    )


def loud_frames(power: np.ndarray, whole: np.ndarray, rate: int) -> np.ndarray:
    hertz = np.arange(BINS) * rate / SIZE
    voice = power[:, (hertz >= 200) & (hertz < 4000)].sum(1)
    return (
        np.flatnonzero(
            whole
            & (
                voice
                > np.quantile(voice[whole], 0.95) * 10 ** (-OPEN_UNDER_LOUD_DB / 10)
            )
        )
        if whole.any()
        else np.empty(0, int)
    )


def still_while_loud(
    power: np.ndarray, whole: np.ndarray, rate: int
) -> tuple[np.ndarray, np.ndarray]:
    frames, level = loud_frames(power, whole, rate), low_level(power, rate)
    if len(frames) < OPEN_FEWEST:
        return np.zeros(len(power), bool), level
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
    return higher - lowest < STILL_DB, lowest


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
        (tensors.tensor(lowest) + MIDDLE_OVER_LOWEST_DB - at_rest).clamp(PRESSED_DB, 0)
        / 10
    )


def floors_of(
    power: np.ndarray,
    whole: np.ndarray,
    still: np.ndarray,
    lowest: np.ndarray,
    loud: np.ndarray,
    rate: int,
    sings: bool = True,
) -> list[dict]:
    level, telling = in_bands(power, rate), telling_frames(
        power, whole, still, lowest, rate
    )
    found = quiet_runs(level, telling, ~(still & loud), rate)
    runs = without_dying_notes(power, found, rate) if sings else found
    if not runs:
        return []
    telling, rested = telling.copy(), np.zeros(len(power), bool)
    for first, last in found:
        telling[first:last], rested[first:last] = False, True
    for first, last in runs:
        telling[first:last] = True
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
        here, step = rested[ends[at] : ends[at + 1]], rate / HOP
        kept = (here & telling[ends[at] : ends[at + 1]]).sum()
        trusted = kept >= min(TRUSTED_SHARE * here.sum(), TRUSTED_S * step)
        known = (
            trusted
            and len(frames) >= LEAST_FRAMES
            and (len(among) >= 2 or len(frames) >= LONG_RUN)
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


def lowest_tone(power: np.ndarray, open_frames: np.ndarray, rate: int) -> float:
    hertz = np.arange(BINS) * rate / SIZE
    top = int(1000 * SIZE / rate)
    voice = power[open_frames][:, (hertz >= 200) & (hertz < 4000)].sum(1)
    some = power[
        open_frames[voice > np.quantile(voice, 0.95) * 10 ** (-LOWEST_TONE_DB / 10)],
        :top,
    ] * (hertz[:top] >= UNDER_TONE_HZ[0])
    strong = some > some.max(1, keepdims=True) * 10 ** (-LOWEST_TONE_DB / 10)
    return float(np.quantile(hertz[strong.argmax(1)], LOWEST_TONE_SHARE))


def under_the_lowest_tone(power: np.ndarray, open_frames: np.ndarray, rate: int) -> int:
    return round(
        float(
            np.clip(
                lowest_tone(power, open_frames, rate) * UNDER_LOWEST_TONE,
                *UNDER_TONE_HZ,
            )
        )
        * SIZE
        / rate
    )


def open_floor(
    power: np.ndarray, whole: np.ndarray, still: np.ndarray, rate: int
) -> tuple[np.ndarray, torch.Tensor, torch.Tensor, slice] | None:
    frames = loud_frames(power, whole, rate)
    if len(frames) < OPEN_FEWEST:
        return None
    top, step = under_the_lowest_tone(power, frames, rate), rate / HOP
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
        tensors.tensor(np.array(rows, np.float32)),
        tensors.tensor(boxed(power[:, band].mean(1), 3, 0)),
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
    louder &= tensors.tensor((nodes >= first) & (nodes < last))
    return (
        (nodes, torch.where(louder[:, None], rows, np.log(TINY)), level, band)
        if louder.any()
        else None
    )


def with_the_voice(floor: torch.Tensor, opened: tuple, first: int, last: int) -> None:
    nodes, rows, level, band = opened
    here, top = floor_at(nodes, rows, np.arange(first, last)), rows.shape[1]
    is_open = level[first:last] > here[:, band].mean(1) * 10 ** (-OPEN_FALLS_DB / 10)
    floor[:, :top] = torch.where(
        is_open[:, None], torch.maximum(floor[:, :top], here), floor[:, :top]
    )


def usual_lows_out(
    noise: np.ndarray, audio: np.ndarray, found: Found, rate: int
) -> np.ndarray:
    power = power_of(audio)
    sung = loud_frames(power, whole_frames(audio, len(power)), rate)
    if len(sung) < OPEN_FEWEST or not found.known.any():
        return noise
    last = int(min(USUAL_TO_HZ, lowest_tone(power, sung, rate)) * SIZE / rate)
    second = np.minimum(
        np.round(np.arange(len(power)) * HOP / rate).astype(int), len(found.known) - 1
    )
    frames, bins = USUAL_PATCH
    heard, usual = (
        boxed(boxed(rows[:, : last + bins], frames, 0), bins, 1)[:, :last]
        for rows in (power, found.floor[second])
    )
    over = 10 * np.log10(np.maximum(heard, TINY) / np.maximum(usual, TINY))
    stays = np.ones_like(power)
    singing = np.zeros((len(power), 1))
    singing[sung] = 1
    beside = np.minimum(
        boxed(singing, 2 * round(BESIDE_THE_VOICE_S * rate / HOP) + 1, 0) * frames, 1
    )
    stays[:, :last] = (
        np.clip((over - USUAL_DB) / (OVER_USUAL_DB - USUAL_DB), 0, 1) * beside
    )
    stays[~found.known[second]] = 1
    return audio - through(audio - noise, in_steps(stays))


@tensors.on_card
def as_written(noise: torch.Tensor, audio: torch.Tensor) -> torch.Tensor:
    written = (noise * FULL_24).round() / FULL_24
    for first, last in runs_of(tensors.array(~(audio != 0).any(1))):
        if last - first >= SILENT_SAMPLES:
            written[first:last] = 0
    return written


def floor_of(
    audio: np.ndarray, rate: int, sings: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    found = noise_of(audio, rate, sings=sings, only_the_floor=True)
    return found.floor, found.known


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
    sound, depth = tensors.tensor(audio), depths_at(rate, depth_db)
    heard = power_of(sound)
    power = tensors.array(heard)
    gains = np.full((0, BINS) if only_the_floor else power.shape, WHOLE, np.uint16)
    moments = np.minimum(
        np.round(np.arange(len(audio) // rate + 1) * rate / HOP).astype(int),
        len(power) - 1,
    )
    rows_at, known = np.zeros((len(moments), BINS), np.float32), np.zeros(
        len(moments), bool
    )
    whole = tensors.array(whole_frames(sound, len(power)))
    still, lowest = still_while_loud(power, whole, rate)
    loud = np.zeros(len(power), bool)
    loud[loud_frames(power, whole, rate)] = True
    takes = floors_of(power, whole, still, lowest, loud, rate, sings)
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
            begin, end = max(take["from"], first - PAD), min(take["to"], last + PAD)
            floor = floor_at(nodes, rows, np.arange(begin, end))
            pressed = still[begin:end] & loud[begin:end] & take["known"] & sings
            if pressed.any():
                quiet = tensors.tensor(np.flatnonzero(pressed))
                floor[quiet] *= pressed_by(
                    floor[quiet], lowest[begin:end][pressed], rate
                ).to(floor.dtype)[:, None]
            if gated:
                with_the_voice(floor, gated, begin, end)
            with_lines(floor, lines, begin, end)
            here = (moments >= first) & (moments < last)
            rows_at[here], known[here] = (
                tensors.array(floor[tensors.tensor(moments[here] - begin)]),
                take["known"],
            )
            if only_the_floor:
                continue
            gains[first:last] = in_steps(
                gains_at(
                    power[begin:end] / np.maximum(tensors.array(floor), TINY),
                    depth,
                    rate,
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
