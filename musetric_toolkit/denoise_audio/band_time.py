# ruff: noqa: PLR2004
from dataclasses import dataclass
from itertools import pairwise

import numpy as np
import torch
from torch.nn.functional import avg_pool1d, max_pool1d

RATE = 44100
REACH, HERTZ, SMOOTH = 1.0, (180.0, 4000.0), 301
SHORTEST, REST_EDGE = 1.2, 0.05
DRIFT, SAME, TOLD_FROM = 1e-4, 0.001, 100.0
FIRST_SOUND, LAST_FOLLOWED = 0.002, 0.01
SILENT_DB, SILENT_S, HOP = -65.0, 1.0, 1024
COPIED_HZ, SOFT_HZ, COPIED, NEAR = (500, 1000, 2000, 4000), 200, 0.9, 0.3

Stretch = tuple[float, float]


@dataclass
class Take:
    start: float
    end: float
    late: float
    pieces: int
    told: float
    halves: tuple[float, float]

    @property
    def holds(self) -> bool:
        return self.told > TOLD_FROM and abs(self.halves[0] - self.halves[1]) <= SAME


def pieces_of(rests: list[Stretch]) -> list[Stretch]:
    pieces = []
    for left, right in rests:
        start, end = left + REST_EDGE, right - REST_EDGE
        count = int((end - start) / SHORTEST)
        if count:
            edges = np.linspace(start, end, count + 1).tolist()
            pieces += list(pairwise(edges))
    return pieces


def told_by(
    voice: np.ndarray, band: np.ndarray, pieces: list[Stretch], device: str = "cpu"
) -> tuple[list[Stretch], torch.Tensor]:
    most, length = int(REACH * RATE), min(len(voice), len(band))
    lags = torch.arange(-most, most + 1, device=device)
    kept, rows = [], []

    def even(sound: np.ndarray, count: int) -> torch.Tensor:
        lines = torch.fft.rfft(
            torch.as_tensor(
                np.ascontiguousarray(sound), dtype=torch.float32, device=device
            ),
            count,
        )
        hertz = torch.fft.rfftfreq(count, 1 / RATE, device=device)
        power = avg_pool1d((lines.abs() ** 2)[None, None], SMOOTH, 1, SMOOTH // 2)[0, 0]
        inner = (hertz > HERTZ[0]) & (hertz < HERTZ[1])
        return torch.where(inner, lines / torch.sqrt(power + 1e-20), 0)

    for start, end in pieces:
        first, last = int(start * RATE), min(int(end * RATE), length)
        early, late = max(0, first - most), min(length, last + most)
        if last - first < 0.9 * SHORTEST * RATE:
            continue
        heard, played = voice[first:last] * np.hanning(last - first), band[early:late]
        if min((heard**2).mean(), (played**2).mean()) < 1e-12:
            continue
        count = 1 << (late - early + last - first).bit_length()
        alike = torch.fft.irfft(even(heard, count) * even(played, count).conj(), count)
        there = alike[(lags - (first - early)) % count]
        spread = there.abs().median() / 0.6745
        kept.append((start, end))
        rows.append((there / spread) ** 2 / 2)
    return kept, torch.stack(rows) if rows else torch.zeros(0, len(lags), device=device)


def alike(inner: torch.Tensor, outer: torch.Tensor) -> float:
    size, count = inner.shape[1], 1 << outer.shape[1].bit_length()
    crossed = torch.fft.rfft(outer, count) * torch.fft.rfft(inner, count).conj()
    met = torch.fft.irfft(crossed, count)[:, : outer.shape[1] - size + 1]
    power = torch.nn.functional.pad((outer.double() ** 2).cumsum(1), (1, 0))
    there = (power[:, size:] - power[:, :-size]) * (inner.double() ** 2).sum(
        1, keepdim=True
    )
    return float((met / torch.sqrt(there.clamp_min(1e-24))).amax(1).min())


def copies_among(
    voice: np.ndarray, pieces: list[Stretch], device: str = "cpu"
) -> list[int]:
    count = 1 << (len(voice) + RATE).bit_length()
    lines = torch.fft.rfft(
        torch.as_tensor(voice, dtype=torch.float32, device=device), count
    )
    hertz = torch.arange(len(lines), device=device) * RATE / count
    ranges = []
    for low, high in pairwise(COPIED_HZ):
        inside = torch.minimum(hertz - low, high - hertz) / SOFT_HZ
        part = lines * torch.sin(torch.clamp(inside + 0.5, 0, 1) * np.pi / 2) ** 2
        ranges.append(torch.fft.irfft(part, count)[: len(voice)])
    sound = torch.stack(ranges)
    kinds: list[int] = []
    for start, end in pieces:
        kind = max(kinds, default=-1) + 1
        for (first, last), known in zip(pieces, kinds, strict=False):
            inner, outer = sorted(
                [(start, end), (first, last)], key=lambda it: it[1] - it[0]
            )
            near = max(0.0, outer[0] - NEAR), outer[1] + NEAR
            cut = [sound[:, int(a * RATE) : int(b * RATE)] for a, b in (inner, near)]
            if alike(*cut) > COPIED:
                kind = known
                break
        kinds.append(kind)
    return kinds


def best_of(rows: torch.Tensor) -> float:
    return (int(rows.sum(0).argmax()) - rows.shape[1] // 2) / RATE


def wander(before: Stretch, after: Stretch) -> int:
    return max(1, round(min(DRIFT * (after[1] - before[0]), SAME) * RATE))


def way_through(pieces: list[Stretch], rows: torch.Tensor) -> list[int]:
    price = float(np.log(rows.shape[1]))
    now, nothing, ways, came = rows[0] - price, 0.0, [], []
    for turn in range(1, len(pieces)):
        ways.append((now, nothing))
        wide = wander(pieces[turn - 1], pieces[turn])
        near, where = max_pool1d(
            now[None, None], 2 * wide + 1, 1, wide, return_indices=True
        )
        nothing = max(nothing, float(now.max()))
        near, fresh = near[0, 0] - float(np.log(2 * wide + 1)), nothing - price
        came.append(torch.where(near >= fresh, where[0, 0], -1))
        now = near.clamp_min(fresh) + rows[turn]
    ways.append((now, nothing))
    path, state = [-1] * len(pieces), -1
    for turn in range(len(pieces) - 1, -1, -1):
        told, nothing = ways[turn]
        if state < 0 and float(told.max()) > nothing:
            state = int(told.argmax())
        path[turn] = state
        state = int(came[turn - 1][state]) if turn and state >= 0 else -1
    return path


def takes_in(
    voice: np.ndarray, band: np.ndarray, rests: list[Stretch], device: str = "cpu"
) -> list[Take]:
    pieces, rows = told_by(voice, band, pieces_of(rests), device)
    middle, kinds = rows.shape[1] // 2, copies_among(voice, pieces, device)
    while pieces:
        path, found, holding, first = way_through(pieces, rows), [], [], 0
        while first < len(pieces):
            last = first + 1
            while (
                last < len(pieces)
                and min(path[last - 1], path[last]) >= 0
                and abs(path[last] - path[last - 1])
                <= wander(pieces[last - 1], pieces[last])
            ):
                last += 1
            span = range(first, last)
            once = [at for at in span if kinds[at] not in kinds[first:at]]
            if path[first] >= 0 and len(once) > 1:
                late = (float(np.median(path[first:last])) - middle) / RATE
                told = sum(float(rows[at, path[at]]) for at in once) - sum(
                    float(np.log(2 * wander(pieces[before], pieces[after]) + 1))
                    for before, after in pairwise(once)
                )
                ways = {kinds[at]: turn % 2 for turn, at in enumerate(once)}
                one, other = (
                    best_of(rows[[at for at in span if ways[kinds[at]] == way]])
                    for way in (0, 1)
                )
                start, end = pieces[first][0], pieces[last - 1][1]
                take = Take(start, end, late, len(once), told, (one, other))
                if take.holds:
                    found.append(take)
                    holding += span
            first = last
        if len(holding) == len(pieces):
            return found
        pieces, rows = [pieces[at] for at in holding], rows[holding]
        kinds = [kinds[at] for at in holding]
    return []


def silence_between(voice: np.ndarray, start: float, end: float) -> float | None:
    part = voice[int(start * RATE) : int(end * RATE)]
    count = len(part) // HOP
    power = (part[: count * HOP].reshape(count, HOP) ** 2).mean(1)
    silent = np.r_[False, 10 * np.log10(power + 1e-20) < SILENT_DB, False]
    edges = np.nonzero(silent[1:] != silent[:-1])[0].reshape(-1, 2)
    longest = max(edges.tolist(), key=lambda edge: edge[1] - edge[0], default=[0, 0])
    if (longest[1] - longest[0]) * HOP < SILENT_S * RATE:
        return None
    return start + sum(longest) / 2 * HOP / RATE


def reach_of(voice: np.ndarray, takes: list[Take]) -> list[tuple[float, float, float]]:
    ways, start = [], 0.0
    for take, after in zip(takes, [*takes[1:], None], strict=True):
        if after is None:
            ways.append((start, len(voice) / RATE, take.late))
        elif abs(after.late - take.late) <= SAME:
            middle = (take.end + after.start) / 2
            ways.append((start, middle, take.late))
            start = middle
        else:
            silence = silence_between(voice, take.end, after.start)
            ways.append((start, silence or take.end, take.late))
            start = silence or after.start
    return ways


def by_takes(
    voice: np.ndarray, band: np.ndarray, takes: list[Take]
) -> tuple[list[tuple[np.ndarray, list[Stretch]]], list[Stretch]]:
    whole = (0.0, len(voice) / RATE)
    if all(0 <= take.late <= LAST_FOLLOWED for take in takes):
        return [(band, [whole])], []
    times: list[float] = []
    parts: list[tuple[np.ndarray, list[Stretch]]] = []
    unknown, before = [], 0.0
    for start, end, late in reach_of(voice, takes):
        same = [at for at, time in enumerate(times) if abs(time - late) <= SAME]
        if not same:
            same = [len(times)]
            times.append(late)
            parts.append((np.zeros_like(band), []))
        out, reach = parts[same[0]]
        steps, first = round((times[same[0]] - FIRST_SOUND) * RATE), int(start * RATE)
        last = min(int(end * RATE), band.shape[-1])
        since, until = max(0, first - steps), min(band.shape[-1], last - steps)
        out[..., since + steps : until + steps] = band[..., since:until]
        reach.append((start, end))
        if start > before:
            unknown.append((before, start))
        before = end
    return parts, unknown


def within(rests: list[Stretch], reach: list[Stretch]) -> list[Stretch]:
    return [
        (max(start, first), min(end, last))
        for start, end in rests
        for first, last in reach
        if min(end, last) > max(start, first)
    ]
