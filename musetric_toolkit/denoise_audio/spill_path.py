# ruff: noqa: PLR2004, E731
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch
from torch.nn.functional import avg_pool2d

from musetric_toolkit.denoise_audio import tensors

if TYPE_CHECKING:
    from collections.abc import Callable

RATE, SIZE, HOP = 44100, 8192, 2048
AROUND, FLOOR, LEAST = (9, 3), 0.02, 1e-13
LOW, HIGH, OCTAVES = 62.5, 16000.0, 8
BLOCK, GUARD, RENDER_SIZE = 22050, 4096, 65536
LOW_LATE, HIGH_LATE, PIECE_S, ALIKE = 3e-3, 1.5e-3, 2.0, 2.0
with torch.device(tensors.DEVICE):
    GRID = torch.arange(RENDER_SIZE // 2 + 1) * RATE / RENDER_SIZE
    WINDOW = torch.hann_window(SIZE)
    HERTZ = torch.arange(SIZE // 2 + 1) * RATE / SIZE
    INNER = (HERTZ > LOW) & (HERTZ < HIGH)
    HERTZ = HERTZ[INNER]
    OCTAVE = torch.log2(HERTZ / LOW).long().clamp(max=OCTAVES - 1)
    BELOW = HERTZ < 1000
    OF = torch.where(BELOW, torch.arange(len(HERTZ)) // 5, 0)
    OF = torch.where(
        BELOW, OF, OF.max() + 1 + (torch.arange(len(HERTZ)) - int(BELOW.sum())) // 5
    )
    GROUPS = int(OF[-1]) + 1
    CENTRE = torch.exp(
        -2j * torch.pi * HERTZ.double() * torch.where(BELOW, LOW_LATE, HIGH_LATE)
    )[:, None].to(torch.complex64)
    LAGS = torch.arange(-0.6e-3, 0.6e-3 + 1e-9, 5e-6)
    MIDDLES = torch.zeros(GROUPS, dtype=torch.float64).index_add_(
        0, OF, HERTZ.double()
    ) / torch.bincount(OF)
    BESIDE = (torch.searchsorted(MIDDLES, HERTZ.double(), right=True) - 1).clamp(
        0, GROUPS - 2
    )
    PART = (
        (HERTZ.double() - MIDDLES[BESIDE]) / (MIDDLES[BESIDE + 1] - MIDDLES[BESIDE])
    ).clamp(0, 1)
    EDGE = int(OF[int(BELOW.sum()) - 1])
    PART = torch.where(BESIDE == EDGE, (HERTZ >= 1000).double(), PART)
    TURN = torch.exp(2j * torch.pi * MIDDLES[:, None] * LAGS[None].double()).to(
        torch.complex64
    )
    OF_OCTAVE = OCTAVE[
        torch.nn.functional.pad((OF[1:] != OF[:-1]).nonzero()[:, 0] + 1, (1, 0))
    ]


def lines(sound: torch.Tensor) -> torch.Tensor:
    one = sound
    return torch.stft(one, SIZE, HOP, window=WINDOW, center=False, return_complex=True)[
        INNER
    ] / (WINDOW.sum() / 2)


def honest(voice: torch.Tensor, shut: list[tuple[float, float]]) -> torch.Tensor:
    under, start = (78.0, 0.0)
    loud = 10 * torch.log10((voice.abs() ** 2).sum(0) + 1e-20)
    kept = loud[loud > loud.max() - 60]
    live = loud > kept.kthvalue(1 + round(0.95 * (len(kept) - 1))).values - under
    at = (torch.arange(voice.shape[1]) * HOP + SIZE / 2) / RATE + start
    for a, z in shut:
        live &= (at < a - SIZE / 2 / RATE) | (at > z + SIZE / 2 / RATE)
    return live


def weights(left: torch.Tensor, live: torch.Tensor) -> torch.Tensor:
    power = left.abs() ** 2
    around = avg_pool2d(
        power[None, None],
        AROUND,
        1,
        tuple(s // 2 for s in AROUND),
        count_include_pad=False,
    )[0, 0]
    kept = around[:, live]
    floor = kept.kthvalue(
        1 + round(FLOOR * (kept.shape[1] - 1)), dim=1, keepdim=True
    ).values
    return torch.where(live, 1 / torch.maximum(around, floor).clamp_min(LEAST), 0)


def summed(cells: torch.Tensor) -> torch.Tensor:
    return torch.zeros(GROUPS, dtype=torch.complex128).index_add_(
        0, OF, cells.sum(1).to(torch.complex128)
    )


def solve(x: torch.Tensor, b: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    k = len(b)
    c = torch.stack([summed(w * x * s.conj()) for s in b], -1)
    joint = torch.stack(
        [torch.stack([summed(w * p.conj() * q) for q in b], -1) for p in b], -2
    )
    low = joint + 0.001 * joint.diagonal(dim1=1, dim2=2).real.mean(-1).clamp_min(1e-30)[
        :, None, None
    ] * torch.eye(k)
    return torch.linalg.solve(low, c[..., None])[..., 0]


def through(b: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
    way = (
        h[BESIDE] * (1 - PART)[:, None]
        + h[(BESIDE + 1).clamp(max=GROUPS - 1)] * PART[:, None]
    )
    return sum((way[:, i][:, None].to(torch.complex64) * s for i, s in enumerate(b)))


WALKS = (4e-06, 1e-05, 3e-05)


def likely(
    x: torch.Tensor, sent: torch.Tensor, w: torch.Tensor, breaks: np.ndarray
) -> tuple[np.ndarray, float]:
    frames = x.shape[1]
    count = max(1, round(frames * HOP / RATE / PIECE_S))
    of = (torch.arange(frames) * count // frames).long()
    rows = torch.zeros(GROUPS, frames, dtype=torch.complex64).index_add_(
        0, OF, w * x * sent.conj()
    )
    met = torch.zeros(GROUPS, count, dtype=torch.complex64).index_add_(1, of, rows)
    told = 2 * (met.T @ TURN).real.double().cpu().numpy() / ALIKE
    lags = LAGS.cpu().numpy().astype(float)
    jumps = {int(k) * count // frames for k in breaks}
    even = np.full((len(lags), len(lags)), 1 / len(lags))
    seen = np.exp(told - told.max(1, keepdims=True))
    best = None
    for pace in WALKS:
        go = np.exp(-((lags[:, None] - lags[None]) ** 2) / (2 * pace**2))
        go /= go.sum(1, keepdims=True)
        ahead, sizes = (np.empty_like(seen), 0.0)
        now = np.full(len(lags), 1 / len(lags))
        for k in range(count):
            now = (now @ (even if k in jumps else go) if k else now) * seen[k]
            if not now.sum() > 0:
                sizes = -np.inf
                break
            sizes += np.log(now.sum())
            now = now / now.sum()
            ahead[k] = now
        if np.isfinite(sizes) and (best is None or sizes > best[0]):
            back = np.ones(len(lags))
            both = ahead.copy()
            for k in range(count - 2, -1, -1):
                back = (even if k + 1 in jumps else go) @ (seen[k + 1] * back)
                back = back / back.max()
                both[k] = ahead[k] * back
            best = (sizes, both / both.sum(1, keepdims=True), pace)
    if best is None or not np.isfinite(best[1]).all():
        raise ValueError("No reliable delay fit")
    return (best[1], best[2])


def among(chance: np.ndarray, at: np.ndarray, count: int) -> np.ndarray:
    place = np.clip(np.asarray(at) * count - 0.5, 0, count - 1)
    low = np.minimum(place.astype(int), max(count - 2, 0))
    part = (place - low)[:, None]
    return chance[low] * (1 - part) + chance[np.minimum(low + 1, count - 1)] * part


def turned_by(chance: np.ndarray, hertz: torch.Tensor) -> torch.Tensor:
    turns = torch.exp(
        -2j * torch.pi * LAGS[:, None].double() * hertz[None].double()
    ).to(torch.complex64)
    return (torch.as_tensor(chance, device=hertz.device).to(torch.complex64) @ turns).T


def answer(way: torch.Tensor, centre_low: float, centre_high: float) -> torch.Tensor:
    middles, grid = (MIDDLES, GRID.double())
    beside = (torch.searchsorted(middles, grid, right=True) - 1).clamp(
        0, len(middles) - 2
    )
    part = ((grid - middles[beside]) / (middles[beside + 1] - middles[beside])).clamp(
        0, 1
    )
    edge = int(OF[int(BELOW.sum()) - 1])
    part = torch.where(beside == edge, (grid >= 1000).double(), part)
    fine = way[beside] * (1 - part)[:, None] + way[beside + 1] * part[:, None]
    edges = ((grid - 0.8 * LOW) / (0.2 * LOW)).clamp(0, 1) * (
        (1.05 * HIGH - grid) / (0.05 * HIGH)
    ).clamp(0, 1)
    turned = torch.exp(
        -2j * torch.pi * grid * torch.where(grid < 1000, centre_low, centre_high)
    )
    return (fine * (edges * turned)[:, None]).to(torch.complex64)


def soft_octaves(by_octave: np.ndarray, hertz: torch.Tensor) -> torch.Tensor:
    place = torch.log2(hertz.double().clamp_min(1) / LOW)
    border = torch.round(place)
    up = 0.5 - 0.5 * torch.cos(torch.pi * ((place - border) * 3 + 0.5).clamp(0, 1))
    given = lambda k: torch.as_tensor(by_octave, dtype=torch.float64)[
        k.long().clamp(0, OCTAVES - 1)
    ] * ((k >= 0) & (k < OCTAVES))
    return given(border - 1) * (1 - up) + given(border) * up


def send(
    band: torch.Tensor,
    fine: torch.Tensor,
    late_at: Callable[[np.ndarray], np.ndarray],
    length: int,
    chance_at: Callable[[np.ndarray], np.ndarray],
) -> torch.Tensor:
    shape = torch.hann_window(2 * BLOCK)
    count = length // BLOCK + 2
    out = torch.zeros((count + 1) * BLOCK)
    held = torch.nn.functional.pad(band[:, :length], (BLOCK + GUARD, 3 * BLOCK + GUARD))
    late = torch.as_tensor(late_at(np.arange(count) * BLOCK / RATE), device=band.device)
    open_ = (
        None
        if chance_at is None
        else turned_by(chance_at(np.arange(count) * BLOCK / RATE), GRID)
    )
    for k in range(count):
        part = torch.fft.rfft(
            held[:, k * BLOCK : k * BLOCK + 2 * BLOCK + 2 * GUARD], RENDER_SIZE
        )
        turn = torch.exp(-2j * torch.pi * GRID.double() * late[k]).to(torch.complex64)
        turn = turn if open_ is None else turn * open_[:, k]
        sound = torch.fft.irfft((part * fine.T).sum(0) * turn, RENDER_SIZE)
        out[k * BLOCK : (k + 2) * BLOCK] += sound[GUARD : GUARD + 2 * BLOCK] * shape
    return out[BLOCK : BLOCK + length]


FINE, STEP, SPANS = (2048, 256, (1, 4, 16))
BANDS = (0, 180, 355, 710, 1000, 1400, 2000, 2800, 4000, 5600, 8000, 11300, 22051)


def standing(voice: torch.Tensor, layer: torch.Tensor) -> torch.Tensor:
    shape = torch.hann_window(FINE)
    look = lambda x: torch.stft(x, FINE, STEP, window=shape, return_complex=True)
    y, layer = (look(voice), look(layer))
    of = torch.bucketize(
        torch.arange(len(y)) * RATE / FINE,
        torch.tensor(BANDS[1:-1], dtype=torch.float32),
        right=True,
    )
    add = lambda q: torch.zeros(len(BANDS) - 1, q.shape[1]).index_add_(0, of, q)
    here, power, met, cells = (
        add(q)
        for q in (
            y.abs() ** 2,
            layer.abs() ** 2,
            (y * layer.conj()).real,
            torch.ones_like(layer.real),
        )
    )
    turned = torch.ones_like(power)
    for span in SPANS:
        near = lambda q, span=span: torch.nn.functional.avg_pool1d(
            q[:, None], 2 * span + 1, 1, span, count_include_pad=False
        )[:, 0]
        e, p, m = (near(here), near(power).clamp_min(1e-16), near(met))
        count = cells * max(1, (2 * span + 1) * STEP / FINE)
        trust = ((0.35 - (e / p / count).sqrt()) / 0.2).clamp(0, 1)
        turned = torch.minimum(turned, 1 - trust * (1 - (m / p).clamp(0, 1)))
        turned = torch.minimum(turned, (e / p).sqrt().clamp(max=1))
    middles = torch.log2(
        torch.tensor(
            [(a * b) ** 0.5 for a, b in zip((120, *BANDS[1:]), BANDS[1:], strict=False)]
        )
    )
    place = torch.log2((torch.arange(len(y)) * RATE / FINE).clamp_min(1))
    low = (torch.searchsorted(middles, place) - 1).clamp(0, len(middles) - 2)
    part = ((place - middles[low]) / (middles[low + 1] - middles[low])).clamp(0, 1)[
        :, None
    ]
    return torch.istft(
        layer * (turned[low] * (1 - part) + turned[low + 1] * part),
        FINE,
        STEP,
        window=shape,
        length=len(voice),
    )


def spectral_fit(
    voice: torch.Tensor, accompaniment: torch.Tensor, params: dict
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, np.ndarray, np.ndarray]:
    heard = lines(voice)
    live = honest(heard, params["gated_s"])
    frames = heard.shape[1]
    at = (np.arange(frames) * HOP + SIZE / 2) / RATE
    delays = np.full(frames, params["base_samples"], dtype=np.int64)
    for start, stop, lag in params["takes"]:
        delays[(at >= start) & (at < stop)] = lag
    played = None
    for shift in np.unique(delays):
        part = torch.stack(
            [lines(torch.roll(side, int(shift))) for side in accompaniment]
        )
        played = (
            part
            if played is None
            else torch.where(torch.as_tensor(delays == shift)[None, None], part, played)
        )
    if played is None or not live.any():
        raise ValueError("No audible frames for the spill fit")
    for hum in params["hum_hz"]:
        played[:, MIDDLES.round()[OF] == hum] = 0
    return heard, played * CENTRE, live, at, delays


def octave_weights(way: torch.Tensor, params: dict) -> torch.Tensor:
    share = torch.as_tensor(params["share"], dtype=torch.float64)
    kept = np.asarray(params["kept"], dtype=np.float64)
    if share.shape != (GROUPS,) or kept.shape != (OCTAVES,):
        raise ValueError("Invalid spill gains")
    if not (torch.isfinite(share).all() and np.isfinite(kept).all()):
        raise ValueError("Expected finite spill gains")
    power = (way.abs() ** 2).sum(1)
    add = lambda x: torch.zeros(OCTAVES, dtype=torch.float64).index_add_(
        0, OF_OCTAVE, x.double()
    )
    middle = (add(share * power) / add(power).clamp_min(1e-30)).cpu().numpy()
    turn = soft_octaves(np.minimum(1, kept / np.maximum(middle, 1e-3)), MIDDLES)
    if params["correct_octaves"]:
        turn = turn * soft_octaves(params["taken"], MIDDLES)
    return share * turn


def pathway(
    voice: torch.Tensor, accompaniment: torch.Tensor, params: dict
) -> torch.Tensor:
    measured = np.asarray(params["response"], dtype=np.float64)
    if (
        measured.shape != (GROUPS, len(accompaniment), 2)
        or not np.isfinite(measured).all()
    ):
        raise ValueError("Invalid complex filter response")
    way = torch.view_as_complex(torch.as_tensor(measured))
    scale = octave_weights(way, params)
    heard, played, live, at, delays = spectral_fit(voice, accompaniment, params)
    line = np.asarray(params["lag_s"], dtype=np.float64)
    frames = len(at)
    if (
        line.shape != (max(1, round(frames * HOP / RATE / PIECE_S)),)
        or not np.isfinite(line).all()
    ):
        raise ValueError("Invalid spill delay curve")
    middles = (np.arange(len(line)) + 0.5) * frames / len(line)
    late = torch.as_tensor(np.interp(np.arange(frames), middles, line))
    phase = torch.exp(-2j * torch.pi * HERTZ[:, None].double() * late[None]).to(
        torch.complex64
    )
    trust = weights(heard - through(played * phase, way), live)
    breaks = np.flatnonzero(np.diff(delays)) + 1
    for _ in range(2):
        chance, _pace = likely(heard, through(played, way), trust, breaks)
        points = (np.arange(frames) + 0.5) / frames
        now = played * turned_by(among(chance, points, len(chance)), HERTZ)
        way = solve(heard, now, trust)
    del now, played, heard, trust, phase
    if not torch.isfinite(way).all():
        raise ValueError("Spill fit contains undefined frequencies")
    base = params["base_samples"]
    drift = delays / RATE - base / RATE
    seconds = lambda t: drift[np.clip(np.searchsorted(at, t), 0, frames - 1)]
    odds = lambda t: among(chance, np.asarray(t) * RATE / HOP / frames, len(chance))
    fine = answer(way * scale[:, None], LOW_LATE, HIGH_LATE)
    layer = send(torch.roll(accompaniment, base, 1), fine, seconds, len(voice), odds)
    return standing(voice, layer)


def manual(  # noqa: C901, PLR0915
    y: np.ndarray, played: np.ndarray, params: dict
) -> np.ndarray:
    band = played.mean(0).astype(np.float64)
    a, z = (params["start"], params["end"])
    low, high = (params["low_hz"], 9000)
    n, hop = (4096, 256)
    lags = np.arange(-1.2, 1.2001, 0.01) / 1000
    if not 0 <= a < z <= len(y) / RATE or not 0 < low < high or z - a < 0.4:
        raise ValueError("Invalid spill fit range")
    shape = np.hanning(n + 1)[:n]
    f = np.fft.rfftfreq(n, 1 / RATE)
    use = (f >= low) & (f <= high)
    frequencies = f[use]
    at = np.arange(int(a * RATE), int(z * RATE) - n, hop)
    look = lambda q, d=0: np.stack(
        [
            np.fft.rfft(np.take(q, np.arange(t - d, t - d + n), mode="wrap") * shape)[
                use
            ]
            for t in at
        ],
        1,
    )
    recorded = look(y)
    room = np.sqrt(np.median(np.abs(recorded) ** 2, 1, keepdims=True) + 1e-20)
    whitened = recorded / room
    third = np.floor(3 * np.log2(frequencies / low)).astype(int)
    turn = np.exp(-2j * np.pi * frequencies[:, None] * lags[None])

    def way_of(
        backing: np.ndarray, line: np.ndarray, frames: np.ndarray, middles: np.ndarray
    ) -> np.ndarray:
        moved = backing * turn[:, line]
        shapes = np.maximum(
            0,
            1
            - np.abs(np.log2(frequencies)[:, None] - np.log2(middles)[None])
            / (np.log2(middles[1]) - np.log2(middles[0])),
        )
        matrix = shapes.T @ ((np.abs(moved[:, frames]) ** 2).sum(1)[:, None] * shapes)
        c = shapes.T @ (np.conj(moved[:, frames]) * whitened[:, frames]).sum(1)
        return shapes @ np.linalg.solve(
            matrix + np.eye(len(c)) * 0.001 * np.trace(matrix).real / len(c), c
        )

    def followed(backing: np.ndarray, way: np.ndarray) -> np.ndarray:
        gain = (
            2
            * ((np.conj(way[:, None] * backing) * whitened).T @ np.conj(turn)).real
            / 16
        )
        best, back = (gain[0].copy(), [])
        for row in gain[1:]:
            near = np.stack(
                [np.roll(best, k) - abs(k) * 0.5 for k in (-2, -1, 0, 1, 2)]
            )
            k = near.argmax(0)
            back.append(
                (np.arange(len(best)) - np.array([-2, -1, 0, 1, 2])[k]) % len(best)
            )
            best = near[k, np.arange(len(best))] + row
        line = [int(best.argmax())]
        for b in back[::-1]:
            line.append(int(b[line[-1]]))
        return np.array(line[::-1])

    def explain(
        d: int, per: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        backing = look(band, d) / room
        middles = low * 2 ** np.arange(0, np.log2(high / low) + 1 / per, 1 / per)
        every = np.arange(len(at))
        line = np.full(len(at), len(lags) // 2)
        way = None
        for _ in range(12):
            if way is None:
                k = len(at) // 2
                way = way_of(backing, line, np.arange(k, len(at)), middles)
            line = followed(backing, way)
            way = way_of(backing, line, every, middles)
        moved = backing * turn[:, line]
        half, gap = (len(at) // 2, n // hop // 2)
        halves = [
            (every[: half - gap], every[half + gap :]),
            (every[half + gap :], every[: half - gap]),
        ]
        fore = np.zeros(int(third.max()) + 1)
        for learn, ask in halves:
            p = way_of(backing, line, learn, middles)[:, None] * moved[:, ask]
            fore += np.bincount(
                third,
                (2 * (np.conj(p) * whitened[:, ask]).real - np.abs(p) ** 2).sum(1),
                len(fore),
            )
        whole = np.bincount(third, (np.abs(whitened) ** 2).sum(1), len(fore))
        return (fore, whole, line, way)

    d = round(params["delay_ms"] / 1000 * RATE)
    per = params["bins_per_octave"]
    if per not in (1, 2, 3, 6):
        raise ValueError("Invalid number of bands per octave")
    fore, whole, line, way = explain(d, per)
    middles = low * 2 ** ((np.arange(len(fore)) + 0.5) / 3)
    there = (fore / whole > 0.03) * 1.0
    soft = np.interp(np.log2(frequencies), np.log2(middles), there)
    layer, weight = (np.zeros(len(y)), np.zeros(len(y)))
    backing = look(band, d)
    for i, t in enumerate(at):
        full = np.zeros(len(f), complex)
        full[use] = backing[:, i] * way * turn[:, line[i]] * soft
        layer[t : t + n] += np.fft.irfft(full, n) * shape
        weight[t : t + n] += shape**2
    top = weight.max()
    layer = (
        layer / np.maximum(weight, 0.05 * top) * np.minimum(1, weight / (0.05 * top))
    )
    first = max(0, (int(a * RATE) - 2 * RATE) // STEP * STEP)
    last = min(len(y), int(z * RATE) + 2 * RATE)
    fitted = standing(
        tensors.tensor(y[first:last].astype(np.float32)),
        tensors.tensor(layer[first:last].astype(np.float32)),
    )
    layer[first:last] = fitted.cpu().numpy()
    return layer
