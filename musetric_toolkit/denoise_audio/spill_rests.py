# ruff: noqa: PLR2004, E731
from itertools import pairwise

import numpy as np

from musetric_toolkit.denoise_audio.parameters import number

R, N, HOP, PIECE = (44100, 8192, 2048, 0.5)
PER, LOW, COUNT = (6, 125.0, 38)
SHAPE = np.hanning(N + 1)[:N]
HERTZ = np.fft.rfftfreq(N, 1 / R)
OF = np.clip(np.floor(PER * np.log2(np.maximum(HERTZ, 1) / LOW)).astype(int), -1, COUNT)
AGAIN = 1.92 * 1.94
FREE = 0.5
BETTER = 5.0
SURELY = 8.0
CENTRE = LOW * 2 ** ((np.arange(COUNT) + 0.5) / PER)
LAGS = np.arange(-0.15, 0.1501, 0.005) / 1000
SWAYS = (0.0, 0.01, 0.02, 0.04, 0.08)
TURN = np.exp(2j * np.pi * CENTRE * LAGS[:, None])
WIDTHS = (0.0, 0.05, 0.1, 0.2, 0.35, 0.5, 0.8)
MOST = 4.0


def folded(q: np.ndarray) -> np.ndarray:
    return np.stack(
        [np.bincount(OF + 1, s, COUNT + 2)[1 : COUNT + 1] for s in np.atleast_2d(q)]
    ).sum(0)


def met(y: np.ndarray, layer: np.ndarray, a: float, z: float) -> np.ndarray:
    x, p, d = (np.zeros(COUNT, complex), np.zeros(COUNT), np.zeros(COUNT))
    for s in range(int(a * R), int(z * R) - N + 1, HOP):
        recorded, spectrum = (
            np.fft.rfft(y[s : s + N] * SHAPE),
            np.fft.rfft(layer[s : s + N] * SHAPE),
        )
        e, c = (np.abs(spectrum) ** 2, recorded * spectrum.conj())
        x, p, d = (
            x + folded(c.real) + 1j * folded(c.imag),
            p + folded(e),
            d + folded(np.abs(recorded) ** 2 * e),
        )
    return np.stack([x, p + 0j, d * AGAIN / 2 + 0j])


def seen(s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    p, d = (s[1].real, s[2].real)
    with np.errstate(all="ignore"):
        return (np.where(p > 0, s[0] / p, 0), np.where(d > 0, p**2 / d, 0))


def told(
    mean: np.ndarray, var: np.ndarray, s: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    g, sure = seen(s)
    now = 1 / (1 / var + sure)
    return (now * (mean / var + g * sure), now)


def common(s: np.ndarray, wide: float) -> tuple[np.ndarray, np.ndarray]:
    g, sure = seen(s)
    w = 1 / (wide**2 + 1 / np.maximum(sure, 1e-12))
    var = 1 / (1 / FREE**2 + w.sum())
    whole = var * (1 / FREE**2 + (w * g.real).sum())
    return told(np.full(COUNT, whole + 0j), np.full(COUNT, var + wide**2), s)


def likely(
    mean: np.ndarray, var: np.ndarray, s: np.ndarray, by_lag: bool = False
) -> np.ndarray:
    g, sure = seen(s)
    v = var + 1 / np.maximum(sure, 1e-12)
    far = np.abs((g * TURN if by_lag else g) - mean) ** 2 / v
    return ((-0.5 * np.minimum(far, 18) - np.log(v)) * (sure > 0.5)).sum(-1)


def delays(
    parts: list[list[tuple[float, float, np.ndarray]]],
    mean: np.ndarray,
    var: np.ndarray,
) -> tuple[list[float], float]:
    each = [likely(mean, var, s, True) for part in parts for *_, s in part]

    def prior(c: float) -> np.ndarray:
        if c == 0:
            return np.where(LAGS[len(LAGS) // 2] == LAGS, 0, -1e9)
        q = -0.5 * (LAGS * 1000 / c) ** 2
        return q - np.log(np.exp(q).sum())

    marginal = lambda c: sum(np.logaddexp.reduce(e + prior(c)) for e in each)
    sway = max((marginal(c), -c) for c in SWAYS)[1] * -1
    weights = [np.exp(e + prior(sway) - (e + prior(sway)).max()) for e in each]
    return ([float((w * LAGS).sum() / w.sum()) for w in weights], sway)


def of_one_kind(
    parts: list[list[tuple[float, float, np.ndarray]]],
) -> tuple[list[tuple[float, float, np.ndarray, float]], dict]:
    ones, little = (np.ones(COUNT, complex), np.full(COUNT, 1e-06))
    as_it_is = sum(likely(ones, little, np.sum([s for *_, s in p], 0)) for p in parts)
    lags, sway = ([0.0] * sum(map(len, parts)), 0.0)
    mean, var = (ones, np.full(COUNT, 0.05))
    for _ in range(2):
        lags, sway = delays(parts, mean, var)
        k = iter(lags)
        moved = [
            [
                (
                    p,
                    q,
                    np.stack(
                        [s[0] * np.exp(2j * np.pi * CENTRE * next(k)), s[1], s[2]]
                    ),
                )
                for p, q, s in part
            ]
            for part in parts
        ]
        sums = [np.sum([s for *_, s in p], 0) for p in moved]
        total = np.sum(sums, 0)
        score = lambda a, b, sums=sums, total=total: sum(
            (likely(m, v + b**2, s) for s in sums for m, v in [common(total - s, a)])
        )
        best, tones, apart = max(
            (score(a, b), a, b) for a in WIDTHS if a <= 0.35 for b in WIDTHS
        )
        mean, var = common(total, tones)
        var = var + apart**2 + 0.0001
    before = {}
    for k, s in enumerate(sums):
        m, v = common(total - s, tones)
        for i, (*_, one) in enumerate(moved[k]):
            before[k, i] = told(m, v + apart**2 + 1e-06, s - one)
    inside = lambda c: sum(
        (
            likely(m, v + c**2, moved[k][i][2])
            for (k, i), (m, v) in before.items()
            if len(moved[k]) > 1
        )
    )
    within = max((inside(c), c) for c in WIDTHS)[1]
    line = []
    for lag, ((k, i), (m, v)) in zip(lags, before.items(), strict=True):
        p, q, s = moved[k][i]
        g = told(m, v + (within if len(moved[k]) > 1 else 0) ** 2 + 1e-06, s)[0]
        line.append(
            (
                p,
                q,
                g * np.minimum(1, MOST / np.maximum(np.abs(g), 1e-09)) * (g.real > 0),
                lag,
            )
        )
    better = best - as_it_is if len(sums) > 1 else 0.0
    return (
        line,
        dict(
            rests=len(sums),
            tones=tones,
            apart=apart,
            half_seconds=within,
            sway_ms=sway,
            better=round(float(better), 1),
        ),
    )


def gains(
    y: np.ndarray,
    layer: np.ndarray,
    rests: list[tuple[float, float]],
    closed: list[tuple[float, float]],
) -> tuple[list[tuple[float, float, np.ndarray, float]], dict]:
    parts = {"open": [], "turned down": []}
    for a, z in rests:
        if z - a < 0.4:
            continue
        at = np.linspace(a, z, max(1, round((z - a) / PIECE)) + 1)
        part = [
            (p, q, met(y, layer, max(a, p - N / R / 4), min(z, q + N / R / 4)))
            for p, q in pairwise(at)
        ]
        if sum((s[1].real.sum() for *_, s in part)) > 0:
            parts[
                (
                    "turned down"
                    if any((min(z, q) - max(a, p) > 0.1 for p, q in closed))
                    else "open"
                )
            ].append(part)
    line, told_of = ([], {})
    for kind, some in parts.items():
        if some:
            pieces, told_of[kind] = of_one_kind(some)
            line += pieces if told_of[kind]["better"] >= BETTER else []
    return (sorted(line, key=lambda q: q[0]), told_of)


def spread(g: np.ndarray, tones: np.ndarray) -> np.ndarray:
    at = PER * np.log2(np.maximum(tones, 1) / LOW) - 0.5
    return np.interp(at, np.arange(COUNT), g.real) + 1j * np.interp(
        at, np.arange(COUNT), g.imag
    )


def applied(
    layer: np.ndarray,
    line: list[tuple[float, float, np.ndarray, float]],
    rests: list[tuple[float, float]],
) -> np.ndarray:
    n, h = (4096, 1024)
    w = np.hanning(n + 1)[:n] ** 0.5
    tones = np.fft.rfftfreq(n, 1 / R)
    x = np.pad(layer, ((0, 0), (n, n)))
    out, norm = (np.zeros(x.shape), np.zeros(x.shape[1]))
    marks = [((p + q) / 2, spread(g, tones), lag) for p, q, g, lag in line]
    for s in range(0, x.shape[1] - n, h):
        t = (s - n / 2) / R
        piece = x[:, s : s + n]
        norm[s : s + n] += w**2
        if not piece.any():
            continue
        g = np.ones(n // 2 + 1, complex)
        rest = next(((a, z) for a, z in rests if a < t < z), None)
        near = [m for m in marks if rest and rest[0] <= m[0] <= rest[1]]
        if near:
            k = int(np.searchsorted([m[0] for m in near], t))
            one, two = (near[max(0, k - 1)], near[min(k, len(near) - 1)])
            part = 0.0 if one[0] == two[0] else (t - one[0]) / (two[0] - one[0])
            lag = one[2] + part * (two[2] - one[2])
            here = (one[1] + part * (two[1] - one[1])) * np.exp(
                -2j * np.pi * tones * lag
            )
            g = g + (here - g) * min(1, (t - rest[0]) / 0.06, (rest[1] - t) / 0.06)
        out[:, s : s + n] += np.fft.irfft(np.fft.rfft(piece * w) * g, n) * w
    return (out / np.maximum(norm, 1e-09))[:, n:-n]


def tone_by_tone(
    y: np.ndarray, layer: np.ndarray, rests: list[tuple[float, float]]
) -> tuple[np.ndarray, float]:
    n, h, at, beside = (4096, 1024, 9, 1)
    w = np.hanning(n + 1)[:n] ** 0.5
    tones = np.fft.rfftfreq(n, 1 / R)
    use = (tones > 180) & (tones < 9000)
    k = np.hanning(2 * at + 3)[1:-1][:, None] * np.array([0.5, 1, 0.5])[None]
    near = lambda q, k: sum(
        k[i, j] * np.roll(np.roll(q, i - at, 0), j - beside, 1)
        for i in range(2 * at + 1)
        for j in range(2 * beside + 1)
    )
    looked = []
    mono = layer.mean(0)
    for a, z in rests:
        first, last = (int(np.ceil((a * R - n / 4) / h)), int((z * R - n * 3 / 4) / h))
        if last - first < 4:
            continue
        starts = [s * h for s in range(max(first, 0), last) if s * h + n <= len(y)]
        cut = lambda x, starts=starts: np.fft.rfft(
            np.stack([x[s : s + n] for s in starts]) * w[None] ** 2, axis=1
        )[:, use]
        recorded, spectrum = (cut(y), cut(mono))
        pad = lambda q: np.pad(q, ((at, at), (beside, beside)))
        error, power = (recorded - spectrum, np.abs(spectrum) ** 2)
        c, p = (near(pad(error * spectrum.conj()), k), near(pad(power), k))
        d, m, f = (
            near(pad(np.abs(error) ** 2 * power), k**2),
            near(pad(error * spectrum.conj() * power), k**2),
            near(pad(power**2), k**2),
        )
        inner = lambda q: q[at:-at, beside:-beside]
        c, p, d, m, f = (inner(q) for q in (c, p, d, m, f))
        with np.errstate(all="ignore"):
            e = np.where(p > 0, c / p, 0)
            few = np.where(p > 0, np.clip(1.5 * f / p**2, 0, 0.8), 0.8)
            left = np.maximum(d - 2 * (e.conj() * m).real + np.abs(e) ** 2 * f, 0) / (
                1 - few
            )
            var = np.where(p > 0, 2.5 * left / p**2, np.inf)
        looked.append((starts, e, var, p))
    if not looked:
        return (layer, 0.0)
    e, var, p = (np.concatenate([q[i].ravel() for q in looked]) for i in (1, 2, 3))
    clear = var < 0.1
    wrong = (
        float(
            np.sqrt(
                max(
                    0.0,
                    np.average(
                        np.minimum(np.abs(e[clear]) ** 2, 1) - var[clear],
                        weights=np.sqrt(p[clear]),
                    )
                    / 2,
                )
            )
        )
        if clear.sum() > 50
        else 0.0
    )
    wrong = min(wrong, 0.35)
    if wrong < 0.03:
        return (layer, wrong)
    more = np.zeros(layer.shape)
    for starts, e, var, _ in looked:
        rest_from, rest_to = (starts[0] / R, (starts[-1] + n) / R)
        alone = np.clip(1 - SURELY * var / np.maximum(np.abs(e) ** 2, 1e-12), 0, 1)
        trust = np.maximum(wrong**2 / (wrong**2 + var / 2), alone)
        g = np.zeros((len(starts), len(tones)), complex)
        g[:, use] = trust * e * np.minimum(1, 1 / np.maximum(np.abs(e), 1e-09))
        for s, q in zip(starts, g, strict=True):
            t = (s + n / 2) / R
            edge = np.clip(min(t - rest_from, rest_to - t) / 0.09, 0, 1)
            more[:, s : s + n] += (
                np.fft.irfft(np.fft.rfft(layer[:, s : s + n] * w) * q * edge, n) * w
            )
    return (layer + more / 2, wrong)


TICK_WINDOW, TICK_HOP, TICK_EARLY, TICK_SIZE = 1024, 256, 1536, 8192
TICK_SHAPE = np.sin(np.pi * (np.arange(TICK_WINDOW) + 0.5) / TICK_WINDOW)
TICK_HZ = np.fft.rfftfreq(TICK_WINDOW, 1 / R)
TICK_USED = np.flatnonzero((TICK_HZ >= 200) & (TICK_HZ <= 10000))
TICK_LAGS = np.arange(-1.6, 1.601, 0.02) / 1000
TICK_FRAMES = np.arange(0, TICK_SIZE + TICK_WINDOW + 1, TICK_HOP)
THIRDS = np.floor(3 * np.log2(TICK_HZ[TICK_USED] / 200)).astype(int)


def tick_frames(audio: np.ndarray, at: np.ndarray) -> np.ndarray:
    moments = (at + TICK_SIZE / R) * R
    starts = np.floor(moments).astype(int) - TICK_EARLY - TICK_WINDOW
    fractions = moments - TICK_EARLY - TICK_WINDOW - starts
    padded = np.pad(audio, (TICK_SIZE, 4 * TICK_SIZE))
    width = TICK_SIZE + 2 * TICK_WINDOW
    windows = np.stack([padded[s : s + width] for s in starts])
    views = np.stack([windows[:, t : t + TICK_WINDOW] for t in TICK_FRAMES], 1)
    spectra = np.fft.rfft(views * TICK_SHAPE)[..., TICK_USED]
    return spectra * np.exp(
        2j * np.pi * TICK_HZ[TICK_USED] * (fractions / R)[:, None, None]
    )


def tick_room(audio: np.ndarray, span: tuple[float, float]) -> np.ndarray:
    a, b = span
    piece = audio[int(a * R) : int(b * R)]
    frames = np.lib.stride_tricks.sliding_window_view(piece, TICK_WINDOW)[::TICK_HOP]
    power = np.abs(np.fft.rfft(frames * TICK_SHAPE)) ** 2
    return np.median(power, 0)[TICK_USED] / np.log(2) + 1e-20


def tick_shape(
    observed: np.ndarray, room: np.ndarray, turns: np.ndarray, active: np.ndarray
) -> np.ndarray:
    normalized = observed / np.sqrt(room)[:, None]
    loud = (np.abs(normalized) ** 2).mean(2, keepdims=True)
    wide = np.apply_along_axis(
        lambda q: np.convolve(q, np.ones(9) / 9, "same"), 1, loud
    )
    held = np.sqrt(np.maximum(wide / 2, 1))
    rotated = normalized / held * turns[:, None]
    mean = rotated.mean(0)
    power = np.abs(mean) ** 2
    for axis in (0, 1):
        power = np.apply_along_axis(
            lambda q: np.convolve(q, np.ones(3) / 3, "same"), axis, power
        )
    prototype = mean * np.clip(1 - 2.2 / len(rotated) / np.maximum(power, 1e-9), 0, 1)
    gain = (
        2 * (prototype.conj() * rotated).sum((1, 2)).real
        - (np.abs(prototype) ** 2).sum()
    )
    moved, trust = normalized / held * held * turns[:, None], 1 / held**2
    weighted = moved * trust
    full = weighted.sum(0) / trust.sum(0)
    a, b = (weighted[i::2].sum(0) / trust[i::2].sum(0) for i in (0, 1))
    keep = np.zeros(len(active))
    for i in np.flatnonzero(active):
        cells = (np.abs(prototype) > 0) & (i == THIRDS)[None]
        if cells.sum() >= 3:
            total = (np.abs(a[cells]) ** 2 + np.abs(b[cells]) ** 2).sum() / 2
            if total > 0:
                keep[i] = (a[cells].conj() * b[cells]).real.sum() / total
    confidence = np.clip((keep - 0.4) / 0.3, 0, 1)
    shrink = np.minimum(np.abs(prototype) / np.maximum(np.abs(mean), 1e-12), 1)
    level = np.sqrt(np.average(room, axis=0, weights=np.clip(gain, 1e-6, None)))
    return full * shrink * confidence[THIRDS][None] * level


def tick_train(
    strokes: np.ndarray, times: np.ndarray, indices: np.ndarray, frames: int
) -> np.ndarray:
    output = np.zeros(frames + 6 * TICK_SIZE)
    for beat, at in zip(indices, times, strict=True):
        spot = at * R - TICK_EARLY - TICK_WINDOW
        start = int(np.floor(spot))
        full = np.zeros((len(TICK_FRAMES), len(TICK_HZ)), complex)
        full[:, TICK_USED] = strokes[beat % len(strokes)]
        full *= np.exp(-2j * np.pi * TICK_HZ * ((spot - start) / R))
        chunks = np.fft.irfft(full, TICK_WINDOW) * TICK_SHAPE
        for part, offset in zip(chunks, TICK_FRAMES, strict=True):
            left = TICK_SIZE + start + offset
            output[left : left + TICK_WINDOW] += part / (TICK_WINDOW / TICK_HOP / 2)
    return output[TICK_SIZE : TICK_SIZE + frames]


def check_ticks(params: dict, frames: int) -> tuple[np.ndarray, ...]:
    at = np.asarray(params["observations_s"])
    numbers = np.asarray(params["beat_indices"])
    rooms = np.asarray(params["rest_ids"])
    delay = np.asarray(params["delay_indices"])
    active = np.asarray(params["active_thirds"])
    if (
        type(params["bar"]) is not int
        or params["bar"] != 3
        or at.ndim != 1
        or at.dtype.kind not in "fiu"
        or not 6 <= len(at) <= 128
        or not all(
            v.shape == at.shape and v.dtype.kind in "iu"
            for v in (numbers, rooms, delay)
        )
        or not np.isfinite(at).all()
        or at[0] < 0
        or at[-1] > frames / R
        or np.any(np.diff(at) <= 0)
        or active.shape != (int(THIRDS[-1]) + 1,)
        or active.dtype.kind != "b"
        or delay.min() < 0
        or delay.max() >= len(TICK_LAGS)
        or rooms.min() < 0
        or rooms.max() >= len(params["rests"])
    ):
        raise ValueError("Invalid metronome observations")
    first, beat = number(params["first_s"]), number(params["beat_s"])
    begin, end = params["render_from"], params["render_to"]
    if not (
        0 <= first < beat
        and 0.25 <= beat <= 2
        and type(begin) is int
        and type(end) is int
        and 0 <= begin <= end <= frames / R / beat
        and np.all(numbers >= 0)
        and np.all(numbers <= frames / R / beat)
        and np.all(numbers[1:] > numbers[:-1])
        and all(
            params["rests"][i][0] <= t <= params["rests"][i][1]
            for i, t in zip(rooms, at, strict=True)
        )
    ):
        raise ValueError("Invalid metronome timing")
    return at.astype(np.float64), numbers, rooms, delay, active


def metronome(audio: np.ndarray, params: dict) -> np.ndarray:
    at, numbers, rooms, delay, active = check_ticks(params, len(audio))
    moments = TICK_LAGS[delay]
    turns = np.exp(2j * np.pi * TICK_HZ[TICK_USED][None] * moments[:, None])
    selected = tick_frames(audio, at)
    profiles = {i: tick_room(audio, params["rests"][i]) for i in np.unique(rooms)}
    room = np.stack([profiles[i] for i in rooms])
    strokes = []
    for beat in range(params["bar"]):
        take = numbers % params["bar"] == beat
        if take.sum() < 2:
            raise ValueError("Too few samples of a metronome beat")
        strokes.append(tick_shape(selected[take], room[take], turns[take], active))
    first, beat = params["first_s"], params["beat_s"]
    begin, end = params["render_from"], params["render_to"]
    indices = np.arange(begin, end + 1)
    grid = first + indices * beat
    return tick_train(
        np.stack(strokes), grid + np.interp(grid, at, moments), indices, len(audio)
    )
