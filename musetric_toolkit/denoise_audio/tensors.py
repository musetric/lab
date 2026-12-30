# ruff: noqa: PLR0913
from __future__ import annotations

import functools
import inspect
import os

import numpy as np
import torch
from torch.nn.functional import pad as torch_pad

DEVICE = torch.device(os.environ.get("MUSETRIC_DENOISE_DEVICE", "cpu"))
if DEVICE.type not in {"cpu", "cuda"}:
    raise ValueError("Select a CPU or CUDA device")
if DEVICE.type == "cuda" and not torch.cuda.is_available():
    raise RuntimeError("Requested CUDA backend is unavailable")
BLOCK, SAME_STATE = 64, 1e-9


def tensor(values, kind: torch.dtype | None = None) -> torch.Tensor:
    made = (
        values
        if isinstance(values, torch.Tensor)
        else torch.as_tensor(np.ascontiguousarray(values))
    )
    if kind is None and made.is_floating_point() and made.dtype != torch.float64:
        kind = torch.float32
    return made.to(DEVICE, kind) if kind else made.to(DEVICE)


def array(values):
    if isinstance(values, torch.Tensor):
        return values.detach().cpu().numpy()
    if isinstance(values, dict):
        return {name: array(one) for name, one in values.items()}
    if type(values) in (list, tuple):
        return type(values)(array(one) for one in values)
    return values


def carried(values):
    if isinstance(values, np.ndarray) and values.dtype.kind in "fbiuc":
        return tensor(values)
    if type(values) in (list, tuple):
        return type(values)(carried(one) for one in values)
    return values


def from_outside(values) -> bool:
    return isinstance(values, np.ndarray) or (
        type(values) in (list, tuple) and any(from_outside(one) for one in values)
    )


def on_card(work):
    @functools.wraps(work)
    def called(*given, **named):
        if not from_outside(given) and not from_outside(tuple(named.values())):
            return work(*given, **named)
        with torch.inference_mode():
            return array(
                work(
                    *carried(given),
                    **{name: carried(one) for name, one in named.items()},
                )
            )

    return called


def along(
    count: int, step: float = 1.0, kind: torch.dtype = torch.float64
) -> torch.Tensor:
    return torch.arange(count, device=DEVICE, dtype=kind) * step


def fade(values, first: float, last: float) -> torch.Tensor:
    values = (
        values
        if isinstance(values, torch.Tensor)
        else tensor(np.asarray(values, np.float64))
    )
    return (
        torch.sin(np.pi / 2 * ((values - first) / (last - first)).clamp(0, 1)) ** 2
    ).to(torch.float32)


def padded(
    values: torch.Tensor,
    before: int,
    after: int,
    axis: int,
    mode: str = "edge",
    fill: float = 0.0,
) -> torch.Tensor:
    if before == 0 and after == 0:
        return values
    count = values.shape[axis]
    if mode == "zero":
        shape = list(values.shape)
        ends = []
        for more in (before, after):
            shape[axis] = more
            ends.append(
                torch.full(shape, fill, dtype=values.dtype, device=values.device)
            )
        return torch.cat([ends[0], values, ends[1]], axis)
    at = torch.arange(-before, count + after, device=values.device)
    if mode == "edge":
        at = at.clamp(0, count - 1)
    else:
        round_trip = max(2 * (count - 1), 1)
        at = at.remainder(round_trip)
        at = torch.where(at >= count, round_trip - at, at)
    return values.index_select(axis, at)


def windows(values: torch.Tensor, width: int, axis: int) -> torch.Tensor:
    return values.unfold(axis, width, 1)


def highest(values: torch.Tensor, width: int, axis: int) -> torch.Tensor:
    made, reach = values, 1
    while reach < width:
        step = min(reach, width - reach)
        count = made.shape[axis] - step
        made = torch.maximum(
            made.narrow(axis, 0, count), made.narrow(axis, step, count)
        )
        reach += step
    return made


def lowest(values: torch.Tensor, width: int, axis: int) -> torch.Tensor:
    return -highest(-values, width, axis)


def highest_near(
    values: torch.Tensor, reach: int, axis: int, mode: str = "zero"
) -> torch.Tensor:
    return highest(padded(values, reach, reach, axis, mode), 2 * reach + 1, axis)


def boxed(values: torch.Tensor, count: int, axis: int) -> torch.Tensor:
    if count == 1:
        return values
    half, long = count // 2, values.shape[axis]
    summed = padded(values.to(torch.float64).cumsum(axis), 1, 0, axis, "zero")
    at = torch.arange(long, device=values.device)
    last, first = (at + half + 1).clamp(max=long), (at - half).clamp(min=0)
    shape = [1] * values.ndim
    shape[axis] = long
    return (
        (summed.index_select(axis, last) - summed.index_select(axis, first))
        / (last - first).reshape(shape)
    ).to(torch.float32)


def even(
    values: torch.Tensor, hertz: torch.Tensor, octave: float, least_hz: float
) -> torch.Tensor:
    step, count = float(hertz[1] - hertz[0]), len(hertz)
    summed = padded(values.to(torch.float64).cumsum(1), 1, 0, 1, "zero")
    half = (hertz * (2 ** (octave / 2) - 1)).clamp(min=max(least_hz, step))
    first = torch.floor((hertz - half - hertz[0]) / step).long().clamp(min=0)
    last = (torch.ceil((hertz + half - hertz[0]) / step).long() + 1).clamp(max=count)
    return (
        (summed.index_select(1, last) - summed.index_select(1, first)) / (last - first)
    ).to(torch.float32)


def between(
    at: torch.Tensor, places: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    at, places = at.to(torch.float64), places.to(torch.float64)
    if len(places) == 1:
        none = torch.zeros(at.shape, dtype=torch.long, device=at.device)
        return none, none, torch.zeros_like(at)
    right = torch.searchsorted(places, at.contiguous(), right=True).clamp(
        1, len(places) - 1
    )
    share = ((at - places[right - 1]) / (places[right] - places[right - 1])).clamp(0, 1)
    return right - 1, right, share


def interp(
    at: torch.Tensor, places: torch.Tensor, values: torch.Tensor
) -> torch.Tensor:
    left, right, share = between(at, places)
    values = values.to(torch.complex128 if values.is_complex() else torch.float64)
    return values[left] + share * (values[right] - values[left])


def interp_rows(
    at: torch.Tensor, places: torch.Tensor, rows: torch.Tensor
) -> torch.Tensor:
    left, right, share = between(at, places)
    rows = rows.to(torch.float64)
    return rows[:, left] + share * (rows[:, right] - rows[:, left])


def frames_at(
    wave: torch.Tensor, first: int, last: int, size: int, hop: int
) -> torch.Tensor:
    begin, end = first * hop - size // 2, (last - 1) * hop + size // 2
    piece = padded(
        wave[max(0, begin) : max(0, end)],
        max(0, -begin),
        max(0, end - max(len(wave), 0)),
        0,
        "zero",
    )
    return piece.unfold(0, size, hop)


def spectra(
    wave: torch.Tensor, first: int, last: int, size: int, hop: int, shape: torch.Tensor
) -> torch.Tensor:
    return torch.fft.rfft(
        frames_at(wave, first, last, size, hop).to(shape.dtype) * shape, dim=2
    )


def laid(out: torch.Tensor, waves: torch.Tensor, first: int, hop: int) -> None:
    count, channels, size = waves.shape
    times = size // hop
    begin = first * hop + size // 2
    added = torch.zeros(
        (count + times - 1, channels, hop), dtype=waves.dtype, device=waves.device
    )
    parts = waves.reshape(count, channels, times, hop)
    for one in range(times):
        added[one : one + count] += parts[:, :, one]
    flat = added.permute(0, 2, 1).reshape(-1, channels)
    end = min(begin + len(flat), len(out))
    out[begin:end] += flat[: end - begin]


def back(spectrum: torch.Tensor, size: int, shape: torch.Tensor) -> torch.Tensor:
    return torch.fft.irfft(spectrum, size, dim=2) * shape


def root_hann(size: int) -> torch.Tensor:
    return tensor(np.sqrt(np.hanning(size + 1)[:-1]).astype(np.float32))


def energy(spectrum: torch.Tensor) -> torch.Tensor:
    return (spectrum.real.square() + spectrum.imag.square()).sum(1)


def walked(rows: tuple[torch.Tensor, ...], starts: torch.Tensor, step) -> torch.Tensor:
    walks, count = rows[0].shape[:2]
    whole = -(-count // BLOCK)
    blocks = [
        padded(one, 0, whole * BLOCK - count, 1, "zero").reshape(
            walks * whole, BLOCK, -1
        )
        for one in rows
    ]
    states, made = starts.new_zeros((walks * whole, starts.shape[1])), starts.new_zeros(
        (walks * whole, BLOCK, starts.shape[1])
    )
    states[::whole] = starts
    todo = torch.arange(walks * whole, device=starts.device)
    while len(todo):
        state, went = states[todo], []
        for parts in zip(*(one[todo].unbind(1) for one in blocks), strict=False):
            state = step(*parts, state)
            went.append(state)
        made[todo] = torch.stack(went, 1)
        goes_on = (todo + 1) % whole != 0
        after, state = todo[goes_on] + 1, state[goes_on]
        changed = ((states[after] - state).abs() > SAME_STATE).any(1)
        todo = after[changed]
        states[todo] = state[changed]
    return made.reshape(walks, whole * BLOCK, -1)[:, :count]


def quantile(values: torch.Tensor, share: float, axis: int = 0) -> torch.Tensor:
    count = values.shape[axis]
    ordered = values.sort(axis).values
    place = share * (count - 1)
    low = min(int(place), count - 1)
    high = min(low + 1, count - 1)
    first, second = ordered.select(axis, low), ordered.select(axis, high)
    return first + (second - first) * (place - low)


def median(values: torch.Tensor, axis: int = 0) -> torch.Tensor:
    return quantile(values, 0.5, axis)


def zero_padded(values: torch.Tensor, before: int, after: int) -> torch.Tensor:
    return torch_pad(values, (before, after))


def carries(*names: str):
    def around(work):
        places = inspect.signature(work)

        @functools.wraps(work)
        def called(*given, **named):
            here = places.bind(*given, **named)
            outside = any(from_outside(here.arguments.get(name)) for name in names)
            for name in names:
                if from_outside(here.arguments.get(name)):
                    here.arguments[name] = carried(here.arguments[name])
            with torch.inference_mode():
                made = work(*here.args, **here.kwargs)
            return array(made) if outside else made

        return called

    return around
