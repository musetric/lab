# ruff: noqa: PLR0913, PLR2004
from __future__ import annotations

import functools
from dataclasses import dataclass

import numpy as np
import torch

from musetric_toolkit.denoise_audio import noise_floor as nf
from musetric_toolkit.denoise_audio.tensors import (
    along,
    highest,
    interp,
    median,
    on_card,
    padded,
    quantile,
)

SIZES, FRAMES_AT_LEAST, REST_INSIDE = (32768, 16384, 8192), 4, 0.95
FROM_HZ, BESIDE_HZ, CORE_HZ = 30.0, 45.0, 3.0
STANDS_OVER_DB, GOES_ON_QUANTILE, GOES_ON_SHARE, MOST_LINES, MOST_FRAMES = (
    9.0,
    0.2,
    0.2,
    120,
    60,
)
STEP_S, KEEP_HZ, LIKE_THE_LINE, SUNG_WEIGHT = 0.05, 2.0, 1.6, 0.3
SPANS_S, LEVEL_SPANS_S, KNOWN_LEAST, OFF_AT_MOST = (
    (0.75, 1.5, 3.0, 6.0),
    (4.0, 10.0, 30.0, 1000.0),
    0.25,
    0.5,
)
(
    UNDER_VOICE,
    UNDER_KEEP_HZ,
    UNDER_TIMES,
    UNDER_FRAMES,
    UNDER_OVER_USUAL,
    UNDER_MULTIPLE,
    UNDER_MULTIPLES,
) = (0.75, 8.0, 5.0, 9, 1.3, 3e-3, 10)
NEXT_TO_HZ, NEXT_KEEP_HZ, IS_A_LINE, HUM_HZ = 16.0, 5.0, (2.0, 4.0), (20.0, 35.0)
SOUND_CHUNK, TIMES_AT_ONCE = 1 << 21, 1024
REST_AT_LEAST_S, REST_APART_S, SILENT, SILENT_BLOCK = 1.2, 2.0, 1e-6, 256
STANDS_S, STANDS_KNOWN, LOUDER_IS_VOICE = (0.75, 4.0), 0.4, 4.0
EVEN_FEWEST, EVEN_WITHIN_DB, TURNS_ALIKE, LAGS_APART = 40, (2.5, 5.0), (0.85, 0.93), 1.3
WHOLE_IN_REST = 0.6
GONE_UNDER, GONE_FRAMES, GONE_SHARE = 0.5, 9, (0.5, 0.8)
(
    NAMED_NEAR_HZ,
    NAMED_IS_SEEN,
    NAMED_KEEP_HZ,
    NAMED_BESIDE_HZ,
    NAMED_TIMES,
    NAMED_EVEN_S,
) = (1.0, 0.05, 12.0, 28.0, 3.0, 0.1)


@dataclass(frozen=True)
class Line:
    hertz: float
    over_db: float
    under_voice: bool = False
    power: float = 0.0


def rest_frames(rest: np.ndarray, hop: int, length: int, size: int) -> np.ndarray:
    starts = np.arange(0, length - size + 1, size // 4)
    summed = np.r_[
        0,
        np.cumsum(
            np.interp(np.arange(0, length, 64), np.arange(len(rest)) * hop, rest) > 0.9
        ),
    ]
    inside = (
        summed[np.minimum((starts + size) // 64, len(summed) - 1)]
        - summed[starts // 64]
    ) / (size // 64)
    return starts[inside >= REST_INSIDE]


def tell_enough(starts: np.ndarray, size: int, rate: int) -> bool:
    if not len(starts):
        return False
    whole = (
        len(
            np.unique(
                np.concatenate(
                    [np.arange(at // 1024, (at + size) // 1024) for at in starts]
                )
            )
        )
        * 1024
        / rate
    )
    return whole >= REST_AT_LEAST_S or (starts[-1] - starts[0]) / rate >= REST_APART_S


def rests_heard(
    length: int, rest: np.ndarray, hop: int, rate: int
) -> tuple[int, np.ndarray]:
    for size in SIZES:
        starts = rest_frames(rest, hop, length, size)
        if len(starts) >= FRAMES_AT_LEAST and tell_enough(starts, size, rate):
            return (
                size,
                starts[
                    np.unique(
                        np.linspace(
                            0, len(starts) - 1, min(len(starts), MOST_FRAMES)
                        ).astype(int)
                    )
                ],
            )
    return SIZES[-1], np.zeros(0, int)


def energy(values: torch.Tensor) -> torch.Tensor:
    return (
        values.real.square() + values.imag.square()
        if values.is_complex()
        else values.square()
    ).sum(1)


def read_between(rows: torch.Tensor, places: torch.Tensor) -> torch.Tensor:
    places = places.clamp(0, len(rows) - 1)
    before = places.long().clamp(max=max(len(rows) - 2, 0))
    share = (places - before)[:, None]
    return (
        rows[before] * (1 - share) + rows[(before + 1).clamp(max=len(rows) - 1)] * share
    )


def mean_of(values: torch.Tensor, count: int) -> torch.Tensor:
    return padded(values, count // 2, count // 2, 0, "edge").unfold(0, count, 1).mean(1)


@on_card
def sounds_at(audio: torch.Tensor) -> torch.Tensor:
    blocks = -(-len(audio) // SILENT_BLOCK)
    loud = (
        padded(audio.abs().amax(1), 0, blocks * SILENT_BLOCK - len(audio), 0, "zero")
        .reshape(blocks, SILENT_BLOCK)
        .amax(1)
        > SILENT
    )
    inner = padded(loud.to(torch.float64), 1, 1, 0, "zero", 1.0).unfold(0, 3, 1).amin(1)
    return read_between(inner[:, None], along(len(audio)) / SILENT_BLOCK - 0.5)[:, 0]


def over_beside(
    audio: torch.Tensor,
    less: torch.Tensor,
    starts: np.ndarray,
    size: int,
    rate: int,
    near: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    step, shape = rate / size, torch.as_tensor(
        np.hanning(size + 1)[:-1], device=audio.device
    )
    wide, core = round(BESIDE_HZ / step), max(3, round(CORE_HZ / step))
    bins = (
        slice(None)
        if near is None
        else slice(max(0, round(near / step) - 2 * wide), round(near / step) + 2 * wide)
    )
    at = (
        torch.as_tensor(starts, device=audio.device)[:, None]
        + torch.arange(size, device=audio.device)
    ).flatten()
    frames = (
        (audio[at] - less[at])
        .to(torch.float64)
        .reshape(len(starts), size, -1)
        .transpose(1, 2)
    )
    power = energy(torch.fft.rfft(frames * shape, dim=2)[:, :, bins])
    mean, steady = power.mean(0), quantile(power, GOES_ON_QUANTILE, 0)
    away = torch.as_tensor(
        np.r_[0 : wide - core, wide + core + 1 : 2 * wide + 1], device=audio.device
    )
    beside = median(
        padded(mean, wide, wide, 0, "reflect").unfold(0, 2 * wide + 1, 1)[:, away], 1
    )
    over = 10 * torch.log10(mean.clamp(min=1e-30) / beside.clamp(min=1e-30))
    peak = mean == highest(padded(mean, core, core, 0, "edge"), 2 * core + 1, 0)
    hertz = (np.arange(len(mean)) + (bins.start or 0)) * step
    stands = (
        peak
        & (over > STANDS_OVER_DB)
        & (steady > GOES_ON_SHARE * mean)
        & (mean > 1e-12)
    )
    return hertz, over.cpu().numpy(), stands.cpu().numpy() & (hertz > FROM_HZ)


def spectrum_of(audio: torch.Tensor, size: int) -> torch.Tensor:
    return torch.stack(
        [
            torch.fft.rfft(side.to(torch.float64), size).to(torch.complex64)
            for side in audio.T
        ],
        1,
    )


def at_zero(
    spectrum: torch.Tensor,
    size: int,
    hertz: float,
    times: torch.Tensor,
    rate: int,
    keep_hz: float = KEEP_HZ,
    begins: int = 0,
) -> torch.Tensor:
    middle, width = hertz * size / rate, keep_hz * size / rate
    bins = np.arange(int(np.ceil(middle - width)), int(np.floor(middle + width)) + 1)
    bins = bins[(bins > 0) & (bins >= begins) & (bins < begins + len(spectrum))]
    away = torch.as_tensor(bins - middle, device=times.device)
    kept = (
        spectrum[bins[0] - begins : bins[-1] + 1 - begins].to(torch.complex128)
        * torch.cos(np.pi / 2 * away / width)[:, None] ** 2
    )
    parts = (
        torch.outer(some, away) / size
        for some in times.to(torch.float64).split(TIMES_AT_ONCE)
    )
    return (
        torch.cat(
            [
                torch.polar(torch.ones_like(turns), 2 * np.pi * (turns - turns.round()))
                @ kept
                for turns in parts
            ]
        )
        / size
    )


@functools.lru_cache(16)
def spans_heard(
    count: int, spans: tuple[float, ...], device: torch.device
) -> tuple[int, torch.Tensor, list[int], list[float]]:
    shapes = [np.hanning(2 * min(round(span / STEP_S), count) + 3) for span in spans]
    size = 2 ** int(np.ceil(np.log2(count + max(len(shape) for shape in shapes))))
    return (
        size,
        torch.stack(
            [
                torch.fft.fft(torch.as_tensor(shape, device=device), size)
                for shape in shapes
            ]
        ),
        [len(shape) // 2 for shape in shapes],
        [float(shape.sum()) for shape in shapes],
    )


@on_card
def held(
    values: torch.Tensor, weights: torch.Tensor, spans: tuple[float, ...] = SPANS_S
) -> torch.Tensor:
    count, weights = len(values), weights.to(torch.float64)
    size, shapes, middles, sums = spans_heard(count, tuple(spans), values.device)
    laid = torch.cat(
        [weights[:, None].to(torch.complex128), values * weights[:, None]], 1
    )
    summed = torch.fft.ifft(
        torch.fft.fft(laid, size, dim=0)[None] * shapes[:, :, None], dim=1
    )
    made, open_share = torch.zeros_like(laid[:, 1:]), torch.ones(
        count, dtype=torch.float64, device=values.device
    )
    for order, (middle, whole) in enumerate(zip(middles, sums, strict=False)):
        known, here = (
            summed[order, middle : middle + count, 0].real / whole,
            summed[order, middle : middle + count, 1:],
        )
        share = open_share * (
            (known / KNOWN_LEAST).clamp(0, 1)
            if order < len(middles) - 1
            else (known > 1e-6)
        )
        made = made + here / (known * whole).clamp(min=1e-9)[:, None] * share[:, None]
        open_share = open_share - share
    return made if values.is_complex() else made.real


@on_card
def multiple_of(hertz: float, lowest: float) -> bool:
    times = round(hertz / lowest)
    return (
        1 < times <= UNDER_MULTIPLES
        and abs(hertz / times / lowest - 1) < UNDER_MULTIPLE
    )


def lasting(level: torch.Tensor) -> torch.Tensor:
    return (
        padded(level, UNDER_FRAMES // 2, UNDER_FRAMES // 2, 0, "edge")
        .unfold(0, UNDER_FRAMES, 1)
        .median(1)
        .values
    )


def usual_in_rests(
    level: torch.Tensor, quiet: torch.Tensor, nearby: bool
) -> torch.Tensor:
    return held(level[:, None], quiet, LEVEL_SPANS_S)[:, 0].clamp(
        min=1e-12 if nearby else float(median(level[quiet]))
    )


def swelling(slow: torch.Tensor, quiet: torch.Tensor) -> torch.Tensor:
    level = energy(slow).sqrt()
    return lasting(level) / usual_in_rests(level, quiet, True)


def under_the_voice(
    slow: torch.Tensor,
    beside: torch.Tensor,
    quiet: torch.Tensor,
    others: list[torch.Tensor] | None = None,
) -> torch.Tensor:
    level = energy(slow).sqrt()
    steps = torch.log(
        level.clamp(min=1e-12) / beside.clamp(min=1e-12) / IS_A_LINE[0]
    ) / np.log(IS_A_LINE[1] / IS_A_LINE[0])
    clear = mean_of(steps.clamp(0, 1), UNDER_FRAMES)
    most = UNDER_TIMES**clear * usual_in_rests(level, quiet, False)
    if others:
        as_the_others = (UNDER_OVER_USUAL * torch.stack(others).amin(0)).clamp(
            min=1
        ) * usual_in_rests(level, quiet, True)
        most = torch.where(quiet, most, torch.minimum(most, as_the_others))
    most = torch.minimum(UNDER_OVER_USUAL * lasting(level), most)
    return slow * (most / level.clamp(min=1e-12)).clamp(max=1)[:, None]


def apart_in_rests(slow: torch.Tensor, inside: torch.Tensor) -> float:
    level = 10 * torch.log10(energy(slow) + 1e-20)[inside]
    return (
        float(quantile(level, 0.84) - quantile(level, 0.16))
        if len(level) >= EVEN_FEWEST
        else np.inf
    )


def turn_of(slow: torch.Tensor, inside: torch.Tensor) -> float:
    turn, lag = (
        float(
            torch.angle(
                (
                    slow[1:] * slow[:-1].conj() * (inside[1:] & inside[:-1])[:, None]
                ).sum()
            )
        ),
        2,
    )
    while lag < len(slow):
        pairs = (slow[lag:] * slow[:-lag].conj()).sum(1) * (
            inside[lag:] & inside[:-lag]
        )
        both, size, count = (
            pairs.sum() * np.exp(-1j * turn * lag),
            float(pairs.abs().sum()),
            int((pairs != 0).sum()),
        )
        if count >= EVEN_FEWEST:
            if float(both.abs()) < TURNS_ALIKE[0] * size:
                break
            turn += float(torch.angle(both)) / lag
        lag = max(lag + 1, round(LAGS_APART * lag))
    return turn


@on_card
def straight_wave(
    slow: torch.Tensor, inside: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    if apart_in_rests(slow, inside) > EVEN_WITHIN_DB[1]:
        return torch.zeros_like(slow), torch.zeros(
            (len(slow), 1), dtype=torch.float64, device=slow.device
        )
    turn = turn_of(slow, inside)
    straight = torch.exp(1j * turn * along(len(slow)))[:, None]
    wave, loud = held(slow / straight, inside, LEVEL_SPANS_S), held(
        slow.abs(), inside, LEVEL_SPANS_S
    )
    alike = (energy(wave) / energy(loud).clamp(min=1e-24)).sqrt()
    return (
        wave * straight,
        ((alike - TURNS_ALIKE[0]) / (TURNS_ALIKE[1] - TURNS_ALIKE[0])).clamp(0, 1)[
            :, None
        ],
    )


@on_card
def one_wave(
    slow: torch.Tensor, inside: torch.Tensor, line: torch.Tensor
) -> torch.Tensor | None:
    if apart_in_rests(slow, inside) > EVEN_WITHIN_DB[0]:
        return None
    usual = held(energy(slow).sqrt()[:, None], inside, LEVEL_SPANS_S)[:, 0]
    return line * (usual / energy(line).sqrt().clamp(min=1e-12))[:, None]


def heard_in_rests(
    rests: torch.Tensor,
    begins: int,
    size: int,
    hertz: float,
    times: torch.Tensor,
    quiet: torch.Tensor,
    rate: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    turns = (begins + along(len(rests))) * times[len(times) // 2] / size
    kernel = at_zero(
        torch.exp(-2j * np.pi * (turns - turns.round()))[:, None],
        size,
        hertz,
        times,
        rate,
        begins=begins,
    ).abs()[:, 0]
    long = 2 ** int(np.ceil(np.log2(2 * len(times))))
    whole = torch.fft.irfft(
        torch.fft.rfft(quiet.to(torch.float64), long)
        * torch.fft.rfft(kernel / kernel.sum(), long),
        long,
    )[len(times) // 2 :][: len(times)]
    return at_zero(rests, size, hertz, times, rate, begins=begins) / whole.clamp(
        min=WHOLE_IN_REST
    )[:, None], quiet & (whole > WHOLE_IN_REST)


def line_of(slow: torch.Tensor, quiet: torch.Tensor) -> torch.Tensor:
    level = energy(slow).sqrt()
    usual = held(
        level.clamp(max=3 * float(median(level[quiet])))[:, None], quiet, LEVEL_SPANS_S
    )[:, 0].clamp(min=1e-12)
    like = (level < LIKE_THE_LINE * usual) & (level > usual / LIKE_THE_LINE)
    weight = torch.where(quiet, 1.0, SUNG_WEIGHT).to(torch.float64)
    guess = held(slow, like * weight)
    for _ in range(3):
        guess = held(slow, (energy(slow - guess).sqrt() < usual) * weight * like)
    away = slow - guess
    return (
        guess
        + away
        * (OFF_AT_MOST * usual / energy(away).sqrt().clamp(min=1e-12)).clamp(max=1)[
            :, None
        ]
    )


def where_it_stands(slow: torch.Tensor, line: torch.Tensor) -> torch.Tensor:
    size = energy(line)
    like = 1 / (1 + (energy(slow) / (LOUDER_IS_VOICE * size).clamp(min=1e-24)) ** 2)
    told, known = [], []
    for span in STANDS_S:
        shape = torch.as_tensor(
            np.hanning(2 * min(round(span / STEP_S), len(size)) + 3), device=slow.device
        )

        def near(values: torch.Tensor, shape: torch.Tensor = shape) -> torch.Tensor:
            return (
                padded(values, len(shape) // 2, len(shape) // 2, 0, "zero").unfold(
                    0, len(shape), 1
                )
                @ shape
            )

        told.append(
            near(like * (line.conj() * slow).sum(1).real)
            / near(like * size).clamp(min=1e-24)
        )
        known.append(near(like) / near(torch.ones_like(size)))
    close = (known[0] / STANDS_KNOWN).clamp(0, 1)
    return (close * told[0] + (1 - close) * told[1]).clamp(0, 1)


@on_card
def heard_there(slow: torch.Tensor, line: torch.Tensor) -> torch.Tensor:
    gone = energy(slow) < GONE_UNDER**2 * energy(line)
    share = mean_of(gone.to(torch.float64), GONE_FRAMES)
    return 1 - ((share - GONE_SHARE[0]) / (GONE_SHARE[1] - GONE_SHARE[0])).clamp(0, 1)


def as_sound(
    slow: torch.Tensor, step: float, hertz: float, length: int, rate: int
) -> torch.Tensor:
    made = torch.empty((length, slow.shape[1]), dtype=torch.float64, device=slow.device)
    for first in range(0, length, SOUND_CHUNK):
        at = first + along(min(SOUND_CHUNK, length - first))
        turns = hertz * at / rate
        turns = 2 * np.pi * (turns - turns.round())[:, None]
        wave = read_between(slow, at / step)
        made[first : first + len(at)] = 2 * (
            wave.real * torch.cos(turns) - wave.imag * torch.sin(turns)
        )
    return made


def moments_of(
    spectrum: torch.Tensor,
    size: int,
    middle: int,
    rate: int,
    keep_hz: float,
    count: int,
) -> torch.Tensor:
    away = torch.arange(
        -int(keep_hz * size / rate),
        int(keep_hz * size / rate) + 1,
        device=spectrum.device,
    )
    kept = torch.zeros(
        (count, spectrum.shape[1]), dtype=torch.complex128, device=spectrum.device
    )
    kept[away % count] = (
        spectrum[middle + away]
        * torch.cos(np.pi / 2 * away.to(torch.float64) * rate / size / keep_hz)[:, None]
        ** 2
    )
    return torch.fft.ifft(kept, dim=0) * count / size


def at_its_moment(
    spectrum: torch.Tensor,
    size: int,
    middle: int,
    rate: int,
    line: torch.Tensor,
    usual: torch.Tensor,
    step: float,
) -> tuple[float, torch.Tensor]:
    count, apart = 2 ** int(np.ceil(np.log2(8 * NAMED_KEEP_HZ * size / rate))), round(
        NAMED_BESIDE_HZ * size / rate
    )
    now, below, above = (
        moments_of(spectrum, size, middle + away, rate, NAMED_KEEP_HZ, count)
        for away in (0, -apart, apart)
    )
    places, loud = along(count) * size / count / step, energy(now).sqrt()
    wide = 2 * round(NAMED_EVEN_S * count * rate / size / 2) + 1
    over = (
        mean_of(loud**2, wide)
        / torch.minimum(
            mean_of(energy(below), wide), mean_of(energy(above), wide)
        ).clamp(min=1e-24)
    ).sqrt()
    clear = (
        torch.log(over.clamp(min=1e-9) / IS_A_LINE[0])
        / np.log(IS_A_LINE[1] / IS_A_LINE[0])
    ).clamp(0, 1)[:, None]
    held_back = (
        NAMED_TIMES
        * read_between(usual[:, None], places)
        / loud.clamp(min=1e-12)[:, None]
    ).clamp(max=1)
    return size / count, clear * now * held_back + (1 - clear) * read_between(
        line, places
    )


@on_card
def lines_by_name(
    audio: torch.Tensor, rate: int, named_hz: tuple[float, ...]
) -> tuple[torch.Tensor, list[Line]]:
    out, lines = torch.zeros_like(audio), []
    if not named_hz:
        return out, lines
    size, step = 2 ** int(np.ceil(np.log2(len(audio) + rate))), round(STEP_S * rate)
    whole, times, sounds = (
        spectrum_of(audio, size),
        along(len(audio) // step + 2, step),
        sounds_at(audio),
    )
    heard = sounds[times.long().clamp(max=len(audio) - 1)] > 0.5
    for named in named_hz:
        first = int((named - NAMED_NEAR_HZ) * size / rate)
        middle = first + int(
            energy(
                whole[first : int((named + NAMED_NEAR_HZ) * size / rate) + 2]
            ).argmax()
        )
        exact = middle * rate / size
        slow = at_zero(whole, size, exact, times, rate)
        sides = (
            sum(
                energy(at_zero(whole, size, exact + off, times, rate))
                for off in (-NEXT_TO_HZ, NEXT_TO_HZ)
            )
            / 2
        )
        over = energy(slow) / sides.clamp(min=1e-24)
        seen = heard & (over > IS_A_LINE[0] ** 2)
        if int(seen.sum()) < NAMED_IS_SEEN * int(heard.sum()) or not seen.any():
            continue
        part = line_of(slow, seen)
        usual = held(energy(slow).sqrt()[:, None], seen, LEVEL_SPANS_S)[:, 0]
        apart, wave = at_its_moment(
            whole,
            size,
            middle,
            rate,
            part * where_it_stands(slow, part)[:, None],
            usual,
            step,
        )
        out += as_sound(wave, apart, exact, len(audio), rate)
        lines.append(
            Line(round(exact, 2), round(float(10 * torch.log10(median(over[seen]))), 1))
        )
    return out * sounds[:, None], lines


@on_card
def standing_lines(
    audio: torch.Tensor,
    rest: torch.Tensor,
    hop: int,
    rate: int,
    lowest_hz: float = 0.0,
    stays_hz: tuple[tuple[float, float], ...] = (),
) -> tuple[torch.Tensor, list[Line]]:
    out, lines = torch.zeros_like(audio), []
    heard_at, starts = rests_heard(len(audio), rest.cpu().numpy(), hop, rate)
    if not len(starts):
        return out, lines
    hertz, over, stands = over_beside(audio, out, starts, heard_at, rate)
    found = np.flatnonzero(
        stands
        & ~np.any(
            [(hertz > low) & (hertz < high) for low, high in stays_hz]
            or [np.zeros(len(hertz), bool)],
            axis=0,
        )
    )
    if not len(found):
        return out, lines
    size, step, sounds = (
        2 ** int(np.ceil(np.log2(len(audio) + rate))),
        round(STEP_S * rate),
        sounds_at(audio),
    )
    in_rest = (interp(along(len(audio)), along(len(rest), hop), rest) > 0.9) & (
        sounds > 0.5
    )
    reach = rate / heard_at + 2 * KEEP_HZ
    in_rests = spectrum_of(torch.where(in_rest[:, None], audio, 0), size)
    rests = {
        one: (
            begins,
            in_rests[begins : int((hertz[one] + reach) * size / rate)].clone(),
        )
        for one in found
        for begins in [max(0, int((hertz[one] - reach) * size / rate))]
    }
    del in_rests
    whole, times = spectrum_of(audio, size), along(len(audio) // step + 2, step)
    quiet = in_rest[times.long().clamp(max=len(audio) - 1)]
    order = found[np.argsort(-over[found])][:MOST_LINES]
    under = hertz[order] < UNDER_VOICE * lowest_hz

    def at_its_peak(one, first, last):
        return float(
            (
                first
                + int(
                    energy(
                        rests[one][1][first - rests[one][0] : last - rests[one][0]]
                    ).argmax()
                )
            )
            * rate
            / size
        )

    def around(one):
        return (
            max(1, int((hertz[one] - rate / heard_at) * size / rate)),
            int((hertz[one] + rate / heard_at) * size / rate) + 2,
        )

    low = order[under]
    of_low = {
        one: [
            other
            for other in order
            if other != one
            and abs(hertz[other] - hertz[one]) > NEXT_TO_HZ
            and (other in low or multiple_of(hertz[other], hertz[one]))
        ]
        for one in low
    }
    swell = {
        one: swelling(
            at_zero(
                whole, size, at_its_peak(one, *around(one)), times, rate, UNDER_KEEP_HZ
            ),
            quiet,
        )
        for one in {other for others in of_low.values() for other in others}
    }
    for one, alone in zip(
        np.r_[order[under], order[~under]], np.sort(under)[::-1], strict=False
    ):
        if lines:
            near_hertz, _, still = over_beside(
                audio, out, starts, heard_at, rate, hertz[one]
            )
            if not (
                still & (np.abs(near_hertz - hertz[one]) < 1.5 * rate / heard_at)
            ).any():
                continue
        begins, by_itself = rests[one]
        exact = at_its_peak(one, *around(one))
        if alone:
            sides = (
                sum(
                    energy(at_zero(whole, size, exact + off, times, rate, NEXT_KEEP_HZ))
                    for off in (-NEXT_TO_HZ, NEXT_TO_HZ)
                )
                / 2
            )
            part = under_the_voice(
                at_zero(whole, size, exact, times, rate, UNDER_KEEP_HZ),
                (sides * UNDER_KEEP_HZ / NEXT_KEEP_HZ).sqrt(),
                quiet,
                [swell[other] for other in of_low[one]],
            )
        else:
            slow = at_zero(whole, size, exact, times, rate)
            part = line_of(slow, quiet)
            by_rests = heard_in_rests(
                by_itself, begins, size, exact, times, quiet, rate
            )
            even, (straight, sure) = one_wave(*by_rests, part), straight_wave(*by_rests)
            seen = part * where_it_stands(slow, part)[:, None]
            laid = seen if even is None else even
            laid = laid + sure * (straight - laid)
            part = seen + heard_there(slow, laid)[:, None] * (laid - seen)
        out += as_sound(part, step, exact, len(audio), rate)
        if alone:
            whole = spectrum_of(audio - out, size)
        level = 2 * energy(part) / part.shape[1]
        lines.append(
            Line(
                round(exact, 2),
                round(float(over[one]), 1),
                bool(alone),
                float(median(level[quiet])) if quiet.any() else 0.0,
            )
        )
    return out * sounds[:, None], lines


@on_card
def around_hums(hertz: torch.Tensor, named: list[Line]) -> torch.Tensor:
    near = torch.zeros_like(hertz)
    for line in named:
        if line.under_voice:
            near = torch.maximum(
                near,
                (
                    (HUM_HZ[1] - (hertz - line.hertz).abs()) / (HUM_HZ[1] - HUM_HZ[0])
                ).clamp(0, 1),
            )
    return near


@on_card
def floors_without(
    floors: torch.Tensor,
    audio: torch.Tensor,
    lines: torch.Tensor,
    named: list[Line],
    rest: torch.Tensor,
    hop: int,
    rate: int,
) -> torch.Tensor:
    before, after = nf.power_of(audio), nf.power_of(audio - lines)
    quiet = interp(along(len(before), nf.HOP), along(len(rest), hop), rest) > 0.9
    if not quiet.any():
        return floors
    left = (
        after[quiet].mean(0, dtype=torch.float64)
        / before[quiet].mean(0, dtype=torch.float64).clamp(min=nf.TINY)
    ).clamp(max=1)
    return (
        (
            floors
            * torch.maximum(left, around_hums(along(nf.BINS) * rate / nf.SIZE, named))
        )
        .clamp(min=nf.TINY)
        .to(floors.dtype)
    )
