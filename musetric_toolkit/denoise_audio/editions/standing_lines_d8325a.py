# ruff: noqa: PLR0913, PLR2004
from __future__ import annotations

import numpy as np
import torch

from musetric_toolkit.denoise_audio import noise_floor
from musetric_toolkit.denoise_audio.editions.card_d8325a import (
    along,
    highest,
    interp,
    median,
    on_card,
    padded,
    quantile,
)
from musetric_toolkit.denoise_audio.editions.noise_floor_d8325a import (
    power_of as nf_power_of,
)
from musetric_toolkit.denoise_audio.editions.standing_lines_97a14f import (
    UNDER_FRAMES,
    UNDER_KEEP_HZ,
    UNDER_OVER_USUAL,
    UNDER_TIMES,
    UNDER_VOICE,
)
from musetric_toolkit.denoise_audio.standing_lines import (
    BESIDE_HZ,
    CORE_HZ,
    FROM_HZ,
    GOES_ON_QUANTILE,
    GOES_ON_SHARE,
    GONE_FRAMES,
    GONE_SHARE,
    GONE_UNDER,
    HUM_HZ,
    IS_A_LINE,
    KEEP_HZ,
    KNOWN_LEAST,
    LEVEL_SPANS_S,
    LIKE_THE_LINE,
    LOUDER_IS_VOICE,
    MOST_LINES,
    NAMED_BESIDE_HZ,
    NAMED_EVEN_S,
    NAMED_IS_SEEN,
    NAMED_KEEP_HZ,
    NAMED_NEAR_HZ,
    NAMED_TIMES,
    NEXT_KEEP_HZ,
    NEXT_TO_HZ,
    OFF_AT_MOST,
    SILENT,
    SILENT_BLOCK,
    SOUND_CHUNK,
    SPANS_S,
    STANDS_KNOWN,
    STANDS_OVER_DB,
    STANDS_S,
    STEP_S,
    SUNG_WEIGHT,
    WHOLE_IN_REST,
    Line,
    at_zero,
    energy,
    moments_of,
    read_between,
    rests_heard,
    spans_heard,
    spectrum_of,
)

EVEN_FEWEST, EVEN_WITHIN_DB, TURNS_ALIKE = (40, (2.5, 5.0), (0.85, 0.93))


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
    step, shape = (
        rate / size,
        torch.as_tensor(np.hanning(size + 1)[:-1], device=audio.device),
    )
    wide, core = (round(BESIDE_HZ / step), max(3, round(CORE_HZ / step)))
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
    mean, steady = (power.mean(0), quantile(power, GOES_ON_QUANTILE, 0))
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
    return (hertz, over.cpu().numpy(), stands.cpu().numpy() & (hertz > FROM_HZ))


@on_card
def held(
    values: torch.Tensor, weights: torch.Tensor, spans: tuple[float, ...] = SPANS_S
) -> torch.Tensor:
    count, weights = (len(values), weights.to(torch.float64))
    size, shapes, middles, sums = spans_heard(count, tuple(spans), values.device)
    laid = torch.cat(
        [weights[:, None].to(torch.complex128), values * weights[:, None]], 1
    )
    summed = torch.fft.ifft(
        torch.fft.fft(laid, size, dim=0)[None] * shapes[:, :, None], dim=1
    )
    made, open_share = (
        torch.zeros_like(laid[:, 1:]),
        torch.ones(count, dtype=torch.float64, device=values.device),
    )
    for order, (middle, whole) in enumerate(zip(middles, sums, strict=False)):
        known, here = (
            summed[order, middle : middle + count, 0].real / whole,
            summed[order, middle : middle + count, 1:],
        )
        share = open_share * (
            (known / KNOWN_LEAST).clamp(0, 1)
            if order < len(middles) - 1
            else known > 1e-06
        )
        made = made + here / (known * whole).clamp(min=1e-09)[:, None] * share[:, None]
        open_share = open_share - share
    return made if values.is_complex() else made.real


@on_card
def under_the_voice(
    slow: torch.Tensor, beside: torch.Tensor, quiet: torch.Tensor
) -> torch.Tensor:
    level = energy(slow).sqrt()
    steps = torch.log(
        level.clamp(min=1e-12) / beside.clamp(min=1e-12) / IS_A_LINE[0]
    ) / np.log(IS_A_LINE[1] / IS_A_LINE[0])
    clear = mean_of(steps.clamp(0, 1), UNDER_FRAMES)
    lasts = (
        padded(level, UNDER_FRAMES // 2, UNDER_FRAMES // 2, 0, "edge")
        .unfold(0, UNDER_FRAMES, 1)
        .median(1)
        .values
    )
    usual = held(level[:, None], quiet, LEVEL_SPANS_S)[:, 0].clamp(
        min=float(median(level[quiet]))
    )
    most = torch.minimum(UNDER_OVER_USUAL * lasts, UNDER_TIMES**clear * usual)
    return slow * (most / level.clamp(min=1e-12)).clamp(max=1)[:, None]


def apart_in_rests(slow: torch.Tensor, inside: torch.Tensor) -> float:
    level = 10 * torch.log10(energy(slow) + 1e-20)[inside]
    return (
        float(quantile(level, 0.84) - quantile(level, 0.16))
        if len(level) >= EVEN_FEWEST
        else np.inf
    )


@on_card
def straight_wave(
    slow: torch.Tensor, inside: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    if apart_in_rests(slow, inside) > EVEN_WITHIN_DB[1]:
        return (
            torch.zeros_like(slow),
            torch.zeros((len(slow), 1), dtype=torch.float64, device=slow.device),
        )
    turn = float(
        torch.angle(
            (slow[1:] * slow[:-1].conj() * (inside[1:] & inside[:-1])[:, None]).sum()
        )
    )
    straight = torch.exp(1j * turn * along(len(slow)))[:, None]
    wave, loud = (
        held(slow / straight, inside, LEVEL_SPANS_S),
        held(slow.abs(), inside, LEVEL_SPANS_S),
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
    return (
        at_zero(rests, size, hertz, times, rate, begins=begins)
        / whole.clamp(min=WHOLE_IN_REST)[:, None],
        quiet & (whole > WHOLE_IN_REST),
    )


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
    told, known = ([], [])
    for span in STANDS_S:
        shape = torch.as_tensor(
            np.hanning(2 * min(round(span / STEP_S), len(size)) + 3), device=slow.device
        )

        def near(values, shape=shape):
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


def at_its_moment(
    spectrum: torch.Tensor,
    size: int,
    middle: int,
    rate: int,
    line: torch.Tensor,
    usual: torch.Tensor,
    step: float,
) -> tuple[float, torch.Tensor]:
    count, apart = (
        2 ** int(np.ceil(np.log2(8 * NAMED_KEEP_HZ * size / rate))),
        round(NAMED_BESIDE_HZ * size / rate),
    )
    now, below, above = (
        moments_of(spectrum, size, middle + away, rate, NAMED_KEEP_HZ, count)
        for away in (0, -apart, apart)
    )
    places, loud = (along(count) * size / count / step, energy(now).sqrt())
    wide = 2 * round(NAMED_EVEN_S * count * rate / size / 2) + 1
    over = (
        mean_of(loud**2, wide)
        / torch.minimum(
            mean_of(energy(below), wide), mean_of(energy(above), wide)
        ).clamp(min=1e-24)
    ).sqrt()
    clear = (
        torch.log(over.clamp(min=1e-09) / IS_A_LINE[0])
        / np.log(IS_A_LINE[1] / IS_A_LINE[0])
    ).clamp(0, 1)[:, None]
    held_back = (
        NAMED_TIMES
        * read_between(usual[:, None], places)
        / loud.clamp(min=1e-12)[:, None]
    ).clamp(max=1)
    return (
        size / count,
        clear * now * held_back + (1 - clear) * read_between(line, places),
    )


@on_card
def lines_by_name(
    audio: torch.Tensor, rate: int, named_hz: tuple[float, ...]
) -> tuple[torch.Tensor, list[Line]]:
    out, lines = (torch.zeros_like(audio), [])
    if not named_hz:
        return (out, lines)
    size, step = (2 ** int(np.ceil(np.log2(len(audio) + rate))), round(STEP_S * rate))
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
    return (out * sounds[:, None], lines)


@on_card
def standing_lines(
    audio: torch.Tensor,
    rest: torch.Tensor,
    hop: int,
    rate: int,
    lowest_hz: float = 0.0,
    stays_hz: tuple[tuple[float, float], ...] = (),
) -> tuple[torch.Tensor, list[Line]]:
    out, lines = (torch.zeros_like(audio), [])
    heard_at, starts = rests_heard(len(audio), rest.cpu().numpy(), hop, rate)
    if not len(starts):
        return (out, lines)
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
        return (out, lines)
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
    whole, times = (spectrum_of(audio, size), along(len(audio) // step + 2, step))
    quiet = in_rest[times.long().clamp(max=len(audio) - 1)]
    order = found[np.argsort(-over[found])][:MOST_LINES]
    under = hertz[order] < UNDER_VOICE * lowest_hz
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
        first, last = (
            max(1, int((hertz[one] - rate / heard_at) * size / rate)),
            int((hertz[one] + rate / heard_at) * size / rate) + 2,
        )
        begins, by_itself = rests[one]
        exact = float(
            (first + int(energy(by_itself[first - begins : last - begins]).argmax()))
            * rate
            / size
        )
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
            )
        else:
            slow = at_zero(whole, size, exact, times, rate)
            part = line_of(slow, quiet)
            by_rests = heard_in_rests(
                by_itself, begins, size, exact, times, quiet, rate
            )
            even, (straight, sure) = (
                one_wave(*by_rests, part),
                straight_wave(*by_rests),
            )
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
    return (out * sounds[:, None], lines)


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
    before, after = (nf_power_of(audio), nf_power_of(audio - lines))
    quiet = (
        interp(along(len(before), noise_floor.HOP), along(len(rest), hop), rest) > 0.9
    )
    if not quiet.any():
        return floors
    left = (
        after[quiet].mean(0, dtype=torch.float64)
        / before[quiet].mean(0, dtype=torch.float64).clamp(min=noise_floor.TINY)
    ).clamp(max=1)
    return (
        (
            floors
            * torch.maximum(
                left,
                around_hums(along(noise_floor.BINS) * rate / noise_floor.SIZE, named),
            )
        )
        .clamp(min=noise_floor.TINY)
        .to(floors.dtype)
    )
