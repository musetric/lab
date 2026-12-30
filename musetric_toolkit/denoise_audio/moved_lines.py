# ruff: noqa: PLR2004
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import torch
from torch.nn.functional import conv1d, pad

from musetric_toolkit.denoise_audio import standing_lines as sl
from musetric_toolkit.denoise_audio.tensors import (
    along,
    array,
    highest_near,
    quantile,
    tensor,
)

SIZE, HOP, FINER, STEP, REACH = 4096, 1024, 8, 5e-4, 0.1
FEWEST, FROM_HZ, TO_HZ, MOST, WINDOWS_AT_LEAST = 4, 50.0, 18000.0, 40, 4
BESIDE_HZ, BESIDE_STEP, OVERLAP = (12.0, 40.0), 8, 0.4
OTHERWISE, OTHER_DB, LEVEL_WITHIN_DB, FLANKS_WITHIN_DB, NOISE_DB, NOISE_WITHIN_DB = (
    0.05,
    (60.0, 40.0),
    4.0,
    1.0,
    -2.5,
    5.6,
)
MOVES, JUMPS, MOVE_CELLS = 0.001, 2e-3, 24
CLEAR_FRAMES, CLEAR, MOVED_BY, MOVED_LEAST_S, MOVED_EVIDENCE = 5, 9.0, 0.004, 1.0, 100.0
(
    STANDS_TIMES,
    STANDS_MOST,
    STANDS_SHARE,
    SAME_HZ,
    MULTIPLE_HZ,
    AS_IN_REST,
    WANDERS_IN_REST,
    SURE_WITHIN,
    OFF_HZ,
) = (1.5, 6.0, (0.3, 0.45), 30.0, 3.0, 4.0, 0.003, 0.002, (3.0, 6.0))
SAME_FAMILY = 1e-3
SLOW_HOP, SLOW_IN, SIDE_BINS, SEEN_TIMES, LEAST_SEEN_S = (
    256,
    (8192, 4096, 2048),
    3.0,
    4.0,
    0.3,
)
SPANS_S, OVER_USUAL, VOICE_TIMES, CHUNK = (
    (2.0, 6.0, 20.0, 1000.0),
    1.3,
    (1.5, 3.5),
    1 << 20,
)


@dataclass(frozen=True)
class Family:
    hertz: np.ndarray
    power: np.ndarray
    in_rest: np.ndarray
    step: float

    def level_near(self, hertz: float) -> float:
        reach = 4 * self.step + WANDERS_IN_REST * hertz
        return (
            self.in_rest[
                round((hertz - reach) / self.step) : round((hertz + reach) / self.step)
                + 1
            ].sum()
            / 1.5
        )


def frames_of(audio: torch.Tensor, first: int, last: int) -> torch.Tensor:
    shape = torch.hann_window(SIZE, dtype=torch.float32, device=audio.device)
    at = torch.arange(first, last, device=audio.device)[:, None] * HOP + torch.arange(
        SIZE, device=audio.device
    )
    found = torch.fft.rfft(audio[at].transpose(1, 2) * shape, FINER * SIZE, dim=2)
    return (found.real.square() + found.imag.square()).mean(1) * (
        2 / float(shape.sum())
    ) ** 2


def count_of(audio: torch.Tensor) -> int:
    return max(0, (len(audio) - SIZE) // HOP + 1)


def shown_by(
    audio: torch.Tensor, rest: torch.Tensor, hop: int, rate: int
) -> Family | None:
    size, starts = sl.rests_heard(len(audio), array(rest), hop, rate)
    if not len(starts):
        size, starts = sl.SIZES[-1], sl.rest_frames(
            array(rest), hop, len(audio), sl.SIZES[-1]
        )
    if len(starts) < WINDOWS_AT_LEAST:
        return None
    hertz, over, stands = sl.over_beside(
        audio, torch.zeros_like(audio), starts, size, rate
    )
    found = np.flatnonzero(stands & (hertz > FROM_HZ) & (hertz < TO_HZ))
    found = found[np.argsort(-over[found])][:MOST]
    if len(found) < FEWEST:
        return None
    shape = np.hanning(size + 1)[:-1]
    wave = array(audio)
    power = (
        np.mean(
            [
                np.square(
                    np.abs(np.fft.rfft(wave[at : at + size] * shape[:, None], axis=0))
                ).mean(1)
                for at in starts
            ],
            0,
        )
        * (2 / shape.sum()) ** 2
    )
    below, middle, above = (
        np.log(np.maximum(power[np.clip(found + side, 0, len(power) - 1)], 1e-30))
        for side in (-1, 0, 1)
    )
    return Family(
        (found + (below - above) / (2 * (below - 2 * middle + above) - 1e-12))
        * rate
        / size,
        power[found],
        power,
        rate / size,
    )


def decibels(power: torch.Tensor) -> torch.Tensor:
    return 10 * torch.log10(power.clamp(min=1e-20))


def bell(away: torch.Tensor, square: torch.Tensor) -> torch.Tensor:
    return torch.exp(-away.square() / (2 * square)) / torch.sqrt(2 * np.pi * square)


def told_by(
    middle: torch.Tensor,
    below: torch.Tensor,
    above: torch.Tensor,
    beside: torch.Tensor,
    level: torch.Tensor,
) -> torch.Tensor:
    line = level[None, :, None]
    here, apart, other = (
        decibels(middle),
        decibels(below) - decibels(above),
        OTHERWISE / (OTHER_DB[0] * OTHER_DB[1]),
    )
    share, flanks = beside / (beside + 0.85 * line), beside / (beside + 0.85 * line / 4)
    noise = tensor(np.float32(NOISE_WITHIN_DB**2))
    shown = bell(
        here - decibels(line + beside) - NOISE_DB * share,
        (LEVEL_WITHIN_DB * (1 - share)).square() + noise * share,
    ) * bell(apart, FLANKS_WITHIN_DB**2 * (1 - flanks) + 2 * noise * flanks)
    without = bell(here - decibels(beside) - NOISE_DB, noise) * bell(apart, 2 * noise)
    return torch.log(
        ((1 - OTHERWISE) * shown + other) / ((1 - OTHERWISE) * without + other)
    )


def beside_along(power: torch.Tensor, rate: int) -> torch.Tensor:
    inner, outer = (round(hertz * FINER * SIZE / rate) for hertz in BESIDE_HZ)
    around = tensor(np.r_[0 : outer - inner + 1, outer + inner : 2 * outer + 1])
    laid = pad(power[:, None], (outer, outer), "reflect")[:, 0].unfold(
        1, 2 * outer + 1, BESIDE_STEP
    )
    return laid[:, :, around].median(2).values / np.log(2)


def between(rows: torch.Tensor, places: torch.Tensor) -> torch.Tensor:
    before = places.floor().long().clamp(0, rows.shape[1] - 2)
    share = (places - before).clamp(0, 1).to(rows.dtype)
    return rows[:, before] * (1 - share) + rows[:, before + 1] * share


def evidence_of(
    audio: torch.Tensor, family: Family, rate: int, factors: np.ndarray
) -> torch.Tensor:
    places = tensor(np.outer(family.hertz, factors) * FINER * SIZE / rate)
    level, made, most = (
        tensor(family.power.astype(np.float32)),
        [],
        int(places.max()) + round(2 * BESIDE_HZ[1] * FINER * SIZE / rate),
    )
    for first in range(0, count_of(audio), 128):
        power = frames_of(audio, first, min(first + 128, count_of(audio)))[:, :most]
        beside = between(beside_along(power, rate), places / BESIDE_STEP).clamp(
            min=1e-17
        )
        told = (
            told_by(
                *(
                    between(power.sqrt(), places + side * FINER).square()
                    for side in (0, -1, 1)
                ),
                beside,
                level,
            ).sum(1)
            * OVERLAP
        )
        made.append(told * (power.amax(1) > 1e-14)[:, None])
    return torch.cat(made)


def followed(told: np.ndarray, factors: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    count, cells = told.shape
    away = np.arange(-MOVE_CELLS, MOVE_CELLS + 1) * STEP
    moves = np.exp(-np.abs(away) / MOVES)
    moves *= (1 - JUMPS) / moves.sum()
    likely = np.exp(told - told.max(1, keepdims=True))
    ahead, behind = np.empty_like(likely), np.ones_like(likely) / cells
    ahead[0] = likely[0] / likely[0].sum()
    for at in range(1, count):
        ahead[at] = (
            np.convolve(ahead[at - 1], moves, "same") + JUMPS / cells
        ) * likely[at]
        ahead[at] /= ahead[at].sum()
    for at in range(count - 2, -1, -1):
        next_one = behind[at + 1] * likely[at + 1]
        behind[at] = (
            np.convolve(next_one / next_one.sum(), moves, "same") + JUMPS / cells
        )
    both = ahead * behind
    both /= both.sum(1, keepdims=True)
    best = factors[both.argmax(1)]
    near = both * (np.abs(factors[None] / best[:, None] - 1) < 10 * STEP)
    middle = (near * factors).sum(1) / near.sum(1)
    return middle, np.sqrt(
        (both * np.square(factors[None] / middle[:, None] - 1)).sum(1)
    )


def summed_near(told: np.ndarray, count: int = CLEAR_FRAMES) -> np.ndarray:
    summed = np.cumsum(np.pad(told, ((count // 2 + 1, count // 2), (0, 0))), 0)
    return summed[count:] - summed[:-count]


def standing_with(
    audio: torch.Tensor,
    family: Family,
    factor: np.ndarray,
    clear: np.ndarray,
    rate: int,
) -> Family:
    at, step = np.flatnonzero(clear), rate / (FINER * SIZE)
    at = at[np.unique(np.linspace(0, len(at) - 1, min(len(at), 600)).astype(int))]
    moved, over, level = along(round(TO_HZ / step)), [], 0.0
    for one in at:
        power = frames_of(audio, int(one), int(one) + 1)[
            :, : round(TO_HZ * 1.12 / step)
        ]
        places = moved * float(factor[one])
        here, beside = between(power.sqrt(), places)[0].square(), between(
            beside_along(power, rate), places / BESIDE_STEP
        )[0].clamp(min=1e-17)
        over.append((here / beside).clamp(max=STANDS_MOST))
        level = level + torch.log(here.clamp(min=1e-20)) / len(at)
    over = torch.stack(over)
    summed, often = over.mean(0), quantile(over, STANDS_SHARE[0], 0) > STANDS_SHARE[1]
    of_rests = tensor(np.round(family.hertz / step).astype(np.int64))
    peak = summed == highest_near(summed[:, None], round(24 / step), 0)[:, 0]
    found = np.flatnonzero(
        array(peak & often & (summed > STANDS_TIMES) & (moved * step > FROM_HZ))
    )
    of_family = [one * step / family.hertz for one in found]
    level = array(torch.exp(level))
    as_in_rest = [
        family.level_near(one * step) > level[one] / AS_IN_REST for one in found
    ]
    found = [
        one
        for one, times, same in zip(found, of_family, as_in_rest, strict=False)
        if same
        and np.abs(one * step - family.hertz).min() > SAME_HZ
        and (np.abs(times - times.round()) * family.hertz)[times > 1.5].min(
            initial=np.inf
        )
        < MULTIPLE_HZ
    ][: MOST - len(family.hertz)]
    return Family(
        np.r_[family.hertz, np.array(found) * step],
        np.r_[level[array(of_rests)], level[found]].astype(np.float64),
        family.in_rest,
        family.step,
    )


def with_every_multiple(hertz: np.ndarray, highest: float) -> np.ndarray:
    steps = np.maximum(np.round(hertz[None] / hertz[:, None]), 1)
    fits = np.abs(hertz[None] / steps / hertz[:, None] - 1) < SAME_FAMILY
    first = int(fits.sum(1).argmax())
    if fits[first].sum() < FEWEST:
        return hertz
    lowest = float(np.median((hertz / steps[first])[fits[first]]))
    every = lowest * np.arange(1, int(highest / lowest) + 1)
    return np.r_[hertz, every[np.abs(every[:, None] - hertz[None]).min(1) > SAME_HZ]]


def slow_waves(
    audio: torch.Tensor, turns: torch.Tensor, size: int, rate: int
) -> torch.Tensor:
    shape = torch.hann_window(size, dtype=torch.float64, device=audio.device)
    at = (along(size) - size // 2) / size
    sides = torch.stack(
        [
            torch.polar(shape / shape.sum(), -2 * np.pi * off * at)
            for off in (0.0, -SIDE_BINS, SIDE_BINS)
        ]
    )
    kernels = torch.cat(
        [
            torch.stack([sides.real, -sides.imag], 1),
            torch.stack([sides.imag, sides.real], 1),
        ]
    ).to(torch.float32)
    turning, made = (
        torch.polar(torch.ones_like(turns), -2 * np.pi * (turns - turns.round())),
        [],
    )
    for side in audio.T:
        moved = side.to(torch.float64) * turning
        laid = pad(
            torch.stack([moved.real, moved.imag]).to(torch.float32),
            (size // 2, size // 2),
        )
        found = conv1d(laid[None], kernels, stride=SLOW_HOP)[
            0, :, : len(audio) // SLOW_HOP + 1
        ]
        made.append(torch.complex(found[:3], found[3:]).to(torch.complex128))
    return torch.stack(made, 2)


def clearest(
    audio: torch.Tensor,
    turns: torch.Tensor,
    heard: torch.Tensor,
    known: torch.Tensor,
    rate: int,
) -> tuple[torch.Tensor, torch.Tensor, float] | None:
    slow, share, usual, over = [], [], None, 0.0
    for size in SLOW_IN:
        found = slow_waves(audio, turns, size, rate)
        here, beside = sl.energy(found[0]), torch.maximum(
            sl.energy(found[1]), sl.energy(found[2])
        ).clamp(min=1e-24)
        if usual is None:
            seen = heard & (known > 0.5) & (here > SEEN_TIMES * beside)
            if float(seen.sum()) * SLOW_HOP / rate < LEAST_SEEN_S:
                return None
            level = here.sqrt()
            usual = held_level(
                level.clamp(max=2 * float(level[seen].median())), seen, rate
            )
            over = float(10 * torch.log10((here / beside)[seen].median()))
        alone = usual.square() + beside
        likes = 1 - ((here / alone).log2() - VOICE_TIMES[0]).div(
            VOICE_TIMES[1] - VOICE_TIMES[0]
        ).clamp(0, 1)
        slow.append(
            found[0]
            * (OVER_USUAL * usual / here.sqrt().clamp(min=1e-12)).clamp(max=1)[:, None]
        )
        share.append(likes * usual.square() / alone)
    slow, share = torch.stack(slow), torch.stack(share)
    weight = share**8 + 1e-30
    weight = weight / weight.sum(0)
    return (slow * (weight * share)[:, :, None]).sum(0) * known[:, None], usual, over


def taken_of(
    audio: torch.Tensor,
    family: Family,
    factor: np.ndarray,
    within: np.ndarray,
    rate: int,
) -> tuple[torch.Tensor, list[sl.Line]]:
    out, lines, middle = (
        torch.zeros_like(audio, dtype=torch.float64),
        [],
        HOP * np.arange(len(factor)) + SIZE // 2,
    )
    turned = tensor(
        np.r_[0.0, np.cumsum(np.interp(np.arange(len(audio)), middle, factor))[:-1]]
        / rate
    )
    off = tensor(
        np.interp(np.arange(len(audio) // SLOW_HOP + 1) * SLOW_HOP, middle, within)
    )
    sounds = sl.sounds_at(audio)
    heard = (
        sounds[
            (torch.arange(len(off), device=audio.device) * SLOW_HOP).clamp(
                max=len(audio) - 1
            )
        ]
        > 0.5
    )
    for hertz in family.hertz:
        turns = turned * float(hertz)
        found = clearest(
            audio,
            turns,
            heard,
            1
            - ((off * float(hertz) - OFF_HZ[0]) / (OFF_HZ[1] - OFF_HZ[0])).clamp(0, 1),
            rate,
        )
        if found is None:
            continue
        slow, usual, over = found
        for first in range(0, len(audio), CHUNK):
            part = slice(first, min(first + CHUNK, len(audio)))
            wave = sl.read_between(
                slow, (first + along(part.stop - part.start)) / SLOW_HOP
            )
            angle = 2 * np.pi * (turns[part] - turns[part].round())[:, None]
            out[part] += 2 * (
                wave.real * torch.cos(angle) - wave.imag * torch.sin(angle)
            )
        lines.append(
            sl.Line(
                round(float(hertz), 2),
                round(over, 1),
                False,
                float(2 * usual.square().median() / audio.shape[1]),
            )
        )
    return (out * sounds[:, None]).to(audio.dtype), lines


def held_level(level: torch.Tensor, seen: torch.Tensor, rate: int) -> torch.Tensor:
    slower = round(sl.STEP_S * rate / SLOW_HOP)
    return torch.repeat_interleave(
        sl.held(level[::slower, None], seen[::slower], SPANS_S)[:, 0], slower
    )[: len(level)]


@dataclass(frozen=True)
class Moved:
    wave: torch.Tensor
    lines: list[sl.Line]
    told: dict
    factor: np.ndarray
    within: np.ndarray


def moved_lines(
    audio: torch.Tensor, rest: torch.Tensor, hop: int, rate: int, lowest_hz: float = 0.0
) -> Moved | None:
    family = (
        shown_by(audio, rest, hop, rate) if count_of(audio) > CLEAR_FRAMES else None
    )
    if family is None:
        return None
    factors = np.exp(np.arange(-round(REACH / STEP), round(REACH / STEP) + 1) * STEP)
    for once_more in (True, False):
        told = array(evidence_of(audio, family, rate, factors)).astype(np.float64)
        factor, within = followed(told, factors)
        near = summed_near(told)
        clear = (near.max(1) > CLEAR) & (within < SURE_WITHIN)
        at = np.abs(factors[None] - factor[:, None]).argmin(1)
        away = clear & (np.abs(factor - 1) > MOVED_BY)
        gained = float(
            (told[np.arange(len(at)), at] - told[:, len(factors) // 2])[clear].sum()
        )
        if away.sum() * HOP / rate < MOVED_LEAST_S or gained < MOVED_EVIDENCE:
            return None
        if once_more:
            family = standing_with(audio, family, factor, clear, rate)
    under = family.hertz * (1 + REACH) < lowest_hz
    taken = with_every_multiple(
        family.hertz[~under], min(TO_HZ, rate / 2 * (1 - REACH))
    )
    out, lines = taken_of(audio, replace(family, hertz=taken), factor, within, rate)
    if len(lines) + under.sum() < FEWEST:
        return None
    return Moved(
        out,
        lines,
        {
            "lines_hz": [line.hertz for line in lines],
            "followed_hz": [round(float(one), 2) for one in family.hertz[under]],
            "clear_s": round(float(clear.sum()) * HOP / rate, 1),
            "moved_s": round(float(away.sum()) * HOP / rate, 1),
            "known_s": round(float((within < 0.005).sum()) * HOP / rate, 1),
            "gained": round(gained),
            "factor": [
                round(float(one), 4)
                for one in np.quantile(factor[clear], (0.05, 0.5, 0.95))
            ],
        },
        factor,
        within,
    )
