# ruff: noqa: PLR2004
from __future__ import annotations

from dataclasses import dataclass, replace
from fractions import Fraction

import numpy as np
import torch

from musetric_toolkit.denoise_audio import standing_lines as sl
from musetric_toolkit.denoise_audio.tensors import along, array, tensor

NEAR_HZ, KEEP_HZ, SIDES_HZ, SPAN_S = 1.0, 1.5, (3.0, 5.0), 0.05
BAND_SHARE, FILTER_S, INSIDE_LEAST = 0.75, 2.0, 0.2
LOW_S, LOW_SHARE, LOW_EVERY, LEVEL_LEAST, SOFTEST = 10.0, 0.1, 20, 0.1, 1e-20
FREE_PACES, PACES = (0.03, 0.3, 1.0), (0.001, 0.003, 0.01)
ROUNDS, PASSES, PLAYING_S, PLAYING_MOST, HUM_S = 4, 2, 0.5, 10.0, (4.0, 1.0)
CLOCK_S, CLOCK_HZ, CLOCK_SURE = (2.0, 8.0), 200.0, 30.0
JUMP_LEAST, JUMPS_MOST, JUMP_APART_S, SETTLED = 30.0, 16, (1.0, 3.0), 200
FAMILY, LEADERS, FAMILY_WITHIN, SAME_CLOCK = 9, 3, (0.05, 1.1e-4), (0.01, 3e-5)
PROVEN_TIMES, PARTS, PARTS_PROVEN, PART_PROVEN_S = 8.0, 10, 3, 3.0
SURE_ALONE, SURE_LED, DOUBT, RUNS_THROUGH, UNSURE_SHARE = (
    10**-1.55,
    10**-0.8,
    10**0.1,
    0.25,
    0.1,
)
GONE_S, GONE_SHARE, ROOM_BACK = 2.0, (0.5, 0.8), 0.67
SUNK, SUNK_LEAST, SECTION_S, OWN_IS_SURER = 4.0, 0.01, 10.0, 2.0
LOUDER, WINDOW_S, STRIP_HZ = 10**0.15, 6.0, 0.45


@dataclass(frozen=True)
class Reading:
    hertz: float
    slow: np.ndarray
    side: np.ndarray


@dataclass(frozen=True)
class Hum:
    hertz: float
    slow: np.ndarray
    side: np.ndarray
    wave: np.ndarray
    apart: np.ndarray
    clock: np.ndarray
    jumps_s: tuple[float, ...]
    pace: float
    led: bool
    confirmed: bool = False

    def unsure(self, heard: np.ndarray) -> float:
        return float(np.median((self.apart / energy(self.wave).clip(SOFTEST))[heard]))

    def turning(self, heard: np.ndarray) -> float:
        sure = (
            np.sqrt(energy(self.wave) / self.apart.clip(1e-30)).clip(max=CLOCK_SURE)
            * heard
        )
        return (
            self.hertz
            + float(
                np.polyfit(np.arange(len(heard)) * SPAN_S, self.clock, 1, w=sure)[0]
            )
            / 2
            / np.pi
        )


def energy(values: np.ndarray) -> np.ndarray:
    return np.square(np.abs(values)).sum(1)


def evenly(values: np.ndarray, span_s: float) -> np.ndarray:
    shape = np.hanning(2 * round(span_s / SPAN_S / 2) + 3)
    return np.convolve(
        np.pad(values, len(shape) // 2, "edge"), shape / shape.sum(), "valid"
    )


def running(values: np.ndarray, share: float, reach_s: float, every: int) -> np.ndarray:
    reach, at = round(reach_s / SPAN_S), np.arange(0, len(values), every)
    return np.interp(
        np.arange(len(values)),
        at,
        [
            np.quantile(values[max(0, one - reach) : one + reach + 1], share)
            for one in at
        ],
    )


def inside_the_sound(heard: np.ndarray) -> np.ndarray:
    away, hertz = np.arange(
        -round(FILTER_S / SPAN_S), round(FILTER_S / SPAN_S) + 1
    ) * SPAN_S, np.linspace(-KEEP_HZ, KEEP_HZ, 301)
    shape = (
        np.cos(np.pi / 2 * hertz / KEEP_HZ) ** 2
        * np.cos(2 * np.pi * away[:, None] * hertz)
    ).sum(1)
    return np.convolve(heard, shape / shape.sum(), "same").clip(INSIDE_LEAST)


def followed(
    slow: np.ndarray, playing: np.ndarray, drift: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    count, channels = slow.shape
    unsure, before, share, apart = 1e9 * float(drift.max()) + 1e-30, [], [], []
    for moves, covers in zip(drift.tolist(), playing.tolist(), strict=False):
        unsure += moves
        before.append(unsure)
        share.append(unsure / (unsure + covers))
        unsure *= 1 - share[-1]
        apart.append(unsure)
    whole, waves, pulls, offs = np.array(before) + playing, [], [], []
    back = (np.array(apart[:-1]) / np.array(before[1:])).tolist()
    for side in slow.T:
        now, wave, off = 0j, [], []
        for seen, part in zip(side.tolist(), share, strict=False):
            off.append(seen - now)
            now += part * off[-1]
            wave.append(now)
        pull, pulled = 0j, []
        for one, part in zip(
            (np.array(off) / whole)[::-1].tolist(), share[::-1], strict=False
        ):
            pull = one + (1 - part) * pull
            pulled.append(pull)
        for at in range(count - 2, -1, -1):
            wave[at] += back[at] * (wave[at + 1] - wave[at])
        waves.append(wave)
        pulls.append(pulled[::-1])
        offs.append(off)
    weight, weights = 0.0, []
    for one, part in zip((1 / whole)[::-1].tolist(), share[::-1], strict=False):
        weight = one + (1 - part) ** 2 * weight
        weights.append(weight)
    for at in range(count - 2, -1, -1):
        apart[at] += back[at] ** 2 * (apart[at + 1] - before[at + 1])
    breaks = energy(np.array(pulls).T) / np.array(weights[::-1])
    likely = -float(
        (channels * np.log(whole) + energy(np.array(offs).T) / whole)[SETTLED:].sum()
    )
    return np.array(waves).T, np.array(apart), breaks, likely


def clock_of(wave: np.ndarray, apart: np.ndarray, hertz: float) -> np.ndarray:
    sure = energy(wave) / apart.clip(1e-30)
    turns = np.unwrap(np.angle((wave * wave[int(sure.argmax())].conj()).sum(1)))
    reach = round(
        float(np.clip(CLOCK_S[1] * np.sqrt(CLOCK_HZ / hertz), *CLOCK_S)) / SPAN_S
    )
    away, shape = np.arange(-reach, reach + 1) * SPAN_S, np.hanning(2 * reach + 1)

    def summed(values, weights):
        return np.convolve(np.pad(values, reach), weights[::-1], "valid")

    known = sure.clip(max=CLOCK_SURE)
    one, first, second = (summed(known, shape * away**power) for power in range(3))
    level, slope = summed(known * turns, shape), summed(known * turns, shape * away)
    return (second * level - first * slope) / (second * one - first**2).clip(1e-12)


def jumped(
    slow: np.ndarray,
    playing: np.ndarray,
    level: np.ndarray,
    pace: float,
    heard: np.ndarray,
) -> tuple[float, np.ndarray, list[int], float]:
    drift, jumps, inside = pace * SPAN_S * level, [], np.flatnonzero(heard)
    edge, apart = (round(one / SPAN_S) for one in JUMP_APART_S)
    while True:
        breaks, likely = followed(slow, playing, drift)[2:]
        breaks[: inside[0] + edge], breaks[inside[-1] - edge :] = 0, 0
        for one in jumps:
            breaks[max(0, one - apart) : one + apart] = 0
        at = int(breaks.argmax())
        if breaks[at] < JUMP_LEAST or len(jumps) == JUMPS_MOST:
            return likely - JUMP_LEAST / 2 * len(jumps), drift, jumps, pace
        drift[at] += level.max()
        jumps.append(at)


def followed_through(
    reading: Reading,
    heard: np.ndarray,
    clock: np.ndarray | None = None,
    free_pace: float = FREE_PACES[0],
) -> Hum:
    slow, side, channels = reading.slow, reading.side, reading.slow.shape[1]
    white, nothing = (
        1 / (SPAN_S * BAND_SHARE * KEEP_HZ) / channels,
        1e12 * energy(slow).max() + 1e-30,
    )
    all_of_it = evenly(energy(slow), PLAYING_S)
    lowest = running(all_of_it, LOW_SHARE, LOW_S, LOW_EVERY)
    playing, level = np.maximum(all_of_it, side), lowest

    def moving(wave, span_s):
        return np.maximum(evenly(energy(wave), span_s), LEVEL_LEAST * lowest)

    def covered(left):
        return np.maximum(
            np.minimum(evenly(energy(left), PLAYING_S), PLAYING_MOST * all_of_it), side
        )

    led = clock is not None
    clock = clock if led else np.zeros(len(slow))
    for turn in range(2 * ROUNDS):
        straight = np.exp(-1j * clock)[:, None]
        weights = np.where(heard, playing * white, nothing)
        wave, apart = followed(
            slow * straight,
            weights,
            free_pace * SPAN_S * level.clip(SOFTEST) / channels,
        )[:2]
        playing, level = covered(slow * straight - wave), moving(wave, HUM_S[0])
        if turn == ROUNDS - 1 and not led:
            clock = clock_of(wave, apart, reading.hertz)
    straight = np.exp(-1j * clock)[:, None]
    for _ in range(PASSES):
        weights = np.where(heard, playing * white, nothing)
        _, drift, jumps, pace = max(
            (
                jumped(
                    slow * straight,
                    weights,
                    level.clip(SOFTEST) / channels,
                    pace,
                    heard,
                )
                for pace in PACES
            ),
            key=lambda one: one[0],
        )
        wave, apart = followed(slow * straight, weights, drift)[:2]
        playing, level = covered(slow * straight - wave), moving(wave, HUM_S[1])
    return Hum(
        reading.hertz,
        slow,
        side,
        wave / straight,
        apart * channels,
        clock,
        tuple(sorted(round(one * SPAN_S, 1) for one in jumps)),
        pace,
        led,
    )


def hum_under(
    reading: Reading, heard: np.ndarray, clock: np.ndarray | None = None
) -> Hum:
    ways = (
        [followed_through(reading, heard, clock)]
        if clock is not None
        else [followed_through(reading, heard, None, pace) for pace in FREE_PACES]
    )
    return min(ways, key=lambda one: one.unsure(heard))


def in_its_place(hertz: float, place: float) -> bool:
    return abs(hertz - place) < FAMILY_WITHIN[0] + FAMILY_WITHIN[1] * place


def share_of(wanted: float, leader: float) -> float | None:
    share = float(Fraction(wanted / leader).limit_denominator(FAMILY))
    return share if in_its_place(wanted, share * leader) else None


def strongest_near(reading: Reading, heard: np.ndarray) -> float:
    even = (
        reading.slow
        * (heard / np.maximum(evenly(energy(reading.slow), PLAYING_S), SOFTEST) ** 0.5)[
            :, None
        ]
    )
    size = 8 * len(even)
    hertz, power = np.fft.fftfreq(size, SPAN_S), energy(np.fft.fft(even, size, axis=0))
    return reading.hertz + float(
        hertz[np.where(np.abs(hertz) < NEAR_HZ, power, 0).argmax()]
    )


def taken_of(hum: Hum) -> np.ndarray:
    strong = energy(hum.wave).clip(SOFTEST)
    gone = evenly(
        (np.maximum(energy(hum.slow), hum.side) < strong / 4).astype(float), GONE_S
    )
    there = 1 - ((gone - GONE_SHARE[0]) / (GONE_SHARE[1] - GONE_SHARE[0])).clip(0, 1)
    goes_back = np.sqrt(np.minimum(hum.apart, ROOM_BACK * hum.side) / strong)
    return hum.wave * ((1 - goes_back).clip(0) * there)[:, None]


def sinks_alone(hum: Hum, heard: np.ndarray) -> bool:
    taken, recorded = energy(taken_of(hum)), evenly(energy(hum.slow), PLAYING_S)
    sections = np.array_split(
        np.flatnonzero(heard), max(1, round(float(heard.sum()) * SPAN_S / SECTION_S))
    )
    level, quiet = (
        np.array([np.quantile(one[part], share) for part in sections])
        for one, share in ((taken, 0.5), (recorded, LOW_SHARE))
    )
    usual = np.quantile(level, 0.9)
    return bool(
        (SUNK * np.maximum(level, SUNK_LEAST * usual) < np.minimum(quiet, usual)).any()
    )


def louder_after(hum: Hum, taken: np.ndarray, heard: np.ndarray) -> list[float]:
    size = round(WINDOW_S / SPAN_S)
    strip, shape = (
        np.abs(np.fft.fftfreq(4 * size, SPAN_S)) < STRIP_HZ,
        np.hanning(size)[:, None],
    )

    def peak(slow):
        return energy(np.fft.fft(slow * shape, 4 * size, axis=0))[strip].max()

    windows = [
        slice(at, at + size)
        for at in range(0, len(heard) - size + 1, size)
        if heard[at : at + size].all()
    ]
    return [
        round(part.start * SPAN_S, 1)
        for part in windows
        if peak(hum.slow[part] - taken[part]) > LOUDER * peak(hum.slow[part])
    ]


def against(hum: Hum, heard: np.ndarray, doubt: float = 1 / DOUBT) -> str:
    proven = heard & (energy(hum.wave) > PROVEN_TIMES * hum.apart)
    seen = [
        float(proven[part].sum()) * SPAN_S >= PART_PROVEN_S
        for part in np.array_split(np.flatnonzero(heard), PARTS)
    ]
    unsure = hum.apart / np.maximum(energy(hum.wave), hum.side)
    if hum.unsure(heard) >= (DOUBT if hum.confirmed else doubt) * (
        SURE_LED if hum.led else SURE_ALONE
    ):
        return "not sure"
    if (
        sum(seen) < PARTS_PROVEN
        or not any(seen[: PARTS // 2])
        or not any(seen[PARTS // 2 :])
    ):
        return "heard in too few parts"
    if float(np.quantile(unsure[heard], 1 - UNSURE_SHARE)) >= RUNS_THROUGH:
        return "lost in parts"
    return "sinks alone" if sinks_alone(hum, heard) else ""


def is_a_hum(hum: Hum, heard: np.ndarray) -> bool:
    return not against(hum, heard)


def fixed_lines(
    audio: torch.Tensor, rate: int, wanted_hz: tuple[float, ...]
) -> tuple[torch.Tensor, list[dict]]:
    out, told = torch.zeros_like(audio, dtype=torch.float64), []
    size, step = 2 ** int(np.ceil(np.log2(len(audio) + rate))), round(SPAN_S * rate)
    whole, times, sounds = (
        sl.spectrum_of(audio, size),
        along(len(audio) // step + 2, step),
        sl.sounds_at(audio),
    )
    heard = array(sounds[times.long().clamp(max=len(audio) - 1)] > 0.5)
    inside = inside_the_sound(heard)

    def read(hertz: float) -> Reading:
        def at(place):
            return array(sl.at_zero(whole, size, place, times, rate, KEEP_HZ))

        side = np.median(
            [energy(at(hertz + away * off)) for off in SIDES_HZ for away in (-1, 1)], 0
        )
        return Reading(hertz, at(hertz) / inside[:, None], side)

    alone = {
        wanted: hum_under(read(strongest_near(read(wanted), heard)), heard)
        for wanted in wanted_hz
    }
    settled: dict[float, Hum] = {}
    for wanted, initial in sorted(alone.items(), key=lambda one: one[1].unsure(heard)):
        own = initial
        settled[wanted] = own
        ways = [
            (max(share, 1) ** 2 * one.unsure(heard), share, one)
            for one in settled.values()
            if one is not own and is_a_hum(one, heard)
            for share in [share_of(wanted, one.hertz)]
            if share is not None
        ]
        if ways:
            tried = [
                hum_under(read(share * leader.hertz), heard, share * leader.clock)
                for _, share, leader in sorted(ways, key=lambda way: way[0])[:LEADERS]
            ]
            led = min(
                tried, key=lambda one: (not is_a_hum(one, heard), one.unsure(heard))
            )
            multiple = any(share.is_integer() for _, share, _ in ways)
            agrees = (
                abs(own.turning(heard) - led.turning(heard))
                <= SAME_CLOCK[0] + SAME_CLOCK[1] * wanted
            )
            strays, own = multiple and not agrees, replace(own, confirmed=agrees)
            settled[wanted] = own
            if strays or (
                is_a_hum(led, heard)
                and not (
                    is_a_hum(own, heard)
                    and own.unsure(heard) * (OWN_IS_SURER if multiple else 1)
                    < led.unsure(heard)
                )
            ):
                settled[wanted] = led
    for wanted in wanted_hz:
        found = settled[wanted]
        why_not = against(found, heard)
        row = {
            "wanted_hz": wanted,
            "taken": not why_not,
            "left_db": round(
                10 * float(np.log10(max(found.unsure(heard), SOFTEST))), 1
            ),
        }
        if row["taken"]:
            goes = taken_of(found)
            out += sl.as_sound(tensor(goes), step, found.hertz, len(audio), rate)
            level = 10 * np.log10(
                2 * np.median(energy(found.wave)[heard]) / audio.shape[1]
            )
            row |= {
                "hertz": round(found.turning(heard), 4),
                "level_db": round(float(level), 1),
                "heard_s": round(float(heard.sum()) * SPAN_S, 1),
                "jumps_s": found.jumps_s,
                "pace": found.pace,
                "led": found.led,
                "confirmed": found.confirmed,
                "louder_after_s": louder_after(found, goes, heard),
            }
        else:
            row["why_not"] = why_not if against(found, heard, DOUBT) else "doubtful"
        told.append(row)
    return (out * sounds[:, None]).to(audio.dtype), told


def cut(
    audio: np.ndarray, rate: int, wanted_hz: tuple[float, ...]
) -> tuple[np.ndarray, list[dict]]:
    with torch.inference_mode():
        wave, told = fixed_lines(tensor(np.asarray(audio, np.float64)), rate, wanted_hz)
    return array(wave), told
