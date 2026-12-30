from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from musetric_toolkit.denoise_audio import standing_lines as sl
from musetric_toolkit.denoise_audio.fixed_lines import (
    BAND_SHARE,
    CLOCK_SURE,
    DOUBT,
    FREE_PACES,
    GONE_S,
    GONE_SHARE,
    HUM_S,
    KEEP_HZ,
    LEADERS,
    LEVEL_LEAST,
    LOW_EVERY,
    LOW_S,
    LOW_SHARE,
    PACES,
    PART_PROVEN_S,
    PARTS,
    PARTS_PROVEN,
    PASSES,
    PLAYING_MOST,
    PLAYING_S,
    PROVEN_TIMES,
    ROOM_BACK,
    ROUNDS,
    RUNS_THROUGH,
    SAME_CLOCK,
    SIDES_HZ,
    SOFTEST,
    SPAN_S,
    SURE_ALONE,
    SURE_LED,
    UNSURE_SHARE,
    Reading,
    clock_of,
    energy,
    evenly,
    followed,
    inside_the_sound,
    jumped,
    running,
    share_of,
    strongest_near,
)
from musetric_toolkit.denoise_audio.tensors import along, array, tensor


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


def followed_through(
    reading: Reading,
    heard: np.ndarray,
    clock: np.ndarray | None = None,
    free_pace: float = FREE_PACES[0],
) -> Hum:
    slow, side, channels = (reading.slow, reading.side, reading.slow.shape[1])
    white, nothing = (
        1 / (SPAN_S * BAND_SHARE * KEEP_HZ) / channels,
        1000000000000.0 * energy(slow).max() + 1e-30,
    )
    all_of_it = evenly(energy(slow), PLAYING_S)
    lowest = running(all_of_it, LOW_SHARE, LOW_S, LOW_EVERY)
    playing, level = (np.maximum(all_of_it, side), lowest)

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
        playing, level = (covered(slow * straight - wave), moving(wave, HUM_S[0]))
        if turn == ROUNDS - 1 and (not led):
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
        playing, level = (covered(slow * straight - wave), moving(wave, HUM_S[1]))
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


def is_a_hum(hum: Hum, heard: np.ndarray, doubt: float = 1 / DOUBT) -> bool:
    proven = heard & (energy(hum.wave) > PROVEN_TIMES * hum.apart)
    seen = [
        float(proven[part].sum()) * SPAN_S >= PART_PROVEN_S
        for part in np.array_split(np.flatnonzero(heard), PARTS)
    ]
    unsure = hum.apart / np.maximum(energy(hum.wave), hum.side)
    return (
        hum.unsure(heard) < doubt * (SURE_LED if hum.led else SURE_ALONE)
        and sum(seen) >= PARTS_PROVEN
        and any(seen[: PARTS // 2])
        and any(seen[PARTS // 2 :])
        and (float(np.quantile(unsure[heard], 1 - UNSURE_SHARE)) < RUNS_THROUGH)
    )


def taken_of(hum: Hum) -> np.ndarray:
    strong = energy(hum.wave).clip(SOFTEST)
    gone = evenly(
        (np.maximum(energy(hum.slow), hum.side) < strong / 4).astype(float), GONE_S
    )
    there = 1 - ((gone - GONE_SHARE[0]) / (GONE_SHARE[1] - GONE_SHARE[0])).clip(0, 1)
    goes_back = np.sqrt(np.minimum(hum.apart, ROOM_BACK * hum.side) / strong)
    return hum.wave * ((1 - goes_back).clip(0) * there)[:, None]


HEARD_THRESHOLD = 0.5


def fixed_lines(
    audio: torch.Tensor, rate: int, wanted_hz: tuple[float, ...]
) -> tuple[torch.Tensor, list[dict]]:
    out, told = (torch.zeros_like(audio, dtype=torch.float64), [])
    size, step = (2 ** int(np.ceil(np.log2(len(audio) + rate))), round(SPAN_S * rate))
    whole, times, sounds = (
        sl.spectrum_of(audio, size),
        along(len(audio) // step + 2, step),
        sl.sounds_at(audio),
    )
    heard = array(sounds[times.long().clamp(max=len(audio) - 1)] > HEARD_THRESHOLD)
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
    for wanted, own in sorted(alone.items(), key=lambda one: one[1].unsure(heard)):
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
            led = min(tried, key=lambda one: one.unsure(heard))
            strays = (
                any((share.is_integer() for _, share, _ in ways))
                and abs(own.turning(heard) - led.turning(heard))
                > SAME_CLOCK[0] + SAME_CLOCK[1] * wanted
            )
            if strays or (
                is_a_hum(led, heard)
                and (
                    not (is_a_hum(own, heard) and own.unsure(heard) < led.unsure(heard))
                )
            ):
                settled[wanted] = led
    for wanted in wanted_hz:
        found = settled[wanted]
        row = {
            "wanted_hz": wanted,
            "taken": is_a_hum(found, heard),
            "left_db": round(
                10 * float(np.log10(max(found.unsure(heard), SOFTEST))), 1
            ),
        }
        if row["taken"]:
            out += sl.as_sound(
                tensor(taken_of(found)), step, found.hertz, len(audio), rate
            )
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
            }
        elif is_a_hum(found, heard, DOUBT):
            row["doubtful"] = True
        told.append(row)
    return ((out * sounds[:, None]).to(audio.dtype), told)


def cut(
    audio: np.ndarray, rate: int, wanted_hz: tuple[float, ...]
) -> tuple[np.ndarray, list[dict]]:
    with torch.inference_mode():
        wave, told = fixed_lines(tensor(np.asarray(audio, np.float64)), rate, wanted_hz)
    return (array(wave), told)
