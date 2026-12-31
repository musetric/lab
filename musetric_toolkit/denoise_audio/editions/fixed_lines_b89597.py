# ruff: noqa: PLR2004
from __future__ import annotations

from dataclasses import replace

import numpy as np
import torch

from musetric_toolkit.denoise_audio import standing_lines as sl
from musetric_toolkit.denoise_audio.fixed_lines import (
    DOUBT,
    FREE_PACES,
    KEEP_HZ,
    LEADERS,
    OWN_IS_SURER,
    PART_PROVEN_S,
    PARTS,
    PARTS_PROVEN,
    PROVEN_TIMES,
    RUNS_THROUGH,
    SAME_CLOCK,
    SIDES_HZ,
    SOFTEST,
    SPAN_S,
    SURE_ALONE,
    SURE_LED,
    UNSURE_SHARE,
    Hum,
    Reading,
    energy,
    followed_through,
    inside_the_sound,
    louder_after,
    share_of,
    sinks_alone,
    strongest_near,
    taken_of,
)
from musetric_toolkit.denoise_audio.tensors import along, array, tensor


def hum_under(
    reading: Reading, heard: np.ndarray, clock: np.ndarray | None = None
) -> Hum:
    ways = (
        [followed_through(reading, heard, clock)]
        if clock is not None
        else [followed_through(reading, heard, None, pace) for pace in FREE_PACES]
    )
    return min(ways, key=lambda one: one.unsure(heard))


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
