# ruff: noqa: PLR0913
from __future__ import annotations

import itertools

import numpy as np
import torch

from musetric_toolkit.denoise_audio import noise_floor, standing_lines
from musetric_toolkit.denoise_audio.cells import (
    HOP,
    SHUT_TIMES,
    over_the_floor,
    second_of_frames,
)
from musetric_toolkit.denoise_audio.edges import quiet_edges
from musetric_toolkit.denoise_audio.editions.cells_0cc5de import sounding
from musetric_toolkit.denoise_audio.editions.moved_lines_05a1d4 import moved_lines
from musetric_toolkit.denoise_audio.editions.rest_floor_05a1d4 import floor_of
from musetric_toolkit.denoise_audio.editions.standing_lines_97a14f import (
    standing_lines as sl_standing_lines,
)
from musetric_toolkit.denoise_audio.editions.steady_cut_0cc5de import (
    known_at,
    never_louder,
    second_of,
    without_what_stays,
)
from musetric_toolkit.denoise_audio.editions.steady_cut_764d5a import (
    cut_through_gates,
    without_clicks,
)
from musetric_toolkit.denoise_audio.steady_cut import (
    lines_that_drift,
    lowest_note,
    rests_of,
)
from musetric_toolkit.denoise_audio.tensors import array, tensor


def lines_first(
    audio: torch.Tensor,
    floors: torch.Tensor,
    known: np.ndarray,
    rate: int,
    sings: bool = True,
    stays_hz: tuple[tuple[float, float], ...] = (),
    named_hz: tuple[float, ...] = (),
) -> tuple[torch.Tensor, torch.Tensor, list[standing_lines.Line], dict | None]:
    by_name, told = standing_lines.lines_by_name(audio, rate, named_hz)
    audio = audio - by_name
    power, floors = (
        noise_floor.power_of(audio),
        without_what_stays(floors, rate, stays_hz),
    )
    heard = lines_that_drift(audio, floors, known, rate)
    over = over_the_floor(
        power, heard, second_of_frames(len(power), rate, len(known)), rate
    )
    rest = rests_of(power, heard, known, audio, rate)[0]
    at = np.minimum(
        np.round(np.arange(len(rest)) * HOP / noise_floor.HOP).astype(int),
        len(power) - 1,
    )
    rest = (
        rest
        * (over[at] > SHUT_TIMES)
        * known[second_of(np.arange(len(rest)) * HOP, rate, len(known))]
    )
    rest, lowest = (tensor(rest), lowest_note(audio, rate))
    moved = (
        None if stays_hz or not sings else moved_lines(audio, rest, HOP, rate, lowest)
    )
    if moved is not None:
        floors = standing_lines.floors_without(
            floors, audio, moved.wave, moved.lines, rest, HOP, rate
        ).to(torch.float32)
        audio, by_name = (audio - moved.wave, by_name + moved.wave)
    lines, named = sl_standing_lines(audio, rest, HOP, rate, lowest, stays_hz)
    if named:
        floors = standing_lines.floors_without(
            floors, audio, lines, named, rest, HOP, rate
        ).to(torch.float32)
    return (
        by_name + lines,
        floors,
        told + named,
        None if moved is None else moved.told,
    )


def steady_cut(
    audio: np.ndarray,
    rate: int,
    sings: bool = True,
    stays_hz: tuple[tuple[float, float], ...] = (),
    named_hz: tuple[float, ...] = (),
    rests_beside: np.ndarray | list[np.ndarray] | None = None,
    borders_s: tuple[float, ...] = (),
    rests_s: tuple[tuple[float, ...], ...] = (),
    lines_alone_s: tuple[float, ...] = (),
    told_noise: tuple[np.ndarray, int, np.ndarray] | None = None,
) -> tuple[np.ndarray, dict]:
    by_hand = bool(
        borders_s or rests_s or rests_beside is not None or (told_noise is not None)
    )
    if told_noise is not None and borders_s:
        raise ValueError("a noise told from outside is for a recording without borders")
    begins, ends = (
        (0, len(audio))
        if by_hand
        else quiet_edges(np.asarray(audio, np.float64).reshape(len(audio), -1), rate)
    )
    places = [begins, *(round(border * rate) for border in sorted(borders_s)), ends]
    with torch.inference_mode():
        parts = []
        for first, last in itertools.pairwise(places):
            own = [
                audio[round(begins * rate) : round(ends * rate)]
                * 10 ** (sum(gain_db) / 20)
                for begins, ends, place, *gain_db in (
                    (*rest, rest[0])[:3] + tuple(rest[3:]) for rest in rests_s
                )
                if first <= place * rate < last
            ]
            beside = own or (
                [rests_beside] if isinstance(rests_beside, np.ndarray) else rests_beside
            )
            parts.append(
                cut_whole(
                    audio[first:last],
                    rate,
                    sings,
                    stays_hz,
                    named_hz,
                    beside,
                    any(first <= place * rate < last for place in lines_alone_s),
                    told_noise,
                )
            )
    if len(parts) == 1:
        noise, told = parts[0]
        return (
            (noise, told)
            if ends - begins == len(audio)
            else (
                np.pad(noise, ((begins, len(audio) - ends), (0, 0))),
                told | {"edges_s": [round(begins / rate, 3), round(ends / rate, 3)]},
            )
        )
    told = {
        "seconds": round(len(audio) / rate, 1),
        "floor_known_s": sum((told["floor_known_s"] for _, told in parts)),
        "borders_s": list(borders_s),
        "parts": [told for _, told in parts],
    }
    return (np.concatenate([noise for noise, _ in parts]), told)


def cut_whole(
    given: np.ndarray,
    rate: int,
    sings: bool,
    stays_hz: tuple[tuple[float, float], ...],
    named_hz: tuple[float, ...],
    rests_beside: list[np.ndarray] | None,
    lines_alone: bool = False,
    told_noise: tuple[np.ndarray, int, np.ndarray] | None = None,
) -> tuple[np.ndarray, dict]:
    given = np.asarray(given, np.float64)
    given = given[:, None] if given.ndim == 1 else given
    exact = tensor(given)
    audio = exact.to(torch.float32)
    read = floor_of(given, audio, rate, sings, rests_beside, told_noise)
    floors, known, shutting = (read.floors, read.known, read.shutting)
    lines, floors, named, moved = lines_first(
        exact, floors, known, rate, sings, stays_hz, named_hz
    )
    noise, shut = (lines, 0.0)
    if not lines_alone:
        without, waves = (exact - lines, lines.to(torch.float32))
        drifts = without_what_stays(
            lines_that_drift(without, floors, known, rate) / floors, rate, stays_hz
        )
        turned = (
            (
                tensor(read.turned.floors) * floors / read.floors,
                tensor(read.turned.closed).to(torch.float32)[:, None],
            )
            if read.turned
            else None
        )
        noise, shut = cut_through_gates(
            without,
            floors,
            known,
            rate,
            shutting,
            tuple(named),
            sings,
            drifts,
            waves,
            turned,
        )
        noise = never_louder(noise + waves, audio, rate)
        noise = lines + without_clicks(
            noise - waves, rate, sounding(noise, audio, rate)[:, None] if sings else 1.0
        )
        if known.any() and (not known.all()) and (not shutting):
            noise = lines + (noise - lines) * known_at(len(noise), known, rate)
    noise = array(noise_floor.as_written(noise, exact))
    if not np.isfinite(noise).all():
        raise ValueError("the cut holds values that are no numbers")
    told = {
        "seconds": round(len(audio) / rate, 1),
        "floor_known_s": int(known.sum()),
        "rests_shut_s": shut,
        "floor_over_the_quietest_db": read.over_the_quietest_db,
        "takes": read.takes,
        "lines_hz": [line.hertz for line in named],
        "moved": moved,
        "gate_shuts_s": [gate.shuts_s for gate in shutting],
        "rooms": read.heard,
    }
    return (noise, told)
