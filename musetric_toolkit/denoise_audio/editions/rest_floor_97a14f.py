# ruff: noqa: PLR0913
from __future__ import annotations

import numpy as np
import torch

from musetric_toolkit.denoise_audio import gates, noise_floor
from musetric_toolkit.denoise_audio.editions.rest_floor_764d5a import (
    Floor,
    not_from_breaths,
)
from musetric_toolkit.denoise_audio.editions.rooms_97a14f import (
    rooms_heard as rooms_rooms_heard,
)
from musetric_toolkit.denoise_audio.rest_floor import (
    KNOWN_LEAST,
    gates_that_hold,
    noise_in_the_rests,
    room_grown_louder,
    rows_a_second,
    with_the_fade,
)
from musetric_toolkit.denoise_audio.tensors import array, tensor


def floor_of(
    given: np.ndarray,
    audio: torch.Tensor,
    rate: int,
    sings: bool,
    rests_beside: list[np.ndarray] | None = None,
    told_noise: tuple[np.ndarray, int, np.ndarray] | None = None,
) -> Floor:
    found = noise_floor.noise_of(given, rate, sings=sings, only_the_floor=True)
    floors, known = noise_in_the_rests(
        noise_floor.power_of(audio), tensor(found.floor), found.known, rate
    )
    shutting = (
        gates_that_hold(audio, rate, gates.gates_of(given, rate)) if sings else []
    )
    over, heard = (0.0, None)
    if told_noise is not None:
        floors, known = rows_a_second(*told_noise, len(floors), rate)
    elif rests_beside is not None:
        inside = noise_floor.SIZE // noise_floor.HOP // 2
        alone = torch.cat(
            [
                noise_floor.power_of(tensor(np.asarray(rest, np.float32)))[
                    inside : -inside - 1
                ]
                for rest in rests_beside
            ]
        )
        floors, known = (
            alone.mean(0).clamp(min=noise_floor.TINY)[None].repeat(len(floors), 1),
            np.ones_like(known),
        )
    elif not shutting:
        floors, known, over = not_from_breaths(
            audio,
            floors,
            known,
            rate,
            tuple((take["from"], take["to"]) for take in found.told["takes"]),
        )
        floors, known = (
            room_grown_louder(audio, floors, known, rate),
            known & (known.mean() >= KNOWN_LEAST),
        )
        floors, known = with_the_fade(audio, floors, known, rate)
        heard = rooms_rooms_heard(given, rate, array(floors), known) if sings else None
        if heard:
            floors, known = (tensor(heard.floors), heard.known)
    return Floor(
        floors,
        known,
        shutting,
        over,
        found.told["takes"],
        heard.turned if heard else None,
        heard.told if heard else None,
    )
