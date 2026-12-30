from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from musetric_toolkit.multitracks.cut_songs import given_to_the_noise
from musetric_toolkit.multitracks.steady_cut import steady_cut

if TYPE_CHECKING:
    from collections.abc import Callable


def corrected_cut(
    audio: np.ndarray,
    rate: int,
    params: dict,
    load_reference: Callable[[str], np.ndarray],
) -> tuple[np.ndarray, dict]:
    reference = None
    if donor := params["borrowed_rests"]:
        signal = load_reference(donor["track"])
        reference = np.concatenate(
            [
                signal[round(a * rate) : round(b * rate)]
                * 10 ** (donor["gain_db"] / 20)
                for a, b in donor["seconds"]
            ]
        )
    removed, report = steady_cut(
        audio,
        rate,
        sings=params["vocal"],
        rests_beside=reference,
        borders_s=tuple(params["borders_s"]),
        rests_s=tuple(tuple(x) for x in params["rests_s"]),
        lines_alone_s=tuple(params["lines_alone_s"]),
        named_hz=tuple(params["named_hz"]),
        stays_hz=tuple(tuple(x) for x in params["stays_hz"]),
    )
    for a, b in params["untouched_s"]:
        removed[round(a * rate) : round(b * rate)] = 0
    if params["given_s"]:
        removed = given_to_the_noise(removed, audio, rate, params["given_s"])
    return removed, report
