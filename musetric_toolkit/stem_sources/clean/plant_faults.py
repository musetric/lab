from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from musetric_toolkit.stem_sources.clean import shut_rests

if TYPE_CHECKING:
    from collections.abc import Callable

    Fault = Callable[[np.ndarray, np.ndarray, int], tuple[np.ndarray, np.ndarray]]

GATE_DB, LEFT_DB = 30.0, 20.0
GATE_FADE_S, EDGE_FADE_S = 0.02, 0.002
LEAST_REST_S = 0.4


def gate(sound: np.ndarray, rate: int, fade_s: float) -> np.ndarray:
    gain = np.ones(len(sound))
    fade = max(2, round(fade_s * rate))
    shut = 10 ** (-GATE_DB / 20)
    ramp = shut + (1 - shut) * (0.5 + 0.5 * np.cos(np.pi * np.arange(fade) / fade))
    for start, end in shut_rests.rests_of(sound, rate):
        first, last = round(start * rate), round(end * rate)
        if last - first >= max(2 * fade, LEAST_REST_S * rate):
            gain[first:last] = shut
            gain[first : first + fade], gain[last - fade : last] = ramp, ramp[::-1]
    return gain


def shut(
    recording: np.ndarray, taken: np.ndarray, rate: int
) -> tuple[np.ndarray, np.ndarray]:
    gain = gate(recording, rate, GATE_FADE_S)
    return recording * gain, taken * 10 ** (-GATE_DB / 20)


def too_little(
    recording: np.ndarray, taken: np.ndarray, rate: int
) -> tuple[np.ndarray, np.ndarray]:
    return recording, taken * 10 ** (-LEFT_DB / 20)


def hard_gate(
    recording: np.ndarray, taken: np.ndarray, rate: int
) -> tuple[np.ndarray, np.ndarray]:
    gain = gate(recording, rate, EDGE_FADE_S)
    return recording * gain, taken * gain


FAULTS: dict[str, Fault] = {
    "shut rests": shut,
    "too little taken": too_little,
    "hard gate": hard_gate,
}
