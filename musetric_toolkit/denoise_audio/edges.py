import numpy as np

from musetric_toolkit.denoise_audio import noise_floor as nf
from musetric_toolkit.denoise_audio.tensors import array

UNDER_THE_QUIETEST_DB, QUIETEST, STEP_DB = 15.0, 0.02, 0.5
LEAST_S, MIDDLE_TIMES, BLOCK, OVER_THE_EDGE_DB = 0.25, 4.0, 128, 6.0


def quiet_ends(level: np.ndarray) -> tuple[int, int]:
    from_the_start, from_the_end = np.maximum.accumulate(level), np.maximum.accumulate(
        level[::-1]
    )
    for most in np.arange(
        np.quantile(level, 1 / (1 + MIDDLE_TIMES)), level.min() - STEP_DB, -STEP_DB
    ):
        first, last = int(np.searchsorted(from_the_start, most, "right")), len(
            level
        ) - int(np.searchsorted(from_the_end, most, "right"))
        if last - first < MIDDLE_TIMES * max(1, len(level) - last + first):
            continue
        if np.quantile(level[first:last], QUIETEST) - most >= UNDER_THE_QUIETEST_DB:
            return first, last
    return 0, len(level)


def begins_at(wave: np.ndarray, about: int, rate: int) -> int:
    near = (about + 3 * nf.SIZE) // BLOCK
    loud = 10 * np.log10(
        np.square(wave[: near * BLOCK]).mean(1).reshape(-1, BLOCK).mean(1) + 1e-30
    )
    inside = loud[: max(1, (about - nf.SIZE) // BLOCK)]
    inside = inside[inside > nf.EMPTY_DB]
    return (
        int(
            np.r_[
                np.flatnonzero(loud > np.quantile(inside, 0.99) + OVER_THE_EDGE_DB),
                near,
            ][0]
        )
        * BLOCK
        if len(inside)
        else about
    )


def quiet_edges(audio: np.ndarray, rate: int) -> tuple[int, int]:
    power = nf.power_of(audio)
    heard = np.flatnonzero(array(nf.whole_frames(audio, len(power))))
    if not len(heard):
        return 0, len(audio)
    level = np.asarray(nf.in_bands(array(power), rate)).mean(1)[
        heard[0] : heard[-1] + 1
    ]
    first, last = quiet_ends(level)
    least = LEAST_S * rate / nf.HOP
    begins = (
        begins_at(audio, int(heard[0] + first) * nf.HOP, rate) if first >= least else 0
    )
    after = len(audio) - int(heard[0] + last) * nf.HOP
    return begins, (
        len(audio) - begins_at(audio[::-1], after, rate)
        if len(level) - last >= least
        else len(audio)
    )
