# ruff: noqa: PLR2004
import numpy as np
import torch

from musetric_toolkit.denoise_audio import noise_floor, tensors
from musetric_toolkit.denoise_audio.cells import floor_rows, mirrored, second_of
from musetric_toolkit.denoise_audio.pick import nth_lowest
from musetric_toolkit.denoise_audio.tensors import (
    array,
    boxed,
    fade,
    highest_near,
    tensor,
)
from musetric_toolkit.denoise_audio.whole_sounds import WIDE_OCTAVE, bands_of, in_bands

SIZE, AWAY, REACH_S, PIECE = 512, (4, 20), 0.012, 4096
HEARD_HZ, WHOLE_FROM_HZ = (1500.0, 8000.0), 700.0
LEAST_TIMES, SURE, CELLS_A_BIN, FADES = 4.0, 18.0, 0.66, 1.25
WHOLE_TIMES, APART_S = (1.5, 3.0), 0.03
SELDOM, NEAR_S, AT_LEAST_S = (1.3, 1.9), 20.0, 2.0


def least_times(bins: np.ndarray) -> np.ndarray:
    low, high = np.ones(len(bins)), np.full(len(bins), 1e3)
    for _ in range(60):
        middle = (low + high) / 2
        less = CELLS_A_BIN * bins * (middle - 1 - np.log(middle)) < SURE
        low, high = np.where(less, middle, low), np.where(less, high, middle)
    return np.maximum(high, LEAST_TIMES)


def seldom(hit: np.ndarray, shut: np.ndarray, step_s: float) -> np.ndarray:
    apart, near = round(APART_S / step_s), round(NEAR_S / step_s)
    at = np.flatnonzero(hit)
    begins = np.zeros(len(hit) + 1)
    begins[at[np.r_[True, np.diff(at) > apart]] if len(at) else at] = 1

    def summed(values: np.ndarray) -> np.ndarray:
        whole = np.r_[0, np.cumsum(values)]
        return (
            whole[np.minimum(np.arange(len(hit)) + near, len(hit))]
            - whole[np.maximum(np.arange(len(hit)) - near, 0)]
        )

    a_second = summed(begins[:-1]) / (summed(shut) * step_s + AT_LEAST_S)
    return 1 - np.clip((a_second - SELDOM[0]) / (SELDOM[1] - SELDOM[0]), 0, 1)


@tensors.carries("taken", "floors", "sounds")
def without_lone_lips(
    taken: torch.Tensor, floors: torch.Tensor, rate: int, sounds: torch.Tensor
) -> torch.Tensor:
    size = SIZE * max(1, round(rate / 48000))
    edge, length = min(size, len(taken) - 1), len(taken)
    whole = mirrored(taken, edge)
    hop, hertz, shape, count = (
        size // 4,
        np.arange(size // 2 + 1) * rate / size,
        tensors.root_hann(size),
        len(whole) // (size // 4) + 1,
    )
    middle, first_bin, last_bin = bands_of(rate, size, WHOLE_FROM_HZ)
    places, energy = np.clip(np.arange(count) * hop - edge, 0, length - 1), float(
        shape.square().sum()
    )
    scale, rows = 2 / (noise_floor.SIZE * energy * taken.shape[1]), in_bands(
        floor_rows(floors, hertz, rate), first_bin, last_bin
    )
    pieces = [(first, min(first + PIECE, count)) for first in range(0, count, PIECE)]
    level = torch.cat(
        [
            in_bands(
                tensors.energy(tensors.spectra(whole, first, last, size, hop, shape))
                * scale,
                first_bin,
                last_bin,
            )
            for first, last in pieces
        ]
    )
    before, after = AWAY
    padded = tensors.padded(level, after, after, 0)
    beside = nth_lowest(padded, after - before, (after - before) // 2, 0)
    beside = torch.maximum(
        beside[: len(level)], beside[after + before + 1 :][: len(level)]
    )
    over = level / torch.maximum(
        beside, rows[tensor(second_of(places, rate, len(floors)))]
    ).clamp(min=noise_floor.TINY)
    heard = tensor(
        np.flatnonzero(
            (middle * 2 ** (-WIDE_OCTAVE / 2) >= HEARD_HZ[0] * 0.99)
            & (middle * 2 ** (WIDE_OCTAVE / 2) <= HEARD_HZ[1] * 1.01)
        )
    )
    least = tensor(least_times(last_bin - first_bin).astype(np.float32))[heard]
    shut = 1 - sounds[tensor(places)].reshape(-1)
    hit = ((over[:, heard] / least).amax(1) >= 1).to(torch.float32) * shut
    if not bool((hit > 0.5).any()):
        return taken
    sure = (
        fade((over[:, heard] / least).amax(1), 1.0, FADES)
        * shut
        * tensor(seldom(array(hit) > 0.5, array(shut), hop / rate).astype(np.float32))
    )
    near = highest_near(sure[:, None], round(REACH_S * rate / hop), 0)
    back = (
        near
        * fade(boxed(over, 3, 1), *WHOLE_TIMES)
        * (1 - 1 / over.clamp(min=1).sqrt())
    )
    where = np.clip(
        np.interp(
            np.log2(np.maximum(hertz, 1.0)), np.log2(middle), np.arange(len(middle))
        ),
        0,
        len(middle) - 1.001,
    )
    column, part = (
        tensor(np.floor(where).astype(int)),
        tensor((where % 1).astype(np.float32))[None],
    )
    here = fade(hertz, WHOLE_FROM_HZ / 2 ** (1 / 3), WHOLE_FROM_HZ)
    out = torch.zeros((len(whole) + 2 * size, taken.shape[1]), device=taken.device)
    for first, last in pieces:
        if not bool(back[first:last].any()):
            continue
        gain = (
            torch.lerp(
                back[first:last][:, column], back[first:last][:, column + 1], part
            )
            * here
        )
        tensors.laid(
            out,
            tensors.back(
                tensors.spectra(whole, first, last, size, hop, shape) * gain[:, None],
                size,
                shape,
            ),
            first,
            hop,
        )
    return taken - out[size + edge : size + edge + length] * (hop / energy)
