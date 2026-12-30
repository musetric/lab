from dataclasses import replace

import numpy as np
import torch

from musetric_toolkit.denoise_audio import noise_floor as nf
from musetric_toolkit.denoise_audio.rest_floor import Floor, floor_of
from musetric_toolkit.denoise_audio.tensors import array, tensor

TONE_HZ, SIDE_OCTAVE, SIDE_LEAST, SIDE_QUIET, TONE_DB = (
    (90.0, 4000.0),
    1 / 2,
    6,
    0.1,
    12.0,
)
SHOWN_AT, SHOWN_LOWER_DB, SHOWN_FALLS_DB, HUM_BESIDE = 0.2, 5.0, 10.0, 1 / 8
SINGS_UNDER_LOUD_DB, LOUD, SILENT_DB, AFTER_SINGING_S, BEFORE_SINGING_S, FAR_LEAST_S = (
    30.0,
    0.9,
    -150.0,
    1.5,
    0.15,
    0.3,
)


def over_its_sides(power: np.ndarray, rate: int) -> np.ndarray:
    joined = np.pad(power.astype(np.float64), ((0, 0), (1, 1)), "edge")
    level = 10 * np.log10(
        (joined[:, :-2] + joined[:, 1:-1] + joined[:, 2:]) / 3 + 1e-20
    )
    height = np.zeros_like(level)
    for place in range(*(round(edge * nf.SIZE / rate) for edge in TONE_HZ)):
        reach = max(SIDE_LEAST, round(place * (2**SIDE_OCTAVE - 1)))
        sides = (
            level[:, max(2, place - reach) : place - 1],
            level[:, place + 2 : place + reach + 1],
        )
        height[:, place] = level[:, place] - np.maximum(
            *(np.quantile(side, SIDE_QUIET, axis=1) for side in sides)
        )
    return height


def far_from_singing(power: torch.Tensor, rate: int) -> np.ndarray:
    first, last = (round(edge * nf.SIZE / rate) for edge in TONE_HZ)
    level, at = 10 * np.log10(
        array(power[:, first:last].mean(1)).astype(np.float64) + 1e-20
    ), np.arange(len(power))
    heard = level > SILENT_DB
    if not heard.any():
        return heard
    sings = level > np.quantile(level[heard], LOUD) - SINGS_UNDER_LOUD_DB
    before = np.maximum.accumulate(np.where(sings, at, -len(at) - rate))
    after = np.minimum.accumulate(np.where(sings, at, 2 * len(at) + rate)[::-1])[::-1]
    return (
        heard
        & ((at - before) * nf.HOP / rate > AFTER_SINGING_S)
        & ((after - at) * nf.HOP / rate > BEFORE_SINGING_S)
    )


def held_tones(
    power: torch.Tensor,
    floors: np.ndarray,
    rate: int,
    hums_hz: tuple[float, ...],
    turned_down_db: float,
) -> np.ndarray:
    hertz, far = np.arange(nf.BINS) * rate / nf.SIZE, far_from_singing(power, rate)
    level = 10 * np.log10(floors.astype(np.float64) + 1e-20)
    height = over_its_sides(floors, rate)
    peak = (level >= np.roll(level, 1, 1)) & (level >= np.roll(level, -1, 1))
    hums = np.zeros(nf.BINS, bool)
    for hum in hums_hz:
        hums |= np.abs(hertz - np.maximum(np.round(hertz / hum), 1) * hum) <= min(
            rate / nf.SIZE, HUM_BESIDE * hum
        )
    stands = peak & (height >= TONE_DB) & ~hums
    if far.sum() * nf.HOP / rate >= FAR_LEAST_S:
        bare = np.quantile(array(power[tensor(far)]), SHOWN_AT, axis=0)[None]

        def widest(row: np.ndarray) -> np.ndarray:
            return np.stack([np.roll(row, step) for step in (-1, 0, 1)]).max(0)

        as_high = widest(over_its_sides(bare, rate)[0]) >= height - SHOWN_LOWER_DB
        as_loud = (
            widest(10 * np.log10(bare[0].astype(np.float64) + 1e-20)) + turned_down_db
            >= level - SHOWN_FALLS_DB
        )
        stands &= ~(as_high & as_loud)
    return np.where(stands, height, 0.0)


def nearest_of(places: np.ndarray, node: int) -> int | None:
    return int(places[np.abs(places - node).argmin()]) if len(places) else None


def without_held_tones(
    read: Floor, audio: torch.Tensor, rate: int, hums_hz: tuple[float, ...] = ()
) -> tuple[Floor, dict]:
    known = np.asarray(read.known, bool).copy()
    for begins, ends in (read.heard or {}).get("floor_doubtful_s", []):
        known[round(begins) : round(ends) + 1] = False
    height = (
        held_tones(
            nf.power_of(audio),
            array(read.floors),
            rate,
            hums_hz,
            (read.heard or {}).get("turned_down_by_db") or 0.0,
        )
        * known[:, None]
    )
    held = height.max(1) > 0
    floors, bare, lent = read.floors.clone(), np.flatnonzero(known & ~held), 0
    for node in np.flatnonzero(held):
        begins, ends = next(
            (
                (take["from"], take["to"])
                for take in read.takes
                if take["from"] <= node < take["to"]
            ),
            (0, len(known)),
        )
        lender = nearest_of(bare[(bare >= begins) & (bare < ends)], node)
        if lender is None:
            known[node] = False
        else:
            floors[node], lent = (
                torch.minimum(read.floors[node], read.floors[lender]),
                lent + 1,
            )
    told = {
        "held_tones_hz": sorted(
            {round(float(place * rate / nf.SIZE)) for place in height[held].argmax(1)}
        ),
        "held_tones_s": int(held.sum()),
        "floor_lent_s": lent,
        "floor_doubted_s": int((np.asarray(read.known, bool) & ~known & ~held).sum()),
    }
    return replace(read, floors=floors, known=known), told


def asked(audio: np.ndarray, rate: int, hums_hz: tuple[float, ...] = ()) -> dict:
    with torch.inference_mode():
        heard = tensor(np.asarray(audio, np.float32))
        read = floor_of(audio, heard, rate, True)
        _, told = without_held_tones(read, heard, rate, hums_hz)
    return {
        "stops": told["held_tones_s"] + told["floor_doubted_s"] > 0,
        "floor_known_s": int(np.sum(read.known)),
        **told,
    }
