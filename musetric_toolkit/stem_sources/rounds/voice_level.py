from __future__ import annotations

import numpy as np

RATE = 44100
SIZE = 4096
HOP = 1024
FRAMES = 3 * RATE // HOP
LOW_HZ = 300
HIGH_HZ = 4000
ACTIVE_DROP = 10 ** (-2.5)
ACTIVE_SHARE = 0.6
SHIFTS_S = (-41, -29, -17, 17, 29, 41)
CHANGES_DB = np.arange(-18, 24.01, 0.5)
TELLING = 2
DOMINANCE = 10
LEAST_CELLS = 150
CELL_FLOOR = 1e-05
CHUNK = 2048
TINY = 1e-12
frequencies = np.fft.rfftfreq(SIZE, 1 / RATE)
BAND = (frequencies >= LOW_HZ) & (frequencies < HIGH_HZ)


def decibels(power: float) -> float:
    return float(10 * np.log10(max(power, 1e-09)))


def spectrum(channel: np.ndarray) -> np.ndarray:
    frames = np.lib.stride_tricks.sliding_window_view(channel, SIZE)[::HOP]
    found = np.empty((len(frames), int(BAND.sum())), np.complex64)
    window = np.hanning(SIZE)
    for start in range(0, len(frames), CHUNK):
        found[start : start + CHUNK] = np.fft.rfft(
            frames[start : start + CHUNK] * window, axis=1
        )[:, BAND]
    return found


def spectra(samples: np.ndarray) -> list[np.ndarray]:
    return [spectrum(samples[:, channel]) for channel in range(2)]


def power(channels: list[np.ndarray], start: int) -> np.ndarray:
    return sum(
        (np.abs(channel[start : start + FRAMES]) ** 2).sum(0) for channel in channels
    )


def active_starts(voice: np.ndarray) -> list[int]:
    level = (np.abs(voice) ** 2).sum(1)
    floor = np.percentile(level, 95) * ACTIVE_DROP
    return [
        start
        for start in range(0, len(voice) - FRAMES, FRAMES)
        if np.mean(level[start : start + FRAMES] > floor) >= ACTIVE_SHARE
    ]


def crosses(
    channels: list[np.ndarray], voice: np.ndarray, start: int, other: int
) -> list[np.ndarray]:
    heard = np.conj(voice[start : start + FRAMES])
    return [(channel[other : other + FRAMES] * heard).sum(0) for channel in channels]


def displaced(start: int, length: int) -> list[int]:
    places = [start + int(shift * RATE / HOP) for shift in SHIFTS_S]
    return [place for place in places if place >= 0 and place + FRAMES <= length]


def explained(cross: list[np.ndarray], own: np.ndarray) -> np.ndarray:
    return sum(np.abs(channel) ** 2 for channel in cross) / own


def voice_to_rest(
    own: np.ndarray, here: tuple, elsewhere: list[tuple]
) -> tuple[float, float]:
    cross, total = here
    chance = (
        np.mean(
            [explained(other, own) / (whole + TINY) for other, whole in elsewhere], 0
        )
        * total
    )
    found, expected, whole = (explained(cross, own).sum(), chance.sum(), total.sum())
    part = max((found - expected) / max(1 - expected / whole, 0.001), 0)
    return (decibels(part / max(whole - part, 1e-09)), found / expected)


def mix_ratio(
    mix: list[np.ndarray], voice: np.ndarray, start: int
) -> tuple[float, float]:
    own = (np.abs(voice[start : start + FRAMES]) ** 2).sum(0) + TINY
    places = [start, *displaced(start, len(voice))]
    found = [(crosses(mix, voice, start, place), power(mix, place)) for place in places]
    return voice_to_rest(own, found[0], found[1:])


def both_parts(
    rest: list[np.ndarray],
    track: list[np.ndarray],
    voice: np.ndarray,
    start: int,
    place: int,
) -> tuple:
    frames = slice(place, place + FRAMES)
    shared = sum(
        (
            2 * (first[frames] * np.conj(second[frames])).real.sum(0)
            for first, second in zip(rest, track, strict=False)
        )
    )
    return (
        crosses(rest, voice, start, place),
        crosses(track, voice, start, place),
        power(rest, place),
        power(track, place),
        shared,
    )


def changed_sum(parts: tuple, gain: float) -> tuple:
    rest, track, rest_power, track_power, shared = parts
    return (
        [first + gain * second for first, second in zip(rest, track, strict=False)],
        np.maximum(rest_power + gain**2 * track_power + gain * shared, TINY),
    )


def page_ratios(
    rest: list[np.ndarray], track: list[np.ndarray], voice: np.ndarray, start: int
) -> np.ndarray:
    own = (np.abs(voice[start : start + FRAMES]) ** 2).sum(0) + TINY
    parts = [
        both_parts(rest, track, voice, start, place)
        for place in [start, *displaced(start, len(voice))]
    ]
    found = []
    for change in CHANGES_DB:
        sums = [changed_sum(part, 10 ** (change / 20)) for part in parts]
        found.append(voice_to_rest(own, sums[0], sums[1:])[0])
    return np.maximum.accumulate(found)


def coherent_excess(rest, track, mix, voice, starts: list[int]) -> list[float]:
    found = []
    for start in starts:
        wanted, above_chance = mix_ratio(mix, voice, start)
        if above_chance > TELLING:
            found.append(
                -float(
                    np.interp(
                        wanted, page_ratios(rest, track, voice, start), CHANGES_DB
                    )
                )
            )
    return found


def cell_power(channels: list[np.ndarray], start: int) -> np.ndarray:
    return sum(np.abs(channel[start : start + FRAMES]) ** 2 for channel in channels)


def dominated(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    return (first > 10 ** (DOMINANCE / 10) * second) & (
        first > first.max() * CELL_FLOOR
    )


def power_excess(rest, track, mix, starts: list[int]) -> list[float]:
    page = [first + second for first, second in zip(rest, track, strict=False)]
    found = []
    for start in starts:
        others, own = (cell_power(rest, start), cell_power(track, start))
        voice_cells, other_cells = (dominated(own, others), dominated(others, own))
        if min(voice_cells.sum(), other_cells.sum()) < LEAST_CELLS:
            continue
        played, wanted = (cell_power(page, start), cell_power(mix, start))
        levels = [
            decibels(played[cells].sum() / wanted[cells].sum())
            for cells in (voice_cells, other_cells)
        ]
        found.append(levels[0] - levels[1])
    return found


def summary(values: list[float]) -> dict:
    if not values:
        return {"windows": 0, "median_db": None, "quartiles_db": None}
    return {
        "windows": len(values),
        "median_db": float(np.median(values)),
        "quartiles_db": [float(value) for value in np.percentile(values, [25, 75])],
    }


def excess(rest: np.ndarray, track: np.ndarray, mix: np.ndarray) -> dict:
    voice = spectrum(track.mean(1))
    others, own, whole = (spectra(rest), spectra(track), spectra(mix))
    starts = active_starts(voice)
    return {
        "active_windows": len(starts),
        "coherence": summary(coherent_excess(others, own, whole, voice, starts)),
        "power": summary(power_excess(others, own, whole, starts)),
    }
