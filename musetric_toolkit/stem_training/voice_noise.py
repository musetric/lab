# ruff: noqa: PLR2004
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf

from musetric_toolkit.stem_training.examples import as_stored, read_pinned, smooth_size
from musetric_toolkit.stem_training.manifest import say
from musetric_toolkit.stem_training.separate import DATA, SONGS
from musetric_toolkit.stem_training.song_unet import RATE
from musetric_toolkit.stem_training.voice_levels import run_idle

VOICES = ("dry_lead", "voices", "double_harmony", "backing")
MOMENT = RATE // 50
SPAN = 25
UNDER_VOICE_DB = -25.0
STEADY_DB = 2.0
OVER_FLOOR_DB = np.array((10, 9, 8, 6, 6, 6, 6, 6, 6))
BURST_DB = 12.0
SHORT, GAP = (10, 2)
EDGE = 1
UNSUNG_SHORT, UNSUNG_EDGE = (100, 10)
FADE = RATE // 50
EDGES = (0, 80, 160, 320, 640, 1280, 2560, 5120, 10240, RATE / 2)
LOW_SIZE, LOW_HOP, LOW_TOP = (800, 100, 400)
LOW_OVER_DB, LOW_BESIDE = (3.0, 4)
PASSAGE = 1.5
UNDER_NOTE = 0.7
SLOW = 10
SLOWED = RATE // SLOW
NOTE_WINDOW, NOTE_HOP = (256, 88)
NOTES = (60, 700)
SURE = 0.8
NOTES_NEAR = 10
SUNG_OVER_DB = 10
LONG, LEAST_LONG = (75, 150)
LOUDER_DB, SOUND_DB, ITSELF_DB, SOUND_SPAN, SOUND_BANDS, FIRST_OF_SOUND = (
    3.0,
    4.0,
    2.0,
    10,
    2,
    4,
)
BREATH_S, EVEN_S = (0.15, (0.3, 0.5, 0.75, 1.0))
AIR_HERTZ, AIR_SHARE, OVER_NOISE_DB = (1500, 0.6, 6)
LOWEST_SOFT, SAME_NOTE, SOFT_LEAST, SOFT_BESIDE, LEAST_PAUSES = (80, 0.03, 8, 10, 3)
WORTH_DB = -60.0
SOFT_DB = -35.0
TINY = 1e-14


def told(power: np.ndarray) -> np.ndarray:
    return 10 * np.log10(power + TINY)


def by_bands(wave: np.ndarray) -> np.ndarray:
    count = wave.shape[1] // MOMENT
    parts = wave[:, : count * MOMENT].reshape(len(wave), count, MOMENT) * np.hanning(
        MOMENT
    )
    size = (np.abs(np.fft.rfft(parts, axis=2)) ** 2).mean(0) / MOMENT**2 * 4
    hertz = np.fft.rfftfreq(MOMENT, 1 / RATE)
    return np.stack(
        [
            size[:, (hertz >= low) & (hertz < high)].sum(1)
            for low, high in itertools.pairwise(EDGES)
        ],
        1,
    )


def spans(marks: np.ndarray) -> list[tuple[int, int]]:
    edges = np.flatnonzero(np.diff(np.concatenate(([0], marks.astype(np.int8), [0]))))
    return list(zip(edges[::2].tolist(), edges[1::2].tolist(), strict=False))


def longer(marks: np.ndarray, least: int) -> np.ndarray:
    kept = marks.copy()
    for start, end in spans(marks):
        if end - start < least:
            kept[start:end] = False
    return kept


def nearest(places: list[tuple[int, int]], length: int) -> np.ndarray:
    at = np.arange(length)
    far = np.stack(
        [np.maximum(np.maximum(start - at, at - end + 1), 0) for start, end in places]
    )
    return far.argmin(0)


def of_the_song(
    floors: np.ndarray, places: list[tuple[int, int]], louder_db: float
) -> np.ndarray:
    lasts = np.array([end - start for start, end in places])
    longest = np.flatnonzero(lasts >= LONG)
    order = np.argsort(floors[longest], axis=0)
    ahead = np.cumsum(lasts[longest][order], axis=0)
    middle = (ahead >= ahead[-1] / 2).argmax(0)
    return np.minimum(
        floors,
        np.take_along_axis(
            floors[longest], np.take_along_axis(order, middle[None], 0), 0
        )
        + louder_db,
    )


def pauses(bands: np.ndarray) -> tuple[np.ndarray, list[tuple[int, int]]]:
    whole = told(bands.sum(1))
    nothing = np.zeros(len(whole), bool)
    if len(whole) < SPAN or whole.max() < -100:
        return (nothing, [])
    loud = 10 * np.log10((10 ** (whole[whole > whole.max() - 30] / 10)).mean())
    smooth = np.stack(
        [
            np.convolve(band, np.ones(width) / width, "same")
            for band, width in zip(
                bands.T, (15, *[5] * (bands.shape[1] - 1)), strict=False
            )
        ],
        1,
    )
    quiet = (told(smooth.sum(1)) < loud + UNDER_VOICE_DB) & (whole > -120)
    windows = np.lib.stride_tricks.sliding_window_view(told(smooth[:, 1:].sum(1)), SPAN)
    third = SPAN // 3
    steady = (
        np.lib.stride_tricks.sliding_window_view(quiet, SPAN).all(1)
        & (windows.std(1) < STEADY_DB)
        & (np.abs(windows[:, :third].mean(1) - windows[:, -third:].mean(1)) < STEADY_DB)
    )
    stood = nothing.copy()
    for start in np.flatnonzero(steady):
        stood[start : start + SPAN] = True
    places = spans(stood)
    if sum((end - start for start, end in places if end - start >= LONG)) < LEAST_LONG:
        return (nothing, [])
    floors = of_the_song(
        np.stack([np.median(told(bands[start:end]), 0) for start, end in places]),
        places,
        LOUDER_DB,
    )
    floor = floors[nearest(places, len(whole))]
    around = np.stack(
        [
            np.convolve(band, np.ones(SOUND_SPAN) / SOUND_SPAN, "same")
            for band in bands.T
        ],
        1,
    )
    sounds = ((told(around) > floor + SOUND_DB) & (told(smooth) > floor + ITSELF_DB))[
        :, FIRST_OF_SOUND:
    ].sum(1) >= SOUND_BANDS
    burst = (told(bands) > floor + BURST_DB).any(1) | (whole <= -120)
    under = (
        ~longer(~(quiet & (told(smooth) < floor + OVER_FLOOR_DB).all(1)), GAP + 1)
        & ~burst
        & ~sounds
    )
    return (longer(under, SHORT), places)


def without_sung_notes(held: np.ndarray, wave: np.ndarray) -> np.ndarray:
    spectrum = np.fft.rfft(slowed(wave))
    spectrum[:, : int(LOWEST_SOFT * spectrum.shape[1] * 2 / SLOWED)] = 0
    found = by_moments(notes(np.fft.irfft(spectrum), within_db=200.0), len(held))
    found[~held] = np.nan
    steps = np.abs(found[1:] / found[:-1] - 1) < SAME_NOTE
    stands = longer(
        np.concatenate((steps, [False])) | np.concatenate(([False], steps)), SOFT_LEAST
    )
    for note in np.unique(found[stands]):
        alike = np.abs(found / note - 1) < SAME_NOTE
        if len(spans(alike & stands)) >= LEAST_PAUSES and 2 * alike.sum() > held.sum():
            stands &= ~alike
    beside = np.convolve(stands, np.ones(2 * SOFT_BESIDE + 1), "same") > 0
    return longer(held & ~beside, SHORT)


def gate(held: np.ndarray, length: int, sung: np.ndarray) -> np.ndarray:
    shown = np.zeros(length, np.float32)
    around = round(PASSAGE * RATE / MOMENT)
    for start, end in spans(held):
        notes_near = sung[max(0, start - around) : end + around].sum() >= NOTES_NEAR
        edge = EDGE if notes_near else UNSUNG_EDGE
        if not notes_near and end - start < UNSUNG_SHORT:
            continue
        first, last = (
            0 if start == 0 else start + edge,
            end if end >= len(held) else end - edge,
        )
        if last > first:
            shown[first * MOMENT : length if last == end else last * MOMENT] = 1
    for _ in range(2):
        whole = np.cumsum(
            np.pad(shown, (FADE // 2 + 1, FADE - FADE // 2 - 1), mode="edge"),
            dtype=np.float64,
        )
        shown = (whole - np.pad(whole, (FADE, 0))[: len(whole)])[FADE - 1 :] / FADE
        shown = shown[:length]
    return shown.astype(np.float32)


def slowed(wave: np.ndarray) -> np.ndarray:
    size = smooth_size(math.ceil(wave.shape[1] / SLOW))
    return np.fft.irfft(np.fft.rfft(wave, SLOW * size)[:, : size // 2 + 1], size) / SLOW


def quickened(slow: np.ndarray, length: int) -> np.ndarray:
    return np.fft.irfft(np.fft.rfft(slow), SLOW * slow.shape[1])[:, :length] * SLOW


def frames(wave: np.ndarray, window: np.ndarray, hop: int) -> np.ndarray:
    size = len(window)
    padded = np.pad(wave, ((0, 0), (size, size + hop)))
    return np.fft.rfft(
        np.lib.stride_tricks.sliding_window_view(padded, size, 1)[:, ::hop] * window
    )


def joined(
    spectra: np.ndarray, window: np.ndarray, hop: int, length: int
) -> np.ndarray:
    size = len(window)
    parts = np.fft.irfft(spectra, size) * window
    out = np.zeros((len(spectra), size + hop * (spectra.shape[1] - 1)))
    for at in range(spectra.shape[1]):
        out[:, at * hop : at * hop + size] += parts[:, at]
    return out[:, size : size + length]


def notes(slow: np.ndarray, within_db: float = 40.0) -> np.ndarray:
    parts = np.lib.stride_tricks.sliding_window_view(
        np.pad(slow.mean(0), NOTE_WINDOW // 2), NOTE_WINDOW
    )[::NOTE_HOP]
    parts = parts - parts.mean(1, keepdims=True)
    size = 2 * NOTE_WINDOW
    alike = np.fft.irfft(
        np.abs(np.fft.rfft(parts * np.hanning(NOTE_WINDOW), size)) ** 2, size
    )
    taper = np.fft.irfft(np.abs(np.fft.rfft(np.hanning(NOTE_WINDOW), size)) ** 2, size)
    first, last = (int(SLOWED / NOTES[1]), int(SLOWED / NOTES[0]))
    alike = (
        alike[:, first : last + 1]
        / np.maximum(taper[first : last + 1] / taper[0], 0.001)
        / np.maximum(alike[:, :1], TINY)
    )
    best = alike.max(1)
    lag = (alike > 0.9 * best[:, None]).argmax(1)
    best, lag = (np.where(lag > 0, best, 0), lag + first)
    loud = told((parts**2).mean(1))
    return np.where(
        (best > SURE) & (loud > loud.max() - within_db), SLOWED / lag, np.nan
    )


def by_moments(found: np.ndarray, count: int) -> np.ndarray:
    middles = (np.arange(count) + 0.5) * MOMENT / RATE
    return found[
        np.minimum(np.rint(middles * SLOWED / NOTE_HOP).astype(int), len(found) - 1)
    ]


def sung_over(
    found: np.ndarray, whole: np.ndarray, places: list[tuple[int, int]]
) -> np.ndarray:
    if not places:
        return found
    floors = np.array([np.median(whole[start:end]) for start, end in places])
    level = whole - floors[nearest(places, len(whole))]
    at = np.arange(len(found)) * NOTE_HOP / SLOWED
    return np.where(
        level[np.minimum((at * RATE / MOMENT).astype(int), len(level) - 1)]
        > SUNG_OVER_DB,
        found,
        np.nan,
    )


def rumble(
    slow: np.ndarray, places: list[tuple[int, int]], of: np.ndarray, sung: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    if not places:
        return (np.zeros_like(of), np.zeros(0))
    window = np.sqrt(np.hanning(LOW_SIZE + 1)[:-1])
    spectra, given = (frames(slow, window, LOW_HOP), frames(of, window, LOW_HOP))
    top = LOW_TOP * LOW_SIZE // SLOWED
    middles = (np.arange(spectra.shape[1]) * LOW_HOP - LOW_SIZE / 2) / SLOWED
    power = (np.abs(spectra[..., :top]) ** 2).mean(0)
    moment = MOMENT / RATE
    floors = []
    for start, end in places:
        inside = (middles > start * moment - 0.05) & (middles < end * moment + 0.05)
        near = (
            power[inside].mean(0)
            if inside.any()
            else power[np.abs(middles - (start + end) / 2 * moment).argmin()]
        )
        floors.append(np.convolve(near, np.ones(5) / 5, "same"))
    floors = 10 ** (of_the_song(told(np.stack(floors)), places, LOUDER_DB) / 10)
    count = int(slow.shape[1] / SLOWED / moment) + 1
    chosen = nearest(places, count)[np.clip(middles / moment, 0, count - 1).astype(int)]
    at = np.arange(len(sung)) * NOTE_HOP / SLOWED
    known = ~np.isnan(sung)
    lowest = np.array(
        [
            (
                np.percentile(sung[near], 5)
                if (near := (known & (np.abs(at - middle) < PASSAGE))).sum()
                >= NOTES_NEAR
                else 0.0
            )
            for middle in middles
        ]
    )
    below = np.arange(top) * SLOWED / LOW_SIZE < UNDER_NOTE * lowest[:, None]
    calm = (
        told((power * below).sum(1))
        < told((floors[chosen] * below).sum(1)) + LOW_OVER_DB
    )
    calm = np.lib.stride_tricks.sliding_window_view(
        np.pad(calm, LOW_BESIDE, constant_values=True), 2 * LOW_BESIDE + 1
    ).all(1)
    kept = np.zeros_like(given)
    kept[..., :top] = given[..., :top] * (below & calm[:, None])
    return (
        joined(kept, window, LOW_HOP, slow.shape[1]) * 2 * LOW_HOP / LOW_SIZE,
        lowest,
    )


def noise_of(wave: np.ndarray, of: np.ndarray | None = None) -> tuple[np.ndarray, dict]:
    given = wave if of is None else of
    bands = by_bands(wave)
    held, places = pauses(bands)
    slow = slowed(wave)
    sung = sung_over(notes(slow), told(bands.sum(1)), places)
    low, lowest = rumble(slow, places, slowed(given), sung)
    held = without_sung_notes(held, wave)
    open_ = gate(held, wave.shape[1], ~np.isnan(by_moments(sung, len(held))))
    noise = open_ * given + (1 - open_) * quickened(low, wave.shape[1])
    return (
        noise.astype(np.float32),
        {
            "pause_seconds": round(float(held.sum()) * MOMENT / RATE, 1),
            "gated": round(float(open_.mean()) * wave.shape[1] / RATE, 1),
            "lowest_note": (
                round(float(np.median(lowest[lowest > 0])))
                if (lowest > 0).any()
                else None
            ),
        },
    )


def measured(
    name: str, stem: str, wave: np.ndarray, noise: np.ndarray, told_of: dict
) -> dict:
    left = wave - noise
    before, after = (told(by_bands(one).sum(1)) for one in (wave, left))
    held = pauses(by_bands(wave))[0]
    loud = (
        10 * np.log10((10 ** (before[before > before.max() - 30] / 10)).mean())
        if before.max() > -100
        else 0.0
    )
    floor, kept = (
        (
            float(10 * np.log10((10 ** (one[held] / 10)).mean() + TINY) - loud)
            if held.any()
            else None
        )
        for one in (before, after)
    )
    sung = ~held
    changed = (
        float(
            told(
                (noise**2)
                .mean(0)[: len(held) * MOMENT]
                .reshape(-1, MOMENT)
                .mean(1)[sung]
                .mean()
            )
            - told(
                (wave**2)
                .mean(0)[: len(held) * MOMENT]
                .reshape(-1, MOMENT)
                .mean(1)[sung]
                .mean()
            )
        )
        if sung.any()
        else None
    )
    return {
        "song": name,
        "stem": stem,
        "floor_db": floor and round(floor, 1),
        "left_db": kept and round(kept, 1),
        "taken_under_voice_db": changed and round(changed, 1),
        **told_of,
    }


def moments(wave: np.ndarray) -> np.ndarray:
    count = wave.shape[1] // MOMENT
    return told(
        (wave[:, : count * MOMENT].reshape(len(wave), count, MOMENT) ** 2).mean((0, 2))
    )


def loudness(level: np.ndarray) -> float:
    return float(10 * np.log10((10 ** (level[level > level.max() - 30] / 10)).mean()))


def recorded_noise(wave: np.ndarray, length: int, seed: int) -> np.ndarray:
    held = pauses(by_bands(wave))[0]
    start, end = max(spans(held), key=lambda place: place[1] - place[0])
    part = wave[:, start * MOMENT : end * MOMENT].mean(0)
    size = min(len(part), 2 * RATE) // 2 * 2
    pieces = [part[at : at + size] for at in range(0, len(part) - size + 1, size // 2)]
    shape = np.sqrt(
        np.mean(
            [np.abs(np.fft.rfft(piece * np.hanning(size))) ** 2 for piece in pieces], 0
        )
    )
    freqs = np.fft.rfftfreq(length, 1 / RATE)
    white = np.fft.rfft(np.random.default_rng(seed).standard_normal(length))
    noise = np.fft.irfft(
        white * np.interp(freqs, np.fft.rfftfreq(size, 1 / RATE), shape), length
    )
    return (noise / np.sqrt((noise**2).mean())).astype(np.float32)


def held_notes(
    clean: np.ndarray, most: int = 6, under_db: float = 200.0
) -> list[np.ndarray]:
    level = moments(clean)
    sung = by_moments(notes(slowed(clean)), len(level))
    size, found, at, least = (SPAN * 2, [], 0, loudness(level) - under_db)
    while at + size < min(len(level), len(sung)) and len(found) < most:
        near, loud = (sung[at : at + size], level[at : at + size])
        middle = np.nanmedian(near) if (~np.isnan(near)).mean() > 0.9 else 0.0
        if (
            middle
            and np.nanmax(np.abs(near / middle - 1)) < 0.06
            and (loud.std() < 3)
            and (loud.mean() > least)
        ):
            piece = clean[:, at * MOMENT : (at + size) * MOMENT].copy()
            fade = np.minimum(
                1,
                np.minimum(np.arange(piece.shape[1]), np.arange(piece.shape[1])[::-1])
                / (RATE // 20),
            )
            found.append(piece * fade / np.sqrt((piece**2).mean()))
            at += 4 * size
        else:
            at += 5
    return found


def with_soft_notes(
    clean: np.ndarray, pieces: list[np.ndarray], quiet_db: float = 60.0
) -> tuple[np.ndarray, np.ndarray]:
    level = moments(clean)
    loud, laid, where = (loudness(level), clean.copy(), np.zeros(len(level), bool))
    size = SPAN * 2
    free = [
        (start, end)
        for start, end in spans(level < loud - quiet_db)
        if end - start >= 2 * size
    ]
    for piece, (start, end) in zip(
        pieces, free[:: max(1, len(free) // max(1, len(pieces)))], strict=False
    ):
        at = (start + end - size) // 2
        laid[:, at * MOMENT : (at + size) * MOMENT] += piece * 10 ** (
            (loud + SOFT_DB) / 20
        )
        where[at : at + size] = True
    return (laid, where)


def soft_trial(clean: np.ndarray, noise: np.ndarray, under: float) -> dict:
    laid, where = with_soft_notes(clean, held_notes(clean))
    level = moments(laid)
    added = np.broadcast_to(
        noise * 10 ** ((loudness(level) - under) / 20), clean.shape
    ).astype(np.float32)
    change = np.abs(moments(laid - noise_of(laid + added, laid)[0]) - level)
    inside = where & (level > loudness(level) + SOFT_DB - 10)
    return {
        "under": under,
        "soft_s": round(float(inside.sum()) * MOMENT / RATE, 1),
        "soft_changed_1db": (
            round(100 * float((change[inside] > 1).mean()), 1) if inside.any() else None
        ),
    }


def airy_part(wave: np.ndarray) -> np.ndarray:
    count = wave.shape[1] // MOMENT
    power = (
        np.abs(
            np.fft.rfft(
                wave[:, : count * MOMENT].reshape(len(wave), count, MOMENT)
                * np.hanning(MOMENT),
                axis=2,
            )
        )
        ** 2
    )
    return told(
        power[..., np.fft.rfftfreq(MOMENT, 1 / RATE) >= AIR_HERTZ].sum(2).mean(0)
        / MOMENT**2
        * 4
    )


def breaths_of(
    clean: np.ndarray, draw: np.random.Generator, most: int = 4
) -> list[np.ndarray]:
    level, air = (moments(clean), airy_part(clean))
    loud, sung = (
        loudness(level),
        ~np.isnan(by_moments(notes(slowed(clean)), len(level))),
    )
    airy = longer(
        (air > level + 10 * np.log10(AIR_SHARE))
        & (level < loud - 12)
        & (level > loud - 45)
        & ~sung,
        int(BREATH_S * RATE / MOMENT),
    )
    found = []
    for start, end in spans(airy)[:: max(1, len(spans(airy)) // most)][:most]:
        piece = clean[:, start * MOMENT : end * MOMENT].mean(0)
        found.append(piece)
        size = min(len(piece), RATE // 12) // 2 * 2
        even = piece / np.sqrt(
            np.convolve(piece**2, np.ones(RATE // 25) / (RATE // 25), "same")
            + 0.001 * (piece**2).mean()
        )
        for seconds in EVEN_S:
            made = np.zeros(int(seconds * RATE) + size)
            for at in range(0, int(seconds * RATE), size // 2):
                begin = int(draw.integers(len(even) - size + 1))
                made[at : at + size] += even[begin : begin + size] * np.sqrt(
                    np.hanning(size)
                )
            found.append(made[size // 2 : size // 2 + int(seconds * RATE)])
    edge = RATE // 50
    return [
        piece
        * np.minimum(
            1, np.minimum(np.arange(len(piece)), np.arange(len(piece))[::-1]) / edge
        )
        / np.sqrt((piece**2).mean())
        for piece in found
    ]


def breath_trial(
    clean: np.ndarray, noise: np.ndarray, under: float | None, below: float, seed: int
) -> dict:
    level = moments(clean)
    loud, draw, laid, wheres = (
        loudness(level),
        np.random.default_rng(seed),
        np.zeros_like(clean),
        [],
    )
    free = [(start, end) for start, end in spans(level < loud - 60)]
    for piece in breaths_of(clean, np.random.default_rng(0)):
        size = len(piece) // MOMENT + 1
        roomy = [place for place in free if place[1] - place[0] >= size + SPAN]
        if not roomy:
            continue
        start, end = roomy[int(draw.integers(len(roomy)))]
        at = start + int(draw.integers(SPAN // 2, end - start - size - SPAN // 2 + 1))
        laid[:, at * MOMENT : at * MOMENT + len(piece)] += piece * 10 ** (
            (loud - below) / 20
        )
        wheres.append((at, at + size))
        free = [
            part
            for place in free
            for part in (
                [place]
                if place != (start, end)
                else [(start, at - 2), (at + size + 2, end)]
            )
            if part[1] > part[0]
        ]
    added = (
        np.zeros_like(clean)
        if under is None
        else np.broadcast_to(noise * 10 ** ((loud - under) / 20), clean.shape).astype(
            np.float32
        )
    )
    lost = noise_of((clean + laid + added).astype(np.float32), laid.astype(np.float32))[
        0
    ]
    before, after, beside = (airy_part(laid), airy_part(laid - lost), airy_part(added))
    heard = (before > beside + OVER_NOISE_DB) & (before > loud - below - 20)
    whole = [
        float(
            told(np.square(laid[:, a * MOMENT : b * MOMENT]).mean())
            - told(np.square((laid - lost)[:, a * MOMENT : b * MOMENT]).mean())
        )
        for a, b in wheres
        if heard[a:b].mean() > 0.5
    ]
    return {
        "under": under,
        "breaths_below": below,
        "breaths": len(whole),
        "breath_s": round(float(heard.sum()) * MOMENT / RATE, 1),
        "breath_changed_1db": (
            round(100 * float((np.abs(after - before)[heard] > 1).mean()), 1)
            if heard.any()
            else None
        ),
        "most_lost_db": round(max(whole), 1) if whole else None,
    }


def trial(clean: np.ndarray, noise: np.ndarray, under: float) -> dict:
    level = moments(clean)
    loud = loudness(level)
    added = np.broadcast_to(noise * 10 ** ((loud - under) / 20), clean.shape).astype(
        np.float32
    )
    mix = clean + added
    lost = noise_of(mix, clean)[0]
    left = added - noise_of(mix, added)[0]
    kept = moments(clean - lost)
    change = np.abs(kept - level)
    bands = by_bands(clean)
    silent = level < loud - under - 10
    sound = level > loud - under + 6
    airy = sound & (told(bands[:, 6:].sum(1)) > told(bands[:, :6].sum(1)))
    burst = (
        sound
        & (told(bands[:, :2].sum(1)) > told(bands[:, 2:].sum(1)) + 3)
        & (told(bands[:, :2].sum(1)) > loud - under + 10)
    )

    def share(which, over):
        return (
            round(100 * float((change[which] > over).mean()), 1)
            if which.sum() >= 5
            else None
        )

    return {
        "under": under,
        "noise_less_db": (
            round(
                float(
                    told((added**2).mean())
                    - 10 * np.log10((10 ** (moments(left)[silent] / 10)).mean() + TINY)
                ),
                1,
            )
            if silent.sum() >= 5
            else None
        ),
        "silent_s": round(float(silent.sum()) * MOMENT / RATE, 1),
        "voice_lost_db": round(
            float(told((lost**2).mean()) - told((clean**2).mean())), 1
        ),
        "sound_changed_1db": share(sound, 1),
        "airy_s": round(float(airy.sum()) * MOMENT / RATE, 1),
        "airy_changed_1db": share(airy, 1),
        "burst_s": round(float(burst.sum()) * MOMENT / RATE, 1),
        "burst_changed_1db": share(burst, 1),
    }


def main(argv: list[str] | None = None) -> None:  # noqa: C901, PLR0912, PLR0915
    parser = argparse.ArgumentParser(
        description=(
            "What of a voice stem is steady noise of the "
            "recording: in the pauses everything that stands "
            "still at the level of the song's own floor, and "
            "under the voice only what lies far below its lowest "
            "note and is as quiet as in the pauses. The rest of a "
            "pause, a breath, a whisper, a tail, stays in the "
            "voice. Measures and tells, and with --write keeps "
            "the noise of every stem that has any."
        )
    )
    parser.add_argument("--only", type=lambda told: told.split(","))
    parser.add_argument("--out", type=Path)
    parser.add_argument(
        "--write",
        type=Path,
        help=f"folder under the data for the noise of the stems whose "
        f"pauses hold more than {WORTH_DB:.0f} dB; what is left in the voice is the stem less this file, to the bit",  # noqa: E501
    )
    parser.add_argument(
        "--pin", type=Path, help="where the list of these files goes, with their hashes"
    )
    parser.add_argument(
        "--noise",
        type=lambda told: told.split(","),
        help=(
            "lay the noise of these leads under the clean voices "
            "of --stems, 30 and 40 dB under the voice, and tell "
            "what is taken"
        ),
    )
    parser.add_argument(
        "--stems",
        type=lambda told: [one.split(":") for one in told.split(",")],
        help="song:stem, or file:path under the folder of the data",
    )
    args = parser.parse_args(argv)
    run_idle()
    every = {
        song["song"]: song for song in json.loads(SONGS.read_text(encoding="utf-8"))
    }

    def stem_of(name: str, stem: str) -> np.ndarray:
        return (
            as_stored(
                read_pinned(DATA, every[name]["stems"][stem])[0],
                every[name].get("gain_db", 0.0),
            )
            .numpy()
            .astype(np.float32)
            / 32767
        )

    def read_file_of(path: str) -> np.ndarray:
        audio, rate = sf.read(DATA / path, dtype="float32", always_2d=True)
        if rate != RATE:
            raise SystemExit(f"{path}: {rate} Hz")
        return np.repeat(audio, 2, 1)[:, :2] if audio.shape[1] == 1 else audio

    if args.noise:
        rows = []
        for name, stem in args.stems:
            clean = (
                as_stored(read_file_of(stem)).numpy().astype(np.float32) / 32767
                if name == "file"
                else stem_of(name, stem)
            )
            for seed, source in enumerate(args.noise):
                noise = recorded_noise(
                    stem_of(source, "dry_lead"), clean.shape[1], seed
                )
                for under in (30.0, 40.0):
                    rows.append(
                        {
                            "song": name,
                            "stem": stem,
                            "noise": source,
                            **trial(clean, noise, under),
                        }
                    )
                    say(rows[-1], flush=True)
                for under in (45.0, 55.0):
                    rows.append(
                        {
                            "song": name,
                            "stem": stem,
                            "noise": source,
                            **soft_trial(clean, noise, under),
                        }
                    )
                    say(rows[-1], flush=True)
                for under in (45.0, 60.0, *([None] if not seed else [])):
                    for below in (30.0, 40.0):
                        rows.append(
                            {
                                "song": name,
                                "stem": stem,
                                "noise": source if under else "none",
                                **breath_trial(clean, noise, under, below, seed),
                            }
                        )
                        say(rows[-1], flush=True)
        if args.out:
            args.out.write_text(
                json.dumps(rows, indent=1) + "\n", encoding="utf-8", newline="\n"
            )
        return
    songs = [
        song
        for song in json.loads(SONGS.read_text(encoding="utf-8"))
        if not args.only or song["song"] in args.only
    ]
    jobs = [
        (song["song"], stem, song["stems"][stem], song.get("gain_db", 0.0))
        for song in songs
        for stem in VOICES
        if stem in song["stems"]
    ]

    def look(job: tuple) -> dict:
        name, stem, pinned, gain = job
        wave = (
            as_stored(read_pinned(DATA, pinned)[0], gain).numpy().astype(np.float32)
            / 32767
        )
        noise, told_of = noise_of(wave)
        stored = as_stored(noise.T).numpy()
        row = measured(name, stem, wave, stored.astype(np.float32) / 32767, told_of)
        if args.write and row["floor_db"] is not None and (row["floor_db"] > WORTH_DB):
            path = args.write / f"{name}-{stem}.flac"
            sf.write(path, stored.T, RATE, subtype="PCM_16")
            row["file"], row["sha256"] = (
                path.relative_to(DATA).as_posix(),
                hashlib.sha256(path.read_bytes()).hexdigest(),
            )
        return row

    if args.write:
        args.write.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(2) as pool:
        rows = []
        for row in pool.map(look, jobs):
            rows.append(row)
            say(row, flush=True)
    if args.out:
        args.out.write_text(
            json.dumps(rows, indent=1) + "\n", encoding="utf-8", newline="\n"
        )
    if args.pin:
        pinned = {}
        for row in rows:
            if "file" in row:
                pinned.setdefault(row["song"], {})[row["stem"]] = {
                    "file": row["file"],
                    "sha256": row["sha256"],
                }
        args.pin.write_text(
            json.dumps(pinned, indent=1) + "\n", encoding="utf-8", newline="\n"
        )


if __name__ == "__main__":
    main()
