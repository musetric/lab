from __future__ import annotations

import numpy as np

RATE, WINDOW, HOP = (11025, 700, 441)
LOWEST, HIGHEST = (60, 1200)
AT_ONCE = 2000
QUIET = 0.03
ONE_PITCH, SUNG = (0.15, 0.2)
CLIMB, JUMP = (15, 200)
SAME_TONE = 150
SHORTEST_TONE = 4


def yin(wave: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    lags = RATE // LOWEST
    frames = max(0, (len(wave) - WINDOW - lags) // HOP)
    pitch, unclear, level = (np.zeros(frames), np.ones(frames), np.zeros(frames))
    size = 1 << int(np.ceil(np.log2(2 * WINDOW + lags)))
    energy, lag = (np.concatenate([[0], np.cumsum(wave**2)]), np.arange(lags))
    first = RATE // HIGHEST
    for start in range(0, frames, AT_ONCE):
        at = np.arange(start, min(frames, start + AT_ONCE)) * HOP
        short, long = (
            np.stack([wave[i : i + length] for i in at])
            for length in (WINDOW, WINDOW + lags)
        )
        alike = np.fft.irfft(
            np.conj(np.fft.rfft(short, size)) * np.fft.rfft(long, size), size
        )[:, :lags]
        own = (energy[at + WINDOW] - energy[at])[:, None]
        moved = energy[at[:, None] + lag + WINDOW] - energy[at[:, None] + lag]
        apart = np.maximum(own + moved - 2 * alike, 0)
        relative = np.ones_like(apart)
        relative[:, 1:] = (
            apart[:, 1:] * lag[1:] / np.maximum(np.cumsum(apart, 1)[:, 1:], 1e-12)
        )
        relative = relative[:, first:]
        clear = relative < ONE_PITCH
        best = np.where(clear.any(1), clear.argmax(1), relative.argmin(1))
        for row, lowest in enumerate(best):
            while (
                lowest + 1 < relative.shape[1]
                and relative[row, lowest + 1] < relative[row, lowest]
            ):
                lowest += 1  # noqa: PLW2901
            pitch[start + row], unclear[start + row] = (
                RATE / (lowest + first),
                relative[row, lowest],
            )
        level[start : start + len(at)] = np.sqrt(own[:, 0] / WINDOW)
    return (pitch, unclear, level)


def held_tones(cents: np.ndarray, clear: np.ndarray) -> list[np.ndarray]:
    tones, start = ([], None)
    for at in range(len(cents) + 1):
        sounds = at < len(cents) and clear[at]
        if start is not None and (
            not (sounds and abs(cents[at] - cents[at - 1]) < SAME_TONE)
        ):
            if at - start >= SHORTEST_TONE:
                tones.append(cents[start:at])
            start = None
        if start is None and sounds:
            start = at
    return tones


def sound_of(wave: np.ndarray) -> dict:
    pitch, unclear, level = yin(wave)
    if not len(pitch) or level.max() <= 0:
        return {"line": 0.0, "glide": 0.0, "sung": 0.0, "height": 0}
    sounds = level > QUIET * level.max()
    clear = sounds & (unclear < ONE_PITCH)
    voiced = sounds & (unclear < SUNG)
    tones = held_tones(1200 * np.log2(np.maximum(pitch, 1) / 55), clear)
    steps = [np.abs(tone[2:] - tone[:-2]) for tone in tones]
    moving = sum(int(((step > CLIMB) & (step < JUMP)).sum()) for step in steps)
    return {
        "line": round(float(clear.sum() / sounds.sum()), 3),
        "glide": round(moving / max(sum(map(len, tones)), 1), 3),
        "sung": round(float(voiced.sum() / sounds.sum()), 3),
        "height": round(float(np.median(pitch[voiced]))) if voiced.any() else 0,
    }
