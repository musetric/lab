from __future__ import annotations

import numpy as np

from musetric_toolkit.stem_training import pitch
from musetric_toolkit.stem_training.song_unet import RATE

AUDIO_AXES = 2
AT_PEAK, HELD_SAMPLES = (0.998, 3)


def held_at_the_peak(audio: np.ndarray) -> int:
    if audio.ndim != AUDIO_AXES or not audio.size or not np.isfinite(audio).all():
        raise ValueError("Expected finite audio in samples by channels")
    held = 0
    for channel in np.abs(audio).T:
        at_top = (
            np.concatenate(
                ([0], (channel >= AT_PEAK * channel.max()).astype(np.int8), [0])
            )
            if channel.max()
            else np.zeros(2, np.int8)
        )
        turns = np.flatnonzero(np.diff(at_top))
        held = max(held, int((turns[1::2] - turns[::2] >= HELD_SAMPLES).sum()))
    return held


def sung_heights(mono: np.ndarray) -> dict:
    if mono.ndim != 1 or not np.isfinite(mono).all():
        raise ValueError("Expected a finite mono signal")
    stride = RATE // pitch.RATE
    whole = len(mono) // stride * stride
    hertz, unclear, level = pitch.yin(
        np.ascontiguousarray(mono[:whole].reshape(-1, stride).mean(1))
    )
    clear = (level > pitch.QUIET * max(level.max(initial=0), 1e-09)) & (
        unclear < pitch.ONE_PITCH
    )
    held = pitch.held_tones(1200 * np.log2(np.maximum(hertz, 1) / 55), clear)
    tones = np.concatenate(held) if held else np.zeros(0)
    lowest, middle, highest = (
        (55 * 2 ** (np.percentile(tones, (5, 50, 95)) / 1200))
        .round()
        .astype(int)
        .tolist()
        if len(tones)
        else (0, 0, 0)
    )
    return {
        "held_s": round(len(tones) * pitch.HOP / pitch.RATE, 1),
        "lowest": lowest,
        "middle": middle,
        "highest": highest,
    }
