import numpy as np

FULL_24, WINDOW, SOFT_EDGE_S = 2**23, 1024, 0.015
BY_HAND = ("borders_s", "rests_s", "lines_alone_s", "named_hz")


def in_range(wave: np.ndarray, rate: int, low: float, high: float) -> np.ndarray:
    hop, shape = WINDOW // 4, np.hanning(WINDOW + 1)[:-1, None]
    hertz, padded = np.fft.rfftfreq(WINDOW, 1 / rate), np.pad(
        wave, ((WINDOW, WINDOW + hop), (0, 0))
    )
    keep, out = ((hertz >= low) & (hertz <= high)).astype(float)[
        :, None
    ], np.zeros_like(padded)
    for first in range(0, len(padded) - WINDOW + 1, hop):
        out[first : first + WINDOW] += np.fft.irfft(
            np.fft.rfft(padded[first : first + WINDOW] * shape, axis=0) * keep,
            WINDOW,
            axis=0,
        )
    return out[WINDOW : WINDOW + len(wave)] / 2


def given_to_the_noise(
    noise: np.ndarray, audio: np.ndarray, rate: int, places: list[list[float]]
) -> np.ndarray:
    noise = noise.copy()
    for begins, ends, *hertz in places:
        first, last = max(0, round((begins - SOFT_EDGE_S) * rate)), min(
            len(noise), round((ends + SOFT_EDGE_S) * rate)
        )
        at, edge = np.arange(first, last) / rate, np.ones(last - first)
        edge = np.minimum(edge, (at - begins) / SOFT_EDGE_S + 1) if first else edge
        edge = (
            np.minimum(edge, (ends - at) / SOFT_EDGE_S + 1)
            if last < len(noise)
            else edge
        )
        voice = (audio - noise)[first:last] * edge.clip(0, 1)[:, None]
        noise[first:last] += in_range(voice, rate, *hertz) if hertz else voice
    return np.round(noise * FULL_24) / FULL_24
