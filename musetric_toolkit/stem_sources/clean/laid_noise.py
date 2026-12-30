# ruff: noqa: PLR0913
from __future__ import annotations

import numpy as np

import musetric_toolkit.denoise_audio.noise_floor as nf

SIZE, HOP = (4096, 1024)
RANGES_HZ = (
    (60, 150),
    (150, 400),
    (400, 800),
    (800, 2000),
    (2000, 5000),
    (5000, 12000),
)
PIECES_S, FADE_SHARE, STEP_S, REST_LEAST, PLAYING_MOST = (
    (0.5, 0.25, 0.12),
    0.1,
    0.02,
    0.9,
    0.05,
)


def places_at_rest(
    length: int, rest: np.ndarray, hop: int, rate: int
) -> tuple[int, np.ndarray]:
    calm = (
        np.interp(np.arange(0, length, 64), np.arange(len(rest)) * hop, rest)
        > REST_LEAST
    )
    summed = np.r_[0, np.cumsum(calm)]
    for seconds in PIECES_S:
        piece = round(seconds * rate)
        starts = np.arange(0, length - piece, round(STEP_S * rate))
        starts = starts[
            summed[(starts + piece) // 64] - summed[starts // 64]
            == (starts + piece) // 64 - starts // 64
        ]
        if len(starts):
            return (piece, starts)
    raise ValueError("the recording rests nowhere long enough")


def noise_of_the_rests(
    audio: np.ndarray, rest: np.ndarray, hop: int, rate: int, seed: int = 0
) -> np.ndarray:
    piece, starts = places_at_rest(len(audio), rest, hop, rate)
    faded, shape, rng = (
        round(FADE_SHARE * piece),
        np.ones(piece),
        np.random.default_rng(seed),
    )
    shape[:faded] = np.sin(np.linspace(0, np.pi / 2, faded))
    shape[-faded:] = shape[:faded][::-1]
    out = np.zeros((len(audio) + piece, audio.shape[1]))
    for at in range(0, len(audio), piece - faded):
        start = rng.choice(starts)
        out[at : at + piece] += audio[start : start + piece] * shape[:, None]
    return out[: len(audio)]


def spectra(wave: np.ndarray, rows: np.ndarray) -> np.ndarray:
    return np.stack(
        [
            np.fft.rfft(wave[at : at + SIZE] * np.hanning(SIZE + 1)[:-1, None], axis=0)
            for at in rows
        ]
    )


def told(
    clean: np.ndarray,
    laid: np.ndarray,
    taken: np.ndarray,
    rest: np.ndarray,
    hop: int,
    rate: int,
) -> list[dict]:
    rows = np.arange(0, len(clean) - SIZE, HOP)
    near = np.stack(
        [
            np.interp(rows + part * SIZE, np.arange(len(rest)) * hop, rest)
            for part in (0, 0.25, 0.5, 0.75, 1)
        ],
        1,
    ).max(1)
    rows, hertz, out = (rows[near < PLAYING_MOST], np.fft.rfftfreq(SIZE, 1 / rate), [])
    if not len(rows):
        raise ValueError("nobody plays here")
    sound, noise, cut = (spectra(wave, rows) for wave in (clean, laid, taken))

    def energy(values):
        return float(np.square(np.abs(values)).sum()) + nf.TINY

    for low, high in RANGES_HZ:
        inside = (hertz >= low) & (hertz < high)
        played, there, found = (sound[:, inside], noise[:, inside], cut[:, inside])
        both = float(np.real((there * found.conj()).sum()))
        out.append(
            {
                "from_hz": low,
                "to_hz": high,
                "playing_over_noise_db": round(
                    10 * np.log10(energy(played) / energy(there)), 1
                ),
                "level_db": round(10 * np.log10(energy(found) / energy(there)), 1),
                "like": round(both / np.sqrt(energy(there) * energy(found)), 2),
                "left_wrong_db": round(
                    10 * np.log10(energy(there - found) / energy(there)), 1
                ),
            }
        )
    return out
