# ruff: noqa: PLC0415, PLR0913
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from musetric_toolkit.stem_sources.output import emit

HOP, WINDOWS = (512, (2048, 4096, 8192))
PITCH_WINDOW, PITCHES, COMB = (8192, 65.0 * 2 ** (np.arange(0, 208) / 48), 6)
HARMONICS = (1, 2, 3, 4, 5, 6, 8, 10)
NEAR_PEAK_HZ, SURE_SHARE, UNDER_LOUD_DB, LEAST_FRAMES, STANDS_OUT_DB, OVER_CUT_DB = (
    32.0,
    0.45,
    28.0,
    10,
    10.0,
    15.0,
)
MOST_OVER_DB = 0.0
PICTURE_HZ, PICTURE_DB, PICTURE_ROWS = ((50.0, 16000.0), 80.0, 420)


def db(power: np.ndarray) -> np.ndarray:
    return 10 * np.log10(np.maximum(power, 1e-20))


def power_by(wave: np.ndarray, window: int) -> np.ndarray:
    wave = wave if wave.ndim > 1 else wave[:, None]
    shape, frames = (np.hanning(window + 1)[:-1], len(wave) // HOP + 1)
    power = np.zeros((frames, window // 2 + 1))
    for channel in np.pad(wave, ((window // 2, window // 2), (0, 0))).T:
        pieces = np.lib.stride_tricks.sliding_window_view(channel, window)[::HOP]
        for first in range(0, frames, 256):
            power[first : first + 256] += (
                np.abs(np.fft.rfft(pieces[first : min(first + 256, frames)] * shape))
                ** 2
            )
    return power / (window * np.square(shape).sum())


def pitch_of(recording: np.ndarray, rate: int) -> tuple[np.ndarray, np.ndarray]:
    level = db(power_by(recording, PITCH_WINDOW))

    def at(hertz):
        return np.minimum(
            np.round(hertz * PITCH_WINDOW / rate).astype(int), level.shape[1] - 1
        )

    comb = sum(
        (level[:, at(PITCHES * step)] - level[:, at(PITCHES * (step - 0.5))])
        / step**0.5
        for step in range(1, COMB + 1)
    )
    loud = db((10 ** (level[:, at(np.array(80.0)) : at(np.array(4000.0))] / 10)).sum(1))
    sure = comb.max(1)
    return (
        PITCHES[comb.argmax(1)],
        (sure > np.quantile(sure, SURE_SHARE)) & (loud > loud.max() - UNDER_LOUD_DB),
    )


def tones_over_the_noise(
    taken: np.ndarray,
    recording: np.ndarray,
    rate: int,
    windows: tuple[int, ...] = WINDOWS,
) -> dict:
    pitch, sung = pitch_of(recording, rate)
    moments = np.flatnonzero(sung)
    told: dict = {
        "sung_s": round(len(moments) * HOP / rate, 1),
        "pitch_hz": (
            round(float(np.median(pitch[moments])), 1) if len(moments) else None
        ),
        "over_db": {},
    }
    if len(moments) < LEAST_FRAMES:
        return told
    for window in windows:
        heard, cut, bin_hz = (
            power_by(recording, window),
            power_by(taken, window),
            rate / window,
        )
        near, found = (max(1, round(NEAR_PEAK_HZ / bin_hz)), {})
        for step in HARMONICS:
            middle = np.round(pitch[moments] * step / bin_hz).astype(int)
            fits = middle + round(pitch.max() / bin_hz) + near < heard.shape[1]
            frames, middle, half = (
                moments[fits],
                middle[fits],
                np.maximum(np.round(pitch[moments][fits] / 2 / bin_hz).astype(int), 2),
            )
            around = np.maximum(middle[:, None] + np.arange(-near, near + 1), 1)
            peak = around[
                np.arange(len(frames)), heard[frames[:, None], around].argmax(1)
            ]

            def beside(power, frames=frames, peak=peak, half=half):
                return np.mean(
                    [
                        power[frames, np.maximum(peak + side * half + more, 1)]
                        for side in (-1, 1)
                        for more in (-1, 0, 1)
                    ],
                    0,
                )

            clear = (db(heard[frames, peak]) - db(beside(heard)) > STANDS_OUT_DB) & (
                db(heard[frames, peak]) - db(beside(cut)) > OVER_CUT_DB
            )
            found[step] = (
                round(
                    float(
                        db(cut[frames, peak][clear].mean())
                        - db(beside(cut)[clear].mean())
                    ),
                    1,
                )
                if clear.sum() >= LEAST_FRAMES
                else None
            )
        told["over_db"][window] = found
    read = [
        value
        for found in told["over_db"].values()
        for value in found.values()
        if value is not None
    ]
    if read:
        told["worst_db"] = max(read)
        told["passes"] = told["worst_db"] <= MOST_OVER_DB
    return told


def picture(
    parts: list[tuple[str, np.ndarray, float]],
    rate: int,
    path: Path,
    seconds: tuple[float, float] | None = None,
    window: int = 8192,
    to_hz: float = PICTURE_HZ[1],
) -> None:
    from PIL import Image, ImageDraw

    rows, top = ([], None)
    lines = np.geomspace(PICTURE_HZ[0], to_hz, PICTURE_ROWS)[::-1]
    for name, wave, raised in parts:
        piece = (
            wave
            if seconds is None
            else wave[int(seconds[0] * rate) : int(seconds[1] * rate)]
        )
        level = db(power_by(piece, window))[
            :, np.round(lines * window / rate).astype(int)
        ].T
        top = level.max() - 3 if top is None else top
        shade = np.clip((level + raised - top + PICTURE_DB) / PICTURE_DB, 0, 1)
        colour = np.stack(
            [
                np.clip(shade * 2.2 - 0.5, 0, 1),
                np.clip(shade * 2 - 1, 0, 1),
                np.clip(shade * 1.6, 0, 1) * (1 - 0.5 * shade),
            ],
            2,
        )
        image = Image.fromarray((colour * 255).astype(np.uint8)).resize(
            (1500, PICTURE_ROWS), Image.BILINEAR
        )
        ImageDraw.Draw(image).text(
            (6, 4),
            f"{name}, {PICTURE_HZ[0]:.0f} to {to_hz:.0f} Hz"
            + (f", raised by {raised:.0f} dB" if raised else ""),
            fill="white",
        )
        rows.append(image)
    whole = Image.new("RGB", (1500, (PICTURE_ROWS + 8) * len(rows)))
    for index, image in enumerate(rows):
        whole.paste(image, (0, index * (PICTURE_ROWS + 8)))
    whole.save(path)


def main() -> None:
    import soundfile as sf

    parser = argparse.ArgumentParser(
        description=(
            "Say whether the voice's tone is heard in the noise "
            "that was cut out of a recording: at the harmonics of "
            "the voice, how far the cut noise stands over the cut "
            "noise halfway to the next one, in windows of 2048, "
            "4096 and 8192. Only moments count in which the tone "
            "stands 10 dB over its surroundings in the recording "
            "and 15 dB over the cut noise, for a random peak of the "
            "noise itself would else pass for a tone. A steady line "
            "of a tone grows by 3 dB with each doubling of the "
            "window, a noise does not. The bar is 0 dB."
        )
    )
    parser.add_argument("recording", type=Path)
    parser.add_argument("taken", type=Path)
    parser.add_argument(
        "--picture",
        type=Path,
        help=(
            "draw the recording, what is left and the noise as the "
            "page does: a logarithmic scale from 50 Hz, the noise "
            "raised to the loudness of what is left"
        ),
    )
    args = parser.parse_args()
    (recording, rate), (taken, same) = (
        sf.read(path, always_2d=True) for path in (args.recording, args.taken)
    )
    if same != rate or recording.shape != taken.shape:
        parser.error("the two files are not cut from one recording")
    emit(json.dumps(tones_over_the_noise(taken, recording, rate)))
    if args.picture:
        left = recording - taken
        picture(
            [
                ("as it was", recording, 0),
                ("cleaned", left, 0),
                (
                    "noise",
                    taken,
                    float(db(np.square(left).mean()) - db(np.square(taken).mean())),
                ),
            ],
            rate,
            args.picture,
        )


if __name__ == "__main__":
    main()
