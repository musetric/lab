from __future__ import annotations

import torch
from torch.nn import functional

from musetric_toolkit.stem_training.song_unet import RATE

FFT, HOP, MOMENT = (1024, 441, 8)

WINDOW, STEP, SIDE = (300, 100, 100)

VOICE_HZ, SOUNDS_DB, SINGS_DB = ((100, 4000), -20.0, -10.0)

BANDS_HZ = ((1000, 4000), (4000, 9000), (9000, 15000))

WINDOWS, ONE_SPREAD_DB, BOTH_SPREAD_DB, FAINTEST_DB = (10, 2.5, 5.0, -68.0)

AUDIO_AXES = 2


@torch.no_grad()
def gaps(wave: torch.Tensor) -> dict | None:
    if wave.ndim != AUDIO_AXES or wave.shape[0] < 1:
        raise ValueError("Expected channels by samples")
    if wave.shape[1] < (WINDOW - 1) * HOP:
        return None
    power = (
        torch.stft(
            wave,
            FFT,
            HOP,
            window=torch.hann_window(FFT, device=wave.device),
            return_complex=True,
        )
        .abs()
        .square()
        .mean(0)
    )
    hertz = torch.fft.rfftfreq(FFT, 1 / RATE, device=wave.device)
    voice = power[(hertz >= VOICE_HZ[0]) & (hertz < VOICE_HZ[1])].sum(0)
    loud = voice[voice >= voice.max() * 10 ** (SOUNDS_DB / 10)].mean()
    if voice.max() == 0 or len(voice) < WINDOW:
        return None
    level = (10 * torch.log10(voice / loud + 1e-14)).unfold(0, WINDOW, STEP)
    between = (level[:, :SIDE].amax(1) > SINGS_DB) & (
        level[:, -SIDE:].amax(1) > SINGS_DB
    )
    if between.sum() < WINDOWS:
        return None
    told = []
    for low, high in BANDS_HZ:
        band = power[(hertz >= low) & (hertz < high)].sum(0) / loud
        moments = 10 * torch.log10(
            functional.avg_pool1d(band[None, None], MOMENT, 1)[0, 0] + 1e-14
        )
        lowest = moments.unfold(0, WINDOW - MOMENT + 1, STEP)[between].amin(1)
        first, middle, last = (
            float(lowest.quantile(part)) for part in (0.25, 0.5, 0.75)
        )
        told.append(
            {
                "hz": [low, high],
                "db": round(middle, 1),
                "spread_db": round(last - first, 1),
            }
        )
    return {"windows": int(between.sum()), "bands": told}


def stands(row: dict) -> bool:
    spreads = [band["spread_db"] for band in row["bands"][1:]]
    return (
        min(spreads) <= ONE_SPREAD_DB
        and max(spreads) <= BOTH_SPREAD_DB
        and (row["bands"][1]["db"] >= FAINTEST_DB)
    )
