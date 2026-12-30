# ruff: noqa: PLC0415
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import soundfile as sf

if TYPE_CHECKING:
    from pathlib import Path

RATE = 48000
ACTIVE_DB = -25
SAMPLE_TOLERANCE = 2


def loud_gain(samples: np.ndarray, rate: int) -> float:
    length = rate // 20
    full = samples.size // length
    if not full:
        return 1.0
    energy = np.square(samples[: full * length]).reshape(-1, length).mean(1)
    above = energy[energy > energy.max() / 100]
    if not above.size:
        return 1.0
    return float(10 ** (ACTIVE_DB / 20) / np.sqrt(above.mean()))


class ListeningReference:
    def __init__(self, checkpoint: Path, device: str, policy: str) -> None:
        import torch
        from inworld.voice_isolation.isolator import VoiceIsolator

        if device == "cuda":
            torch.cuda.set_per_process_memory_fraction(0.38)
        self.model = VoiceIsolator(str(checkpoint), device=device, policy=policy)

    def channel(self, wave: np.ndarray, rate: int) -> np.ndarray:
        import soxr
        import torch

        if not np.any(wave):
            return wave
        gain = loud_gain(wave, rate)
        samples = soxr.resample(wave * gain, rate, RATE, "VHQ")
        with torch.inference_mode():
            result = self.model.isolate(
                torch.from_numpy(samples.astype(np.float32)), RATE
            )
        audio = result.float().cpu().numpy().reshape(-1).astype(np.float64)
        back = soxr.resample(audio / gain, RATE, rate, "VHQ")
        if abs(back.size - wave.size) > SAMPLE_TOLERANCE or not np.isfinite(back).all():
            raise ValueError("invalid reference length or non-finite audio")
        return np.pad(back[: wave.size], (0, max(0, wave.size - back.size)))

    def compare(self, source: Path, output: Path) -> None:
        if output.resolve() == source.resolve() or output.exists():
            raise FileExistsError(output)
        audio, rate = sf.read(source, always_2d=True)
        channels = []
        for channel in audio.T:
            if channels and np.array_equal(channel, audio[:, 0]):
                channels.append(channels[0])
            else:
                channels.append(self.channel(channel, rate))
        temp = output.with_suffix(".part")
        sf.write(temp, np.stack(channels, 1), rate, format="WAV", subtype="FLOAT")
        temp.replace(output)
