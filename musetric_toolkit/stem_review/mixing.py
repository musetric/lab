import hashlib
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

FULL_SCALE = 1 << 23
MAX_PEAK = 0.98


@dataclass(frozen=True)
class Segment:
    path: Path
    sha256: str
    first: int
    stop: int

    def read(self) -> tuple[np.ndarray, int]:
        with self.path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != self.sha256:
                raise ValueError("Source digest does not match the recipe")
            stream.seek(0)
            with sf.SoundFile(stream) as sound:
                if not 0 <= self.first < self.stop <= sound.frames:
                    raise ValueError("Segment outside the source")
                if sound.channels not in (1, 2):
                    raise ValueError("Only mono and stereo stems are supported")
                sound.seek(self.first)
                block = sound.read(
                    self.stop - self.first, dtype="float64", always_2d=True
                )
                if len(block) != self.stop - self.first or not np.isfinite(block).all():
                    raise ValueError("Incomplete or nonfinite segment")
                return block, sound.samplerate


@dataclass(frozen=True)
class StemMix:
    stem: np.ndarray
    noise: np.ndarray
    mixture: np.ndarray
    rate: int
    stem_gain: float
    noise_gain: float
    snr_db: float


def rms(samples: np.ndarray) -> float:
    level = math.sqrt(float(np.mean(np.square(samples, dtype=np.float64))))
    if not math.isfinite(level) or not level:
        raise ValueError("Cannot set a power ratio with silent or nonfinite samples")
    return level


def noise_at_rate(
    samples: np.ndarray, rate: int, frames: int, channels: int, target_rate: int
) -> np.ndarray:
    if rate != target_rate:
        factor = math.gcd(rate, target_rate)
        samples = resample_poly(samples, target_rate // factor, rate // factor, axis=0)
    if len(samples) < frames:
        raise ValueError("Noise segment too short for the selected stem")
    block = samples[:frames]
    if block.shape[1] == channels:
        return block
    if channels == 1:
        return block.mean(axis=1, keepdims=True)
    return np.broadcast_to(block, (frames, channels))


def mix_stem(stem: Segment, noise: Segment, snr_db: float) -> StemMix:
    if stem.sha256 == noise.sha256 or not math.isfinite(snr_db):
        raise ValueError("Use different recordings and a finite noise ratio")
    clean, rate = stem.read()
    sound, origin = noise.read()
    block = noise_at_rate(sound, origin, len(clean), clean.shape[1], rate)
    ratio = rms(clean) / rms(block) * 10 ** (-snr_db / 20)
    added = block * ratio
    peak = max(float(np.abs(x).max()) for x in (clean, added, clean + added))
    scale = min(1.0, MAX_PEAK / peak)
    target = np.rint(clean * (scale * FULL_SCALE)).astype(np.int32)
    layer = np.rint(added * (scale * FULL_SCALE)).astype(np.int32)
    measured = 20 * math.log10(rms(target) / rms(layer))
    return StemMix(target, layer, target + layer, rate, scale, ratio * scale, measured)
