from __future__ import annotations

import hashlib
import json
import math
import platform
from importlib.metadata import version
from typing import TYPE_CHECKING

import numpy as np
import soundfile as sf

from musetric_toolkit.denoise_audio.parameters import SCALE

if TYPE_CHECKING:
    from pathlib import Path


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def diagnostic(value: object) -> object:
    if isinstance(value, dict):
        return {k: diagnostic(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [diagnostic(item) for item in value]
    if isinstance(value, np.ndarray):
        return diagnostic(value.tolist())
    if isinstance(value, np.generic):
        return diagnostic(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def decoded(path: Path, rate: int | None = None) -> tuple[np.ndarray, int]:
    data, hz = sf.read(path, dtype="float64", always_2d=True)
    if rate is not None and hz != rate:
        raise ValueError(f"Expected {rate} Hz, got {hz} Hz")
    if data.shape[1] not in (1, 2) or not np.isfinite(data).all() or not len(data):
        raise ValueError("Expected finite mono or stereo audio")
    return data, hz


def pcm_hash(x: np.ndarray) -> str:
    pcm = np.rint(x * SCALE)
    if pcm.min() < -SCALE or pcm.max() >= SCALE:
        raise ValueError("Layer exceeds the PCM24 range")
    return hashlib.sha256((pcm.astype("<i4") << 8).tobytes()).hexdigest()


def save_layer(path: Path, x: np.ndarray, rate: int, flac: bool) -> dict:
    fmt, subtype = ("FLAC", "PCM_24") if flac else ("WAV", "DOUBLE")
    if flac and (
        x.min() < -1
        or x.max() >= 1
        or not np.array_equal(np.rint(x * SCALE), x * SCALE)
    ):
        raise ValueError("Lossless FLAC24 output requires representable samples")
    sf.write(path, x, rate, format=fmt, subtype=subtype)
    y, hz = sf.read(path, always_2d=x.ndim > 1, dtype="float64")
    if hz != rate or not np.array_equal(y, x):
        raise ValueError("Audio round trip changed samples")
    return dict(
        path=path.name,
        sha256=digest(path),
        pcm_f64le_sha256=hashlib.sha256(
            y.astype("<f8", copy=False).tobytes()
        ).hexdigest(),
    )


def environment() -> dict[str, str]:
    return dict(
        python=platform.python_version(),
        numpy=np.__version__,
        scipy=version("scipy"),
        soundfile=sf.__version__,
        libsndfile=sf.__libsndfile_version__,
        torch=version("torch"),
    )


def save_results(
    output: Path,
    rate: int,
    layers: dict[str, np.ndarray],
    report: dict,
    *,
    flac: bool = False,
) -> dict:
    extension = ".flac" if flac else ".wav"
    result = dict(report)
    result["environment"] = environment()
    if flac:
        for x in layers.values():
            if not np.array_equal(x * SCALE, np.rint(x * SCALE)):
                raise ValueError("Use double WAV output to retain fractional samples")
            pcm_hash(x)
    output.mkdir(parents=True, exist_ok=False)
    paths = {
        key: save_layer(output / (key + extension), x, rate, flac)
        for key, x in layers.items()
    }
    result["output_sha256"] = {name: r["sha256"] for name, r in paths.items()}
    result["outputs"] = paths
    result = json.loads(json.dumps(diagnostic(result), allow_nan=False))
    (output / "receipt.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    return result
