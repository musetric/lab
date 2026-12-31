from __future__ import annotations

import hashlib
import io
import zipfile
from typing import TYPE_CHECKING

import numpy as np
import soundfile as sf

from musetric_toolkit.denoise_audio.audio_io import digest
from musetric_toolkit.multitracks.noise import audio_of

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

LINK = "file_id"


def check(actual: str, expected: str, label: str) -> None:
    if actual != expected:
        raise ValueError(f"{label} SHA-256 mismatch, got {actual}")


def pcm_sha256(signal: np.ndarray) -> str:
    if signal.dtype.kind != "i" or signal.dtype.itemsize != np.dtype(np.int32).itemsize:
        raise TypeError("Expected int32 PCM")
    data = np.ascontiguousarray(signal, dtype="<i4")
    return hashlib.sha256(memoryview(data).cast("B")).hexdigest()


def in_dataset(spec: dict) -> bool:
    return all(item.get(LINK) for item in spec["inputs"])


def of_archive(spec: dict, archive: Path) -> Iterator[tuple[dict, np.ndarray, int]]:
    check(digest(archive), spec["archive_sha256"], "Archive")
    with zipfile.ZipFile(archive) as zipped:
        for item in spec["inputs"]:
            member = item["raw_member"]
            payload = zipped.read(member)
            check(hashlib.sha256(payload).hexdigest(), item["raw_file_sha256"], member)
            pcm, rate = sf.read(io.BytesIO(payload), dtype="int32", always_2d=True)
            yield item, pcm, rate


def of_dataset(spec: dict, root: Path) -> Iterator[tuple[dict, np.ndarray, int]]:
    for item in spec["inputs"]:
        info, signal = audio_of(root, item[LINK])
        yield item, np.rint(signal * 2**31).astype("<i4"), info["sample_rate"]


def takes(
    spec: dict, root: Path, archive: Path | None
) -> Iterator[tuple[dict, np.ndarray]]:
    found = of_dataset(spec, root) if archive is None else of_archive(spec, archive)
    for item, pcm, rate in found:
        name = item["raw_member"]
        shape = (item["raw_frames"], item["raw_channels"])
        if rate != spec["sample_rate"] or pcm.shape != shape:
            raise ValueError(f"Unexpected sample rate or dimensions in {name}")
        check(pcm_sha256(pcm), item["raw_pcm_s32le_sha256"], f"{name} PCM")
        yield item, pcm
