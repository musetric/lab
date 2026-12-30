# ruff: noqa: PLC0415
from __future__ import annotations

import hashlib
import json
from typing import TYPE_CHECKING

import numpy as np
import soundfile as sf

from musetric_toolkit.stem_review.quiet import quiet_cut
from musetric_toolkit.stem_review.sustained import RATE, reduce_sustained
from musetric_toolkit.stem_review.workbench import digest

if TYPE_CHECKING:
    from pathlib import Path

SCALE = 1 << 23
CHANNELS = 2


def checksum(pcm: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(pcm, dtype="<i4")).hexdigest()


def load(path: Path, expected: dict) -> np.ndarray:
    info = sf.info(path)
    if (info.samplerate, info.frames, info.channels, info.subtype) != (
        RATE,
        expected["frames"],
        CHANNELS,
        "PCM_24",
    ):
        raise ValueError("Expected an aligned stereo PCM24 stem")
    pcm = sf.read(path, dtype="int32", always_2d=True)[0] // 256
    if checksum(pcm) != expected["pcm_sha256"]:
        raise ValueError("Wrong stem or preparation stage")
    return pcm


def checked_quiet(pcm: np.ndarray, record: dict) -> np.ndarray:
    trial = quiet_cut(pcm)
    if trial.regions != record["regions"]:
        raise ValueError("Quiet interval selection changed")
    return trial.removed


def run(record: dict, pcm: np.ndarray, band: Path | None) -> np.ndarray | None:
    algorithm = record["algorithm"]
    if algorithm == "leakage":
        if band is None:
            raise ValueError("This comparison needs the matching instrumental stem")

        from musetric_toolkit.denoise_audio.leakage import remove_leakage

        other = load(band, record["band"])
        if other.shape != pcm.shape:
            raise ValueError("Instrumental timeline mismatch")
        estimate, _, report = remove_leakage(pcm / SCALE, other / SCALE, None)
        if (
            report["fit"]["reason"] != record["reason"]
            or report["filter_applied"] != record["applied"]
        ):
            raise ValueError("The leakage decision changed")
        if not report["filter_applied"]:
            return None
    elif algorithm == "floor":

        from musetric_toolkit.denoise_audio.inference import denoise

        estimate = denoise(
            pcm / SCALE, RATE, method="floor", parameters={"vocal": True}
        ).estimate
    elif algorithm == "quiet":
        return checked_quiet(pcm, record)
    elif algorithm == "sustained":
        return reduce_sustained(pcm, RATE).removed
    else:
        raise ValueError("Unknown algorithm")
    if (
        estimate.shape != pcm.shape
        or not np.isfinite(estimate).all()
        or np.any(np.abs(estimate) > 1.0)
    ):
        raise ValueError("Invalid estimate")
    return np.rint(estimate * SCALE).astype(np.int32)


def checked_pair(record: dict, pcm: np.ndarray, removed: np.ndarray) -> dict:
    if removed.shape != pcm.shape:
        raise ValueError("Estimate shape mismatch")
    pair = {"candidate": pcm.astype(np.int64) - removed, "removed": removed}
    for name, samples in pair.items():
        if np.any(samples < -SCALE) or np.any(samples >= SCALE):
            raise ValueError("PCM24 overflow")
        if checksum(samples) != record[name]["pcm_sha256"]:
            raise ValueError("Output differs from the recorded samples")
    return pair


def restored_noise(
    pcm: np.ndarray, previous: np.ndarray, operation: dict
) -> np.ndarray:
    from musetric_toolkit.multitracks.raw_edits import _move

    if (
        pcm.shape != previous.shape
        or pcm.dtype != np.int32
        or previous.dtype != np.int32
    ):
        raise ValueError("Use matching signed PCM arrays")
    start = operation["start_sample"]
    end = operation["end_sample"]
    if not 0 <= start < end <= len(pcm) or operation["action"] != "move_to_voice":
        raise ValueError("Invalid voice correction")
    removed = pcm - previous
    if removed.min() < -SCALE or removed.max() >= SCALE:
        raise ValueError("Invalid prior noise")
    voice = previous.copy()
    _move(operation, RATE, removed, voice)
    for layer in (voice, removed):
        if layer.min() < -SCALE or layer.max() >= SCALE:
            raise ValueError("PCM24 overflow after correction")
    if not np.array_equal(voice + removed, pcm):
        raise ValueError("Changed layer sum")
    return removed


def replay(  # noqa: PLR0913
    source: Path,
    step: str,
    stem: Path,
    output: Path,
    band: Path | None,
    *,
    prior: Path | None = None,
) -> None:
    data = json.loads(source.read_text(encoding="utf8"))
    record = data["steps"][step]
    if data["version"] != 1 or record["status"] != "measured":
        raise ValueError("This trial is unavailable")
    pcm = load(stem, record["input"])
    if record["algorithm"] == "restore":
        if prior is None or band is not None:
            raise ValueError("Supply only the previous cleaned candidate with --prior")
        removed = restored_noise(pcm, load(prior, record["prior"]), record["operation"])
    else:
        if prior is not None:
            raise ValueError("Unexpected prior candidate")
        removed = run(record, pcm, band)
    if record["applied"] != (removed is not None):
        raise ValueError("Unexpected layer count")
    pair = {} if removed is None else checked_pair(record, pcm, removed)
    output.mkdir(parents=True, exist_ok=False)
    files = {}
    for key, array in pair.items():
        path = output / (key + ".flac")
        sf.write(path, array.astype(np.int32) * 256, RATE, subtype="PCM_24")
        load(path, record[key])
        files[key] = digest(path)
    receipt = dict(
        spec_sha256=digest(source),
        step=step,
        track=data["track"],
        stem_sha256=digest(stem),
        outputs=files,
        review_only=True,
    )
    (output / "receipt.json").write_text(
        json.dumps(receipt) + "\n", encoding="utf8", newline="\n"
    )
