# ruff: noqa: PLR2004
from __future__ import annotations

import json
from typing import TYPE_CHECKING

import numpy as np
import soundfile as sf

from musetric_toolkit.stem_review.measure import compare, db, frame_power
from musetric_toolkit.stem_review.sustained import RATE, reduce_sustained
from musetric_toolkit.stem_review.workbench import digest

if TYPE_CHECKING:
    from pathlib import Path


def select_windows(m: dict[str, np.ndarray], rate: int, frames: int) -> dict:
    levels = m["input_db"]
    n = len(levels)
    top = np.percentile(levels, 99)
    voiced = (levels > max(top - 22, -65)) & (m["input_periodic"] > 0.52)
    quiet = (
        (levels < top - 16)
        & (levels > max(top - 45, -87))
        & (m["input_periodic"] < 0.47)
        & (m["input_bands"][:, 3] > -91)
    )
    delta = m["ours_bands"] - m["reference_bands"]
    under = np.minimum(27, np.maximum(delta[:, 2:], 0)) * (m["ours_bands"][:, 2:] > -84)
    diff = under.max(1)
    qloss = np.clip(m["ours_db"] - m["reference_db"], 0, 44)

    def best(score: np.ndarray, mask: np.ndarray, fallback: np.ndarray) -> int:
        if not mask.any():
            mask = fallback
        if not mask.any():
            return int(levels.argmax())
        weights = np.where(mask, score, 0)
        return int(np.convolve(weights, np.ones(min(n, 6)), mode="same").argmax())

    a = best(2 + diff, voiced, levels >= top - 8)
    b = best(1 + qloss, quiet, (levels > max(top - 42, -82)) & (levels < top - 10))
    if abs(a - b) < 17:
        b = best(
            1 + qloss,
            quiet & (np.abs(np.arange(n) - a) > 17),
            (levels > max(top - 42, -82)) & (np.abs(np.arange(n) - a) > 17),
        )

    def span(idx: int, kind: str, mask: np.ndarray) -> dict:
        beg = max(0, min(idx - 8, n - 17))
        end = min(n, beg + 16)
        idx = min(max(beg, idx), end - 1)
        j = slice(beg, end)
        return dict(
            kind=kind,
            at_s=idx / 4,
            start_s=beg / 4,
            end_s=min(end / 4, frames / rate),
            n_flagged=int(mask[j].sum()),
            rms_db={
                k: round(float(m[k][idx]), 2)
                for k in (
                    "input_db",
                    "ours_db",
                    "reference_db",
                    "removed_db",
                    "bleed_db",
                )
                if k in m
            },
            loudest_difference_band=int(np.argmax(under[idx]) + 2),
        )

    windows = [span(a, "held_check", voiced), span(b, "quiet_check", quiet)]
    if "bleed_db" in m:
        i = best(
            (
                np.clip(m["bleed_db"] + 110, 0, 100)
                if m["bleed_db"].max() > -109
                else np.clip(m["bleed_db"] + 145, 0, 100)
            ),
            m["bleed_db"] > -109,
            m["bleed_db"] > -145,
        )
        if m["bleed_db"].max() > -130:
            windows.append(span(i, "bleed_check", m["bleed_db"] > -109))

    def count(x: np.ndarray) -> int:
        return int(x.sum())

    return dict(
        frames=frames,
        sample_rate=rate,
        intervals=len(levels),
        window_s=0.25,
        top_db=round(float(top), 2),
        periodic_quarters=count(voiced),
        quiet_quarters=count(quiet),
        periodic_band_gap_over_6_db=count(voiced & (diff > 6)),
        quiet_loss_over_10_db=count(quiet & (qloss > 10)),
        quiet_preserved_by_ours=count(
            quiet & (qloss > 10) & (abs(levels - m["ours_db"]) < 2)
        ),
        windows=windows,
    )


def read_metrics(paths: dict[str, Path]) -> tuple[dict, int, int]:
    source = sf.info(paths["input"])
    if not source.frames:
        raise ValueError("Empty audio")
    rate = source.samplerate
    for item in paths.values():
        info = sf.info(item)
        if info.samplerate != rate or info.frames != source.frames:
            raise ValueError("The versions differ in rate or timing")
    chunks: dict[str, list[np.ndarray]] = {}
    for start in range(0, source.frames, 25 * rate):
        data = {
            k: sf.read(
                p, dtype="float32", always_2d=True, start=start, frames=25 * rate
            )[0]
            for k, p in paths.items()
        }
        pieces = compare(data["input"], data["ours"], data["ref"], rate)
        if "bleed" in data:
            pieces["bleed_db"] = db(frame_power(data["bleed"], rate))
        for key, value in pieces.items():
            chunks.setdefault(key, []).append(value)
    return (
        {key: np.concatenate(values) for key, values in chunks.items()},
        rate,
        source.frames,
    )


def inspect(paths: dict[str, Path], destination: Path) -> dict:
    values, rate, frames = read_metrics(paths)
    report = select_windows(values, rate, frames)
    report["sha256"] = {k: digest(path) for k, path in paths.items()}
    destination.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(destination / "measurements.npz", **values)
    (destination / "report.json").write_text(
        json.dumps(report, allow_nan=False) + "\n", encoding="utf8", newline="\n"
    )
    return report


def audition(stem: Path, destination: Path) -> dict:
    if sf.info(stem).subtype != "PCM_24":
        raise ValueError("Use 24 bit PCM")
    x, rate = sf.read(stem, always_2d=True, dtype="int32")
    pcm = x // 256
    result = reduce_sustained(pcm, rate)
    destination.mkdir(parents=True, exist_ok=False)
    report = dict(
        input_sha256=digest(stem),
        changed_frames=result.changed_frames,
        peak_steps=result.peak_steps,
        clipping_avoided=result.rejected,
    )
    for name, audio in [("candidate", result.voice), ("extra", result.removed)]:
        path = destination / (name + ".flac")
        sf.write(path, audio * 256, RATE, subtype="PCM_24")
        if not np.array_equal(
            sf.read(path, always_2d=True, dtype="int32")[0] // 256, audio
        ):
            raise ValueError("Changed samples in listening copy")
        report[name + "_sha256"] = digest(path)
    (destination / "report.json").write_text(
        json.dumps(report) + "\n", encoding="utf8", newline="\n"
    )
    return report
