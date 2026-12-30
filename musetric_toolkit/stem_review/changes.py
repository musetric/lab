from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import soundfile as sf

from musetric_toolkit.stem_review.measure import QUARTERS, db, frame_power
from musetric_toolkit.stem_review.sustained import RATE
from musetric_toolkit.stem_review.workbench import digest

if TYPE_CHECKING:
    from pathlib import Path

BLOCK = RATE // QUARTERS
MINIMUM_REDUCTION = 3.0
NEAR_INPUT = 12.0
ESTIMATE_FLOOR = -95.0
QUIET_INPUT = -60.0
AUDIO_FLOOR = -95.0
MINUTE = 60 * RATE


def runs(labels: np.ndarray):
    boundaries = np.flatnonzero(labels[1:] != labels[:-1]) + 1
    starts = np.insert(boundaries, 0, 0)
    stops = np.append(boundaries, len(labels))
    for start, end in zip(starts, stops, strict=True):
        if labels[start]:
            yield int(start), int(end), str(labels[start])


def regions(
    before: np.ndarray, after: np.ndarray, removed: np.ndarray, frames: int
) -> list[dict]:
    labels = np.full(len(before), "", dtype="<U24")
    active = (before > AUDIO_FLOOR) & (removed > ESTIMATE_FLOOR)
    close = active & (removed >= before - NEAR_INPUT)
    drop = active & (before - after >= MINIMUM_REDUCTION)
    labels[close] = "strong_estimate"
    labels[drop] = "level_drop"
    labels[drop & (before < QUIET_INPUT)] = "quiet_drop"
    records = []
    for i, j, kind in runs(labels):
        peak = i + int(removed[i:j].argmax())
        records.append(
            dict(
                kind=kind,
                start_frame=i * BLOCK,
                end_frame=min(frames, j * BLOCK),
                peak_frame=peak * BLOCK,
                input_dbfs=round(float(before[peak]), 2),
                output_dbfs=round(float(after[peak]), 2),
                estimate_dbfs=round(float(removed[peak]), 2),
            )
        )
    return records


def activity(source: Path, candidate: Path) -> dict:
    info = sf.info(source)
    out = sf.info(candidate)
    if (
        not info.frames
        or info.samplerate != RATE
        or (info.frames, info.samplerate, info.channels)
        != (out.frames, out.samplerate, out.channels)
    ):
        raise ValueError("Use two nonempty stems on the same 44100 Hz timeline")
    groups = []
    for start in range(0, info.frames, MINUTE):
        left, right = (
            sf.read(path, frames=MINUTE, start=start, always_2d=True, dtype="float64")[
                0
            ]
            for path in (source, candidate)
        )
        if not np.isfinite(left).all() or not np.isfinite(right).all():
            raise ValueError("Non-finite sample")
        groups.append(
            np.stack([db(frame_power(x, RATE)) for x in (left, right, left - right)])
        )
    before, after, removed = np.concatenate(groups, axis=1)
    return dict(
        input_sha256=digest(source),
        candidate_sha256=digest(candidate),
        frames=info.frames,
        block_frames=BLOCK,
        regions=regions(before, after, removed, info.frames),
    )
