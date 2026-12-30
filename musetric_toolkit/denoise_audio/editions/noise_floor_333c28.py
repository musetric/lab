# ruff: noqa: PLR0913, PLR2004
from __future__ import annotations

import numpy as np
import torch

from musetric_toolkit.denoise_audio import tensors
from musetric_toolkit.denoise_audio.noise_floor import (
    BINS,
    CHUNK,
    DEPTH_DB,
    EMPTY_DB,
    HOP,
    LEAST_FRAMES,
    LONG_RUN,
    LOUDER_DB,
    PAD,
    SIZE,
    TINY,
    WHOLE,
    Found,
    as_written,
    border,
    comes_with_the_voice,
    depths_at,
    floor_at,
    floor_of_take,
    gains_at,
    grown,
    in_bands,
    in_steps,
    loud_frames,
    middle_of,
    open_floor,
    power_of,
    pressed_by,
    quiet_runs,
    steady_lines,
    still_while_loud,
    taken_by,
    takes_among,
    telling_frames,
    whole_frames,
    with_lines,
    with_the_voice,
)


def floors_of(
    power: np.ndarray,
    whole: np.ndarray,
    still: np.ndarray,
    lowest: np.ndarray,
    loud: np.ndarray,
    rate: int,
) -> list[dict]:
    level, telling = (
        in_bands(power, rate),
        telling_frames(power, whole, still, lowest, rate),
    )
    runs = quiet_runs(level, telling, ~(still & loud), rate)
    if not runs:
        return []
    rows = np.array([np.median(level[first:last], 0) for first, last in runs])
    rows = np.maximum(rows, EMPTY_DB)
    weights = np.array(
        [min(last - first, LONG_RUN) for first, last in runs], np.float64
    )
    spans = takes_among(rows, weights)
    middles = [
        middle_of(rows[first:last], weights[first:last]) for first, last in spans
    ]
    ends = [0]
    for at in range(1, len(spans)):
        ends.append(
            border(
                level,
                whole,
                runs[spans[at][0] - 1][1],
                runs[spans[at][0]][0],
                middles[at - 1],
                middles[at],
            )
        )
    ends.append(len(power))
    takes = []
    for at, (first, last) in enumerate(spans):
        among = [
            runs[index]
            for index in range(first, last)
            if (rows[index] - middles[at]).mean() < LOUDER_DB
        ]
        frames = (
            np.concatenate([np.arange(*run) for run in among])
            if among
            else np.empty(0, int)
        )
        known = len(frames) >= LEAST_FRAMES and (
            len(among) >= 2 or len(frames) >= LONG_RUN
        )
        if known:
            frames = grown(level, telling, among, ends[at], ends[at + 1], middles[at])
        takes.append(
            {
                "from": ends[at],
                "to": ends[at + 1],
                "known": bool(known),
                "runs": among,
                "frames": frames,
                "bands_db": middles[at],
            }
        )
    return takes


@torch.inference_mode()
def noise_of(
    audio: np.ndarray,
    rate: int,
    depth_db: float = DEPTH_DB,
    sings: bool = True,
    only_the_floor: bool = False,
) -> Found:
    audio = np.asarray(audio, np.float64)
    if audio.ndim == 1:
        audio = audio[:, None]
    sound, depth = (tensors.tensor(audio), depths_at(rate, depth_db))
    heard = power_of(sound)
    power = tensors.array(heard)
    gains = np.full((0, BINS) if only_the_floor else power.shape, WHOLE, np.uint16)
    moments = np.minimum(
        np.round(np.arange(len(audio) // rate + 1) * rate / HOP).astype(int),
        len(power) - 1,
    )
    rows_at, known = (
        np.zeros((len(moments), BINS), np.float32),
        np.zeros(len(moments), bool),
    )
    whole = tensors.array(whole_frames(sound, len(power)))
    still, lowest = still_while_loud(power, whole, rate)
    loud = np.zeros(len(power), bool)
    loud[loud_frames(power, whole, rate)] = True
    takes = floors_of(power, whole, still, lowest, loud, rate)
    lines, opened = (
        (steady_lines(power, whole, rate), open_floor(power, whole, still, rate))
        if sings
        else ([], None)
    )
    told_of = takes or [
        {
            "from": 0,
            "to": len(power),
            "known": False,
            "runs": [],
            "frames": [],
            "bands_db": [],
        }
    ]
    for take in told_of:
        if take["to"] <= take["from"] or (not take["known"] and opened is None):
            continue
        nodes, rows = (
            floor_of_take(heard, take["frames"], take["from"], take["to"], rate)
            if take["known"]
            else (
                np.array([take["from"]]),
                torch.full((1, BINS), float(np.log(TINY)), device=heard.device),
            )
        )
        gated = (
            comes_with_the_voice((nodes, rows), opened, take["from"], take["to"])
            if opened
            else None
        )
        take["with_the_voice"] = gated is not None
        for first in range(take["from"], take["to"], CHUNK):
            last = min(first + CHUNK, take["to"])
            begin, end = (max(take["from"], first - PAD), min(take["to"], last + PAD))
            floor = floor_at(nodes, rows, np.arange(begin, end))
            pressed = still[begin:end] & loud[begin:end] & take["known"] & sings
            if pressed.any():
                quiet = tensors.tensor(np.flatnonzero(pressed))
                floor[quiet] *= pressed_by(
                    floor[quiet], lowest[begin:end][pressed], rate
                ).to(floor.dtype)[:, None]
            if gated:
                with_the_voice(floor, gated, begin, end)
            with_lines(floor, lines, begin, end)
            here = (moments >= first) & (moments < last)
            rows_at[here], known[here] = (
                tensors.array(floor[tensors.tensor(moments[here] - begin)]),
                take["known"],
            )
            if only_the_floor:
                continue
            gains[first:last] = in_steps(
                gains_at(
                    power[begin:end] / np.maximum(tensors.array(floor), TINY),
                    depth,
                    rate,
                )[first - begin : last - begin]
            )
    noise = (
        audio[:0]
        if only_the_floor
        else np.stack(
            [taken_by(audio[:, channel], gains) for channel in range(audio.shape[1])], 1
        )
    )
    seconds = HOP / rate
    told = {
        "depth_db": depth_db,
        "under_the_lowest_tone_hz": (
            round(opened[1].shape[1] * rate / SIZE) if opened else None
        ),
        "takes": [
            {
                "from": round(take["from"] * seconds, 2),
                "to": round(take["to"] * seconds, 2),
                "known": take["known"],
                "with_the_voice": bool(take.get("with_the_voice")),
                "quiet_s": round(len(take["frames"]) * seconds, 2),
                "runs": len(take["runs"]),
                "bands_db": [round(float(level), 1) for level in take["bands_db"]],
            }
            for take in told_of
        ],
        "lines": [
            {
                "from": round(line["from"] * seconds, 2),
                "to": round(line["to"] * seconds, 2),
                "hertz": round(line["bin"] * rate / SIZE, 1),
                "db": round(line["db"], 1),
                "seen": "goes_on" not in line,
            }
            for line in lines
        ],
    }
    return Found(as_written(noise, audio), gains, told, rows_at, known)
