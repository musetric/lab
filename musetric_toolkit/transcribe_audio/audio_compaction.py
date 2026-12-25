import math
from typing import NamedTuple

import numpy as np

from musetric_toolkit.transcribe_audio.rounding import js_round, round_to
from musetric_toolkit.transcribe_audio.spectral_chunker import (
    SAMPLE_RATE,
    compute_chunks,
)


class Compaction(NamedTuple):
    compacted: np.ndarray
    voice: np.ndarray
    chunks: list[dict]
    mapping: list[tuple[float, float, float]]


def compute_packed_chunks(
    audio: np.ndarray,
    chunk_size: float,
    seam_seconds: float,
    min_chunk: float | None = None,
) -> list[list[tuple[float, float]]]:
    spans = compute_chunks(audio, chunk_size, min_chunk)
    packed: list[list[tuple[float, float]]] = []
    current: list[tuple[float, float]] = []
    current_total = 0.0
    for start, end in spans:
        duration = end - start
        seam = seam_seconds if current else 0.0
        if current and current_total + seam + duration > chunk_size:
            packed.append(current)
            current = []
            current_total = 0.0
            seam = 0.0
        current.append((start, end))
        current_total += seam + duration
    if current:
        packed.append(current)
    return packed


def build_compaction(
    audio: np.ndarray,
    packed_chunks: list[list[tuple[float, float]]],
    seam_seconds: float,
) -> Compaction:
    pieces: list[np.ndarray] = []
    chunks: list[dict] = []
    mapping: list[tuple[float, float, float]] = []
    pad = np.zeros(js_round(seam_seconds * SAMPLE_RATE), dtype=audio.dtype)
    voice = np.zeros_like(audio)
    voice_end = 0
    cursor = 0.0
    for chunk in packed_chunks:
        chunk_start = cursor
        prev_end: float | None = None
        for start, end in chunk:
            lo = js_round(start * SAMPLE_RATE)
            hi = js_round(end * SAMPLE_RATE)
            if hi <= lo:
                continue
            if prev_end is not None and seam_seconds > 0:
                pieces.append(pad)
                mapping.append((cursor, cursor + seam_seconds, prev_end))
                cursor += seam_seconds
            pieces.append(audio[lo:hi])
            voice[lo:hi] = audio[lo:hi]
            voice_end = max(voice_end, hi)
            duration = (hi - lo) / SAMPLE_RATE
            mapping.append((cursor, cursor + duration, lo / SAMPLE_RATE))
            cursor += duration
            prev_end = end
        if cursor > chunk_start:
            chunks.append({"start": chunk_start, "end": cursor})
    compacted = np.concatenate(pieces) if pieces else np.zeros(0, dtype=audio.dtype)
    return Compaction(compacted, voice[:voice_end], chunks, mapping)


def map_time(
    compacted_seconds: float,
    mapping: list[tuple[float, float, float]],
    *,
    is_end: bool = False,
) -> float:
    if not mapping:
        return compacted_seconds
    index = next(
        (
            index
            for index, (_, comp_end, _) in enumerate(mapping)
            if compacted_seconds < comp_end
            or (is_end and compacted_seconds == comp_end)
        ),
        len(mapping) - 1,
    )
    comp_start, comp_end, original_start = mapping[index]
    inside = min(max(compacted_seconds, comp_start), comp_end)
    following = mapping[index + 1][2] if index + 1 < len(mapping) else math.inf
    return min(original_start + inside - comp_start, following)


def map_words_to_song(
    words: list[dict], mapping: list[tuple[float, float, float]]
) -> list[dict]:
    mapped = []
    for word in words:
        start = round_to(map_time(word["start"], mapping), 3)
        end = round_to(map_time(word["end"], mapping, is_end=True), 3)
        mapped.append({**word, "start": start, "end": max(start, end)})
    return mapped
