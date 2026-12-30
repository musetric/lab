from __future__ import annotations

from pathlib import Path

import numpy as np

from musetric_toolkit.stem_training.moved_copies import alike

NEAREST = 3


def of_three(taken: np.ndarray, sounds: list[np.ndarray]) -> float:
    taken, sounds = (taken.mean(0), np.stack([sound.mean(0) for sound in sounds], 1))
    explained = sounds @ np.linalg.lstsq(sounds, taken, rcond=None)[0]
    return float(np.sqrt(np.square(explained).sum() / (np.square(taken).sum() + 1e-12)))


def lag_of(sound: np.ndarray, band: np.ndarray) -> int:
    sound, band = (wave.mean(0) - wave.mean() for wave in (sound, band))
    size = 1 << (len(sound) + len(band)).bit_length()
    told = np.abs(
        np.fft.irfft(np.fft.rfft(sound, size) * np.fft.rfft(band, size).conj(), size)
    )
    lag = int(told.argmax())
    return lag if lag < size // 2 else lag - size


def moved(sound: np.ndarray, lag: int, length: int) -> np.ndarray:
    kept = np.pad(sound[:, max(lag, 0) :], ((0, 0), (max(-lag, 0), 0)))[:, :length]
    return np.pad(kept, ((0, 0), (0, length - kept.shape[1])))


def labels_in(told: object) -> dict[str, str]:
    if isinstance(told, dict):
        own = (
            {told["path"]: told["label"]}
            if isinstance(told.get("path"), str) and told.get("label")
            else {}
        )
        return own | labels_in(list(told.values()))
    return (
        {path: label for one in told for path, label in labels_in(one).items()}
        if isinstance(told, list)
        else {}
    )


def said_of(file: str, labels: dict[str, str]) -> str:
    return f"{Path(file).name} ({labels[file]})" if file in labels else Path(file).name


def told_of(
    place: dict,
    taken: np.ndarray,
    band: np.ndarray,
    sounds: dict[str, np.ndarray],
    labels: dict[str, str],
) -> dict:
    if taken.shape != band.shape or any(
        sound.shape != band.shape for sound in sounds.values()
    ):
        raise ValueError("Expected aligned sources in channels by samples")
    power = np.square(sum(sounds.values())).sum() + 1e-12 if sounds else 0
    rows = sorted(
        (
            {
                "file": file,
                "named": said_of(file, labels),
                "alike": round(alike(taken, sound), 2),
                "of_band_db": round(
                    float(10 * np.log10((np.square(sound).sum() + 1e-12) / power)), 1
                ),
            }
            for file, sound in sounds.items()
        ),
        key=lambda row: -row["alike"],
    )
    return {
        **{
            key: place[key]
            for key in ("place", "song", "from", "to", "strong_db")
            if key in place
        },
        "alike_the_band": round(alike(taken, band), 2),
        "files": len(rows),
        "nearest": rows[:NEAREST],
        "three_together": (
            round(of_three(taken, [sounds[row["file"]] for row in rows[:NEAREST]]), 2)
            if rows
            else 0.0
        ),
    }
