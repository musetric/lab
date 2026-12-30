from __future__ import annotations

import numpy as np

from musetric_toolkit.denoise_audio.editions.rooms_0cc5de import (
    Windows,
    even_windows,
    in_octaves,
)
from musetric_toolkit.denoise_audio.editions.rooms_764d5a import (
    Heard,
    Turned,
    floors_of_rooms,
    turned_down_by,
)
from musetric_toolkit.denoise_audio.rooms import (
    HOP,
    SIZE,
    db,
    lows_under_singing,
    no_room,
    rooms_among,
    states_of,
    with_the_lows,
)

CLOSED_DB, CLOSED_FRAMES = ((2.0, 5.0), 5)


def closed_at(
    windows: Windows, floors: np.ndarray, down_db: float, length: int
) -> np.ndarray:
    second = np.minimum(
        (np.arange(len(windows.octaves)) * windows.step).astype(int), len(floors) - 1
    )
    level = 10 * np.log10(
        np.stack(
            [
                np.convolve(row, np.ones(CLOSED_FRAMES) / CLOSED_FRAMES, "same")
                for row in windows.octaves.T
            ],
            1,
        )
        + 1e-20
    )
    over = np.median(level - floors[second], 1)
    near, far = (min(CLOSED_DB[0], down_db / 4), min(CLOSED_DB[1], down_db / 2))
    share = np.convolve(
        np.clip((far - over) / (far - near), 0, 1),
        np.ones(CLOSED_FRAMES) / CLOSED_FRAMES,
        "same",
    )
    return np.interp(
        np.arange(length), np.arange(len(share)) * HOP + SIZE // 2, share
    ).astype(np.float32)


def gate_heard(
    wave: np.ndarray, rate: int, windows: Windows, floors: np.ndarray, known: np.ndarray
) -> Heard | None:
    level = db(in_octaves(floors, rate))
    down = turned_down_by(wave, windows, level, known)
    if not down:
        return None
    closed = closed_at(windows, level, down[0], len(wave))
    opened, lows = with_the_lows(
        floors * 10 ** (down[0] / 10),
        lows_under_singing(wave, rate, closed, len(floors)),
    )
    return Heard(
        floors,
        known,
        Turned(opened, closed),
        {
            "turned_down_by_db": round(down[0], 1),
            "places": down[1],
            "lows_db": lows,
            "changed": True,
        },
    )


def rooms_heard(
    wave: np.ndarray, rate: int, floors: np.ndarray, known: np.ndarray
) -> Heard | None:
    wave = np.asarray(wave, np.float32)
    wave = wave[:, None] if wave.ndim == 1 else wave
    windows = even_windows(wave, rate)
    if windows is None:
        return None
    floors, known = (np.array(floors, np.float32), np.array(known, bool))
    if gate := gate_heard(wave, rate, windows, floors, known):
        return gate
    told = known & ~no_room(db(in_octaves(floors, rate)), windows.loud_db, rate)
    kept = np.flatnonzero(
        windows.still & ~no_room(windows.level, windows.loud_db, rate)
    )
    rooms = (
        rooms_among(
            states_of(windows.at[kept], windows.level[kept], windows.even[kept]),
            windows.loud_db,
            rate,
        )
        if len(kept)
        else []
    )
    heard = (
        floors_of_rooms(wave, windows, kept, rooms, floors, told, known)
        if rooms
        else Heard(floors, told, None, {"parts": [], "lows_db": None})
    )
    return Heard(
        heard.floors,
        heard.known,
        None,
        {
            **heard.told,
            "changed": bool(
                (heard.known != known).any() or (heard.floors != floors).any()
            ),
        },
    )
