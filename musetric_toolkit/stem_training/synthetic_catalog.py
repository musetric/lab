import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from musetric_toolkit.stem_training import (
    held_seconds,
    never_clean,
    never_noise,
    noise_lesson,
    train,
)


def use_catalog() -> None:
    folder = Path(unittest.enterModuleContext(tempfile.TemporaryDirectory()))
    files = {
        "songs.json": [{"song": str(index)} for index in range(8)],
        "never_clean.json": [],
        "never_noise.json": [
            dict(
                song="reserve",
                track="dry_lead",
                file="reserve.flac",
                pieces=[[3.0, 4.0]],
                why="withheld",
            )
        ],
        "held_seconds.json": [
            dict(
                voice="reserve.dry_lead",
                reason="excluded take",
                **{"from": 0.5, "to": 1.5},
            )
        ],
        "noise_sides.json": {
            "listened to, never learned from or tested with": [],
            "headphones not known, and yet clean sound in the noise lesson alone": [],
            "fills at most this share of the examples with a voice": {},
        },
    }
    for name, rows in files.items():
        (folder / name).write_text(json.dumps(rows), encoding="utf-8")
    for module, attr, name in (
        (train, "SONGS", "songs.json"),
        (never_clean, "RECORDINGS", "never_clean.json"),
        (never_noise, "PLACES", "never_noise.json"),
        (held_seconds, "PLACES", "held_seconds.json"),
        (noise_lesson, "CATALOG", ""),
    ):
        unittest.enterModuleContext(patch.object(module, attr, folder / name))
    for cached in (
        held_seconds.listed,
        never_noise.listed,
        never_clean.listed,
        noise_lesson.policy,
    ):
        cached.cache_clear()
        unittest.addModuleCleanup(cached.cache_clear)
