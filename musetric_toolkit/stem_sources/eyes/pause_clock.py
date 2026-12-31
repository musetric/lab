from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf

from musetric_toolkit.stem_sources.eyes import pauses
from musetric_toolkit.stem_sources.locations import STEM_PROJECT, catalog
from musetric_toolkit.stem_sources.output import emit
from musetric_toolkit.stem_sources.rounds import regular_clicks

SETTINGS = catalog(
    "eyes",
    "pause_clock",
    "two songs whose leads are known to hold regular strokes",
)
HERE = STEM_PROJECT / "tools" / "eyes"
LONGEST, SHORTEST, REACH = (1.3, 0.24, 240.0)
LEAST_STROKES, LEAST_PAUSES, TRIALS = (14, 4, 40)
KEEPS_A_CLOCK, WITH_THE_BAND = (1.15, 1.1)
SAME_BEAT, MULTIPLES = (0.004, (1, 2, 3, 4))
ALONE = ("click", "knock", "rustle", "click by a word", "knock by a word")
KNOWN = (
    "a foot or hand to the beat of the band, docs/noise-bank.md",
    "strokes like a drum every 0.577 s, docs/noise-bank.md",
)


def own_clock(
    times: np.ndarray, group: np.ndarray, seed: int = 1
) -> tuple[float, float, float]:
    draw = np.random.default_rng(seed)
    beats = np.arange(
        1 / LONGEST, 1 / SHORTEST, 1 / (4 * min(max(np.ptp(times), 5.0), REACH))
    )
    own = regular_clicks.strength(times, beats)
    chance = [
        regular_clicks.strength(
            times + draw.uniform(0, LONGEST, group.max() + 1)[group], beats
        ).max()
        for _ in range(TRIALS)
    ]
    return (
        float(1 / beats[own.argmax()]),
        float(own.max()),
        float(np.percentile(chance, 95)),
    )


def band_beats(wave: np.ndarray) -> list[float]:
    second = regular_clicks.RATE / regular_clicks.HOP
    level, found = (
        regular_clicks.envelopes(wave, ((40, 200), (200, 2000), (4000, 12000))),
        [],
    )
    for line in level.T:
        rise = np.diff(np.maximum(line, np.percentile(line, 20)), prepend=line[0]).clip(
            0
        )
        power = np.abs(np.fft.rfft(rise - rise.mean(), 1 << 18))
        hertz = np.fft.rfftfreq(1 << 18, 1 / second)
        power[(hertz < 1 / LONGEST) | (hertz > 1 / SHORTEST)] = 0
        found.append(float(1 / hertz[power.argmax()]))
    return found


def same_beat(period: float, beats: list[float]) -> bool:
    return any(
        abs(period * up / (beat * down) - 1) < SAME_BEAT
        for beat in beats
        for up in MULTIPLES
        for down in MULTIPLES
        if 1 in (up, down)
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Ask the single strokes of every voice for a clock of "
            "their own and for the beat of the band; those that "
            "keep one are no noise."
        )
    )
    parser.add_argument("songs", type=Path)
    parser.add_argument("--folder", type=Path, default=pauses.DATA / "eyes" / "pauses")
    args = parser.parse_args()
    SETTINGS.check()
    pauses.idle()
    songs = {
        song["song"]: song["stems"]
        for song in json.loads(args.songs.read_text(encoding="utf-8"))
    }
    strokes = [
        json.loads(line)
        for line in (args.folder / "strokes.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    tracks, told = (defaultdict(list), [])
    for stroke in strokes:
        if stroke["kind"] in (*ALONE, "regular"):
            tracks[stroke["song"], stroke["track"]].append(stroke)
    known = {
        (song, "dry_lead"): why
        for song, why in zip(SETTINGS.numbered("known", 1, 2), KNOWN, strict=True)
    }
    for (song, name), own in tracks.items():
        times, group = (
            np.array([stroke["at"] for stroke in own]),
            np.unique([stroke["in"][0] for stroke in own], return_inverse=True)[1],
        )
        row = {
            "song": song,
            "track": name,
            "strokes": len(own),
            "regular": (song, name) in known,
            "why": known.get((song, name), ""),
        }
        if len(own) >= LEAST_STROKES and group.max() + 1 >= LEAST_PAUSES:
            period, strength, chance = own_clock(times, group)
            row.update(
                period=round(period, 4),
                strength=round(strength, 2),
                chance=round(chance, 2),
            )
            if strength / chance >= WITH_THE_BAND and (not row["regular"]):
                band = songs[song].get("instrumental")
                beats = (
                    band_beats(
                        sf.read(
                            pauses.DATA / band["file"], dtype="float32", always_2d=True
                        )[0].mean(1)
                    )
                    if band
                    else []
                )
                row["band"] = [round(beat, 4) for beat in beats]
                shared = same_beat(period, beats)
                row["regular"] = shared or strength / chance >= KEEPS_A_CLOCK
                row["why"] = (
                    "the beat of the band"
                    if shared
                    else "a clock of its own" if row["regular"] else ""
                )
        told.append(row)
    (args.folder / "clocks.json").write_text(
        json.dumps(told, indent=1), encoding="utf-8"
    )
    regular = {(row["song"], row["track"]) for row in told if row["regular"]}
    with (args.folder / "strokes.jsonl").open("w", encoding="utf-8") as out:
        for stroke in strokes:
            if stroke["kind"] in ALONE and (stroke["song"], stroke["track"]) in regular:
                stroke["kind"] = "regular"
            out.write(json.dumps(stroke) + "\n")
    emit("asked", sum("period" in row for row in told), "of", len(told), "tracks")
    for row in told:
        if row["regular"]:
            emit(row)


if __name__ == "__main__":
    main()
