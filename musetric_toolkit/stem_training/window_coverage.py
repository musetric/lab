from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from musetric_toolkit.stem_training.manifest import DATA, checked_file, say
from musetric_toolkit.stem_training.song_unet import RATE

FRAMES_PER_SECOND = 20
WINDOW = round(10.98 * FRAMES_PER_SECOND)
MINIMUM = 3 * FRAMES_PER_SECOND
REACH = 2048 / RATE


def levels(path: Path) -> np.ndarray:
    samples, rate = sf.read(path, always_2d=True, dtype="float32")
    frame = rate // FRAMES_PER_SECOND
    if rate != RATE or len(samples) < frame:
        raise ValueError("Expected audio at 44100 Hz and at least 50 ms")
    mono = samples.mean(1)
    blocks = mono[: len(mono) // frame * frame].reshape(-1, frame)
    return 10 * np.log10(np.square(blocks).mean(1) + 1e-20)


def mask(n: int, intervals: list, reach: float = 0.0) -> np.ndarray:
    rejected = np.zeros(n, bool)
    for start, end, *_ in intervals:
        if not 0 <= start < end:
            raise ValueError("Expected ordered nonnegative seconds")
        first = max(0, int(np.floor((start - reach) * FRAMES_PER_SECOND)))
        last = int(np.ceil((end + reach) * FRAMES_PER_SECOND))
        rejected[first:last] = True
    return rejected


def windows(active: np.ndarray, excluded: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    kept = np.r_[0, np.cumsum(active & ~excluded)]
    omitted = np.r_[0, np.cumsum(excluded)]
    whole, some = np.zeros((2, len(active)), bool)
    for first in range(max(1, len(active) - WINDOW + 1)):
        last = min(len(active), first + WINDOW)
        if omitted[first] == omitted[last]:
            whole[first:last] = True
        if kept[last] - kept[first] >= MINIMUM:
            some[first:last] = True
    return whole, some


def coverage(
    level: dict[str, np.ndarray], notes: dict[str, dict], reject_soft: bool
) -> list[dict]:
    if not level or level.keys() != notes.keys():
        raise ValueError("Each vocal stem requires its own annotation")
    frames = max(map(len, level.values()))
    active, held, own, volume = {}, {}, {}, {}
    for name, values in level.items():
        row = notes[name]
        db = np.pad(values, (0, frames - len(values)), constant_values=-200)
        volume[name] = db
        threshold = np.quantile(db[db > db.max() - 40], 0.95) - 40
        active[name] = mask(frames, row["singing"]) & (db > threshold)
        own[name] = mask(frames, row["singing_out"], REACH)
        if reject_soft:
            own[name] |= mask(frames, row["soft_by_the_band"], REACH)
        held[name] = own[name] | mask(frames, row["rests_out"], REACH)
    singing = np.any(list(active.values()), 0)
    rejected = np.any(list(held.values()), 0)
    whole, some = windows(singing, rejected)
    result = []
    for name, heard in active.items():
        if heard.sum() < FRAMES_PER_SECOND:
            continue
        parts = np.digitize(
            volume[name], np.quantile(volume[name][heard], (0.25, 0.5, 0.75))
        )
        eligible = heard & ~rejected
        subsets = dict(
            sung=heard,
            alone=heard & ~own[name],
            counts=eligible,
            whole=eligible & whole,
            some=eligible & some,
        )
        result.append(
            dict(
                stem=name,
                soft_out=reject_soft,
                rest=int((~singing).sum()),
                rest_counts=int((~singing & ~rejected).sum()),
                **{
                    key: np.bincount(parts[where], minlength=4).tolist()
                    for key, where in subsets.items()
                },
            )
        )
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Count usable 50 ms frames by vocal level quartile and window eligibility."  # noqa: E501
    )
    parser.add_argument("songs", type=Path)
    parser.add_argument(
        "marks", type=Path, help="One file named SONG.STEM.json per vocal stem"
    )
    args = parser.parse_args(argv)
    for song in json.loads(args.songs.read_text(encoding="utf-8")):
        level, notes = {}, {}
        for name, pin in song["stems"].items():
            if name == "instrumental":
                continue
            mark = checked_file(args.marks, {"file": f"{song['song']}.{name}.json"})
            row = json.loads(mark.read_text(encoding="utf-8"))
            if row["of"] != pin["sha256"]:
                raise ValueError(f"Wrong recording for {mark.name}")
            notes[name] = row
            level[name] = levels(checked_file(DATA, pin))
        if level:
            for mode in (True, False):
                for entry in coverage(level, notes, mode):
                    say(json.dumps(dict(song=song["song"], **entry)))


if __name__ == "__main__":
    main()
