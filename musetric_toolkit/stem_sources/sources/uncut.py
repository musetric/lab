# ruff: noqa: PLR2004
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile
from scipy.ndimage import uniform_filter1d

from musetric_toolkit.stem_sources.eyes import pauses
from musetric_toolkit.stem_sources.locations import STEM_PROJECT
from musetric_toolkit.stem_sources.output import emit
from musetric_toolkit.stem_sources.sources.table import BAND, by_voice, lines_of

HERE = STEM_PROJECT / "tools" / "sources"
RATE = 44100
LOWEST_HZ, HIGHEST_HZ, SMOOTH_BINS, SMOOTH_SAMPLES = (150, 9000, 41, 9)
BEFORE_S, LATEST_S, FAR_S = (0.002, 0.04, (0.06, 0.16))
LEAST_S, MOST_S, JOIN_S = (0.18, 1.6, 0.03)
QUIETEST_DB, COUNTS_DB, SILENT = (-58.0, -50.0, 1e-08)
SURE, TOP, SAME_MS = (15.0, 5.0, 1.0)
MOVED_S = 1.7


def part(path: Path, start: float, stop: float) -> np.ndarray:
    with soundfile.SoundFile(path) as opened:
        opened.seek(min(int(start * opened.samplerate), opened.frames))
        wave = opened.read(
            int((stop - start) * opened.samplerate), dtype="float32", always_2d=True
        ).mean(1)
    if opened.samplerate != RATE:
        raise ValueError(f"{path} has {opened.samplerate} samples a second")
    wanted = int((stop - start) * RATE)
    return np.pad(wave, (0, max(0, wanted - len(wave))))[:wanted]


def even(spectrum: np.ndarray, hertz: np.ndarray) -> np.ndarray:
    return (
        spectrum
        / (uniform_filter1d(np.abs(spectrum), SMOOTH_BINS) + 1e-09)
        * ((hertz > LOWEST_HZ) & (hertz < HIGHEST_HZ))
    )


def likeness(voice: np.ndarray, source: np.ndarray) -> tuple[float, float, float]:
    length = min(len(voice), len(source))
    size = 1 << int(np.ceil(np.log2(2 * length)))
    hertz, window = (np.fft.rfftfreq(size, 1 / RATE), np.hanning(length))
    ours, theirs = (
        even(np.fft.rfft(wave[:length] * window, size), hertz)
        for wave in (voice, source)
    )
    raw = np.abs(np.fft.irfft(ours * np.conj(theirs), size))
    before, latest, (first, last) = (
        int(BEFORE_S * RATE),
        int(LATEST_S * RATE),
        (int(edge * RATE) for edge in FAR_S),
    )

    def sides(line: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return (
            np.r_[line[-before:], line[:latest]],
            np.r_[line[first:last], line[-last:-first]],
        )

    near, far = sides(uniform_filter1d(raw, SMOOTH_SAMPLES))
    sure = float((near.max() - far.mean()) / (far.std() + 1e-12))
    near, far = sides(raw)
    top = near[near > TOP * np.sqrt(np.square(far).mean())]
    whole = (
        np.sqrt(np.square(np.abs(ours)).sum() * np.square(np.abs(theirs)).sum())
        * 2
        / size
    )
    return (
        sure,
        (int(near.argmax()) - before) / RATE * 1000,
        float(min(1.0, np.sqrt(np.square(top).sum()) / (whole + 1e-12))),
    )


def uncut(rows: list[dict]) -> list[tuple[float, float, list[str]]]:
    out = []
    for row in sorted(
        (row for row in rows if row["kind"] != "voice"), key=lambda row: row["from"]
    ):
        if (
            out
            and row["from"] - out[-1][1] < JOIN_S
            and (row["to"] - out[-1][0] < MOST_S)
        ):
            out[-1] = (
                out[-1][0],
                max(out[-1][1], row["to"]),
                [*out[-1][2], row["kind"]],
            )
        else:
            out.append((row["from"], row["to"], [row["kind"]]))
    return [
        (start, stop, kinds)
        for start, stop, kinds in out
        if stop - start >= LEAST_S and set(kinds) != {"tail"}
    ]


def one_delay(finds: list[dict]) -> list[dict]:
    pairs = defaultdict(list)
    for find in finds:
        pairs[find["song"], find["voice"], find["source"]].append(find)
    return [
        find
        for pair in pairs.values()
        for find in pair
        if any(
            other is not find
            and abs(other["delay_ms"] - find["delay_ms"]) <= SAME_MS
            and (not repeated(other, find))
            for other in pair
        )
    ]


def repeated(one: dict, other: dict) -> bool:
    lengths = [find["to"] - find["from"] for find in (one, other)]
    return (
        abs(lengths[0] - lengths[1]) < 0.05
        and abs(one["level_db"] - other["level_db"]) < 1.5
    )


def main() -> None:  # noqa: C901
    parser = argparse.ArgumentParser(
        description=(
            "places outside the singing where the band or another "
            "voice is left in a cleaned voice; a place counts when "
            "another of the same pair has the same delay"
        )
    )
    parser.add_argument("--songs", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--built", type=Path, required=True)
    parser.add_argument("--map", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    pauses.idle()
    built, mapped = (
        {row["song"]: row for row in lines_of(args.built)},
        by_voice(lines_of(args.map)),
    )
    finds, chance, asked = ([], [], 0)
    for song in json.loads(args.songs.read_text(encoding="utf-8")):
        name, stems, files = (song["song"], song["stems"], built[song["song"]]["files"])
        loud = {row["voice"]: row["loud_db"] for row in built[name]["voices"]}
        for voice in stems:
            if voice == BAND or loud[voice] is None:
                continue
            clean = args.root / (files.get(f"{voice}.cleaned") or stems[voice])["file"]
            for start, stop, kinds in uncut(mapped[name, voice]):
                if any(
                    (
                        first <= start and stop <= last
                        for first, last in song.get("skipped", ())
                    )
                ):
                    continue
                wave = part(clean, start, stop)
                level = 10 * np.log10(np.square(wave).mean() + 1e-14) - loud[voice]
                if level < QUIETEST_DB:
                    continue
                asked, best = (asked + 1, None)
                for source in stems:
                    if source == voice:
                        continue
                    at_once, moved = (
                        part(
                            args.root / stems[source]["file"], start + late, stop + late
                        )
                        for late in (0.0, MOVED_S)
                    )
                    if np.square(moved).mean() > SILENT:
                        chance.append(likeness(wave, moved)[0])
                    if np.square(at_once).mean() > SILENT:
                        best = max(best or (0.0,), (*likeness(wave, at_once), source))
                if best and best[0] > SURE:
                    sure, delay, share, source = best
                    finds.append(
                        {
                            "song": name,
                            "voice": voice,
                            "source": source,
                            "from": round(start, 2),
                            "to": round(stop, 2),
                            "about_db": round(
                                float(level + 20 * np.log10(share + 1e-06)), 1
                            ),
                            "delay_ms": round(delay, 1),
                            "level_db": round(float(level), 1),
                            "sure": round(sure, 1),
                            "the_map_said": "+".join(dict.fromkeys(kinds)),
                        }
                    )
    kept = one_delay(finds)
    args.out.write_text(
        json.dumps(kept, indent=1) + "\n", encoding="utf-8", newline="\n"
    )
    over = [find for find in kept if find["about_db"] > COUNTS_DB]
    emit(
        json.dumps(
            {
                "asked": asked,
                "alike": len(finds),
                "alike by chance": sum(sure > SURE for sure in chance),
                "with a shared delay": len(kept),
                "of them over -50 dB": len(over),
                "seconds": round(sum(find["to"] - find["from"] for find in over), 1),
            }
        )
    )


if __name__ == "__main__":
    main()
