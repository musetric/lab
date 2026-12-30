from __future__ import annotations

import argparse
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from musetric_toolkit.stem_sources.locations import FFMPEG
from musetric_toolkit.stem_sources.output import emit

RATE = 16000
FRAME = 4096
LONG = 2 * FRAME
HOP = FRAME // 2
SIDE = (LONG - FRAME) // 2
STEP_SECONDS = HOP / RATE
UNDER_VOICE_DB = 25.0
LOUD_DB = 20.0
SILENCE = 1e-05
SOUNDS = 0.001
LEAST_PAUSE = 12
LEAST_FRAMES = 60
EDGES_HZ = (120, 200, 300, 450, 700, 1000, 1400, 1900, 2500, 3300, 4300, 5700, 7500)
WIDE = ((0, 4), (4, 8), (8, 12))
DELAY_SECONDS = (-0.016, 0.112)
PEAK = 256
BEFORE, AFTER = (64, 704)
TAPS = BEFORE + PEAK + AFTER
STEADIED = (0.01, 0.1, 1.0, 10.0)
HALF_FRAMES = 16
SHIFTS_SECONDS = tuple(
    sign * (3.1 + 1.37 * step) for step in range(16) for sign in (1, -1)
)
LEVEL_SHIFTS = 4
LEAST_SCORE = 12.0
LEAST_AT_A_KNOWN_DELAY = 6.0
SAME_DELAY = round(0.006 * RATE)
NEAR_FRAMES = 5
PLACE_SECONDS = (3.0, 4.0, 5.0)
MOST_PLACES = 8
LEAST_OF_THE_BEST = 0.05
LEAST_NOTES = 5.0
NOTES_HZ = (250, 3000)
AROUND_NOTE = 7
MOST_OVER_DB = 12
FAR_SECONDS = (2.6, 40.0)
NEAR_STEPS = 2
VOICES = ("dry_lead", "double_harmony", "backing", "voices")
BAND = "instrumental"
SOURCES = (BAND, "dry_lead", "double_harmony", "backing")
HERTZ = np.fft.rfftfreq(LONG, 1 / RATE)
USED = (EDGES_HZ[0] <= HERTZ) & (EDGES_HZ[-1] > HERTZ)
NARROW = np.digitize(HERTZ[USED], EDGES_HZ) - 1
STARTS = np.flatnonzero(np.diff(NARROW, prepend=-1))
SIZES = np.diff(np.append(STARTS, len(NARROW)))
IN_WIDE = [(low <= NARROW) & (high > NARROW) for low, high in WIDE]
FIRST_LAG, LAST_LAG = (round(seconds * RATE) for seconds in DELAY_SECONDS)


def read(ffmpeg: str, path: Path) -> np.ndarray:
    command = [
        ffmpeg,
        "-v",
        "error",
        "-i",
        str(path),
        "-ac",
        "1",
        "-ar",
        str(RATE),
        "-f",
        "f32le",
        "-",
    ]
    return np.frombuffer(
        subprocess.run(command, capture_output=True, check=True).stdout,  # noqa: S603
        np.float32,
    )


def framed(wave: np.ndarray, count: int, size: int) -> np.ndarray:
    kept = wave[: count * HOP + FRAME]
    padded = np.zeros(count * HOP + 2 * LONG, np.float32)
    padded[LONG : LONG + len(kept)] = kept
    return np.lib.stride_tricks.as_strided(
        padded[LONG - (size - FRAME) // 2 :],
        (count, size),
        (HOP * padded.itemsize, padded.itemsize),
    )


def source_spectra(wave: np.ndarray, count: int) -> np.ndarray:
    edge = np.sin(np.linspace(0, np.pi / 2, 512)) ** 2
    window = np.concatenate([edge, np.ones(LONG - 1024), edge[::-1]]).astype(np.float32)
    return np.fft.rfft(framed(wave, count, LONG) * window)[:, USED].astype(np.complex64)


def voice_spectra(wave: np.ndarray, count: int) -> np.ndarray:
    frames = framed(wave, count, FRAME) * np.hanning(FRAME).astype(np.float32)
    return np.fft.rfft(np.pad(frames, ((0, 0), (SIDE, SIDE))))[:, USED].astype(
        np.complex64
    )


def level(wave: np.ndarray, count: int) -> np.ndarray:
    return np.sqrt((framed(wave, count, FRAME) ** 2).mean(1))


def decibels(ratio: float) -> float:
    return round(float(20 * np.log10(max(ratio, 1e-09))), 1)


class Voice:

    def __init__(self, wave: np.ndarray, count: int):
        self.wave = wave
        self.level = level(wave, count)
        sounds = self.level > SOUNDS
        self.loud = (
            float(np.percentile(self.level[sounds], 90))
            if sounds.any()
            else float(self.level.max())
        )
        parts = np.sqrt((framed(wave, count, FRAME).reshape(count, 8, -1) ** 2).mean(2))
        self.alive = parts.min(1) > SILENCE
        self.pause = self.alive & (
            parts.max(1) < self.loud * 10 ** (-UNDER_VOICE_DB / 20)
        )
        self.sings = self.level > self.loud * 10 ** (-LOUD_DB / 20)
        self.spectra = voice_spectra(wave, count)
        power = np.abs(self.spectra) ** 2
        still = (
            np.median(power[self.pause], 0)
            if self.pause.sum() >= LEAST_PAUSE
            else (
                np.percentile(power[self.alive], 20, 0)
                if self.alive.any()
                else power[0]
            )
        )
        self.still = np.maximum(still, 1e-10)
        self.over_still = np.add.reduceat(power / self.still, STARTS, 1) / SIZES

    def without_me(self, source: np.ndarray) -> np.ndarray:
        mine = self.spectra[self.sings]
        path = (source[self.sings] * mine.conj()).sum(0) / np.maximum(
            (np.abs(mine) ** 2).sum(0), 1e-30
        )
        return source - path * self.spectra


def by_delay(spectrum: np.ndarray) -> np.ndarray:
    whole = np.zeros(LONG // 2 + 1, np.complex128)
    whole[USED] = spectrum
    return np.roll(np.fft.irfft(whole, LONG), -FIRST_LAG)


def power_through(path: np.ndarray, cross: np.ndarray, table: np.ndarray) -> float:
    return max(float(path @ cross), 0.0) ** 2 / max(float(path @ table @ path), 1e-30)


class Pair:

    def __init__(self, voice: Voice, source: np.ndarray, rows: np.ndarray):
        self.voice, self.source, self.rows = (voice, source, rows)
        quiet = voice.over_still[rows]
        self.weight = np.repeat(
            1 / np.maximum(quiet, np.percentile(quiet, 10, 0)), SIZES, 1
        ).astype(np.float32)
        self.weighted = voice.spectra[rows] * self.weight
        self.power = (np.abs(voice.spectra[rows]) ** 2 * self.weight).sum(0)
        self.across = {shift: self.moved(shift) for shift in (0.0, *SHIFTS_SECONDS)}

    def moved(self, shift: float) -> tuple[np.ndarray, np.ndarray]:
        theirs = self.source[
            (self.rows + round(shift / STEP_SECONDS)) % len(self.source)
        ]
        return (
            (self.weighted * theirs.conj()).sum(0),
            (np.abs(theirs) ** 2 * self.weight).sum(0),
        )

    def peaks(self, shift: float) -> np.ndarray:
        cross, other = self.across[shift]
        same = cross / np.sqrt(np.maximum(self.power * other, 1e-30))
        found = []
        for band in IN_WIDE:
            total = np.cumsum(
                np.concatenate(
                    [
                        [0.0],
                        by_delay(np.where(band, same, 0))[: LAST_LAG - FIRST_LAG] ** 2,
                    ]
                )
            )
            found.append(total[PEAK:] - total[:-PEAK])
        return np.array(found)

    def scores(self) -> tuple[float, np.ndarray, int]:
        real, moved = (
            self.peaks(0.0),
            np.array([self.peaks(shift) for shift in SHIFTS_SECONDS]),
        )
        usual = np.maximum(np.median(moved.max(2), 0), 1e-30)
        height = (real / usual[:, None]).sum(0)
        chance = (moved / usual[None, :, None]).sum(1).max(1)
        middle, low = np.percentile(chance, [50, 16])
        spread = max((middle - low) / 0.972, 1e-09)
        base = middle - 0.3665 * spread
        return (
            float((height.max() - base) / spread),
            (chance - base) / spread,
            FIRST_LAG + int(height.argmax()),
        )

    def sums(
        self, shift: float, delay: int, own: np.ndarray, half: int
    ) -> tuple[np.ndarray, np.ndarray]:
        inside = np.arange(len(self.rows)) // HALF_FRAMES % 2 == half
        rows = (self.rows[inside] + round(shift / STEP_SECONDS)) % len(self.source)
        theirs = self.source[rows].conj()
        cross = by_delay((self.weighted[inside] * theirs).sum(0))
        alike = by_delay((own[rows] * self.weight[inside] * theirs).sum(0))
        steps = np.arange(TAPS)
        apart = np.abs(steps[:, None] - steps[None, :])
        table = (
            alike[(apart - FIRST_LAG) % LONG] + alike[(-apart - FIRST_LAG) % LONG]
        ) / 2
        return (cross[(delay - BEFORE - FIRST_LAG + steps) % LONG], table)

    def path(
        self, shift: float, delay: int, own: np.ndarray
    ) -> tuple[np.ndarray, float]:
        (cross, table), (other_cross, other_table) = (
            self.sums(shift, delay, own, half) for half in (0, 1)
        )
        even = np.eye(TAPS) * (table[0, 0] + other_table[0, 0]) / 2
        tried = []
        for steady in STEADIED:
            here, there = (
                np.linalg.solve(table + even * steady, cross),
                np.linalg.solve(other_table + even * steady, other_cross),
            )
            tried.append(
                (
                    power_through(here, other_cross, other_table)
                    + power_through(there, cross, table),
                    steady,
                )
            )
        power, steady = max(tried)
        whole = table + other_table
        found = np.linalg.solve(whole + 2 * even * steady, cross + other_cross)
        return (
            found * np.sqrt(power / max(float(found @ whole @ found), 1e-30)),
            power / max(self.voice_power(), 1e-30),
        )

    def voice_power(self) -> float:
        return (
            float((self.weighted * self.voice.spectra[self.rows].conj()).real.sum())
            * 2
            / LONG
        )


def through(path: np.ndarray, delay: int, wave: np.ndarray, length: int) -> np.ndarray:
    size = 1 << int(np.ceil(np.log2(len(wave) + len(path) + LONG)))
    made = np.fft.irfft(np.fft.rfft(wave, size) * np.fft.rfft(path, size), size)
    made = np.roll(made, delay - BEFORE)[:length]
    return np.pad(made, (0, length - len(made))).astype(np.float32)


def places(
    heard: np.ndarray, loud: np.ndarray, rows: np.ndarray, seconds: float
) -> list[dict]:
    total = np.concatenate([[0.0], np.cumsum(heard)])
    found = []
    for length in PLACE_SECONDS:
        size = round(length / STEP_SECONDS)
        if len(total) > size:
            found += [
                (value / np.sqrt(length), start * STEP_SECONDS, length)
                for start, value in enumerate(total[size:] - total[:-size])
            ]
    chosen, best = ([], max(found, default=(0.0,))[0])
    for value, start, length in sorted(found, reverse=True):
        if len(chosen) == MOST_PLACES or value <= best * LEAST_OF_THE_BEST:
            break
        end = min(start + length, seconds)
        if all(end + 1 < other["from"] or start > other["to"] + 1 for other in chosen):
            inside = rows[(rows * STEP_SECONDS >= start) & (rows * STEP_SECONDS < end)]
            if len(inside):
                chosen.append(
                    {
                        "from": round(start, 1),
                        "to": round(end, 1),
                        "db": decibels(float(np.sqrt((loud[inside] ** 2).mean()))),
                    }
                )
    return chosen


class Leak:

    def __init__(self, voice: Voice, path: np.ndarray, wave: np.ndarray, delay: int):
        count = len(voice.level)
        self.voice = voice
        self.made = through(path, delay, wave, count * HOP + FRAME)
        self.spectra = voice_spectra(self.made, count)
        self.level = level(self.made, count)

    def heard(self, rows: np.ndarray) -> np.ndarray:
        ours, theirs = (self.voice.spectra[rows], self.spectra[rows])
        near = np.ones(NEAR_FRAMES)
        spread = []
        for value in (
            (ours * theirs.conj()).real,
            np.abs(ours) ** 2,
            np.abs(theirs) ** 2,
        ):
            line = np.zeros(len(self.level))
            line[rows] = (value / self.voice.still).sum(1)
            spread.append(np.convolve(line, near, "same"))
        alike = np.clip(
            spread[0] / np.sqrt(np.maximum(spread[1] * spread[2], 1e-30)), 0, None
        )
        heard = np.zeros(len(self.level))
        heard[rows] = (alike * self.level)[rows]
        return heard


def told(
    pair: Pair, wave: np.ndarray, delay: int, sounds: np.ndarray, seconds: float
) -> dict:
    voice = pair.voice
    everywhere = np.flatnonzero(voice.alive & sounds)
    paused = np.flatnonzero(voice.pause & sounds)
    rows = paused if len(paused) >= LEAST_PAUSE else everywhere
    own = voice_spectra(wave, len(voice.level))
    path, share = pair.path(0.0, delay, own)
    chances = [
        pair.path(shift, delay, own)[1] for shift in SHIFTS_SECONDS[:LEVEL_SHIFTS]
    ]
    leak = Leak(voice, path, wave, delay)
    size = float(np.sqrt((leak.level[rows] ** 2).mean()))
    return {
        "db": decibels(size / voice.loud) if size else None,
        "share": round(share, 4),
        "chance": round(float(np.median(chances)), 4),
        "places": places(
            leak.heard(everywhere), leak.level / voice.loud, everywhere, seconds
        ),
    }


def notes(spectra: np.ndarray, rows: np.ndarray) -> np.ndarray:
    note = np.floor(12 * np.log2(HERTZ[USED] / NOTES_HZ[0])).astype(int)
    count = int(12 * np.log2(NOTES_HZ[1] / NOTES_HZ[0]))
    strength = 10 * np.log10(
        np.stack(
            [(np.abs(spectra[:, note == one]) ** 2).mean(1) for one in range(count)], 1
        )
        + 1e-09
    )
    side = AROUND_NOTE // 2
    padded = np.concatenate(
        [
            [[0.0]] * len(strength),
            np.cumsum(np.pad(strength, ((0, 0), (side, side)), "edge"), 1),
        ],
        1,
    )
    over = strength - (padded[:, AROUND_NOTE:] - padded[:, :-AROUND_NOTE]) / AROUND_NOTE
    return np.clip(over - np.median(over[rows], 0), -MOST_OVER_DB, MOST_OVER_DB)


def same_notes(
    voice: np.ndarray, band: np.ndarray, rows: np.ndarray
) -> tuple[float, int]:
    steps = np.arange(
        -round(FAR_SECONDS[1] / STEP_SECONDS), round(FAR_SECONDS[1] / STEP_SECONDS) + 1
    )
    alike = []
    for step in steps:
        theirs = band[(rows + step) % len(band)]
        alike.append(
            (voice[rows] * theirs).sum()
            / np.sqrt(max((voice[rows] ** 2).sum() * (theirs**2).sum(), 1e-09))
        )
    alike = np.array(alike)
    far, near = (
        alike[np.abs(steps) * STEP_SECONDS > FAR_SECONDS[0]],
        np.where(np.abs(steps) <= NEAR_STEPS, alike, -1),
    )
    middle = np.median(far)
    return (
        float(
            (near.max() - middle) / max(1.4826 * np.median(np.abs(far - middle)), 1e-09)
        ),
        int(steps[near.argmax()]),
    )


def other_music(
    voice: Voice, band: np.ndarray, sounds: np.ndarray, seconds: float
) -> dict:
    rows = np.flatnonzero(voice.pause & sounds)
    if len(rows) < LEAST_PAUSE:
        return {"score": None, "found": False}
    ours, theirs = (notes(voice.spectra, rows), notes(band, np.flatnonzero(sounds)))
    score, step = same_notes(ours, theirs, rows)
    row = {
        "score": round(score, 1),
        "among": "pauses",
        "seconds": round(len(rows) * STEP_SECONDS, 1),
        "found": score >= LEAST_NOTES,
    }
    if row["found"]:
        size = np.sqrt((voice.level[rows] ** 2).mean()) / voice.loud
        heard = np.zeros(len(voice.level))
        heard[rows] = (
            np.clip((ours[rows] * theirs[(rows + step) % len(theirs)]).mean(1), 0, None)
            * voice.level[rows]
        )
        row.update(
            {
                "db": decibels(float(size)),
                "share": None,
                "chance": None,
                "places": places(heard, voice.level / voice.loud, rows, seconds),
            }
        )
    return row


def of_waves(song: str, waves: dict[str, np.ndarray]) -> list[dict]:  # noqa: C901
    count = max(len(wave) for wave in waves.values()) // HOP - 1
    spectra = {
        name: source_spectra(waves[name], count) for name in SOURCES if name in waves
    }
    sounds = {name: level(waves[name], count) > SOUNDS for name in spectra}
    pairs, others = ([], [])
    for track in VOICES:
        if track not in waves:
            continue
        voice = Voice(waves[track], count)
        if BAND in spectra:
            others.append(
                {
                    "song": song,
                    "track": track,
                    "source": "other",
                    **other_music(
                        voice, spectra[BAND], sounds[BAND], len(waves[track]) / RATE
                    ),
                }
            )
        for source in spectra:  # noqa: PLC0206
            if source == track:
                continue
            clean = voice.without_me(spectra[source])
            tries = []
            for among, frames, least in (
                ("pauses", voice.pause, LEAST_PAUSE),
                ("everywhere", voice.alive, LEAST_FRAMES),
            )[: 2 if source == BAND else 1]:
                rows = np.flatnonzero(frames & sounds[source])
                if len(rows) >= least:
                    pair = Pair(voice, clean, rows)
                    score, _, delay = pair.scores()
                    tries.append((score, delay, among, pair))
            asked = {"song": song, "track": track, "source": source}
            if not tries:
                pairs.append(({**asked, "score": None}, None))
                continue
            score, delay, among, pair = max(tries, key=lambda one: one[0])
            pairs.append(
                (
                    {
                        **asked,
                        "score": round(score, 1),
                        "delay_ms": round((delay + PEAK / 2) / RATE * 1000, 1),
                        "among": among,
                        "seconds": round(len(pair.rows) * STEP_SECONDS, 1),
                    },
                    (pair, delay),
                )
            )
    sure = [found[1] for row, found in pairs if found and row["score"] >= LEAST_SCORE]
    rows = []
    for row, found in pairs:
        known = found is not None and any(
            abs(found[1] - delay) <= SAME_DELAY for delay in sure
        )
        row["found"] = found is not None and (
            row["score"] >= LEAST_SCORE
            or (known and row["score"] >= LEAST_AT_A_KNOWN_DELAY)
        )
        if row["found"]:
            row.update(
                told(
                    found[0],
                    waves[row["source"]],
                    found[1],
                    sounds[row["source"]],
                    len(waves[row["track"]]) / RATE,
                )
            )
        rows.append(row)
    explained = {row["track"] for row in rows if row["found"] and row["source"] == BAND}
    for row in others:
        row["found"] = row["found"] and row["track"] not in explained
    return rows + others


def of_song(task: tuple[str, str, dict]) -> list[dict]:
    ffmpeg, root, song = task
    return of_waves(
        song["song"],
        {
            name: read(ffmpeg, Path(root) / stem["file"])
            for name, stem in song["stems"].items()
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Which other stem is heard in each voice, such as the "
            "music of the singer's headphones: a sound that comes "
            "at one fixed delay after that stem, and not after the "
            "same stem moved by several seconds."
        )
    )
    parser.add_argument("--songs", type=Path, required=True)
    parser.add_argument(
        "--root",
        type=Path,
        required=True,
        help="the folder with the data of all rounds",
    )
    parser.add_argument("--ffmpeg", default=FFMPEG)
    parser.add_argument("--out", type=Path, required=True, help="what was found")
    parser.add_argument(
        "--all", type=Path, help="every pair with its score, found or not"
    )
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    songs = json.loads(args.songs.read_text(encoding="utf-8"))
    with ProcessPoolExecutor(args.workers) as pool:
        rows = [
            row
            for rows in pool.map(
                of_song, [(args.ffmpeg, str(args.root), song) for song in songs]
            )
            for row in rows
        ]
    found = [row for row in rows if row["found"]]
    for path, kept in ((args.out, found), (args.all, rows)):
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(
                json.dumps(kept, indent=1) + "\n", encoding="utf-8", newline="\n"
            )
    emit(len(songs), "songs,", len(rows), "pairs,", len(found), "found")


if __name__ == "__main__":
    main()
