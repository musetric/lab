# ruff: noqa: PLR2004
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, resample_poly, sosfilt

from musetric_toolkit.stem_sources.eyes import pauses
from musetric_toolkit.stem_sources.eyes.pauses import (
    CENTRES,
    EDGES,
    FRAMES,
    HOP,
    LONG,
    RATE,
    SHORT,
    SPLIT_HZ,
    runs,
)
from musetric_toolkit.stem_sources.locations import STEM_PROJECT
from musetric_toolkit.stem_sources.output import emit
from musetric_toolkit.stem_sources.rounds import bleed

HERE = STEM_PROJECT / "tools" / "eyes"
BESIDE_SECONDS, FADE_SECONDS, AFTER_SINGING = (0.02, 0.01, 0.3)
STRICT, WIDE = (("steady",), ("steady", "tail", "unknown", "edit"))
LEAST_OPEN, LEAST_ROWS, LEAST_FRAMES = (0.4, 8, 60)
LOWEST_HZ, HIGHEST_HZ, DEEP_DB = (120, 12000, 60.0)
PLANTED_DELAY_SECONDS, PLANTED_TO_HZ = (0.02, 7500)
LAGS = tuple(range(-4, 17, 2))
SHIFTS = tuple(
    sign * round(FRAMES * (3.1 + 1.37 * step)) for step in range(20) for sign in (1, -1)
)
LEVEL_CLIP, LOUD_SHARE = (12.0, 25)
BANDS = (CENTRES >= LOWEST_HZ) & (CENTRES < HIGHEST_HZ)


def read(path: Path) -> np.ndarray:
    wave, rate = sf.read(path, dtype="float32", always_2d=True)
    wave = wave.mean(1)
    return wave if rate == RATE else resample_poly(wave, RATE, rate).astype("float32")


def open_places(
    rows: list[dict], kinds: tuple[str, ...], singing_ends: bool
) -> list[tuple[float, float]]:
    out = []
    for row in rows:
        if row["kind"] not in kinds:
            continue
        start, stop = (row["from"] + BESIDE_SECONDS, row["to"] - BESIDE_SECONDS)
        if singing_ends and row["in"][0] > 0:
            start = max(start, row["in"][0] + AFTER_SINGING)
        if stop - start > 3 * FADE_SECONDS:
            out.append((start, stop))
    return out


def mask_of(places: list[tuple[float, float]], length: int, rate: int) -> np.ndarray:
    mask, fade = (np.zeros(length, "float32"), round(FADE_SECONDS * rate))
    edge = np.sin(np.linspace(0, np.pi / 2, fade)) ** 2
    for start, stop in places:
        first, last = (round(start * rate), min(round(stop * rate), length))
        if last - first > 2 * fade:
            mask[first:last] = 1
            mask[first : first + fade], mask[last - fade : last] = (edge, edge[::-1])
    return mask


def levels(wave: np.ndarray, loud: float) -> np.ndarray:
    count, split = (len(wave) // HOP, int(np.searchsorted(CENTRES, SPLIT_HZ)))
    power = np.concatenate(
        [
            pauses.powers(wave, LONG, count, EDGES[: split + 1]),
            pauses.powers(wave, SHORT, count, EDGES[split:]),
        ],
        axis=1,
    )
    return 10 * np.log10(power[:, BANDS] / loud + 1e-14)


def score_of(real: float, chance: np.ndarray) -> float:
    middle, low = np.percentile(chance, [50, 16])
    return float((real - middle) / max(middle - low, 1e-09))


def moves_together(
    voice: np.ndarray, band: np.ndarray, open_: np.ndarray
) -> dict | None:
    count = min(len(voice), len(open_))
    stretches = [
        (start, stop) for start, stop in runs(open_[:count]) if stop - start >= 8
    ]
    rows = (
        np.concatenate([np.arange(start, stop) for start, stop in stretches])
        if stretches
        else np.zeros(0, int)
    )
    if len(rows) < LEAST_FRAMES:
        return None
    sizes = np.array([stop - start for start, stop in stretches])
    starts = np.concatenate([[0], np.cumsum(sizes)[:-1]])

    def moving(values: np.ndarray) -> np.ndarray:
        return np.clip(
            values
            - np.repeat(np.add.reduceat(values, starts) / sizes[:, None], sizes, 0),
            -LEVEL_CLIP,
            LEVEL_CLIP,
        )

    ours = moving(voice[rows])
    ours /= np.sqrt((ours**2).sum(0) + 1e-09)
    heard = np.maximum(band, np.percentile(band, 95) - DEEP_DB)

    def alike(shift: int) -> tuple[float, int]:
        found = []
        for lag in LAGS:
            theirs = moving(heard[(rows - lag + shift) % len(heard)])
            found.append(
                float(
                    (ours * theirs / np.sqrt((theirs**2).sum(0) + 1e-09)).sum(0).mean()
                )
            )
        return (max(found), LAGS[int(np.argmax(found))])

    real, lag = alike(0)
    chance = np.array([alike(shift)[0] for shift in SHIFTS])
    theirs, power = (heard[(rows - lag) % len(heard)], 10 ** (voice[rows] / 10))
    low, high = np.percentile(theirs, [LOUD_SHARE, 100 - LOUD_SHARE], axis=0)
    with_it, without = (
        (power * mask).sum(0) / np.maximum(mask.sum(0), 1)
        for mask in (theirs >= high, theirs <= low)
    )
    more = with_it - without
    return {
        "score": round(score_of(real, chance), 1),
        "alike": round(real, 4),
        "chance": [round(float(np.percentile(chance, share)), 4) for share in (50, 95)],
        "lag_ms": lag * 10,
        "seconds": round(len(rows) / FRAMES, 1),
        "more_db": [
            (
                round(float(10 * np.log10(1 + value / base)), 1)
                if base > 0 and value > -base
                else None
            )
            for value, base in zip(more, without, strict=False)
        ],
    }


class Masked(bleed.Voice):

    def __init__(self, wave: np.ndarray, mask: np.ndarray, count: int):
        super().__init__(wave, count)
        self.singing_spectra = self.spectra
        shape = np.hanning(bleed.FRAME).astype("float32") ** 2
        open_ = (bleed.framed(mask, count, bleed.FRAME) ** 2 * shape).sum(
            1
        ) / shape.sum()
        self.rows = np.flatnonzero((open_ >= LEAST_OPEN) & self.alive)
        scale = np.zeros(count, "float32")
        scale[self.rows] = 1 / np.sqrt(open_[self.rows])
        self.spectra = bleed.voice_spectra(wave * mask, count) * scale[:, None]
        power = np.abs(self.spectra) ** 2
        self.still = np.maximum(
            np.median(power[self.rows], 0) if len(self.rows) else power[0], 1e-12
        )
        self.over_still = (
            np.add.reduceat(power / self.still, bleed.STARTS, 1) / bleed.SIZES
        )

    def without_me(self, source: np.ndarray) -> np.ndarray:
        mine = self.singing_spectra[self.sings]
        path = (source[self.sings] * mine.conj()).sum(0) / np.maximum(
            (np.abs(mine) ** 2).sum(0), 1e-30
        )
        return source - path * self.singing_spectra


def predicted(
    wave: np.ndarray,
    band: np.ndarray,
    places: list[tuple[float, float]],
    worth: float = -np.inf,
) -> dict | None:
    count = max(len(wave), len(band)) // bleed.HOP - 1
    voice = Masked(wave, mask_of(places, len(wave), bleed.RATE), count)
    spectra, sounds = (
        bleed.source_spectra(band, count),
        bleed.level(band, count) > bleed.SOUNDS,
    )
    rows = voice.rows[sounds[voice.rows]]
    if len(rows) < LEAST_ROWS:
        return None
    pair = bleed.Pair(voice, voice.without_me(spectra), rows)
    score, _, delay = pair.scores()
    found = {
        "score": round(score, 1),
        "delay_ms": round((delay + bleed.PEAK / 2) / bleed.RATE * 1000, 1),
        "seconds": round(len(rows) * bleed.STEP_SECONDS, 1),
    }
    if not np.isfinite(score):
        return None
    if score < worth:
        return found
    try:
        path, share = pair.path(0.0, delay, bleed.voice_spectra(band, count))
        chances = [
            pair.path(shift, delay, bleed.voice_spectra(band, count))[1]
            for shift in bleed.SHIFTS_SECONDS[: bleed.LEVEL_SHIFTS]
        ]
    except np.linalg.LinAlgError:
        return {**found, "share": None}
    leak = bleed.voice_spectra(
        bleed.through(path, delay, band, count * bleed.HOP + bleed.FRAME), count
    )[rows]
    within = float((np.abs(leak) ** 2).sum()) / max(
        float((np.abs(voice.spectra[rows]) ** 2).sum()), 1e-30
    )
    singing = float(np.median((np.abs(voice.singing_spectra[voice.sings]) ** 2).sum(1)))
    return {
        **found,
        "share": round(share, 4),
        "chance": round(float(np.median(chances)), 4),
        "under_noise_db": round(float(10 * np.log10(max(within, 1e-12))), 1),
        "under_voice_db": round(
            float(
                10
                * np.log10(
                    max(
                        float((np.abs(leak) ** 2).sum(1).mean()) / max(singing, 1e-30),
                        1e-14,
                    )
                )
            ),
            1,
        ),
    }


def planted(
    voice: np.ndarray, band: np.ndarray, rows: list[dict], under_noise_db: float
) -> np.ndarray:
    delay = round(PLANTED_DELAY_SECONDS * RATE)
    late = np.zeros(len(voice), "float32")
    kept = band[: len(voice) - delay]
    late[delay : delay + len(kept)] = kept
    mask = mask_of(open_places(rows, STRICT, False), len(voice), RATE) > 0.99
    heard = sosfilt(
        butter(4, (LOWEST_HZ, PLANTED_TO_HZ), "bandpass", fs=RATE, output="sos"),
        np.stack([voice, late]),
    )[:, mask]
    noise, music = (float((line**2).mean()) for line in heard)
    return voice + late * np.sqrt(noise / max(music, 1e-20)) * 10 ** (
        -under_noise_db / 20
    )


def asked(
    voice: np.ndarray,
    band: np.ndarray,
    rows: list[dict],
    loud: float,
    wide: bool = True,
) -> dict:
    out = {}
    ours, theirs = (
        resample_poly(wave, 160, 441).astype("float32") for wave in (voice, band)
    )
    fine, other = (levels(voice, loud), levels(band, pauses.noise.loudness(band)))
    for name, kinds, after in (("steady", STRICT, False), ("wide", WIDE, True))[
        : 2 if wide else 1
    ]:
        places = open_places(rows, kinds, after)
        mask = mask_of(places, len(voice), RATE)[HOP // 2 :: HOP] > 0.99
        out[name] = {
            "open": round(sum((stop - start for start, stop in places)), 1),
            "predicted": predicted(ours, theirs, places),
            "moves": moves_together(fine, other, mask),
        }
    return out


def of_song(task: tuple[dict, dict, dict]) -> list[dict]:
    pauses.idle()
    song, other, maps, plant = task
    out, bands = ([], {})
    for label, whose in (("own", song), ("another song's", other)):
        if "instrumental" in whose["stems"]:
            bands[label] = read(pauses.DATA / whose["stems"]["instrumental"]["file"])
    for track, rows in maps.items():
        wave = read(pauses.DATA / song["stems"][track]["file"])
        loud = 10 ** (rows[0]["loud_db"] / 10)
        for label, original_band in ({} if plant else bands).items():
            band = (
                np.resize(original_band, len(wave)) if label != "own" else original_band
            )
            out.append(
                {
                    "song": song["song"],
                    "track": track,
                    "band": label,
                    "of": (song if label == "own" else other)["song"],
                    **asked(wave, band, rows, loud),
                }
            )
        for under in plant:
            band = np.resize(bands["another song's"], len(wave))
            out.append(
                {
                    "song": song["song"],
                    "track": track,
                    "band": "planted",
                    "of": other["song"],
                    "under_noise_db": under,
                    **asked(planted(wave, band, rows, under), band, rows, loud, False),
                }
            )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Look below the noise of the pauses for the song's own "
            "band, by prediction and by levels that move together, "
            "each against wrong times of the same band, and against "
            "the band of another song."
        )
    )
    parser.add_argument("songs", type=Path)
    parser.add_argument("--folder", type=Path, default=pauses.DATA / "eyes" / "pauses")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--only", nargs="*", help="songs to ask instead of all")
    parser.add_argument(
        "--plant",
        nargs="*",
        type=float,
        default=(),
        help=(
            "instead of the search: lay the recorded band of "
            "another song so many dB under the noise and ask for "
            "that"
        ),
    )
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    songs = json.loads(args.songs.read_text(encoding="utf-8"))
    maps = defaultdict(lambda: defaultdict(list))
    for line in (args.folder / "map.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        maps[row["song"]][row["track"]].append(row)
    with_band = [song for song in songs if "instrumental" in song["stems"]]
    done = (
        {
            json.loads(line)["song"]
            for line in args.out.read_text(encoding="utf-8").splitlines()
        }
        if args.out.exists()
        else set()
    )
    tasks = []
    for index, song in enumerate(with_band):
        if song["song"] in done or (args.only and song["song"] not in args.only):
            continue
        other = next(
            each
            for each in with_band[index + 1 :] + with_band[:index]
            if each["singer"] != song["singer"]
        )
        tasks.append((song, other, dict(maps[song["song"]]), args.plant))
    with (
        ProcessPoolExecutor(args.jobs) as pool,
        args.out.open("a", encoding="utf-8", newline="\n") as out,
    ):
        for rows in pool.map(of_song, tasks):
            for row in rows:
                out.write(json.dumps(row) + "\n")
                if row["band"] in ("own", "planted"):
                    emit(
                        row["song"],
                        row["track"],
                        row.get("under_noise_db", ""),
                        *(
                            row[name][way] and row[name][way]["score"]
                            for name in ("steady", "wide")
                            if name in row
                            for way in ("predicted", "moves")
                        ),
                        flush=True,
                    )
            out.flush()


if __name__ == "__main__":
    main()
