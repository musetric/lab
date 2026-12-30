from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import musetric_toolkit.stem_sources.rounds.noise_in_voices as noise
from musetric_toolkit.stem_sources.locations import FFMPEG
from musetric_toolkit.stem_sources.output import emit

SIZE, HOP = (512, 128)
BANDS = {
    "low": (60.0, 400.0),
    "middle": (400.0, 1500.0),
    "high": (1500.0, 5000.0),
    "top": (5000.0, 16000.0),
}
BOTTOM_DB = -80.0
LEAST_DB = -34.0
OVER_DB = 12.0
CORE_DB = 10.0
CORE_SECONDS = 0.07
ONSET_SECONDS = 0.012
ONSET_DB = 12.0
NEAR_SECONDS, FAR_SECONDS = (0.02, 0.3)
VOICE_DB = -30.0
VOICE_SECONDS = 0.15
AFTER_VOICE_SECONDS = 0.35
BEFORE_VOICE_SECONDS = 0.25
ONE_SOUND_SECONDS = 0.5
BREATH_WITHIN_SECONDS = 0.6
BREATH_SECONDS, BREATH_SWELLS_DB = (0.12, 4.0)
MUTED_DB = -78.0


def sung(whole: np.ndarray, rate: float) -> np.ndarray:
    voiced = np.zeros(len(whole), bool)
    for start, stop in noise.joined(noise.runs(whole > VOICE_DB), int(0.02 * rate)):
        voiced[start:stop] = stop - start > VOICE_SECONDS * rate
    return voiced


def alone(voiced: np.ndarray, start: int, stop: int, rate: float) -> bool:
    before, after = (int(AFTER_VOICE_SECONDS * rate), int(BEFORE_VOICE_SECONDS * rate))
    return not voiced[max(0, start - before) : stop + after].any()


def sudden(level: np.ndarray, rate: float) -> list[tuple[int, int, int]]:
    reach, onset = (int(0.03 * rate), max(1, round(ONSET_SECONDS * rate)))
    near, far, longest = (
        int(NEAR_SECONDS * rate),
        int(FAR_SECONDS * rate),
        CORE_SECONDS * rate,
    )
    highest = np.lib.stride_tricks.sliding_window_view(
        np.pad(level, reach, constant_values=-np.inf), 2 * reach + 1
    ).max(1)
    found = []
    for peak in np.flatnonzero((level == highest) & (level > LEAST_DB)):
        start = stop = int(peak)
        while (
            start > 0
            and level[start - 1] > level[peak] - CORE_DB
            and (stop - start <= longest)
        ):
            start -= 1
        while (
            stop < len(level)
            and level[stop] > level[peak] - CORE_DB
            and (stop - start <= longest)
        ):
            stop += 1
        before, after = (
            level[max(0, start - far) : max(0, start - near)],
            level[stop + near : stop + far],
        )
        if stop - start > longest or not len(before) or (not len(after)):
            continue
        rise = level[peak] - level[max(0, start - onset) : start + 1].min()
        if (
            rise >= ONSET_DB
            and level[peak] - max(np.percentile(before, 75), np.percentile(after, 75))
            >= OVER_DB
        ):
            found.append((start, int(peak), stop))
    return found


def at_mute(whole: np.ndarray, start: int, stop: int, rate: float) -> bool:
    beside = int(0.03 * rate)
    return bool(
        (whole[max(0, start - beside) : start] <= MUTED_DB).any()
        or (whole[stop : stop + beside] <= MUTED_DB).any()
    )


def of_mouth(
    levels: dict[str, np.ndarray], whole: np.ndarray, peak: int, stop: int, rate: float
) -> bool:
    heights = {
        name: level[max(0, peak - 1) : peak + 2].max() for name, level in levels.items()
    }
    if max(heights, key=heights.get) not in ("middle", "high"):
        return False
    after = whole[stop + int(0.03 * rate) : stop + int(BREATH_WITHIN_SECONDS * rate)]
    quiet = np.percentile(whole[max(0, peak - int(0.35 * rate)) : peak + 1], 20)
    smooth = (
        np.convolve(np.pad(after, 4, mode="edge"), np.ones(9) / 9, "valid")
        if len(after)
        else after
    )
    louder = noise.joined(noise.runs(smooth > quiet + 8), int(0.02 * rate))
    return any(
        (
            end - begin > BREATH_SECONDS * rate
            and smooth[begin:end].max() - smooth[begin] > BREATH_SWELLS_DB
            for begin, end in louder
        )
    )


def single_sounds(voice: np.ndarray, others: np.ndarray) -> dict | None:
    loud = noise.loudness(voice)
    if loud is None:
        return None
    own, theirs = (noise.spectra(voice, SIZE, HOP), noise.spectra(others, SIZE, HOP))
    powers = {name: own.band(*hertz) for name, hertz in BANDS.items()}
    levels = {
        name: np.maximum(noise.decibels(power / loud), BOTTOM_DB)
        for name, power in powers.items()
    }
    whole = np.maximum(noise.decibels(sum(powers.values()) / loud), BOTTOM_DB)
    voiced = sung(whole, own.rate)
    hits = []
    for name, level in levels.items():
        band = theirs.band(*BANDS[name])
        for start, peak, stop in sudden(level, own.rate):
            if alone(voiced, start, stop, own.rate) and (
                not noise.of_band(powers[name], band, start, stop)
            ):
                hits.append(
                    {
                        "from": start / own.rate,
                        "to": stop / own.rate + SIZE / noise.RATE,
                        "db": float(level[peak]),
                        "band": name,
                        "mouth": of_mouth(levels, whole, peak, stop, own.rate),
                        "edge": at_mute(whole, start, stop, own.rate),
                    }
                )
    hits.sort(key=lambda hit: hit["from"])
    sounds: list[dict] = []
    for hit in hits:
        if sounds and hit["from"] - sounds[-1]["to"] < ONE_SOUND_SECONDS:
            last = sounds[-1]
            last.update(
                {
                    "to": max(last["to"], hit["to"]),
                    "hits": last["hits"] + 1,
                    "mouth": last["mouth"] and hit["mouth"],
                    "edge": last["edge"] and hit["edge"],
                }
            )
            if hit["db"] > last["db"]:
                last.update({"db": hit["db"], "band": hit["band"]})
        else:
            sounds.append({**hit, "hits": 1})
    pauses = ~voiced & (whole > MUTED_DB)
    rounded = [
        {
            **sound,
            "from": round(sound["from"], 2),
            "to": round(sound["to"], 2),
            "db": round(sound["db"], 1),
        }
        for sound in sounds
    ]
    return {
        "pause_seconds": round(float(pauses.sum() / own.rate), 1),
        "sounds": rounded,
    }


def of_song(task: tuple[str, str, list[dict]]) -> list[dict]:
    ffmpeg, root, rows = task
    waves = {row["track"]: noise.read(ffmpeg, Path(root) / row["file"]) for row in rows}
    whole = np.zeros(max(len(wave) for wave in waves.values()), np.float32)
    for wave in waves.values():
        whole[: len(wave)] += wave
    return [
        {
            "song": row["song"],
            "track": row["track"],
            "found": single_sounds(
                waves[row["track"]],
                whole[: len(waves[row["track"]])] - waves[row["track"]],
            ),
        }
        for row in rows
        if row.get("asked", True)
    ]


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Single sounds in the pauses of a voice, knocks, clicks "
            "and rustles: sudden, short and apart from the singing, "
            "and not explained by the rest of the song. A sound of "
            "the lips before a breath is marked as of the mouth, "
            "one beside a muted stretch as an edge."
        )
    )
    parser.add_argument(
        "--tracks",
        type=Path,
        required=True,
        help=(
            "rows with song, track and file; rows with asked: false "
            "are only the rest of the song"
        ),
    )
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--ffmpeg", default=FFMPEG)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    songs: dict[str, list[dict]] = {}
    for row in json.loads(args.tracks.read_text(encoding="utf-8")):
        songs.setdefault(row["song"], []).append(row)
    with ProcessPoolExecutor(args.workers) as pool:
        rows = [
            row
            for found in pool.map(
                of_song,
                [(args.ffmpeg, str(args.root), rows) for rows in songs.values()],
            )
            for row in found
        ]
    args.out.write_text(
        "[\n" + ",\n".join(json.dumps(row) for row in rows) + "\n]\n",
        encoding="utf-8",
        newline="\n",
    )
    emit(
        len(rows),
        "tracks,",
        sum(len(row["found"]["sounds"]) for row in rows if row["found"]),
        "sounds",
    )


if __name__ == "__main__":
    main()
