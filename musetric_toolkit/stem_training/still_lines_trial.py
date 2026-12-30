# ruff: noqa: PLR2004
from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from musetric_toolkit.stem_training.examples import as_stored, read_file
from musetric_toolkit.stem_training.manifest import say
from musetric_toolkit.stem_training.separate import DATA, SONGS
from musetric_toolkit.stem_training.song_unet import RATE
from musetric_toolkit.stem_training.still_lines import alive, lines_of, without_lines
from musetric_toolkit.stem_training.voice_levels import run_idle
from musetric_toolkit.stem_training.voice_noise import MOMENT, loudness, moments, spans

LINES_HZ, UNDER_DB = ((50, 60, 120, 240, 500, 1024), (40.0, 50.0))
DRIFTS_HZ, SWELLS_DB, ASKED_OFF_HZ = (0.05, 1.5, 0.2)
WIDE = 32768
SINGS_DB, HEARD_DB, STANDS_OVER_DB = (25.0, 40.0, 6.0)
LOUDER_DB, SILENT_DB, MUTED_MOMENTS, LEAST_FRAMES = (3.0, -90.0, 25, 20)


def laid_line(hertz: float, length: int, level_db: float, seed: int) -> np.ndarray:
    draw, time = (np.random.default_rng(seed), np.arange(length) / RATE)
    around, swell = (draw.uniform(40, 90), draw.uniform(30, 60))
    turned = 2 * np.pi * hertz * time + DRIFTS_HZ * around * np.sin(
        2 * np.pi * time / around + draw.uniform(0, 6)
    )
    size = (
        10 ** ((level_db + SWELLS_DB * np.sin(2 * np.pi * time / swell)) / 20) * 2**0.5
    )
    return np.stack([size * np.sin(turned + draw.uniform(0, 6))] * 2).astype(np.float32)


def less(before: np.ndarray, after: np.ndarray) -> float:
    return round(
        float(
            10
            * np.log10(np.square(before).mean() / max(np.square(after).mean(), 1e-20))
        ),
        1,
    )


def standing(wave: np.ndarray, hertz: float) -> tuple[float, float]:
    frames = np.lib.stride_tricks.sliding_window_view(wave.mean(0), WIDE)[:: WIDE // 4]
    there = np.lib.stride_tricks.sliding_window_view(alive(wave.mean(0)) > 0.5, WIDE)[
        :: WIDE // 4
    ].mean(1)
    frames = frames[
        (
            there == 1
            if (there == 1).sum() >= LEAST_FRAMES
            else there > 0.5 if (there > 0.5).any() else there >= 0
        )
    ]
    at = round(hertz * WIDE / RATE)
    power = np.concatenate(
        [
            np.abs(
                np.fft.rfft(frames[first : first + 64] * np.hanning(WIDE))[
                    :, at - 10 : at + 11
                ]
            )
            ** 2
            for first in range(0, len(frames), 64)
        ]
    )
    usual = np.percentile(power, 30, 0) / WIDE**2
    return tuple(
        round(float(10 * np.log10(one + 1e-20)), 1)
        for one in (usual[9:12].max(), np.median(np.r_[usual[:7], usual[14:]]))
    )


def louder(before: np.ndarray, after: np.ndarray) -> float:
    levels = (moments(before), moments(after))
    return round(
        100
        * float(((levels[1] > levels[0] + LOUDER_DB) & (levels[1] > SILENT_DB)).mean()),
        2,
    )


def muted_pauses(clean: np.ndarray) -> np.ndarray:
    level, there = (moments(clean), np.ones(clean.shape[1]))
    for start, end in spans(level < loudness(level) - HEARD_DB):
        if end - start >= MUTED_MOMENTS:
            there[start * MOMENT : end * MOMENT] = 0
    return np.convolve(there, np.ones(RATE // 200) / (RATE // 200), "same")


def trial(
    clean: np.ndarray,
    hertz: float,
    under: float | None,
    seed: int,
    there: np.ndarray | None = None,
) -> dict:
    loud = loudness(moments(clean))
    line = (
        laid_line(hertz, clean.shape[1], loud - under, seed)
        if under is not None
        else np.zeros_like(clean)
    )
    if there is not None:
        last_bit = np.random.default_rng(seed).integers(-1, 2, clean.shape) / 32767
        clean, line = (
            (clean * there + last_bit).astype(np.float32),
            (line * there).astype(np.float32),
        )
    taken, told = without_lines(
        clean + line,
        [hertz + np.random.default_rng(seed).uniform(-ASKED_OFF_HZ, ASKED_OFF_HZ)],
    )
    left, level = (line - taken, moments(clean))
    sings = np.repeat(level > loud - SINGS_DB, RATE // 50)[: clean.shape[1]]
    heard = (level > loud - HEARD_DB) & (level > moments(line) + STANDS_OVER_DB)
    row = {
        "hz": hertz,
        "under": under,
        "voice_taken_db": (
            -less(clean, left)
            if under is None
            else round(
                float(
                    10
                    * np.log10(
                        max(np.square(left).mean(), 1e-20) / np.square(clean).mean()
                    )
                ),
                1,
            )
        ),
        "changed_1db": round(
            100 * float((np.abs(moments(clean + left) - level) > 1)[heard].mean()), 2
        ),
        "louder": louder(clean + line, clean + left),
        "clear": told[0]["sides"][0]["clear"],
    }
    if under is not None:
        row.update(
            less_db=less(line, left),
            less_under_singing_db=less(
                line[:, : len(sings)][:, sings], left[:, : len(sings)][:, sings]
            ),
        )
    return row


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Lays lines of known place into clean voices and "
            "tells what still_lines.py takes of them and of the "
            "voice; then what it leaves of the lines of real "
            "leads."
        )
    )
    parser.add_argument(
        "--voices",
        type=lambda told: told.split(","),
        required=True,
        help="songs whose lead is clean, or file:path under the folder of the data",
    )
    parser.add_argument(
        "--real",
        type=lambda told: told.split(","),
        default=[],
        help="songs whose lead holds a line by --finds",
    )
    parser.add_argument(
        "--muted",
        action="store_true",
        help=(
            "the pauses are muted down to the last bit, voice and "
            "line alike, as a singer's track that is cut"
        ),
    )
    parser.add_argument(
        "--finds", type=Path, default=DATA / "queue/noise-in-voices.json"
    )
    parser.add_argument(
        "--hertz",
        type=float,
        nargs="+",
        default=LINES_HZ,
        help="where the lines are laid",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="the first of the seeds, one for each trial of a voice",
    )
    parser.add_argument("--jobs", type=int, default=3, help="trials at a time")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    run_idle()
    songs, rows = (
        {song["song"]: song for song in json.loads(SONGS.read_text(encoding="utf-8"))},
        [],
    )

    def voice(name: str) -> np.ndarray:
        if name.startswith("file:"):
            import soundfile as sf  # noqa: PLC0415

            audio, _ = sf.read(DATA / name[5:], dtype="float32", always_2d=True)
            return (
                as_stored(audio if audio.shape[1] == 2 else np.repeat(audio, 2, 1))
                .numpy()
                .astype(np.float32)
                / 32767
            )
        return (
            read_file(
                DATA, songs[name]["stems"]["dry_lead"], songs[name].get("gain_db", 0.0)
            )
            .numpy()
            .astype(np.float32)
            / 32767
        )

    for name in args.voices:
        clean = voice(name)
        there = muted_pauses(clean) if args.muted else None
        jobs = [(hertz, under) for hertz in args.hertz for under in (*UNDER_DB, None)]
        with ThreadPoolExecutor(args.jobs) as pool:
            for row in pool.map(
                lambda job, clean=clean, there=there: trial(
                    clean, *job[1], job[0], there
                ),
                enumerate(jobs, args.seed),
            ):
                rows.append({"voice": name, **row})
                say(json.dumps(rows[-1]), flush=True)
    finds = json.loads(args.finds.read_text(encoding="utf-8"))
    for name in args.real:
        wave = voice(name)
        hertz = lines_of(finds, name, "dry_lead")
        taken, _ = without_lines(wave, hertz)
        level = [
            (*standing(wave, one), standing(wave - taken, one)[0]) for one in hertz
        ]
        rows.append(
            {
                "real": name,
                "lines": [
                    {
                        "hz": one,
                        "less_db": round(before - after, 1),
                        "beside_db": round(before - around, 1),
                    }
                    for one, (before, around, after) in zip(hertz, level, strict=False)
                ],
                "taken_under_voice_db": round(
                    float(
                        10 * np.log10(np.square(taken).mean() / np.square(wave).mean())
                    ),
                    1,
                ),
                "voice_changed_1db": round(
                    100
                    * float(
                        (np.abs(moments(wave - taken) - moments(wave)) > 1)[
                            moments(wave) > loudness(moments(wave)) - SINGS_DB
                        ].mean()
                    ),
                    2,
                ),
            }
        )
        say(json.dumps(rows[-1]), flush=True)
    args.out.write_text(
        json.dumps(rows, indent=1) + "\n", encoding="utf-8", newline="\n"
    )


if __name__ == "__main__":
    main()
