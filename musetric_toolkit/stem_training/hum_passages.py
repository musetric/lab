# ruff: noqa: PLR2004
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from musetric_toolkit.stem_training.examples import as_stored, read_file
from musetric_toolkit.stem_training.manifest import say
from musetric_toolkit.stem_training.separate import DATA, SONGS
from musetric_toolkit.stem_training.song_unet import RATE
from musetric_toolkit.stem_training.still_lines import without_lines
from musetric_toolkit.stem_training.voice_levels import run_idle
from musetric_toolkit.stem_training.voice_noise import loudness, moments, spans

MOMENTS = 50
SECONDS, LONGEST = (20, 35)
PAUSE_DB, HUM_DB, SINGS_DB, LEAST_PAUSE_S, LEAST_SUNG_S = (30.0, 55.0, 20.0, 1.5, 8.0)
TOOLS = {"line": "still_lines.py", "noise": "voice_noise.py"}


def passage(clean: np.ndarray, taken: np.ndarray) -> tuple[float, float, list[float]]:
    level = moments(clean)
    loud = loudness(level)
    sings = level > loud - SINGS_DB
    free = [
        (start, end)
        for start, end in spans(
            (level < loud - PAUSE_DB) & (moments(taken) > loud - HUM_DB)
        )
        if end - start >= LEAST_PAUSE_S * MOMENTS
    ]
    for seconds in range(SECONDS, LONGEST + 1, 5):
        size, best = (seconds * MOMENTS, None)
        for start, end in free:
            for lead in (0.3, 0.5, 0.7):
                first = int(
                    np.clip(
                        (start + end) / 2 - lead * size, 0, max(0, len(level) - size)
                    )
                )
                kept = (max(start, first), min(end, first + size))
                quiet, sung = (
                    (kept[1] - kept[0]) / MOMENTS,
                    float(sings[first : first + size].sum()) / MOMENTS,
                )
                both = (
                    first < kept[0]
                    and kept[1] < first + size
                    and sings[first : kept[0]].any()
                    and sings[kept[1] : first + size].any()
                )
                worth = min(quiet, 5) + sung / seconds
                if (
                    both
                    and quiet >= LEAST_PAUSE_S
                    and (sung >= LEAST_SUNG_S)
                    and (best is None or worth > best[0])
                ):
                    best = (
                        worth,
                        first / MOMENTS,
                        (first + size) / MOMENTS,
                        [kept[0] / MOMENTS, kept[1] / MOMENTS],
                    )
        if best:
            return best[1:]
    raise SystemExit("no passage with singing and a pause in which the hum sounds")


def alike_db(voice: np.ndarray, taken: np.ndarray) -> float:
    power = [float(np.square(one.astype(np.float64)).mean()) for one in (voice, taken)]
    most = 32000 / max(1, int(np.abs(taken).max()))
    return round(
        min(
            10 * np.log10(max(power[0], 1e-09) / max(power[1], 1e-09)),
            20 * np.log10(most),
        ),
        1,
    )


def written(path: Path, wave: np.ndarray) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, wave.T, RATE, subtype="PCM_16")
    return {
        "file": path.relative_to(DATA).as_posix(),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Passages for the reviewer's ear: a voice as it is, "
            "without its hum or noise, what a tool took, and the "
            "instrumental, all at the level of the song, so that "
            "the voice is to the bit the sum of the other two."
        )
    )
    parser.add_argument(
        "asked",
        nargs="+",
        help=(
            "song:stem:tool+tool, the tools being line and noise, "
            "and :from-to in seconds if the passage is not to be "
            "sought"
        ),
    )
    parser.add_argument(
        "--rule",
        type=Path,
        required=True,
        help="what still_lines_rule.py wrote; a line goes only where it allows it",
    )
    parser.add_argument(
        "--noise", type=Path, required=True, help="the pinned files of voice_noise.py"
    )
    parser.add_argument(
        "--out", type=Path, required=True, help="folder of the round under the data"
    )
    parser.add_argument(
        "--below-hz", type=float, default=200, help="only lines under this leave"
    )
    args = parser.parse_args(argv)
    run_idle()
    songs = {
        song["song"]: song for song in json.loads(SONGS.read_text(encoding="utf-8"))
    }
    chosen = {
        (row["song"], row["stem"]): [
            line for line in row["chosen"] if line < args.below_hz
        ]
        for row in json.loads(args.rule.read_text(encoding="utf-8"))
        if row["passes"]
    }
    allowed = {track: lines for track, lines in chosen.items() if lines}
    noises, told = (json.loads(args.noise.read_text(encoding="utf-8")), [])
    for one in args.asked:
        name, stem, tools, *place = one.split(":")
        song = songs[name]

        def wave_of(pinned: dict, song: dict = song) -> np.ndarray:
            return (
                read_file(DATA, pinned, song.get("gain_db", 0.0))
                .numpy()
                .astype(np.int32)
            )

        voice, band = (
            wave_of(song["stems"][stem]),
            (
                wave_of(song["stems"]["instrumental"])
                if "instrumental" in song["stems"]
                else None
            ),
        )
        taken = {}
        for tool in tools.split("+"):
            if tool == "noise":
                taken[tool] = (
                    read_file(DATA, noises[name][stem]).numpy().astype(np.int32)
                )
            elif (name, stem) in allowed:
                taken[tool] = (
                    as_stored(
                        without_lines(
                            voice.astype(np.float32) / 32767, allowed[name, stem]
                        )[0].T
                    )
                    .numpy()
                    .astype(np.int32)
                )
            else:
                say(name, stem, "keeps its hum by the rule", flush=True)
        if not taken:
            continue
        most = max(
            taken.values(),
            key=lambda wave: float(np.square(wave.astype(np.float64)).mean()),
        )

        def as_wave(wave):
            return wave.astype(np.float32) / 32767

        start, end, pause = (
            (*map(float, place[0].split("-")), None)
            if place
            else passage(as_wave(voice - most), as_wave(most))
        )
        cut = slice(round(start * RATE), round(end * RATE))
        folder = args.out / "clips" / f"{name}-{stem}"
        both = {
            "original": written(
                folder / "original.flac", voice[:, cut].astype(np.int16)
            ),
            "instrumental": (
                None
                if band is None
                else written(
                    folder / "instrumental.flac", band[:, cut].astype(np.int16)
                )
            ),
        }
        for tool, wave in taken.items():
            left = voice[:, cut] - wave[:, cut]
            if np.abs(left).max() > 32767:
                raise SystemExit(f"{name}: what is left does not fit 16 bits")
            told.append(
                {
                    "song": name,
                    "voice": stem,
                    "from": start,
                    "to": end,
                    "pause": pause,
                    "tool": TOOLS[tool],
                    **({"lines_hz": allowed[name, stem]} if tool == "line" else {}),
                    "original": both["original"],
                    "cleaned": written(
                        folder / f"cleaned-{tool}.flac", left.astype(np.int16)
                    ),
                    "taken": written(
                        folder / f"taken-{tool}.flac", wave[:, cut].astype(np.int16)
                    ),
                    "instrumental": both["instrumental"],
                    "taken_as_loud_as_the_voice_db": alike_db(
                        voice[:, cut], wave[:, cut]
                    ),
                }
            )
            say(
                json.dumps(
                    {
                        key: value
                        for key, value in told[-1].items()
                        if not isinstance(value, dict)
                    }
                ),
                flush=True,
            )
    work = args.out / "work" / "passages-hum.json"
    work.parent.mkdir(parents=True, exist_ok=True)
    work.write_text(json.dumps(told, indent=1) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
