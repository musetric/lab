from __future__ import annotations

import argparse
import itertools
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf

from musetric_toolkit.stem_sources.locations import STEM_AUDIO
from musetric_toolkit.stem_sources.output import emit

DATA = STEM_AUDIO
RATE, WINDOW = (44100, 2048)
RANGES_HZ = (80, 200, 400, 1000, 2000, 5000, 12000)


def powers(path: Path) -> np.ndarray:
    wave = sf.read(path, dtype="float32", always_2d=True)[0].mean(1)
    cut = np.lib.stride_tricks.sliding_window_view(wave, WINDOW)[::WINDOW]
    hertz, shape = (
        np.arange(WINDOW // 2 + 1) * RATE / WINDOW,
        np.hanning(WINDOW).astype("float32"),
    )
    power = np.concatenate(
        [
            np.abs(np.fft.rfft(cut[start : start + 1024] * shape, axis=1)) ** 2
            for start in range(0, len(cut), 1024)
        ]
    )
    return np.stack(
        [
            power[:, (hertz >= low) & (hertz < high)].sum(1)
            for low, high in itertools.pairwise(RANGES_HZ)
        ],
        1,
    )


def row_of(task: tuple) -> dict:
    song, track, voice_path, apart, networks = task
    voice = powers(voice_path)
    row = {"song": song, "track": track}
    for network in networks:
        path = apart / network / f"{song}.{track}.flac"
        if path.exists():
            part = powers(path)[: len(voice)]

            def decibels(taken, whole):
                return round(float(10 * np.log10(taken / (whole + 1e-12) + 1e-09)), 1)

            row[network] = {
                "all": decibels(part.sum(), voice.sum()),
                "ranges": [
                    decibels(part[:, index].sum(), voice[:, index].sum())
                    for index in range(voice.shape[1])
                ],
            }
    return row


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "A voice alone, with no music at all: how much of it "
            "does a network still give to the band? In dB of the "
            "voice, whole and by range of pitch. There is nothing "
            "to confuse the voice with, so what is lost here is "
            "lost for no reason."
        )
    )
    parser.add_argument("list", type=Path)
    parser.add_argument(
        "--apart", type=Path, required=True, help="as written by magnify.py"
    )
    parser.add_argument("--networks", nargs="+", default=["app", "new", "old"])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    tasks = [
        (song["song"], track, DATA / stem["file"], args.apart, args.networks)
        for song in json.loads(args.list.read_text(encoding="utf-8"))
        for track, stem in song["stems"].items()
        if track != "instrumental"
        and all(
            (args.apart / network / f"{song['song']}.{track}.flac").exists()
            for network in args.networks
        )
    ]
    with ProcessPoolExecutor(5) as pool:
        rows = list(pool.map(row_of, tasks))
    args.out.write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8", newline="\n"
    )
    emit(
        "given to the band from a voice alone, dB, the middle track:",
        *(f"{low}-{high}" for low, high in itertools.pairwise(RANGES_HZ)),
    )
    for kind in sorted({row["track"] for row in rows}):
        some = [row for row in rows if row["track"] == kind]
        for network in args.networks:
            emit(
                f"{kind:15}{len(some):4} {network:5} all {np.median([row[network]['all'] for row in some]):6.1f} ",  # noqa: E501
                np.round(np.median([row[network]["ranges"] for row in some], 0), 1),
            )


if __name__ == "__main__":
    main()
