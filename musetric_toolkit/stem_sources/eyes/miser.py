# ruff: noqa: PLR2004
from __future__ import annotations

import argparse
import itertools
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf

from musetric_toolkit.stem_sources.output import emit

RATE, WINDOW, HOP = (44100, 2048, 1024)
RANGES_HZ = (80, 200, 400, 1000, 2000, 5000, 12000)
STEPS_DB = np.arange(-40, 31, 5)
HEARD_DB, SILENT_DB = (60, 50)
EQUAL = list(STEPS_DB).index(0)


def frames_of(path: Path) -> np.ndarray:
    wave = sf.read(path, dtype="float32", always_2d=True)[0].mean(1)
    cut = np.lib.stride_tricks.sliding_window_view(wave, WINDOW)[::HOP]
    shape = np.hanning(WINDOW).astype("float32")
    return np.concatenate(
        [
            np.fft.rfft(cut[start : start + 1024] * shape, axis=1).astype("complex64")
            for start in range(0, len(cut), 1024)
        ]
    )


def gathered(spectrum: np.ndarray, groups: np.ndarray, count: int) -> np.ndarray:
    return np.stack(
        [
            np.add.reduceat(spectrum, groups[:-1], axis=1)[:, index]
            for index in range(count)
        ],
        1,
    )


def song_rows(task: tuple[Path, list[str]]) -> dict:
    folder, networks = task
    true, band = (frames_of(folder / "true.flac"), frames_of(folder / "band.flac"))
    edges = np.unique(
        (np.geomspace(RANGES_HZ[0], RANGES_HZ[-1], 61) * WINDOW / RATE)
        .round()
        .astype(int)
    )
    centres = np.sqrt(edges[:-1] * edges[1:]) * RATE / WINDOW

    def total(values):
        return np.add.reduceat(values, edges, axis=1)[:, :-1]

    voice, music = (total(np.abs(true) ** 2), total(np.abs(band) ** 2))
    against = 10 * np.log10((voice + 1e-12) / (music + 1e-12))
    heard = voice > np.percentile(voice.max(1), 98) * 10 ** (-HEARD_DB / 10)
    silent = voice < music * 10 ** (-SILENT_DB / 10)
    out = {"song": folder.name}
    for network in networks:
        found = frames_of(folder / f"{network}.flac")
        size = min(len(found), len(true))
        along = total(np.real(found[:size] * np.conj(true[:size])))
        stayed = total(
            np.real((true[:size] + band[:size] - found[:size]) * np.conj(band[:size]))
        )
        came = total(np.abs(found[:size]) ** 2)
        rows = {}
        for low, high in itertools.pairwise(RANGES_HZ):
            here = (centres >= low) & (centres < high)
            row = []
            for step in STEPS_DB:
                cells = heard[:size][:, here] & (
                    np.abs(against[:size][:, here] - step) <= 2.5
                )
                kept = along[:, here][cells].sum() / (
                    voice[:size][:, here][cells].sum() + 1e-12
                )
                size_kept = (
                    np.median(
                        np.sqrt(
                            came[:, here][cells]
                            / (voice[:size][:, here][cells] + 1e-12)
                        )
                    )
                    if cells.sum() > 200
                    else np.nan
                )
                band_kept = stayed[:, here][cells].sum() / (
                    music[:size][:, here][cells].sum() + 1e-12
                )
                row.append(
                    [
                        round(float(kept), 3),
                        round(float(size_kept), 3),
                        int(cells.sum()),
                        round(float(band_kept), 3),
                    ]
                )
            rows[f"{low}-{high}"] = row
        empty = silent[:size]
        out[network] = {
            "kept": rows,
            "let_in_db": round(
                float(
                    10
                    * np.log10(
                        came[empty].sum() / (music[:size][empty].sum() + 1e-12) + 1e-12
                    )
                ),
                1,
            ),
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "How much of the true voice comes back, by how loud it "
            "is against the band in the same moment and range: 1 is "
            "all of it, 0 nothing. Beside it, at equal loudness, "
            "how much of the band stays in the music: both shares "
            "less 1 say how well a network tells the two apart, 0 "
            "is a coin and 1 is knowing. A network that only leans "
            "to the voice raises one share and lowers the other. "
            "And how much of the band is let in where nobody sings."
        )
    )
    parser.add_argument("folder", type=Path, help="as written by mixes.py")
    parser.add_argument("--networks", nargs="+", default=["app", "new", "old"])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with ProcessPoolExecutor(4) as pool:
        rows = list(
            pool.map(
                song_rows,
                [
                    (path.parent, args.networks)
                    for path in sorted(args.folder.glob("*/true.flac"))
                ],
            )
        )
    args.out.write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8", newline="\n"
    )
    emit(
        "voice kept (share along the truth), mean over songs; "
        "columns: voice against band, dB"
    )
    emit(f"{'':22}" + "".join(f"{step:>6}" for step in STEPS_DB))
    for band in rows[0][args.networks[0]]["kept"]:
        for network in args.networks:
            table = np.array(
                [
                    [
                        cell[0] if cell[2] > 200 else np.nan
                        for cell in row[network]["kept"][band]
                    ]
                    for row in rows
                ],
                float,
            )
            emit(
                f"{band:>12} {network:>8} "
                + "".join(f"{value:6.2f}" for value in np.nanmean(table, 0))
            )
    emit("at equal loudness, mean over songs: voice kept / band kept / told apart")
    for network in args.networks:
        both = np.array(
            [
                [
                    (cells[EQUAL][0], cells[EQUAL][3])
                    for cells in row[network]["kept"].values()
                ]
                for row in rows
            ]
        ).mean(0)
        emit(
            f"{network:>8} "
            + "  ".join(
                (
                    f"{voice:.2f}/{music:.2f}/{voice + music - 1:.2f}"
                    for voice, music in both
                )
            )
        )
    for network in args.networks:
        emit(
            network,
            "let in where nobody sings, dB of the band:",
            [row[network]["let_in_db"] for row in rows],
        )


if __name__ == "__main__":
    main()
