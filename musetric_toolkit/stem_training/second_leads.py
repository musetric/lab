from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from musetric_toolkit.stem_training.manifest import say
from musetric_toolkit.stem_training.moved_places import (
    COARSER,
    FFT,
    HOP,
    RATE,
    SAME,
    SAME_WITHIN_S,
    WINDOW,
    looks,
)

PIECE_S, LEAST_TOGETHER_S = (1.0, 6.0)
SOUNDS_DB, BESIDE_DB = (25.0, 12.0)
IN_STEP, STEP_WITHIN_S, STEP_EVERY_S = (0.33, 0.15, 0.03)
BLUR = np.hanning(9) / 4
LEADS = ("dry_lead", "voices")


def pieces_of(wave: np.ndarray) -> np.ndarray:
    length = round(PIECE_S * RATE / COARSER)
    return wave[: len(wave) // length * length].reshape(-1, length).astype(float)


def another(one: np.ndarray, other: np.ndarray, loud: float) -> np.ndarray:
    count, size, reach = (
        min(len(one), len(other)),
        2 * one.shape[1],
        round(SAME_WITHIN_S * RATE / COARSER),
    )
    one, other = (one[:count], other[:count])
    ours, theirs = ((some**2).mean(1) for some in (one, other))
    alike = np.abs(
        np.fft.irfft(np.fft.rfft(one, size).conj() * np.fft.rfft(other, size), size)
    )
    alike = np.maximum(
        alike[:, : reach + 1].max(1), alike[:, -reach:].max(1)
    ) / np.sqrt((one**2).sum(1) * (other**2).sum(1) + 1e-20)
    beside = 10 * np.abs(np.log10((ours + 1e-20) / (theirs + 1e-20))) < BESIDE_DB
    return (
        (np.minimum(ours, theirs) > loud * 10 ** (-SOUNDS_DB / 10))
        & beside
        & (alike < SAME)
    )


class Onsets:

    def __init__(self, wave: np.ndarray) -> None:
        rises = looks(wave)[1]
        self.rises = np.stack([np.convolve(row, BLUR, "same") for row in rises.T], 1)
        summed = np.r_[0, np.cumsum(wave.astype(float) ** 2)]
        firsts = np.arange(len(rises)) * HOP
        power = (summed[firsts + FFT] - summed[firsts]) / FFT
        self.sounds, self.frames = (
            power > np.percentile(power, 95) * 10 ** (-SOUNDS_DB / 10),
            (WINDOW - FFT) // HOP + 1,
        )

    def alike(self, start: int, other: int) -> float:
        most, frames = (0.0, self.frames)
        both = self.sounds[start : start + frames] & self.sounds[other : other + frames]
        ours = self.rises[start : start + frames][both]
        for late in range(
            -round(STEP_WITHIN_S * RATE / HOP),
            round(STEP_WITHIN_S * RATE / HOP) + 1,
            round(STEP_EVERY_S * RATE / HOP),
        ):
            if 0 <= other + late <= len(self.rises) - frames:
                theirs = self.rises[other + late : other + late + frames][both]
                most = max(
                    most,
                    float((ours * theirs).sum())
                    / float(np.sqrt((ours**2).sum() * (theirs**2).sum()) + 1e-12),
                )
        return most


def together(wave: np.ndarray, rows: list) -> list:
    onsets, wave = (
        Onsets(wave),
        wave[: len(wave) // COARSER * COARSER].reshape(-1, COARSER).mean(1),
    )
    loud = float(np.percentile((pieces_of(wave) ** 2).mean(1), 90))

    def window(second):
        return pieces_of(wave[round(second * RATE) // COARSER :][: WINDOW // COARSER])

    def frame(second):
        return round(second * RATE / HOP)

    kept = []
    for start, lags in rows:
        free = [
            lag
            for lag in lags
            if PIECE_S * another(window(start), window(start + lag), loud).sum()
            >= LEAST_TOGETHER_S
            and onsets.alike(frame(start), frame(start + lag)) < IN_STEP
        ]
        if free:
            kept.append([start, free])
    return kept


def row_of(song: dict, places: dict, root: Path) -> dict | None:
    name = next((name for name in LEADS if name in song["stems"]), None)
    if name is None or not places.get("places"):
        return None
    if places["band"] != song["stems"]["instrumental"]["sha256"]:
        raise SystemExit(f"{song['song']}: the places were found in another band")
    lead = song["stems"][name]
    wave = sf.read(root / lead["file"], dtype="float32", always_2d=True)[0].mean(1)
    return {
        "song": song["song"],
        "lead": lead["sha256"],
        "places": together(wave, places["places"]),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Of the places where a song's band plays the same "
            "again, those where its lead sings something else: 6 "
            "s or more of the window in which both sound within "
            "12 dB of each other and are not the same recording, "
            "and the onsets of the two are no more alike than "
            "those of two places taken blindly. There the lead of "
            "the one place can be laid over the other as a second "
            "voice that goes its own way."
        )
    )
    parser.add_argument("list", type=Path)
    parser.add_argument(
        "places",
        type=Path,
        help="the table that moved_places.py makes for the same list",
    )
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--root",
        type=Path,
        required=True,
        help="folder that the files of the list lie in",
    )
    args = parser.parse_args(argv)
    found, rows = (
        {
            row["song"]: row
            for row in json.loads(args.places.read_text(encoding="utf-8"))
        },
        [],
    )
    for song in json.loads(args.list.read_text(encoding="utf-8")):
        if row := row_of(song, found.get(song["song"], {}), args.root):
            rows.append(row)
            say(
                song["song"],
                f"{len(row['places'])} of {len(found[song['song']]['places'])} windows, {sum((len(lags) for _, lags in row['places']))} places",  # noqa: E501
                flush=True,
            )
    args.out.write_text(
        "[\n"
        + ",\n".join(json.dumps(row, separators=(",", ":")) for row in rows)
        + "\n]\n",
        encoding="utf-8",
        newline="\n",
    )


if __name__ == "__main__":
    main()
