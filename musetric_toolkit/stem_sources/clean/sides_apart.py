# ruff: noqa: PLR2004
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from musetric_toolkit.stem_sources.output import emit

RATE = 44100
FURTHEST = RATE // 10
STRETCH = 15 * RATE
LIKE_THE_MIDDLE = 0.95
QUIET = 0.0001


def level(wave: np.ndarray) -> float:
    return float(np.sqrt(np.square(wave, dtype=np.float64).mean()))


def later(sides: np.ndarray, middle: np.ndarray) -> tuple[int, float]:
    size = 1 << int(np.ceil(np.log2(2 * len(middle))))
    along = np.fft.irfft(
        np.fft.rfft(sides, size) * np.conj(np.fft.rfft(middle, size)), size
    )
    near = np.concatenate([along[-FURTHEST:], along[: FURTHEST + 1]])
    best = int(np.abs(near).argmax())
    return (
        best - FURTHEST,
        float(near[best] / (np.linalg.norm(sides) * np.linalg.norm(middle) + 1e-12)),
    )


def halves(wave: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return ((wave[:, 0] + wave[:, 1]) / 2, (wave[:, 0] - wave[:, 1]) / 2)


def delay_of(wave: np.ndarray) -> list[dict]:
    middle, sides = halves(wave)
    rows = []
    for start in range(0, len(middle) - STRETCH, STRETCH):
        part = slice(start, start + STRETCH)
        if level(middle[part]) < QUIET:
            continue
        lag, likeness = later(sides[part], middle[part])
        rows.append(
            {
                "second": start // RATE,
                "lag": lag,
                "likeness": round(likeness, 3),
                "db": round(
                    20
                    * float(np.log10(level(sides[part]) / level(middle[part]) + 1e-12)),
                    1,
                ),
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Take a voice apart whose sides are nothing but its "
            "middle played later, a trick that makes one voice "
            "wide. The middle is the dry voice, the sides are its "
            "effect, and both together are the file as it was, to "
            "the last bit of the arithmetic. It refuses a file "
            "whose sides hold anything else."
        )
    )
    parser.add_argument("voice", type=Path)
    parser.add_argument("out", type=Path, help="folder for dry_lead.flac and fx.flac")
    args = parser.parse_args()
    wave, rate = sf.read(args.voice, dtype="float64", always_2d=True)
    if rate != RATE or wave.shape[1] != 2:
        raise SystemExit("a stereo file at 44.1 kHz is wanted")
    rows = delay_of(wave)
    lags = {row["lag"] for row in rows}
    if (
        not rows
        or len(lags) != 1
        or lags == {0}
        or (min(abs(row["likeness"]) for row in rows) < LIKE_THE_MIDDLE)
    ):
        raise SystemExit(
            f"the sides are not the middle played later: {json.dumps(rows)}"
        )
    middle, sides = halves(wave)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, pair in (("dry_lead", (middle, middle)), ("fx", (sides, -sides))):
        sf.write(args.out / f"{name}.flac", np.stack(pair, 1), RATE, subtype="PCM_24")
    back = sum(
        sf.read(args.out / f"{name}.flac", dtype="float64", always_2d=True)[0]
        for name in ("dry_lead", "fx")
    )
    emit(
        f"the middle comes again {lags.pop() / RATE * 1000:.1f} ms later in the sides, {np.median([row['db'] for row in rows]):.1f} dB under it, in {len(rows)} stretches; the two files together differ from the old one by at most {np.abs(back - wave).max():.1e}"  # noqa: E501
    )


if __name__ == "__main__":
    main()
