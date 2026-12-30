# ruff: noqa: PLC0415, PLR2004
from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

import numpy as np

from musetric_toolkit.stem_sources.clean.beside import give_way
from musetric_toolkit.stem_sources.locations import STEM_PROJECT
from musetric_toolkit.stem_sources.output import emit

ROOT = STEM_PROJECT
if __name__ == "__main__":
    give_way()
UNDER_HZ, EDGE_HZ = (80.0, 10.0)
VOICE_HZ = (150.0, 5000.0)
MOMENT_S, SINGS_DB, OVER_THE_REST_DB = (0.02, -35.0, 10.0)
AROUND_S, JOINS_S, FADE_S = (0.15, 0.3, 0.06)
RISES_DB, LEAST_MOMENTS = (6.0, 25)
FULL_24 = 2**23


def only(
    wave: np.ndarray, rate: int, low: float, high: float, edge: float
) -> np.ndarray:
    hertz = np.fft.rfftfreq(len(wave), 1 / rate)
    keep = np.interp(
        hertz, [low - edge, low, high, high + edge], [float(low <= 0), 1, 1, 0]
    )
    return np.fft.irfft(np.fft.rfft(wave, axis=0) * keep[:, None], len(wave), axis=0)


def moments(wave: np.ndarray, size: int) -> np.ndarray:
    return np.square(wave[: len(wave) // size * size]).mean(1).reshape(-1, size).mean(1)


def where_sung(audio: np.ndarray, rate: int) -> np.ndarray:
    size = round(MOMENT_S * rate)
    power = moments(only(audio, rate, *VOICE_HZ, EDGE_HZ), size)
    if not len(power) or power.max() <= 1e-14:
        return np.zeros(len(power), bool)
    loud, live = (power[power >= power.max() / 1000].mean(), power[power > 1e-13])
    return power > max(
        loud * 10 ** (SINGS_DB / 10),
        min(np.quantile(live, 0.1) * 10 ** (OVER_THE_REST_DB / 10), loud / 100),
    )


def widened(sung: np.ndarray, by: int, joins: int) -> np.ndarray:
    edges = np.flatnonzero(np.diff(np.r_[0, sung.astype(np.int8), 0]))
    out, spans = (np.zeros(len(sung), bool), [])
    for first, last in zip(edges[::2], edges[1::2], strict=False):
        if spans and first - by - (spans[-1][1] + by) < joins:
            spans[-1][1] = last
        else:
            spans.append([first, last])
    for first, last in spans:
        out[max(0, first - by) : last + by] = True
    return out


def opening(sung: np.ndarray, size: int, length: int, rate: int) -> np.ndarray:
    gate, fade = (np.zeros(length), round(FADE_S * rate))
    edges = np.flatnonzero(np.diff(np.r_[0, sung.astype(np.int8), 0]))
    rise = np.square(np.sin(np.linspace(0, np.pi / 2, fade + 2)[1:-1]))
    for first, last in zip(edges[::2] * size, edges[1::2] * size, strict=False):
        last = length if last >= length // size * size else last  # noqa: PLW2901
        gate[first:last] = 1
        before, after = (gate[max(0, first - fade) : first], gate[last : last + fade])
        np.maximum(before, rise[fade - len(before) :], out=before)
        np.maximum(after, rise[::-1][: len(after)], out=after)
    return gate


def given_back(
    audio: np.ndarray, noise: np.ndarray, rate: int
) -> tuple[np.ndarray, dict]:
    size = round(MOMENT_S * rate)
    low = only(audio, rate, 0, UNDER_HZ, EDGE_HZ)
    sung, power = (where_sung(audio, rate), moments(low, size))
    wide = widened(sung, round(AROUND_S / MOMENT_S), round(JOINS_S / MOMENT_S))
    rests = ~wide & (moments(audio, size) > 1e-13)
    told = {
        "sung_s": round(float(sung.sum() * MOMENT_S), 1),
        "rises_db": None,
        "back": bool(sung.any()),
    }
    if sung.sum() >= LEAST_MOMENTS and rests.sum() >= LEAST_MOMENTS:
        told["rises_db"] = round(
            float(
                10
                * np.log10(
                    (power[sung].mean() + 1e-14) / (np.median(power[rests]) + 1e-14)
                )
            ),
            1,
        )
        told["back"] = told["rises_db"] >= RISES_DB
    if not told["back"]:
        return (noise, told)
    back = (
        only(noise, rate, 0, UNDER_HZ, EDGE_HZ)
        * opening(wide, size, len(noise), rate)[:, None]
    )
    return (
        np.round(noise * FULL_24) / FULL_24 - np.round(back * FULL_24) / FULL_24,
        told,
    )


def main() -> None:
    import soundfile as sf

    from musetric_toolkit.stem_sources.clean.bank import DATA, of_the_page
    from musetric_toolkit.stem_sources.clean.layers import (
        LOWEST_FREE_GB,
        swap_in,
        write_flac,
    )

    parser = argparse.ArgumentParser(
        description=(
            "Copy the noise layers of the listening page without "
            "the low end that comes with the singing: what comes "
            "and goes with the voice belongs to it, however low it "
            "lies. A low end that is as loud in the pauses is a hum "
            "and stays in the noise. Nothing changes in the pauses, "
            "and the page finds the rest in the clean layer."
        )
    )
    parser.add_argument("--page", type=Path, default=DATA / "queue")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--first", type=int)
    args = parser.parse_args()
    table, rows = (
        json.loads((args.page / "clips" / "layers.json").read_text(encoding="utf-8")),
        [],
    )
    args.out.mkdir(parents=True, exist_ok=True)
    for src, layers in [
        (src, layers) for src, layers in table["tracks"].items() if "noise" in layers
    ][: args.first]:
        if shutil.disk_usage(args.out).free / 1000000000.0 < LOWEST_FREE_GB:
            raise SystemExit(f"less than {LOWEST_FREE_GB} GB are free")
        audio, rate = sf.read(of_the_page(src), dtype="float64", always_2d=True)
        path = args.page / layers["noise"]["src"]
        noise, same = sf.read(path, dtype="float64", always_2d=True)
        if same != rate or noise.shape != audio.shape:
            raise SystemExit(f"{src} and its noise differ in shape")
        changed, told = given_back(audio, noise, rate)
        rows.append({"src": src, **told})
        if told["back"]:
            target = args.out / layers["noise"]["src"]
            write_flac(target, changed.T, rate)
            written = sf.read(target, dtype="float64", always_2d=True)[0]
            differs = np.any(written != noise, 1)
            rows[-1].update(
                exact=bool(np.array_equal(written, changed)),
                changed_share=round(float(differs.mean()), 3),
                stat=os.stat(path).st_mtime_ns,
            )
        emit(json.dumps(rows[-1]), flush=True)
    swap_in(args.out / "low-end.json", {"format": 1, "tracks": rows})


if __name__ == "__main__":
    main()
