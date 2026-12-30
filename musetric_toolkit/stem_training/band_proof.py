# ruff: noqa: PLR2004
from __future__ import annotations

import argparse
import json
from pathlib import Path

from musetric_toolkit.stem_sources.clean.beside import give_way
from musetric_toolkit.stem_training.manifest import say

if __name__ == "__main__":
    give_way()
import numpy as np
import soundfile as sf
import torch
from torch.nn import functional

from musetric_toolkit.stem_sources.clean.stems_apart import loud_power
from musetric_toolkit.stem_training.check_loudness import (
    FFT,
    HOP,
    db,
    network,
    power_of,
)
from musetric_toolkit.stem_training.noise_hand import evened, taken_by_hand
from musetric_toolkit.stem_training.noise_lesson import (
    TESTING,
    SteadyNoises,
    listed,
    quickly_at_rate,
)
from musetric_toolkit.stem_training.own_noise import (
    CELL,
    OCTAVES,
    PLAYS_WITHIN_DB,
    SILENT_DB,
    between_the_partials,
    by_moments,
)
from musetric_toolkit.stem_training.song_unet import RATE
from musetric_toolkit.stem_training.two_loudnesses import OCTAVES_HZ, octave_of

NOTHING = 1e-20
ASKED = range(2, 9)
SECOND, HALF_SECOND = (round(RATE / CELL), round(RATE / CELL / 2))
PIECE = 10 * SECOND
CLEAN_UNDER_DB, OVER_THE_BOUND_DB = (-65.0, 4.0)
LOUDER_DB, RISES_WITHIN_DB = ((0.0, 6.0), 1.0)
MOST_FOLLOWING, OVER_THE_NOISE_DB, LEAST_MOMENTS, LEAST_SPREAD_DB = (0.15, 0.0, 20, 3.0)
PLACES_APART_S, PLACE_S = (5.0, 4.0)
BEATS_S = (0.25, 2.5)
BESIDE_BINS, PARTIALS_HZ = (21, (100.0, 8000.0))
CLEAN, PASSED, NOT_KNOWN = ("clean without a network", "passed", "not known")
BOUND, LAID, FOLLOWS, APART = (
    "1, over the bound",
    "2, a noise laid on it",
    "3, follows the music",
    "4, the two runs apart",
)
NOT_ASKED = "not asked"


def in_octaves(power: torch.Tensor, cells: int) -> torch.Tensor:
    octave = octave_of(torch.arange(len(power), device=power.device) * RATE / FFT)
    summed = (
        power.new_zeros(OCTAVES, power.shape[1]).index_add_(0, octave, power) * 2 / FFT
    )
    return functional.avg_pool1d(
        summed[None], CELL // HOP, CELL // HOP, ceil_mode=True, count_include_pad=False
    )[0][:, :cells]


def in_seconds(
    values: torch.Tensor, where: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    size = min(SECOND, values.shape[-1])
    share = functional.avg_pool1d(where[None, None].float(), size, HALF_SECOND)[0, 0]
    means = functional.avg_pool1d((values * where)[None], size, HALF_SECOND)[
        0
    ] / share.clamp(min=1e-06)
    return (means, share > 0.5)


def as_loud_as(noise: torch.Tensor, wanted: torch.Tensor) -> torch.Tensor:
    spectrum, length = (torch.fft.rfft(noise), noise.shape[1])
    hertz = torch.arange(spectrum.shape[1], device=noise.device) * RATE / length
    octave = octave_of(hertz)
    has = (
        torch.zeros(OCTAVES, device=noise.device).index_add_(
            0, octave, spectrum.abs().square().mean(0)
        )
        * 2
        / length**2
    )
    gains = ((wanted + NOTHING) / (has + NOTHING)).sqrt()
    return torch.fft.irfft(spectrum * gains[octave], n=length)


def rises(
    before: torch.Tensor, after: torch.Tensor, laid: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    return (db(after) - db(before), db(before + laid) - db(before))


def following(
    told: torch.Tensor, sound: torch.Tensor, plays: torch.Tensor
) -> list[float | None]:
    slopes: list[float | None] = []
    for said, heard in zip(told, sound, strict=False):
        where = plays & (db(heard) - db(said) > OVER_THE_NOISE_DB)
        if (
            int(where.sum()) < LEAST_MOMENTS
            or float((x := db(heard)[where]).std()) < LEAST_SPREAD_DB
        ):
            slopes.append(None)
            continue
        x, y = (x - x.mean(), db(said)[where] - db(said)[where].mean())
        slopes.append(float((x * y).sum() / x.square().sum()))
    return slopes


def highest_middle(bound: torch.Tensor) -> torch.Tensor:
    return torch.stack(
        [piece.median(1).values for piece in bound.split(PIECE, 1)]
    ).amax(0)


def beat_of(stroke: torch.Tensor) -> dict[str, float] | None:
    first, last = (round(seconds * RATE / HOP) for seconds in BEATS_S)
    if len(stroke) < 4 * last or float(stroke.std()) < 1e-06:
        return None
    even = (
        stroke
        - functional.avg_pool1d(
            stroke[None, None], 2 * last + 1, 1, last, count_include_pad=False
        )[0, 0]
    )
    size = 2 * len(even)
    alike = torch.fft.irfft(torch.fft.rfft(even, size).abs().square(), size)[: last + 1]
    alike = (
        alike
        / alike[0].clamp(min=1e-12)
        * len(even)
        / (len(even) - torch.arange(last + 1, device=even.device))
    )
    at = first + int(alike[first:].argmax())
    return {"every_s": round(at * HOP / RATE, 2), "alike": round(float(alike[at]), 2)}


def worst_places(
    taken: torch.Tensor, over: torch.Tensor, when: torch.Tensor
) -> tuple[dict[str, float], dict[str, float] | None]:
    window = torch.hann_window(FFT, device=taken.device)
    power = evened(
        torch.stft(taken, FFT, HOP, window=window, return_complex=True)
        .abs()
        .square()
        .mean(0),
        1,
        11,
    )
    low, high = (round(hertz * FFT / RATE) for hertz in PARTIALS_HZ)
    sounds = power.sum(0) > power.sum(0).max() * 1e-06
    usual = power[:, sounds].median(1).values if bool(sounds.any()) else power.mean(1)
    rise = db(power[low:high]) - db(usual[low:high])[:, None]
    beside = rise[: len(rise) // BESIDE_BINS * BESIDE_BINS].reshape(
        -1, BESIDE_BINS, rise.shape[1]
    )
    stroke = beside.median(1).values
    tone = (beside - stroke[:, None]).amax((0, 1))
    seconds = torch.arange(power.shape[1], device=taken.device) * HOP / RATE
    marks = {
        "a tone": (tone * sounds, seconds),
        "a stroke": (stroke.mean(0) * sounds, seconds),
        "most over the bound": (
            torch.where(when, over.amax(0), over.min()),
            torch.arange(over.shape[1], device=taken.device)
            * HALF_SECOND
            * CELL
            / RATE,
        ),
    }
    found: dict[str, float] = {}
    for name, (value, at) in marks.items():
        free = (
            torch.stack(
                [(at - place).abs() > PLACES_APART_S for place in found.values()]
            ).all(0)
            if found
            else torch.ones_like(at, dtype=torch.bool)
        )
        if bool(free.any()):
            found[name] = round(
                float(
                    at[
                        torch.where(
                            free, value, value.new_tensor(-1000000000.0)
                        ).argmax()
                    ]
                ),
                1,
            )
    return (found, beat_of(stroke.mean(0) * sounds))


@torch.no_grad()
def proof_of(
    wave: torch.Tensor,
    runs: list,
    strange: torch.Tensor,
    most_apart: dict[int, float] | None,
) -> tuple[dict, torch.Tensor]:
    loud, bound = (float(loud_power(wave)), between_the_partials(wave))
    cells = bound.shape[1]
    _, level, cut = by_moments(wave)
    level, cut = (
        torch.cat((part, part[-1:].expand(max(0, cells - len(part)))))[:cells]
        for part in (level, cut)
    )
    plays = ~cut & (
        level > max(float(db(torch.tensor(loud))) - PLAYS_WITHIN_DB, SILENT_DB)
    )
    if int(plays.sum()) < SECOND:
        raise ValueError("it plays for less than a second")
    told = [run(wave) for run in runs]
    noises, sound = (
        [in_octaves(noise, cells) for noise, _ in told],
        in_octaves(told[0][1], cells),
    )
    first = noises[0]
    over, when = in_seconds(db(first) - db(bound), plays)
    steady = first[:, plays].mean(1)
    slopes = following(
        *(functional.avg_pool1d(part[None], 3, 3)[0] for part in (first, sound)),
        functional.avg_pool1d(plays[None, None].float(), 3, 3)[0, 0] > 0.99,
    )
    laid = as_loud_as(strange[:, : wave.shape[1]], steady)
    risen = []
    for louder in LOUDER_DB:
        more = laid * 10 ** (louder / 20)
        after = in_octaves(runs[0](wave + more)[0], cells)[:, plays].mean(1)
        risen.append(
            rises(steady, after, in_octaves(power_of(more), cells)[:, plays].mean(1))
        )
    rows, highest = ({}, db(highest_middle(bound[:, plays]) / loud))
    for octave in ASKED:
        middle = float(highest[octave])
        row = {
            "told_under_db": round(float(db(steady[octave] / loud)), 1),
            "bound_under_db": round(middle, 1),
            BOUND: (
                round(float(over[octave, when].max()), 1) if bool(when.any()) else None
            ),
            LAID: [[round(float(part[octave]), 1) for part in pair] for pair in risen],
            FOLLOWS: None if slopes[octave] is None else round(slopes[octave], 2),
            APART: (
                round(
                    abs(
                        float(db(steady[octave]) - db(noises[1][octave, plays].mean()))
                    ),
                    1,
                )
                if len(noises) > 1
                else None
            ),
        }
        rows[f"{OCTAVES_HZ[octave - 1]:.0f} Hz"] = row | dict(
            zip(
                ("word", "why"),
                word_of(row, (most_apart or {}).get(octave)),
                strict=False,
            )
        )
    taken = taken_by_hand(wave, *told[0])
    places, beat = worst_places(taken, over, when)
    return (
        {
            "loud_db": round(float(db(torch.tensor(loud))), 1),
            "octaves": rows,
            "word": (
                NOT_KNOWN
                if any(row["word"] == NOT_KNOWN for row in rows.values())
                else PASSED
            ),
            "places": places,
            "beat": beat,
        },
        taken,
    )


def word_of(row: dict, most_apart: float | None) -> tuple[str, list[str]]:
    if row["bound_under_db"] <= CLEAN_UNDER_DB:
        return (CLEAN, [])
    why = []
    if row[BOUND] is None or row[BOUND] > OVER_THE_BOUND_DB:
        why.append(BOUND)
    if any((abs(rose - should) > RISES_WITHIN_DB for rose, should in row[LAID])):
        why.append(LAID)
    if row[FOLLOWS] is None:
        why.append(f"{FOLLOWS}: {NOT_ASKED}")
    elif abs(row[FOLLOWS]) > MOST_FOLLOWING:
        why.append(FOLLOWS)
    if row[APART] is None or most_apart is None:
        why.append(f"{APART}: {NOT_ASKED}")
    elif row[APART] > most_apart:
        why.append(APART)
    return (NOT_KNOWN if why else PASSED, why)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Ask a band without rests, song by song and octave by "
            "octave, whether what a noise network tells of it can "
            "be believed: the five questions of docs/cleaner.md. "
            "The fifth, what was taken, is written out for the "
            "eye and the ear, and no pass by itself; the beat is "
            "told as the time after which its strokes are most "
            "alike."
        )
    )
    parser.add_argument(
        "weights",
        type=Path,
        nargs=2,
        help="the two runs of one lesson; the first one cuts",
    )
    parser.add_argument("files", type=Path, nargs="+")
    parser.add_argument(
        "--noises",
        type=Path,
        required=True,
        help="the list of the lesson: its testing half has a noise that no lesson had",
    )
    parser.add_argument(
        "--apart",
        type=Path,
        help=(
            "how far the two runs lie apart on bands whose rests "
            "were hidden from them, dB by the number of the "
            "octave; without it nothing passes"
        ),
    )
    parser.add_argument("--out", type=Path, required=True, help="a new folder")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args(argv)
    device = torch.device(args.device)
    runs = [network(path, device) for path in args.weights]
    noises, draw = (
        SteadyNoises(listed(args.noises), TESTING),
        np.random.default_rng(args.seed),
    )
    most = (
        {
            int(octave): float(value)
            for octave, value in json.loads(
                args.apart.read_text(encoding="utf-8")
            ).items()
        }
        if args.apart
        else None
    )
    args.out.mkdir(parents=True)
    for number, path in enumerate(args.files):
        audio, rate = sf.read(path, dtype="float64", always_2d=True)
        wave = (
            torch.from_numpy(
                quickly_at_rate(audio.T[:2], rate).astype(np.float32).copy()
            )
            .to(device)
            .expand(2, -1)
        )
        name = str(draw.choice(sorted(noises.tracks)))
        told, taken = proof_of(
            wave,
            [lambda part, run=run: run(part, "")[:2] for run in runs],
            noises.long(name, wave.shape[1], draw).to(device),
            most,
        )
        for reason, second in told["places"].items():
            start = max(
                0,
                min(
                    round((second - PLACE_S / 2) * RATE),
                    wave.shape[1] - round(PLACE_S * RATE),
                ),
            )
            for part, whole in (
                ("taken", taken),
                ("left", wave - taken),
                ("as it was", wave),
            ):
                sf.write(
                    args.out / f"{number:03} {path.stem}, {reason}, {part}.wav",
                    whole[:, start : start + round(PLACE_S * RATE)].T.cpu().numpy(),
                    RATE,
                    subtype="FLOAT",
                )
        with open(args.out / "proofs.jsonl", "a", encoding="utf-8") as rows:
            rows.write(
                json.dumps(
                    {"file": path.as_posix(), "laid": name, **told}, ensure_ascii=False
                )
                + "\n"
            )
        say(
            path.name,
            told["word"],
            {
                octave: row["why"]
                for octave, row in told["octaves"].items()
                if row["why"]
            },
            flush=True,
        )


if __name__ == "__main__":
    main()
