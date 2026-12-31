from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from musetric_toolkit.stem_sources.clean.beside import give_way
from musetric_toolkit.stem_training.manifest import say

if __name__ == "__main__":
    give_way()
    os.environ["MUSETRIC_DENOISE_DEVICE"] = "cpu"
import numpy as np
import torch

from musetric_toolkit.stem_sources.clean.breaths import breaths_of, pitched_in, runs
from musetric_toolkit.stem_sources.clean.stems_apart import loud_power
from musetric_toolkit.stem_training.check_loudness import network, rests, true_loudness
from musetric_toolkit.stem_training.clean_by_network import CURVE
from musetric_toolkit.stem_training.noise_hand import kept_by_hand
from musetric_toolkit.stem_training.noise_lesson import (
    TESTING,
    VOICE,
    Recordings,
    SteadyNoises,
    by_people,
    from_hertz,
    listed,
)
from musetric_toolkit.stem_training.song_unet import RATE

BREATHS, ESSES, ENDS, SUNG = (
    "breaths",
    "s-sounds",
    "ends of phrases",
    "the rest of the singing",
)
TRUTH = "true loudness"
KINDS = (BREATHS, ESSES, ENDS, SUNG)
LEVELS_DB = (-32.0, -42.0, -52.0)
MOMENT = 441
SOUNDS_DB, REST_S, END_S, ESS_S, ESS_OVER_DB, ESS_WITHIN_DB = (
    -50.0,
    0.25,
    0.3,
    0.05,
    6.0,
    35.0,
)
BELOW_HZ, ABOVE_HZ, READ_FROM_HZ = (2000.0, 4000.0, 250.0)
MUCH_LOST_DB, CLEAN_DB = (3.0, -65.0)


def moments(
    wave: torch.Tensor, first_hz: float = READ_FROM_HZ, last_hz: float = RATE / 2
) -> np.ndarray:
    spectrum = torch.fft.rfft(wave)
    hertz = torch.fft.rfftfreq(wave.shape[1], 1 / RATE, device=wave.device)
    part = torch.fft.irfft(
        spectrum * ((hertz >= first_hz) & (hertz < last_hz)), n=wave.shape[1]
    )
    return (
        part[:, : wave.shape[1] // MOMENT * MOMENT]
        .reshape(2, -1, MOMENT)
        .square()
        .mean((0, 2))
        .cpu()
        .numpy()
        .astype(np.float64)
    )


def places_in(wave: torch.Tensor) -> dict[str, list[tuple[int, int]]]:
    loud, level = (float(loud_power(wave)), moments(wave))
    sounds = level > loud * 10 ** (SOUNDS_DB / 10)
    recording = wave.T.cpu().numpy().astype(np.float64)
    pitched = pitched_in(recording, RATE)
    breaths = [
        (
            round(breath["at_s"][0] * RATE / MOMENT),
            round(breath["at_s"][1] * RATE / MOMENT),
        )
        for breath in breaths_of(recording, RATE, pitched)
    ]
    low, high = (moments(wave, last_hz=BELOW_HZ), moments(wave, ABOVE_HZ))
    taken = marked(breaths, len(level))
    hiss = (
        ~taken
        & (high > low * 10 ** (ESS_OVER_DB / 10))
        & (level > loud * 10 ** (-ESS_WITHIN_DB / 10))
    )
    esses = [run for run in runs(hiss) if run[1] - run[0] >= ESS_S * RATE / MOMENT]
    taken |= marked(esses, len(level))
    sung = sounds & ~marked(breaths, len(level))
    for first, last in runs(~sung):
        if last - first < REST_S * RATE / MOMENT:
            sung[first:last] = True
    ends = [
        (max(first, last - round(END_S * RATE / MOMENT)), last)
        for first, last in runs(sung)
        if last < len(level)
    ]
    ends_too = marked(ends, len(level)) & ~taken
    return {
        BREATHS: breaths,
        ESSES: esses,
        ENDS: runs(ends_too),
        SUNG: runs(sounds & ~taken & ~ends_too),
    }


def marked(spans: list[tuple[int, int]], length: int) -> np.ndarray:
    on = np.zeros(length, bool)
    for first, last in spans:
        on[first:last] = True
    return on


def lost_in(
    places: dict[str, list[tuple[int, int]]], voice: np.ndarray, kept: np.ndarray
) -> dict[str, list[float]]:
    def under(first, last):
        return round(
            float(10 * np.log10(kept[first:last].sum() / voice[first:last].sum())), 2
        )

    return {
        kind: [under(*span) for span in spans if voice[slice(*span)].sum() > 0]
        for kind, spans in places.items()
    }


@torch.no_grad()
def read_voice(
    voice: torch.Tensor, noises: dict[str, torch.Tensor], told_of
) -> list[dict]:
    loud, places, whole = (float(loud_power(voice)), places_in(voice), moments(voice))
    rows = []
    for name, noise in noises.items():
        for level in LEVELS_DB:
            laid = noise * (loud * 10 ** (level / 10)) ** 0.5
            told, sound, _ = told_of(voice + laid, VOICE, laid, voice)
            kept, left = kept_by_hand(voice + laid, told, sound, voice, laid)
            rows.append(
                {
                    "noise": name,
                    "under_db": level,
                    "lost_db": lost_in(places, whole, moments(kept)),
                    "noise_left_db": lost_in(places, moments(laid), moments(left)),
                }
            )
    return rows


def middle_and_worst(values: list[float]) -> str:
    if not values:
        return "none"
    return f"{np.median(values):.1f}, the worst tenth {np.quantile(values, 0.1):.1f}, more than {MUCH_LOST_DB:.0f} dB lost in {100 * np.mean(np.array(values) < -MUCH_LOST_DB):.0f}% of {len(values)}"  # noqa: E501


def lines_of(rows: list[dict]) -> list[str]:
    lines = []
    for voice in dict.fromkeys(row["voice"] for row in rows):
        ours = [row for row in rows if row["voice"] == voice]
        lines.append(
            f"{voice}, {ours[0]['person']}, its own noise {ours[0]['own_db']:.0f} dB under its singing"  # noqa: E501
            + (", decides nothing" if ours[0].get("told_only") else "")
        )
        for kind in KINDS:
            for level in LEVELS_DB:
                here = [row for row in ours if row["under_db"] == level]
                lost, left = (
                    [value for row in here for value in row[key][kind]]
                    for key in ("lost_db", "noise_left_db")
                )
                lines.append(
                    f"  {kind}, noise at {level:.0f} dB: of the voice stays {middle_and_worst(lost)}; of the noise stays {np.median(left):.1f} dB"  # noqa: E501
                    if lost
                    else f"  {kind}, noise at {level:.0f} dB: none"
                )
    return lines


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "How much of a voice goes with the noise: breaths, "
            "s-sounds and ends of phrases apart, singer by "
            "singer. Known noise is laid over clean voices of the "
            "testing side; what the hand does by the word of the "
            "network is done to the voice alone and to the noise "
            "alone."
        )
    )
    parser.add_argument(
        "weights",
        help=f"weights of a run, or '{CURVE}' for the curve that the "
        f"network is shown, or '{TRUTH}' for the noise and the voice told as they are",
    )
    parser.add_argument("--clean", type=Path, required=True)
    parser.add_argument("--noises", type=Path, required=True)
    parser.add_argument(
        "--out", type=Path, required=True, help="a new file for the rows"
    )
    parser.add_argument(
        "--told-only", default="", help="voices that decide nothing, by commas"
    )
    parser.add_argument("--noises-each", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)
    device = torch.device(args.device)
    told_of = {CURVE: rests, TRUTH: true_loudness}.get(args.weights) or network(
        Path(args.weights), device
    )
    noises = SteadyNoises(listed(args.noises), TESTING)
    voices = [
        row
        for row in by_people(listed(args.clean), TESTING, listed(args.noises))
        if row["kind"] == VOICE
    ]
    waves = Recordings(voices, True, lambda row: "").waves
    names, rows = (sorted(noises.tracks), [])
    with args.out.open("x", encoding="utf-8") as file:
        for index, row in enumerate(voices):
            voice, draw = (
                waves[row["file"]].to(device).expand(2, -1),
                np.random.default_rng([args.seed, index]),
            )
            laid = {
                name: noises.long(name, voice.shape[1], draw).to(device)
                for name in (
                    names[int(at)]
                    for at in draw.permutation(len(names))[: args.noises_each]
                )
            }
            laid = {
                name: wave / from_hertz(wave, READ_FROM_HZ).square().mean().sqrt()
                for name, wave in laid.items()
            }
            whose = {
                "voice": f"{row['song']}, {row['track']}",
                "person": row["person"],
                "own_db": row.get("left_under_db") or row["own_noise_db"],
                "told_only": row["song"] in args.told_only.split(","),
            }
            whose["own_db"] = float(
                10
                * np.log10(
                    sum(10 ** (value / 10) for value in np.atleast_1d(whose["own_db"]))
                )
            )
            for read in read_voice(voice, laid, told_of):
                rows.append({**whose, **read})
                file.write(json.dumps(rows[-1]) + "\n")
    say("\n".join(lines_of(rows)))


if __name__ == "__main__":
    main()
