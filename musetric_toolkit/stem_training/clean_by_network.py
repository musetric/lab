from __future__ import annotations

import argparse
import math
from pathlib import Path

from musetric_toolkit.stem_sources.clean.beside import give_way
from musetric_toolkit.stem_training.manifest import say

if __name__ == "__main__":
    give_way()
import numpy as np
import soundfile as sf
import torch

from musetric_toolkit.stem_training.check_loudness import network, rests
from musetric_toolkit.stem_training.examples import smooth_size
from musetric_toolkit.stem_training.noise_hand import taken_by_hand
from musetric_toolkit.stem_training.noise_lesson import quickly_at_rate
from musetric_toolkit.stem_training.song_unet import RATE

CURVE = "quietest cells"


def back_at_rate(wave: np.ndarray, rate: int, length: int) -> np.ndarray:
    if rate == RATE:
        return wave[:, :length]
    shared = math.gcd(rate, RATE)
    units = smooth_size(-(-wave.shape[1] * shared // RATE) + 1)
    size, new = (units * RATE // shared, units * rate // shared)
    spectrum, bins = (np.fft.rfft(wave, n=size), new // 2 + 1)
    whole = np.zeros((len(wave), bins), complex)
    whole[:, : min(bins, spectrum.shape[1])] = spectrum[:, :bins]
    return np.fft.irfft(whole, new)[:, :length] * new / size


@torch.no_grad()
def noise_in(audio: np.ndarray, rate: int, told_of, device: torch.device) -> np.ndarray:
    wave = (
        torch.from_numpy(quickly_at_rate(audio, rate).astype(np.float32).copy())
        .to(device)
        .expand(2, -1)
    )
    noise, sound, _ = told_of(wave, "")
    return back_at_rate(
        taken_by_hand(wave, noise, sound).cpu().numpy().astype(np.float64),
        rate,
        audio.shape[1],
    )[: len(audio)]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Take the noise out of whole recordings by the word "
            "of a network: beside each other a file without the "
            "noise and a file of the noise alone, at the "
            "recording's own rate and loudness."
        )
    )
    parser.add_argument(
        "weights",
        help=f"weights of a run, or '{CURVE}' for the curve that the network is shown",
    )
    parser.add_argument("files", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)
    device = torch.device(args.device)
    told_of = rests if args.weights == CURVE else network(Path(args.weights), device)
    args.out.mkdir(parents=True, exist_ok=True)
    for path in args.files:
        audio, rate = sf.read(path, dtype="float64", always_2d=True)
        audio = audio.T[:2]
        taken = noise_in(audio, rate, told_of, device)
        for name, wave in (("music", audio - taken), ("noise", taken)):
            sf.write(
                args.out / f"{path.parent.name} {path.stem} {name}.wav",
                wave.T,
                rate,
                subtype="FLOAT",
            )
        say(
            path,
            f"{10 * np.log10(np.square(taken).mean() / np.square(audio).mean() + 1e-20):.1f} dB of it taken",  # noqa: E501
            flush=True,
        )


if __name__ == "__main__":
    main()
