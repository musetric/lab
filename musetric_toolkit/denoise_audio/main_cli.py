# ruff: noqa: PLC0415
from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path

from musetric_toolkit.denoise_audio.audio_io import decoded, digest, save_results
from musetric_toolkit.denoise_audio.parameters import DEFAULTS


def select_device(parser: argparse.ArgumentParser, device: str) -> None:
    os.environ["MUSETRIC_DENOISE_DEVICE"] = device
    from musetric_toolkit.denoise_audio.tensors import DEVICE

    if str(DEVICE) != device:
        parser.error(
            "The backend is already initialized. Select the device in a new process"
        )


def main_cli(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Separate background in mono or stereo audio."
    )
    parser.add_argument(
        "audio", type=Path, help="WAV, FLAC or another libsndfile input"
    )
    parser.add_argument("output", type=Path, help="New output directory")
    parser.add_argument("--method", choices=sorted(DEFAULTS), default="steady")
    parser.add_argument(
        "--parameters",
        type=Path,
        help="JSON object with method settings in seconds, Hz and dB",
    )
    parser.add_argument(
        "--reference",
        type=Path,
        help="Aligned band for leakage (automatic, 44100 Hz), bleed or combined",
    )
    parser.add_argument(
        "--donor",
        action="append",
        type=Path,
        default=[],
        help="Recording supplying borrowed rests, in parameter order",
    )
    parser.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default=os.environ.get("MUSETRIC_DENOISE_DEVICE", "cpu"),
    )
    parser.add_argument(
        "--flac24",
        action="store_true",
        help="Require lossless PCM24 instead of double WAV",
    )
    parser.add_argument(
        "--log-level", choices=["debug", "info", "warn", "error"], default="info"
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=args.log_level.upper())
    if args.output.exists():
        parser.error("The output directory must be new")
    select_device(parser, args.device)
    from musetric_toolkit.denoise_audio.inference import Inputs, denoise

    args_data = (
        json.loads(args.parameters.read_text(encoding="utf8"))
        if args.parameters
        else {}
    )
    audio, rate = decoded(args.audio)
    reference = decoded(args.reference, rate)[0] if args.reference else None
    donors = tuple(decoded(p, rate)[0] for p in args.donor)
    out = denoise(
        audio, rate, args.method, parameters=args_data, inputs=Inputs(reference, donors)
    )
    report = dict(
        method=args.method,
        sample_rate=rate,
        frames=len(audio),
        channels=audio.shape[1],
        audio_sha256=digest(args.audio),
        reference_sha256=digest(args.reference) if args.reference else None,
        donor_sha256=[digest(p) for p in args.donor],
        **out.details,
    )
    result = save_results(args.output, rate, out.arrays(), report, flac=args.flac24)
    logging.info("Output checksums %s", result["output_sha256"])


if __name__ == "__main__":
    main_cli()
