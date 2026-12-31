# ruff: noqa: PLC0415
from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import soundfile as sf

from musetric_toolkit.denoise_audio.audio_io import digest, save_results
from musetric_toolkit.denoise_audio.parameters import RATE, SCALE, SPILL_REST

if TYPE_CHECKING:
    from collections.abc import Iterator

__all__ = ["RATE", "SCALE", "main_cli", "separate"]
MAXIMUM_CHANNELS = 2


def read_rows(root: Path, name: str) -> Iterator[dict]:
    with (root / "metadata" / f"{name}.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def select(root: Path, name: str, key: str) -> dict:
    (entry,) = (row for row in read_rows(root, name) if row["id"] == key)
    return entry


def audio_of(root: Path, track: str) -> tuple[dict, np.ndarray]:
    info = select(root, "files", track)
    path = (root / info["path"]).resolve(strict=True)
    if not path.is_relative_to(root.resolve()) or path.suffix.lower() not in {
        ".flac",
        ".mp3",
        ".wav",
    }:
        raise ValueError("Use a local dataset checkout and local audio")
    if digest(path) != info["sha256"]:
        raise ValueError("File hash mismatch")
    signal, rate = sf.read(path, always_2d=True, dtype="float64")
    if rate != info["sample_rate"] or signal.shape != (
        info["frames"],
        info["channels"],
    ):
        raise ValueError("The recording has a different timebase")
    if signal.shape[1] > MAXIMUM_CHANNELS or not np.isfinite(signal).all():
        raise ValueError("Expected finite mono or stereo samples")
    return info, signal


def profiled(settings: dict, record: str) -> dict:
    if not settings.get("profile"):
        raise ValueError(f"{record} names no denoise profile")
    return settings


def window(event: dict, audio: np.ndarray) -> np.ndarray:
    start, end = event["start_sample"], event["end_sample"]
    if (
        event["scope"] != "interval"
        or type(start) is not int
        or type(end) is not int
        or not 0 <= start < end <= len(audio)
        or end - start != event["duration_samples"]
    ):
        raise ValueError("This event has no verified interval")
    return audio[start:end]


def companion(
    root: Path, info: dict, key: str, expected: str | None = None
) -> tuple[dict, np.ndarray]:
    entry, sound = audio_of(root, key)
    if (
        entry["recording"] != info["recording"]
        or entry["sample_rate"] != info["sample_rate"]
    ):
        raise ValueError("Reference has a different recording or sample rate")
    if expected and expected != entry["sha256"]:
        raise ValueError("Reference hash mismatch")
    return entry, sound


def donors_for(
    root: Path, info: dict, params: dict
) -> tuple[tuple[np.ndarray, ...], list[str]]:
    item = params.get("borrowed_rests")
    if not item:
        return (), []
    entries = item if isinstance(item, list) else [item]
    sounds, hashes, settings = [], [], []
    for row in entries:
        copy = row.copy()
        key = copy.pop("track")
        meta, sound = companion(root, info, key, copy.pop("sha256", None))
        hashes.append(meta["sha256"])
        sounds.append(sound)
        settings.append(copy)
    params["borrowed_rests"] = settings if isinstance(item, list) else settings[0]
    return tuple(sounds), hashes


def estimate(
    root: Path, info: dict, audio: np.ndarray, event: dict, method: str
) -> tuple[dict, dict]:
    from musetric_toolkit.denoise_audio.inference import Inputs, denoise

    params = {}
    band = None
    evidence = {}
    if method in ("steady", "combined", "bleed"):
        plan = select(root, "processing", info["id"])
        if method != "bleed":
            if plan["noise_target_sha256"] != info["sha256"]:
                raise ValueError("Processing recipe targets different audio")
            kept = {k: v for k, v in plan["noise_settings"].items() if v is not None}
            params = profiled(kept, f"The processing row {info['id']}")
        if method != "steady":
            fit = plan.get("bleed_settings") or {}
            key = event["related_track"]
            if key != fit.get("reference", key):
                raise ValueError("Reference changed")
            other, band = companion(root, info, key, fit.get("reference_sha256"))
            if (
                other["role"] != "instrumental"
                or other["kind"] != "aligned"
                or info["kind"] != "aligned"
            ):
                raise ValueError("Expected aligned voice and accompaniment")
            evidence["reference_sha256"] = other["sha256"]
            rests = sorted(
                [r["start_s"], r["end_s"]]
                for r in read_rows(root, "events")
                if r["track"] == info["id"]
                and "vocal_rest" in r["attributes"]
                and r["sha256"] == info["sha256"]
                and r["end_s"] is not None
                and r["end_s"] - r["start_s"] > SPILL_REST
            )
            if fit and rests != fit["vocal_rests_s"]:
                raise ValueError("Rest events and reference settings disagree")
            params["vocal_rests_s"] = rests
    if method == "floor":
        params = {"vocal": info["role"] != "instrumental"}
    if method == "fixed_lines":
        chosen = {"fit_hz": event["fit_hz"], "profile": event.get("profile")}
        params = profiled(chosen, f"The event {event['id']}")
    donors, evidence["donor_sha256"] = donors_for(root, info, params)
    result = denoise(
        audio,
        info["sample_rate"],
        method,
        parameters=params,
        inputs=Inputs(band, donors),
    )
    return result.arrays(), {**result.details, **evidence}


def separate(
    root: Path, output: Path, row: dict, method: str, *, flac: bool = False
) -> dict:
    if output.resolve().is_relative_to(root.resolve()):
        raise ValueError("Keep generated output outside the dataset")
    if method not in row["method_ids"]:
        raise ValueError("The event has no recipe for this method")
    if row["target"] == "recipe":
        raise ValueError("Rebuild listening copies with the listening renderer")
    info, audio = audio_of(root, row["track"])
    rate = info["sample_rate"]
    if row["sha256"] != info["sha256"] or row["sample_rate"] != rate:
        raise ValueError("Event and file are from different versions")
    report = dict(
        event=row["id"],
        audio_sha256=info["sha256"],
        method=method,
        sample_rate=rate,
        restrictions=row["restrictions"],
    )
    if method == "window":
        layers = {"excerpt": window(row, audio)}
    else:
        layers, details = estimate(root, info, audio, row, method)
        report.update(details=details, exact_sum=details["exact_sum"])
    return save_results(output, rate, layers, report, flac=flac)


def options(
    parser: argparse.ArgumentParser, argv: list[str] | None
) -> argparse.Namespace:
    parser.add_argument(
        "output", type=Path, help="New output directory outside the dataset"
    )
    parser.add_argument(
        "--log-level", choices=["debug", "info", "warn", "error"], default="info"
    )
    parser.add_argument(
        "--flac24", action="store_true", help="Require lossless 24-bit FLAC output"
    )
    parser.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default=os.environ.get("MUSETRIC_DENOISE_DEVICE", "cpu"),
    )
    args = parser.parse_intermixed_args(argv)
    logging.basicConfig(level=args.log_level.upper())
    if (
        args.output.resolve().is_relative_to(args.dataset.resolve())
        or args.output.exists()
    ):
        parser.error("Use a new directory outside the dataset")
    os.environ["MUSETRIC_DENOISE_DEVICE"] = args.device
    if getattr(args, "method", None) != "window":
        from musetric_toolkit.denoise_audio.tensors import DEVICE

        if str(DEVICE) != args.device:
            parser.error("Select the backend in a fresh process")
    return args


def main_cli(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Review one event or estimate a layer on its complete track."
    )
    parser.add_argument("dataset", type=Path)
    parser.add_argument("event", help="ID from metadata/events.jsonl")
    parser.add_argument(
        "method",
        choices=[
            "window",
            "steady",
            "floor",
            "fixed_lines",
            "hum50",
            "bleed",
            "combined",
        ],
    )
    args = options(parser, argv)
    row = select(args.dataset, "events", args.event)
    report = separate(args.dataset, args.output, row, args.method, flac=args.flac24)
    logging.info("Outputs for %s %s", args.event, report["output_sha256"])


if __name__ == "__main__":
    main_cli()
