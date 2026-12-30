# ruff: noqa: C901, PLC0415
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import soundfile as sf

if TYPE_CHECKING:
    from collections.abc import Iterator

RATE = 44100
MINIMUM_SECONDS = 4
MAXIMUM_CHANNELS = 2
SCALE = 2**23


def read_rows(root: Path, name: str) -> Iterator[dict]:
    with (root / "metadata" / f"{name}.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def select(root: Path, name: str, key: str) -> dict:
    (entry,) = (row for row in read_rows(root, name) if row["id"] == key)
    return entry


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def audio_of(root: Path, track: str) -> tuple[dict, np.ndarray]:
    info = select(root, "files", track)
    path = (root / info["path"]).resolve(strict=True)
    if not path.is_relative_to(root.resolve()) or path.suffix != ".flac":
        raise ValueError("Use a local dataset checkout and a FLAC track")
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


def estimate_bleed(
    root: Path, info: dict, audio: np.ndarray, event: dict
) -> tuple[np.ndarray, dict]:
    from musetric_toolkit.multitracks import headphone_band

    other, band = audio_of(root, event["related_track"])
    if (
        other["role"] != "instrumental"
        or other["kind"] != "aligned"
        or other["recording"] != info["recording"]
        or other["sample_rate"] != RATE
        or len(band) != len(audio)
        or info["kind"] != "aligned"
    ):
        raise ValueError("The reference must be the matching aligned accompaniment")
    rests = sorted(
        (r["start_s"], r["end_s"])
        for r in read_rows(root, "events")
        if r["track"] == info["id"]
        and "vocal_rest" in r["attributes"]
        and r["sha256"] == info["sha256"]
        and r["end_s"] is not None
        and r["end_s"] - r["start_s"] > headphone_band.SHORTEST_REST
    )
    if not rests:
        raise ValueError("No measured vocal rests for the reference fit")
    recording = np.rint(audio.T * SCALE).astype(np.int64)
    _, _, leak, account = headphone_band.three_layers(
        recording, recording, band.T.astype(np.float32), rests
    )
    return leak.T.astype(np.float64) / SCALE, dict(
        rests=rests, reference_sha256=other["sha256"], fits=account
    )


def estimate(
    root: Path, info: dict, audio: np.ndarray, event: dict, method: str
) -> tuple[np.ndarray, dict]:
    rate = info["sample_rate"]
    if len(audio) < MINIMUM_SECONDS * rate:
        raise ValueError("Full-track methods require at least four seconds")
    if method == "hum50":
        from musetric_toolkit.multitracks.without_hum import without_hum

        mono = audio.mean(1)
        estimated = mono - without_hum(mono, rate)
        return np.repeat(estimated[:, None], audio.shape[1], axis=1), dict(
            mains_hz=50, mode="mid"
        )
    if rate != RATE:
        raise ValueError("This method requires a 44100 Hz track")
    if method == "steady":
        from musetric_toolkit.multitracks.conditioning import corrected_cut

        plan = select(root, "processing", info["id"])
        if plan["noise_target_sha256"] != info["sha256"]:
            raise ValueError("Processing recipe targets different audio")

        def reference(key: str) -> np.ndarray:
            entry, sound = audio_of(root, key)
            if entry["recording"] != info["recording"] or entry["sample_rate"] != rate:
                raise ValueError("Reference rest has a different recording or rate")
            return sound

        return corrected_cut(audio, rate, plan["noise_settings"], reference)
    if method == "floor":
        from musetric_toolkit.multitracks.noise_floor import noise_of

        result = noise_of(audio, rate, sings=info["role"] != "instrumental")
        return result.noise, result.told
    if method == "fixed_lines":
        from musetric_toolkit.multitracks.fixed_lines import cut

        tones = tuple(event["fit_hz"])
        if not tones or not all(math.isfinite(x) and 0 < x < rate / 2 for x in tones):
            raise ValueError("No valid frequencies to fit")
        estimate, decisions = cut(audio, rate, tones)
        return estimate, dict(lines=decisions)
    if method == "bleed":
        return estimate_bleed(root, info, audio, event)
    raise ValueError("Unknown noise method")


def save_wave(folder: Path, name: str, audio: np.ndarray, rate: int) -> str:
    target = folder / (name + ".wav")
    sf.write(target, audio, rate, format="WAV", subtype="DOUBLE")
    written, written_rate = sf.read(target, always_2d=True, dtype="float64")
    if written_rate != rate or not np.array_equal(written, audio):
        raise ValueError("Round trip changed samples")
    return digest(target)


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


def separate(root: Path, output: Path, row: dict, method: str) -> dict:
    if method not in row["method_ids"]:
        raise ValueError("The event has no recipe for this method")
    if row["target"] == "recipe":
        raise ValueError("Rebuild listening copies with the listening renderer")
    info, audio = audio_of(root, row["track"])
    rate = info["sample_rate"]
    if row["sha256"] != info["sha256"] or row["sample_rate"] != rate:
        raise ValueError("Event and file are from different versions")
    report = {
        "event": row["id"],
        "audio_sha256": info["sha256"],
        "method": method,
        "sample_rate": rate,
        "restrictions": row["restrictions"],
    }
    if method == "window":
        layers = {"excerpt": window(row, audio)}
    else:
        layer, details = estimate(root, info, audio, row, method)
        if layer.shape != audio.shape or not np.isfinite(layer).all():
            raise ValueError("Invalid noise estimate")
        removed = np.rint(layer * SCALE) / SCALE
        kept = audio - removed
        if not np.array_equal(kept + removed, audio):
            raise ValueError("The two layers do not sum to the input")
        layers = {"estimate": removed, "remainder": kept}
        report.update(details=diagnostics(details), exact_sum=True)
    payload = json.dumps(report, allow_nan=False, default=scalar)
    output.mkdir(parents=True, exist_ok=False)
    files = {key: save_wave(output, key, layer, rate) for key, layer in layers.items()}
    result = {**json.loads(payload), "output_sha256": files}
    (output / "receipt.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    return result


def diagnostics(value: object) -> object:
    if isinstance(value, dict):
        return {key: diagnostics(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [diagnostics(item) for item in value]
    if isinstance(value, (np.ndarray, np.generic)):
        return diagnostics(scalar(value))
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def scalar(value: object) -> object:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(type(value).__name__)


def main_cli(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Review one event or estimate a layer on its complete track."
    )
    parser.add_argument("dataset", type=Path)
    parser.add_argument("event", help="ID from metadata/events.jsonl")
    parser.add_argument(
        "method", choices=["window", "steady", "floor", "fixed_lines", "hum50", "bleed"]
    )
    parser.add_argument(
        "output", type=Path, help="New output directory outside the dataset"
    )
    parser.add_argument(
        "--log-level", choices=["debug", "info", "warn", "error"], default="info"
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=args.log_level.upper())
    if args.output.resolve().is_relative_to(args.dataset.resolve()):
        parser.error("Keep generated output outside the dataset")
    row = select(args.dataset, "events", args.event)
    report = separate(args.dataset, args.output, row, args.method)
    logging.info("Outputs for %s %s", args.event, report["output_sha256"])


if __name__ == "__main__":
    main_cli()
