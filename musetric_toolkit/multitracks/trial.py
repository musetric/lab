# ruff: noqa: PLC0415
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np

from musetric_toolkit.denoise_audio.audio_io import decoded, pcm_hash, save_results
from musetric_toolkit.denoise_audio.corrections import manual_adjustment
from musetric_toolkit.denoise_audio.parameters import RATE, SCALE
from musetric_toolkit.denoise_audio.tone_tail import adjust_end
from musetric_toolkit.multitracks.noise import (
    audio_of,
    companion,
    donors_for,
    options,
    read_rows,
)


def lookup(root: Path, key: str) -> tuple[dict, dict]:
    matches = (
        (plan, item)
        for table in ("processing", "originals")
        for plan in read_rows(root, table)
        for item in plan.get("noise_replays", [])
        if item["trial_id"] == key
    )
    try:
        record, run = next(matches)
    except StopIteration as err:
        raise ValueError(f"Unknown trial {key}") from err
    if next(matches, None) is not None:
        raise ValueError("Duplicate trial ID")
    if record["id"] != run["id"]:
        raise ValueError("Trial track mismatch")
    return record, run


def excerpt(signal: np.ndarray, run: dict) -> np.ndarray:
    start = run.get("first_frame") or 0
    end = start + run["frames"]
    if type(start) is not int or not 0 <= start < end <= len(signal):
        raise ValueError("Invalid trial boundaries")
    if run.get("process_full_then_crop"):
        return (
            np.rint(signal * SCALE) / SCALE
            if run["input_relation"] == "decoded_rounded_excerpt"
            else signal
        )
    part = signal[start:end]
    if run["input_relation"] == "decoded_rounded_excerpt":
        part = np.rint(part * SCALE) / SCALE
    if part.shape[1] != run["channels"]:
        raise ValueError("Trial channel mismatch")
    return part


def verify_input(signal: np.ndarray, checksum: str) -> None:
    if (
        not np.array_equal(signal * SCALE, np.rint(signal * SCALE))
        or pcm_hash(signal) != checksum
    ):
        raise ValueError("Wrong PCM for this trial")


def earlier_estimate(
    plan: dict, run: dict, key: str, signal: np.ndarray
) -> tuple[np.ndarray, bool]:
    from musetric_toolkit.denoise_audio.inference import denoise

    (prior,) = (item for item in plan["noise_replays"] if item["trial_id"] == key)
    if (
        prior["input_relation"] != "direct"
        or prior["source_sha256"] != run["source_sha256"]
        or prior.get("correction_json")
        or prior["filter_id"] != "steady"
    ):
        raise ValueError("Invalid earlier estimate")
    parameters = {k: v for k, v in prior["settings"].items() if v is not None}
    parameters["profile"] = prior["engine_profile"]
    noise = denoise(signal, RATE, "steady", parameters=parameters).estimate
    return noise, pcm_hash(noise) == prior["layers"]["taken"]["pcm_s32le_sha256"]


def prepare(
    root: Path, record: dict, run: dict, info: dict, signal: np.ndarray
) -> tuple[np.ndarray, dict]:
    from musetric_toolkit.denoise_audio.prepare_spill import prepare_spill
    from musetric_toolkit.multitracks.early_layers import (
        KEYS,
        WITHOUT_BAND,
        early_layer,
    )

    key = run.get("preparation_id")
    if not key:
        raise ValueError(
            "Missing reference fit. Supply the archived remainder via --intermediate"
        )
    (fit,) = (row for row in record["headphone_models"] if row["id"] == key)
    if fit["remainder_pcm_s32le_sha256"] != run["analysis_pcm_s32le_sha256"]:
        raise ValueError("Headphone recipe targets a different layer")
    settings = json.loads(fit["parameters_json"])
    report, band = dict(recipe_id=key), None
    if settings["model"] not in WITHOUT_BAND:
        meta, band = companion(root, info, fit["reference"], fit["reference_sha256"])
        if meta["role"] != "instrumental" or len(band) != len(signal):
            raise ValueError("Expected matching instrumental")
        report["reference_sha256"] = meta["sha256"]
    if settings["model"] not in KEYS:
        less, _, details = prepare_spill(signal, band, settings)
        return less, dict(report, fit=details)
    earlier = None
    if settings.get("earlier_trial_id"):
        earlier, report["earlier_match"] = earlier_estimate(
            record, run, settings["earlier_trial_id"], signal
        )
    less, details = early_layer(signal, band, settings, earlier)
    return less, dict(report, fit=details)


def analysis_input(
    root: Path, plan: dict, run: dict, intermediate: Path | None
) -> tuple[dict, np.ndarray, np.ndarray, dict]:
    info, original = audio_of(root, run["id"])
    if (
        info["sha256"] != run["source_sha256"]
        or info["sample_rate"] != run["sample_rate"]
        or run["sample_rate"] != RATE
    ):
        raise ValueError("Wrong source or timebase")
    signal = excerpt(original, run)
    expected = run["analysis_pcm_s32le_sha256"]
    if intermediate:
        data, _ = decoded(intermediate, RATE)
        if data.shape != signal.shape:
            raise ValueError("Intermediate shape mismatch")
        verify_input(data, expected)
        return info, signal, data, dict(intermediate=True)
    if run.get("headphone_id"):
        verify_input(signal, run["source_pcm_s32le_sha256"])
        data, details = prepare(root, plan, run, info, signal)
        return info, signal, data, details
    verify_input(signal, expected)
    return info, signal, signal, {}


def compare(run: dict, sounds: dict) -> dict:
    checks = {}
    for name, samples in sounds.items():
        data = samples
        entry = run["layers"][name]
        count = entry.get("channels") or run["channels"]
        if count == 1 and data.shape[1] > 1 and np.array_equal(data[:, 0], data[:, 1]):
            data = data[:, :1]
        actual = pcm_hash(data)
        expected = entry["pcm_s32le_sha256"]
        checks[name] = dict(expected=expected, actual=actual, match=actual == expected)
    return checks


def apply_edits(
    plan: dict, run: dict, signal: np.ndarray, noise: np.ndarray
) -> tuple[np.ndarray, dict]:
    details = {}
    if run.get("end_adjustment"):
        settings = run["end_adjustment"]
        (base,) = (
            r
            for r in plan["noise_replays"]
            if r["trial_id"] == settings["from_trial_id"]
        )
        details["base_match"] = (
            pcm_hash(noise) == base["layers"]["taken"]["pcm_s32le_sha256"]
        )
        return adjust_end(noise, settings), details
    if not run.get("correction_json"):
        return noise, details
    spec = json.loads(run["correction_json"])
    details["base_match"] = pcm_hash(noise) == spec["base_pcm_s32le_sha256"]
    earlier = None
    if "reference" in spec:
        key = spec["reference"]["trial_id"]
        details["reference_trial"] = key
        earlier, details["reference_match"] = earlier_estimate(plan, run, key, signal)
    return manual_adjustment(signal, noise, spec, earlier), details


def replay(  # noqa: PLR0913
    root: Path,
    key: str,
    output: Path,
    *,
    intermediate: Path | None = None,
    flac: bool = False,
    candidate: str | None = None,
) -> dict:
    import torch

    from musetric_toolkit.denoise_audio.inference import Inputs, denoise

    if output.exists() or output.resolve().is_relative_to(root.resolve()):
        raise ValueError("Use a new directory outside the dataset")
    plan, run = lookup(root, key)
    if run["input_relation"] == "source_match_only":
        raise ValueError("Source version cannot be aligned to the archived input")
    profile = run.get("engine_profile")
    if not profile and not candidate:
        raise ValueError(
            "Unpinned trial. Set --candidate-profile to test a hypothesis."
        )
    params = {k: v for k, v in run["settings"].items() if v is not None}
    params["profile"] = candidate or profile
    info, original, signal, prep = analysis_input(root, plan, run, intermediate)
    donors, hashes = donors_for(root, info, params)
    method = run["filter_id"]
    result = denoise(
        signal, RATE, method, parameters=params, inputs=Inputs(donors=donors)
    )
    noise, edits = apply_edits(plan, run, signal, result.estimate)
    sounds = {"taken": noise, "cleaned": signal - noise}
    if run.get("headphone_id"):
        sounds["headphones"] = original - signal
    actual = pcm_hash(signal)
    if run.get("process_full_then_crop"):
        a = run["first_frame"]
        b = a + run["frames"]
        original = original[a:b]
        sounds = {k: v[a:b] for k, v in sounds.items()}
    checks = compare(run, sounds)
    combined = sum(sounds.values())
    same = np.array_equal(combined, original)
    if not same and run["input_relation"] != "source_match_only":
        raise ValueError("Layers did not restore the source")
    report = dict(
        trial_id=key,
        cpu_threads=torch.get_num_threads(),
        track=info["id"],
        audio_sha256=info["sha256"],
        sample_rate=RATE,
        frames=len(original),
        analysis_frames=len(signal),
        method=method,
        recorded_profile=run["profile_id"],
        candidate_profile=candidate,
        settings=result.details["parameters"],
        analysis=result.details["analysis"],
        device=result.details["device"],
        preparation=prep,
        edits=edits,
        donor_sha256=hashes,
        analysis_pcm_s32le_sha256=actual,
        input_match=actual == run["analysis_pcm_s32le_sha256"],
        exact_sum=same,
        archive=checks,
        archive_match=all(c["match"] for c in checks.values())
        and actual == run["analysis_pcm_s32le_sha256"],
    )
    return save_results(output, RATE, sounds, report, flac=flac)


def main_cli(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Compare a noise separation with archived PCM hashes."
    )
    parser.add_argument("dataset", type=Path)
    parser.add_argument(
        "trial", help="trial_id in processing.noise_replays or originals.noise_replays"
    )
    parser.add_argument(
        "--intermediate",
        type=Path,
        help="Use the archived input to the noise filter. Requires an exact PCM match.",
    )
    parser.add_argument(
        "--candidate-profile",
        help="Test an alternative registered profile.",
    )
    parser.add_argument(
        "--require-exact",
        action="store_true",
        help="Exit with an error on any PCM mismatch after writing the receipt",
    )
    parser.add_argument(
        "--threads", type=int, help="Set PyTorch CPU threads for this replay"
    )
    args = options(parser, argv)
    if args.threads is not None:
        if args.threads < 1:
            parser.error("Use a positive thread count")
        import torch

        torch.set_num_threads(args.threads)
    report = replay(
        args.dataset,
        args.trial,
        args.output,
        intermediate=args.intermediate,
        flac=args.flac24,
        candidate=args.candidate_profile,
    )
    if report["archive_match"]:
        logging.info("All archived PCM hashes match")
    else:
        logging.warning("PCM differs from archive. Inspect receipt.json for each layer")
        if args.require_exact:
            raise SystemExit(1)


if __name__ == "__main__":
    main_cli()
