# ruff: noqa: PLC0415
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np

from musetric_toolkit.denoise_audio.audio_io import (
    decoded,
    digest,
    pcm_hash,
    save_results,
)
from musetric_toolkit.denoise_audio.parameters import RATE
from musetric_toolkit.multitracks import raw_edits, raw_rebuild, raw_takes
from musetric_toolkit.multitracks.noise import audio_of, options, profiled, select
from musetric_toolkit.multitracks.raw_rounding import Rounding


def monitor_input(
    root: Path, spec: dict, pcm: np.ndarray, monitor: Path | None
) -> tuple[np.ndarray, dict]:
    if monitor is None and spec["requires_monitor_subtraction"]:
        from musetric_toolkit.denoise_audio.prepare_spill import prepare_spill

        fit = spec["preparation"]
        file, band = audio_of(root, fit["reference"])
        if file["sha256"] != fit["reference_sha256"] or file["sample_rate"] != RATE:
            raise ValueError("Wrong accompaniment")
        result, _, report = prepare_spill(
            pcm.astype(float) / 2**31, band, json.loads(fit["parameters_json"])
        )
        return result, dict(mode="estimated", fit=report)
    layer = None
    if monitor is not None:
        provided, _ = decoded(monitor, RATE)
        if pcm_hash(provided) != spec["monitor_pcm_s32le_sha256"] or not np.array_equal(
            provided * 2**31, np.rint(provided * 2**31)
        ):
            raise ValueError("Wrong monitor PCM")
        layer = np.rint(provided * 2**31).astype("<i4")
    return raw_rebuild.filter_input(spec, pcm, layer).astype(float) / 2**31, dict(
        mode="verified"
    )


def _requested_rounding(args: argparse.Namespace, row: dict) -> Rounding | None:
    if not args.apply_rounding:
        return None
    spec = row["raw_rebuild"]
    if args.role_only or not spec.get("rounding"):
        raise ValueError(
            "--apply-rounding requires a filtered track with a rounding table"
        )
    if spec["requires_monitor_subtraction"] and (
        args.monitor is None or digest(args.monitor) != spec["monitor_flac_sha256"]
    ):
        raise ValueError(
            "--apply-rounding requires the archived monitor for this track"
        )
    return Rounding.load(args.dataset, row)


def _refusal(args: argparse.Namespace, spec: dict | None) -> str | None:
    if not spec:
        return "This track has no raw role recipe"
    if args.archive is None and not raw_takes.in_dataset(spec):
        return (
            f"The dataset does not hold the takes of {args.track}. Give "
            f"{spec['archive_name']} from {spec['source_page']}, here as ARCHIVE "
            f"and to the processed command as --archive"
        )
    if args.apply_edits and (args.role_only or not spec.get("layers_after_manual")):
        return "--apply-edits requires a filtered track with archived edits"
    if args.monitor and (args.role_only or not spec["requires_monitor_subtraction"]):
        return "This reconstruction does not take a monitor input"
    return None


def main_cli(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Recover a lead from its separately recorded raw takes."
    )
    parser.add_argument("dataset", type=Path)
    parser.add_argument("track", help="processing.id with raw_rebuild")
    parser.add_argument(
        "archive",
        type=Path,
        nargs="?",
        help="The matching stems_raw.zip, for a dataset without the takes",
    )
    parser.add_argument(
        "--monitor",
        type=Path,
        help="Use the exact historical monitor instead of estimating spill",
    )
    parser.add_argument(
        "--role-only",
        action="store_true",
        help="Stop before subtracting monitor or filtering",
    )
    parser.add_argument(
        "--apply-rounding",
        action="store_true",
        help="Correct verified CPU computation differences in PCM24 before edits",
    )
    parser.add_argument(
        "--apply-edits",
        action="store_true",
        help="Replay manual changes. With --require-exact the PCM before and "
        "after editing must match the archive",
    )
    parser.add_argument(
        "--require-exact",
        action="store_true",
        help="Check the selected stage against the archived layer hashes",
    )
    args = options(parser, argv)
    row = select(args.dataset, "processing", args.track)
    spec = row.get("raw_rebuild")
    if refusal := _refusal(args, spec):
        parser.error(refusal)
    rounding = _requested_rounding(args, row)
    takes = raw_takes.takes(spec, args.dataset, args.archive)
    pcm = raw_rebuild.rebuild(spec, takes)
    layers = {"role": pcm.astype(float) / 2**31}
    report = dict(
        track=args.track,
        **(
            dict(takes=[item[raw_takes.LINK] for item in spec["inputs"]])
            if args.archive is None
            else dict(archive_sha256=spec["archive_sha256"])
        ),
        role_pcm_s32le_sha256=raw_takes.pcm_sha256(pcm),
        stage="raw_role",
    )
    if not args.role_only:
        from musetric_toolkit.denoise_audio.inference import denoise

        audio, preparation = monitor_input(args.dataset, spec, pcm, args.monitor)
        if spec["requires_monitor_subtraction"]:
            layers["headphones"] = layers["role"] - audio
        chosen = profiled(spec["filter_settings"], f"The raw recipe of {args.track}")
        result = denoise(audio, RATE, "steady", parameters=chosen)
        layers.update(taken=result.estimate, cleaned=result.remainder)
        if rounding is not None:
            layers["cleaned"], layers["taken"] = rounding.apply(
                audio, result.remainder, result.estimate
            )
            report.update(
                applied_rounding=spec["rounding"],
                before_rounding_pcm_s32le_sha256=rounding.binding["source"],
            )
        hashes = {
            k: pcm_hash(x)
            for k, x in dict(
                input=audio, taken=layers["taken"], cleaned=layers["cleaned"]
            ).items()
        }
        matches = {
            k: h == spec["layers_before_manual"][k]["pcm_s32le_sha256"]
            for k, h in hashes.items()
        }
        report.update(
            stage="before_manual",
            later_edits=bool(spec.get("layers_after_manual")),
            preparation=preparation,
            pcm_s32le_sha256=hashes,
            archive=matches,
            details=result.details,
        )
        if args.apply_edits:
            layers["cleaned"], layers["taken"] = raw_edits.repair(
                row,
                audio,
                layers["cleaned"],
                layers["taken"],
                exact=args.require_exact,
            )
            after = {
                "input": hashes["input"],
                "cleaned": pcm_hash(layers["cleaned"]),
                "taken": pcm_hash(layers["taken"]),
            }
            report.update(
                stage="after_manual",
                before_manual_pcm_s32le_sha256=hashes,
                pcm_s32le_sha256=after,
                archive={
                    k: h == spec["layers_after_manual"][k]["pcm_s32le_sha256"]
                    for k, h in after.items()
                },
                applied_edits=spec["manual_repair_count"],
            )
        if not all(report["archive"].values()):
            logging.warning("One or more layers differ from the archive")
    save_results(args.output, RATE, layers, report, flac=args.flac24)
    if args.require_exact and not all(report.get("archive", {}).values()):
        raise SystemExit(1)
