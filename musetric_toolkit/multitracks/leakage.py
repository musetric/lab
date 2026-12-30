from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from musetric_toolkit.denoise_audio.audio_io import diagnostic, digest
from musetric_toolkit.denoise_audio.parameters import RATE
from musetric_toolkit.denoise_audio.spill_mask import assess
from musetric_toolkit.multitracks.noise import read_rows


def source_of(row: dict) -> str:
    meta = row["leakage"]
    if meta["source_match"] == "aligned_exact":
        return row["flac_sha256"]
    if meta["source_match"] == "raw_rebuild_exact":
        return row["raw_rebuild"]["raw_role_flac_sha256"]
    raise ValueError("Unrecognized vocal source")


def replay(root: Path, row: dict, *, include_levels: bool = False) -> dict:
    track = row["id"]
    meta = row["leakage"]
    relative = f"metadata/leakage/{track}.json"
    if (
        not track.isalnum()
        or meta["evidence_path"] != relative
        or track != meta["track_id"]
    ):
        raise ValueError("Unexpected evidence path or track ID")
    path = root / relative
    if digest(path) != meta["evidence_sha256"]:
        raise ValueError("Leakage evidence checksum mismatch")
    file = json.loads(path.read_text(encoding="utf8"))
    if (
        file["schema"] != 1
        or file["track_id"] != track
        or file["source_sha256"] != meta["source_sha256"]
        or meta["aligned_sha256"] != row["flac_sha256"]
        or meta["sample_rate"] != RATE
    ):
        raise ValueError("Measurement source mismatch")
    if source_of(row) != file["source_sha256"]:
        raise ValueError("Unexpected recording for this measurement")
    result = assess(file["evidence"])
    spans = result.intervals()
    for span in spans:
        span["start_sample"] = span["start_s"] * RATE
        span["end_sample"] = min(span["end_s"] * RATE, meta["frames"])
        if span["end_sample"] <= span["start_sample"]:
            raise ValueError("Empty interval")
    if (
        spans != meta["intervals"]
        or len(result.kinds) != meta["seconds"]
        or result.stable != meta["step_under_singing"]
        or result.detected != (meta["headphones"] == "found")
        or meta["frames"] - spans[-1]["end_sample"] != meta["unclassified_tail_frames"]
    ):
        raise ValueError(f"Leakage assessment differs for {track}")
    output = dict(
        track_id=track,
        source_sha256=file["source_sha256"],
        group=meta["group"],
        headphones=meta["headphones"],
        stable=result.stable,
        seconds=meta["seconds"],
        layer_match=meta["layer_match"],
        unclassified_tail_frames=meta["unclassified_tail_frames"],
        counts=dict(Counter(result.kinds)),
        intervals=spans,
    )
    if include_levels:
        output["levels"] = diagnostic(
            dict(
                before_db=result.before,
                after_db=result.after,
                excluded=result.excluded,
                original_rest_ok=result.original_rest_ok,
            )
        )
    return output


def preparation_for(row: dict) -> dict:
    meta = row["leakage"]
    if not meta["model_available"]:
        raise ValueError("No confirmed settings for the selected layer")
    if meta["layer_match"] == "raw_rebuild_exact":
        model = row["raw_rebuild"]["preparation"]
    else:
        (model,) = (
            item
            for item in row["headphone_models"]
            if item["id"] == meta["headphone_model_id"]
        )
    if (
        model["reference_sha256"] != meta["band_sha256"]
        or model["reference"] != meta["band_track_id"]
    ):
        raise ValueError("Unexpected instrumental reference")
    return dict(preparation=json.loads(model["parameters_json"]))


def main_cli(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Verify a per-second headphone assessment from its measurements."
    )
    parser.add_argument("dataset", type=Path)
    parser.add_argument(
        "track", help="processing.id or 'all' for the complete snapshot"
    )
    parser.add_argument(
        "--levels",
        action="store_true",
        help="Include five octave margins per second in dB",
    )
    parser.add_argument(
        "--settings-output",
        type=Path,
        help="Write a selected filter for denoise --method leakage --parameters",
    )
    args = parser.parse_args(argv)
    if args.settings_output and args.track == "all":
        parser.error("Select a single track for filter export")
    seen = set()
    for row in read_rows(args.dataset, "processing"):
        if not row.get("leakage") or args.track not in ("all", row["id"]):
            continue
        if row["id"] in seen:
            raise ValueError("Duplicate leakage assessment")
        seen.add(row["id"])
        outcome = replay(args.dataset, row, include_levels=args.levels)
        if args.settings_output:
            settings = json.dumps(preparation_for(row), allow_nan=False)
            with args.settings_output.open("x", encoding="utf8") as stream:
                stream.write(settings + "\n")
        sys.stdout.write(json.dumps(outcome, allow_nan=False) + "\n")
    if not seen:
        parser.error("No matching leakage assessment")
