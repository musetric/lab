from __future__ import annotations

import argparse
import logging
from pathlib import Path

from musetric_toolkit.multitracks import raw, trial
from musetric_toolkit.multitracks.noise import options, select

RAW = "raw_rebuild"


def chosen(row: dict) -> tuple[str, str]:
    word = row.get("joint_assessment") or {}
    key, source = word.get("trial_id"), word.get("trial_source")
    if not key:
        raise ValueError(f"No cut was chosen for the track {row['id']}")
    runs = [row[RAW]] if source == RAW else row[source]
    if [run["trial_id"] for run in runs].count(key) != 1:
        raise ValueError(f"The track {row['id']} does not hold its chosen cut {key}")
    return key, source


def arguments(row: dict, archive: Path | None) -> list[str]:
    key, source = chosen(row)
    if source != RAW:
        return [key]
    spec = row[RAW]
    if archive is None:
        raise ValueError(
            f"The track {row['id']} is cut from its raw takes. Give --archive "
            f"{spec['archive_name']} from {spec['source_page']}"
        )
    edits = ["--apply-edits"] if spec.get("layers_after_manual") else []
    return [row["id"], str(archive), *edits]


def main_cli(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Make the chosen processed version of one track."
    )
    parser.add_argument("dataset", type=Path)
    parser.add_argument("track", help="processing.id with a joint_assessment")
    parser.add_argument(
        "--archive", type=Path, help="stems_raw.zip, for a lead cut from its raw takes"
    )
    parser.add_argument(
        "--require-exact",
        action="store_true",
        help="Exit with an error unless every layer has the archived PCM",
    )
    args = options(parser, argv)
    row = select(args.dataset, "processing", args.track)
    passed = [str(args.dataset), *arguments(row, args.archive), str(args.output)]
    passed += ["--device", args.device, "--log-level", args.log_level]
    passed += ["--flac24"] * args.flac24 + ["--require-exact"] * args.require_exact
    word = row["joint_assessment"]
    logging.info("The word on the cut of %s: %s", args.track, word["decision"])
    run = raw.main_cli if word["trial_source"] == RAW else trial.main_cli
    run(passed)


if __name__ == "__main__":
    main_cli()
