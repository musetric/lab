import argparse
import json
import logging
import sys
from pathlib import Path

from musetric_data.manifest import inspect_dataset
from musetric_data.multitracks import (
    ROLES,
    check_multitracks,
    noise_marks,
    select_tracks,
)


def main_cli() -> int:
    parser = argparse.ArgumentParser(
        prog="musetric-data", description="Inspect a local Musetric dataset."
    )
    parser.add_argument(
        "command",
        choices=("status", "verify", "check-multitracks", "noise-marks", "select"),
    )
    parser.add_argument("folder", type=Path, help="Folder with checksums.sha256")
    parser.add_argument("--role", action="append", choices=sorted(ROLES), default=[])
    parser.add_argument("--recording", action="append", default=[], metavar="ID")
    parser.add_argument(
        "--require-all",
        action="store_true",
        help="Require all selected roles in each recording",
    )
    parser.add_argument(
        "--log-level", choices=("debug", "info", "warn", "error"), default="info"
    )
    args = parser.parse_args()
    if args.command != "select" and (args.role or args.recording or args.require_all):
        parser.error("Role and recording filters apply only to select")
    if args.require_all and not args.role:
        parser.error("--require-all needs at least one --role")
    logging.basicConfig(level=args.log_level.upper(), format="%(message)s")
    try:
        if args.command == "check-multitracks":
            result = check_multitracks(args.folder)
        elif args.command == "noise-marks":
            result = noise_marks(args.folder)
        elif args.command == "select":
            result = select_tracks(
                args.folder,
                set(args.role),
                set(args.recording),
                require_all=args.require_all,
            )
        else:
            report = inspect_dataset(args.folder, verify=args.command == "verify")
            result = {"counts": report.counts, "issues": report.issues}
    except (OSError, ValueError) as error:
        logging.error("%s", error, exc_info=args.log_level == "debug")
        return 2
    json.dump(result, sys.stdout, sort_keys=True)
    sys.stdout.write("\n")
    return int(bool(result.get("issues")))
