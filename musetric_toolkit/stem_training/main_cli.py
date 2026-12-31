from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path


def main_cli(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Check prepared stems, train a separator, split a local mix "
            "or export a song U-Net for phones."
        )
    )
    parser.add_argument(
        "--data",
        type=Path,
        required=True,
        help="Directory of the input manifests and their audio",
    )
    parser.add_argument(
        "--log-level", choices=("debug", "info", "warn", "error"), default="info"
    )
    parser.add_argument(
        "command",
        choices=("verify", "train", "separate", "train-loudness", "export"),
        help="Pass --help after the command for its options",
    )
    parser.add_argument("options", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    if not args.data.is_dir():
        parser.error("Expected an existing data directory")
    os.environ["MUSETRIC_STEM_DATA"] = str(args.data.resolve())
    os.environ.setdefault("MUSETRIC_STEM_AUDIO", str(args.data.resolve()))
    logging.basicConfig(level=args.log_level.upper())
    from musetric_toolkit.stem_training.manifest import CATALOG, say  # noqa: PLC0415

    if args.data.resolve() != CATALOG:
        parser.error("Start a new process to work with a different manifest directory")
    if args.command == "verify":
        from musetric_toolkit.stem_training.verify import verify  # noqa: PLC0415

        verify_parser = argparse.ArgumentParser(
            description=(
                "Check the contributor register, test reservations, "
                "file digests and audio headers without creating a "
                "model."
            )
        )
        verify_parser.add_argument(
            "--list", type=Path, help="Read this song list instead of songs.json"
        )
        say(json.dumps(verify(verify_parser.parse_args(args.options).list)))
    elif args.command == "export":
        from musetric_toolkit.stem_training import export  # noqa: PLC0415

        export.main(args.options)
    elif args.command == "separate":
        from musetric_toolkit.stem_training import separate  # noqa: PLC0415

        separate.main(args.options)
    elif args.command == "train-loudness":
        from musetric_toolkit.stem_training.lesson_room import (  # noqa: PLC0415
            beside_others,
        )

        beside_others()
        from musetric_toolkit.stem_training import train_loudness  # noqa: PLC0415

        train_loudness.main(args.options)
    else:
        from musetric_toolkit.stem_training import train  # noqa: PLC0415

        train.main(args.options)
