from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from musetric_toolkit.stem_review.catalog import catalog
from musetric_toolkit.stem_review.reference import ListeningReference


def main_cli(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Inspect joint stem decisions and prepare listening references."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    index = commands.add_parser(
        "catalog", help="Print the checked joint review as JSONL"
    )
    index.add_argument("dataset", type=Path)
    listen = commands.add_parser(
        "reference", help="Create a local reference for listening only"
    )
    listen.add_argument("checkpoint", type=Path, help="Local Inworld v1.5 weights")
    listen.add_argument("stem", type=Path, help="Isolated voice file")
    listen.add_argument("output", type=Path, help="New WAV file")
    listen.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args(argv)
    if args.command == "catalog":
        for row in catalog(args.dataset):
            sys.stdout.write(json.dumps(row) + "\n")
    else:
        model = ListeningReference(args.checkpoint, args.device, "foreground")
        model.compare(args.stem, args.output)


if __name__ == "__main__":
    main_cli()
