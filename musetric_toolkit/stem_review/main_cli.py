from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from musetric_toolkit.stem_review.catalog import catalog
from musetric_toolkit.stem_review.changes import activity
from musetric_toolkit.stem_review.inspection import audition, inspect
from musetric_toolkit.stem_review.reference import ListeningReference
from musetric_toolkit.stem_review.replay import replay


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
    compare = commands.add_parser(
        "compare", help="Locate passages to inspect across three versions"
    )
    for field in ("input", "ours", "reference", "output"):
        compare.add_argument(field, type=Path)
    compare.add_argument("--bleed", type=Path)
    sustain = commands.add_parser(
        "sustained", help="Audition a conservative cut between partials"
    )
    sustain.add_argument("stem", type=Path)
    sustain.add_argument("output", type=Path)
    trial = commands.add_parser("replay", help="Verify a recorded stem comparison")
    trial.add_argument("record", type=Path)
    trial.add_argument("step")
    trial.add_argument("stem", type=Path)
    trial.add_argument("output", type=Path)
    trial.add_argument("--band", type=Path)
    trial.add_argument("--prior", type=Path, help="Prior cleaned stem for a repair")
    changes = commands.add_parser("changes", help="Locate changes between two versions")
    changes.add_argument("stem", type=Path)
    changes.add_argument("candidate", type=Path)
    args = parser.parse_args(argv)
    if args.command == "catalog":
        for row in catalog(args.dataset):
            sys.stdout.write(json.dumps(row) + "\n")
    elif args.command == "changes":
        sys.stdout.write(json.dumps(activity(args.stem, args.candidate)) + "\n")
    elif args.command == "replay":
        replay(
            args.record, args.step, args.stem, args.output, args.band, prior=args.prior
        )
    elif args.command == "compare":
        paths = {"input": args.input, "ours": args.ours, "ref": args.reference}
        if args.bleed:
            paths["bleed"] = args.bleed
        inspect(paths, args.output)
    elif args.command == "sustained":
        audition(args.stem, args.output)
    else:
        model = ListeningReference(args.checkpoint, args.device, "foreground")
        model.compare(args.stem, args.output)


if __name__ == "__main__":
    main_cli()
