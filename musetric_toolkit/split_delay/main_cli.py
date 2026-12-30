import argparse
import json
import logging
import sys
from pathlib import Path

import soundfile as sf

from musetric_toolkit.split_delay.delay import split_delay


def main_cli() -> int:
    parser = argparse.ArgumentParser(
        description="Split a delayed copy of the center from a stereo track."
    )
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path, help="A new output directory")
    parser.add_argument(
        "--log-level", choices=("debug", "info", "warn", "error"), default="info"
    )
    args = parser.parse_args()
    logging.basicConfig(level=args.log_level.upper(), format="%(message)s")
    try:
        result = split_delay(args.source, args.destination)
    except (OSError, ValueError, sf.LibsndfileError) as error:
        logging.error("%s", error, exc_info=args.log_level == "debug")
        return 2
    json.dump(result, sys.stdout, sort_keys=True)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main_cli())
