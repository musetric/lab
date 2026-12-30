from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from musetric_toolkit.stem_training.manifest import PROJECT, say
from musetric_toolkit.stem_training.never_noise import without_never

NOISES = PROJECT / "tools" / "rounds" / "steady_noises.json"
A_REST = "a rest of "


def without_our_rests(rows: list[dict]) -> list[dict]:
    return [row for row in rows if not row["thing"].startswith(A_REST)]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Write the list of noises that a run is pinned to: "
            "the steady noises as they stand now, without the "
            "rests of our own songs, which the reviewer has not "
            "heard as noise."
        )
    )
    parser.add_argument("out", type=Path)
    parser.add_argument("--noises", type=Path, default=NOISES)
    args = parser.parse_args(argv)
    if args.out.exists():
        raise SystemExit(f"{args.out} exists")
    text = args.noises.read_bytes()
    listed = json.loads(text)
    rows = without_never(without_our_rests(listed["pieces"]))
    args.out.write_text(
        json.dumps(
            {
                "what": f"{args.noises.name} without the rests of our songs",
                "of": hashlib.sha256(text).hexdigest(),
                "pieces": rows,
            },
            indent=1,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
        newline="\n",
    )
    for half in dict.fromkeys(row["half"] for row in rows):
        here = [row for row in rows if row["half"] == half]
        say(
            f"{half}: {len({row['noise'] for row in here})} noises by {len({row['person'] for row in here})} people, {sum(row['to'] - row['from'] for row in here) / 60:.1f} min, {dict(Counter(row['kind'] for row in here))}"  # noqa: E501
        )


if __name__ == "__main__":
    main()
