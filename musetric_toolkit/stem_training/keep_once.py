from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import TYPE_CHECKING

from musetric_toolkit.stem_training.manifest import say

if TYPE_CHECKING:
    from collections.abc import Callable

SHOWN = 20


def rows_in(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def merged(rows: list[dict], names: tuple[str, ...]) -> list[dict]:
    kept: dict[tuple, dict] = {}
    for row in rows:
        kept.setdefault(tuple(json.dumps(row.get(name)) for name in names), {}).update(
            row
        )
    return list(kept.values())


def lost(before: list[dict], after: list[dict], names: tuple[str, ...]) -> list[str]:
    there = {tuple(json.dumps(row.get(name)) for name in names): row for row in after}
    told = []
    for row in before:
        key = tuple(json.dumps(row.get(name)) for name in names)
        for field, value in row.items():
            if key not in there or field not in there[key]:
                told.append(f"{' '.join(key)}: {field} is gone")
            elif there[key][field] != value:
                told.append(
                    f"{' '.join(key)}: {field} was {value} and is {there[key][field]}"
                )
    return told


def rewritten(
    path: Path,
    names: tuple[str, ...],
    change: Callable[[list[dict]], list[dict]] | None = None,
) -> tuple[int, int]:
    before = rows_in(path)
    beside = path.with_name(path.name + ".new")
    beside.write_text(
        "".join(
            json.dumps(row) + "\n"
            for row in (change or (lambda rows: merged(rows, names)))(before)
        ),
        encoding="utf-8",
        newline="\n",
    )
    after = rows_in(beside)
    told = lost(before, after, names)
    if told:
        raise SystemExit(
            "\n".join(
                [
                    (
                        f"{path.name} stays as it was, the new one lies beside it as"
                        f" {beside.name}:"
                    ),
                    *told[:SHOWN],
                    *([f"and {len(told) - SHOWN} more"] if len(told) > SHOWN else []),
                ]
            )
        )
    beside.replace(path)
    return len(before), len(after)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Takes doubled rows out of a file of results. The new file is written"
            " beside the old one and takes its place only if every field of every old"
            " row stands in it with the same value."
        )
    )
    parser.add_argument("files", type=Path, nargs="+")
    parser.add_argument(
        "--by",
        nargs="+",
        default=["part", "name"],
        help="the fields that make a row the same row",
    )
    args = parser.parse_args(argv)
    for path in args.files:
        say(path.name, "{} rows, now {}".format(*rewritten(path, tuple(args.by))))


if __name__ == "__main__":
    main()
