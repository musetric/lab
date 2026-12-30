from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

from musetric_toolkit.stem_sources.clean import guaranteed
from musetric_toolkit.stem_training.clean_sides import HEARD
from musetric_toolkit.stem_training.manifest import say
from musetric_toolkit.stem_training.noise_lesson import DATA

TAKES = tuple(
    DATA / "first-training" / "cleaner" / f"opera-without-hum{which}"
    for which in ("", "-2", "-3")
)


def newest(folders: list[Path]) -> dict[str, Path]:
    return {
        path.name: path
        for folder in folders
        for path in sorted(folder.glob("**/*.wav"))
    }


def laid_out(takes: dict[str, Path], folder: Path) -> None:
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    for name, path in takes.items():
        for file in (path, path.with_suffix(".json")):
            if file.exists():
                os.link(file, folder / f"{Path(name).stem}{file.suffix}")


def with_new_takes(rows: list[dict], made: list[dict]) -> list[dict]:
    new = {(row["song"], row["track"]): row for row in made}
    if strange := (set(new) - {(row["song"], row["track"]) for row in rows}):
        raise SystemExit(f"not in the list before: {sorted(strange)}")
    return [new.get((row["song"], row["track"]), row) for row in rows]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "The list of guaranteed clean sounds once more, with "
            "the players and the singers who stand alone cut from "
            "the newest take of each, the hum of the mains taken "
            "out. The older files stay as they are."
        )
    )
    parser.add_argument(
        "out",
        type=Path,
        help=(
            "the list; the takes and the cut sounds go into a "
            "folder of its name beside it"
        ),
    )
    parser.add_argument("--heard", type=Path, default=HEARD)
    parser.add_argument(
        "--takes",
        type=Path,
        nargs="+",
        default=TAKES,
        help="folders with takes, a later one before an earlier one",
    )
    args = parser.parse_args(argv)
    takes, folder = (newest(args.takes), args.out.with_suffix(""))
    laid_out(takes, folder / "takes")
    guaranteed.MADE, guaranteed.SINGERS, guaranteed.CHOIRS = (folder / "cut", (), 0)
    guaranteed.MADE.mkdir(exist_ok=True)
    made = [
        *guaranteed.singers(folder / "takes"),
        *guaranteed.players(folder / "takes"),
    ]
    args.out.write_text(
        json.dumps(
            with_new_takes(json.loads(args.heard.read_text(encoding="utf-8")), made),
            indent=1,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
        newline="\n",
    )
    for name, path in takes.items():
        say(name, "from", path.parent.name)
    for row in made:
        say(row["half"], row["song"], row["track"], row["sounding_s"], "s")


if __name__ == "__main__":
    main()
