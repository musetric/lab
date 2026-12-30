# ruff: noqa: PLR2004
from __future__ import annotations

import argparse
import json
import re
import unicodedata
from pathlib import Path

from musetric_toolkit.stem_sources.locations import STEM_PROJECT
from musetric_toolkit.stem_sources.output import emit

ROOT = STEM_PROJECT
PLACES = (
    "rounds/*/*.json",
    "rounds/*/*.md",
    "rounds/*/*/*.json",
    "rounds/*/*/*.md",
    "tools/train/*.json",
    "docs/*.md",
)
SHARED = (
    "zenodo.org/records/4060432",
    "zenodo.org/records/19187100",
    "zenodo.org/records/19868804",
)


def flat(text: str) -> str:
    plain = (
        unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()
    )
    return re.sub("[^a-z0-9]+", " ", plain).strip()


def marks_of(item: dict) -> set[str]:
    marks = {re.split(",| and ", item["artist"])[0], item["url"].split("//")[-1]}
    uploader = re.search(
        "uploaded to Freesound by (.+?): no\\.", item.get("source", "")
    )
    if uploader:
        marks.add(uploader[1])
    for source in item["sources"]:
        folders = Path(source.get("path", "")).parts
        if "archive" in folders:
            marks.add(folders[folders.index("archive") + 1])
        marks.add(source.get("sha256", ""))
    return {mark for mark in marks if mark not in SHARED and len(flat(mark)) > 2}


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Compare every person, page, folder and file of a "
            "round's singles.json with all other rounds, the lists "
            "of the training and the documents, and print where "
            "each was met before. A round of new people has to "
            "answer for every line. One person under two names is "
            "found only if the page or the file is the same."
        )
    )
    parser.add_argument(
        "round",
        type=Path,
        help="the round's folder in the repository, with singles.json",
    )
    args = parser.parse_args()
    mine = args.round.resolve()
    files = sorted(
        {
            path
            for place in PLACES
            for path in ROOT.glob(place)
            if mine not in path.parents
        }
    )
    texts = {
        path.relative_to(
            ROOT
        ).as_posix(): f" {flat(path.read_text(encoding='utf-8', errors='replace'))} "
        for path in files
    }
    met = {}
    for item in json.loads((args.round / "singles.json").read_text(encoding="utf-8"))[
        "items"
    ]:
        if item.get("ask") == "row":
            continue
        for mark in marks_of(item):
            met.setdefault(mark, []).append(item["id"])
    hits = 0
    for mark, items in sorted(met.items(), key=lambda pair: pair[1]):
        found = [
            f"{name} ({text.count(f' {flat(mark)} ')})"
            for name, text in texts.items()
            if f" {flat(mark)} " in text
        ]
        if found:
            hits += 1
            emit(", ".join(items), "|", mark, "|", ", ".join(found))
    emit(
        f"{len(met)} names, pages and files compared with {len(files)} texts, {hits} met before"  # noqa: E501
    )


if __name__ == "__main__":
    main()
