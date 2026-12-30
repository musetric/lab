from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

from musetric_toolkit.stem_sources.fetch import records
from musetric_toolkit.stem_sources.output import emit

if TYPE_CHECKING:
    from collections.abc import Callable


def files_of(sources: dict) -> list[dict]:
    return [
        file
        for record in sources["records"]
        for file in record["files"]
        if "url" in file
    ]


def wanted_files(files: list[dict], only: list[str] | None) -> list[dict]:
    unknown = set(only or []) - {file["key"] for file in files}
    if unknown or not files:
        raise SystemExit(
            f"sources.json lists no such files{(f': {sorted(unknown)}' if unknown else '')}"  # noqa: E501
        )
    return [file for file in files if only is None or file["key"] in only]


def mismatch(actual: records.Hashes, file: dict) -> list[str]:
    problems = (
        [f"size {actual.size}, sources.json has {file['size']}"]
        if actual.size != file["size"]
        else []
    )
    if "sha1" in file and actual.sha1 != file["sha1"]:
        problems.append(f"SHA-1 {actual.sha1}, sources.json has {file['sha1']}")
    if file["sha256"] is not None and actual.sha256 != file["sha256"]:
        problems.append(f"SHA-256 {actual.sha256}, sources.json has {file['sha256']}")
    return problems


def fetch(file: dict, out: Path, pause: float) -> tuple[str, records.Hashes]:
    target = out / file["path"]
    state = "kept"
    if not target.exists():
        host = urlsplit(file["url"]).hostname
        part = target.with_name(target.name + ".part")
        target.parent.mkdir(parents=True, exist_ok=True)
        published = records.Published(file["size"], "", file["url"])
        records.retrying(
            lambda: records.transfer(host, published, part),
            file["key"],
            records.Patience(host, 1, pause),
        )
        problems = mismatch(records.hashes_of(part), file)
        if problems:
            raise SystemExit(
                f"{file['path']}: {'; '.join(problems)}; left as {part.name}"
            )
        part.rename(target)
        state = "fetched"
    actual = records.hashes_of(target)
    problems = mismatch(actual, file)
    if problems:
        raise SystemExit(
            f"{file['path']} is already there with other content ({'; '.join(problems)}); not overwritten"  # noqa: E501
        )
    return (state, actual)


def parse_args(description: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=f"{description} The files come one at a time over one connection, headless. Each is checked against the SHA-256 of sources.json once it is recorded; until then the measured value is printed to be recorded. Any refusal of the site stops the run and is never retried. A cut transfer stops it too and leaves <file>.part, which the next run goes on from; a file that fails a check stays as .part as well and never takes its place."  # noqa: E501
    )
    parser.add_argument(
        "--sources", type=Path, required=True, help="the round's sources.json"
    )
    parser.add_argument(
        "--out", type=Path, required=True, help="the round's data folder"
    )
    parser.add_argument(
        "--only", nargs="+", metavar="KEY", help="fetch only these file keys"
    )
    parser.add_argument(
        "--pause",
        type=float,
        default=10.0,
        help=(
            "seconds to wait between files (default 10); gate.py "
            "waits longer where the site asks for it"
        ),
    )
    return parser.parse_args()


def run(files_of: Callable[[dict], list[dict]], description: str) -> None:
    args = parse_args(description)
    files = wanted_files(
        files_of(json.loads(args.sources.read_text(encoding="utf-8"))), args.only
    )
    for index, file in enumerate(files):
        if index:
            time.sleep(args.pause)
        try:
            state, actual = fetch(file, args.out, args.pause)
        except records.Refused as refusal:
            raise SystemExit(str(refusal)) from refusal
        emit(
            f"{state:7} {file['path']}  {actual.size} bytes  sha1 {actual.sha1}  sha256 {actual.sha256}",  # noqa: E501
            flush=True,
        )


if __name__ == "__main__":
    run(
        files_of,
        (
            "Download the files of a round's sources.json that a "
            "site of the artist's own serves by a plain link, the "
            "field url of a record's file. Such a site publishes no "
            "checksum, so its size is what a file is checked "
            "against first."
        ),
    )
