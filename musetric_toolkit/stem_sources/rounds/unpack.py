from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import zipfile
from pathlib import Path

from musetric_toolkit.stem_sources.output import emit


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def published_name(file: dict) -> str:
    return file["file_name"] if "file_name" in file else file["key"]


def zips_of(sources: dict, only: list[str] | None) -> list[dict]:
    groups = sources.get("uploads", []) + sources.get("records", [])
    archives = [
        file for group in groups for file in group["files"] if "entries" in file
    ]
    if only is None:
        return archives
    unknown = set(only) - {published_name(archive) for archive in archives}
    if unknown:
        raise SystemExit(f"no zips named {sorted(unknown)} in sources.json")
    return [archive for archive in archives if published_name(archive) in only]


def unpack(archive: dict, round_dir: Path) -> None:
    path = round_dir / archive["path"]
    if not path.is_file():
        raise SystemExit(f"{archive['path']} is missing; fetch it first")
    if sha256_of(path) != archive["sha256"]:
        raise SystemExit(f"{archive['path']}: SHA-256 differs from sources.json")
    with zipfile.ZipFile(path) as opened:
        for entry in archive["entries"]:
            if entry["path"] is None:
                continue
            target = round_dir / entry["path"]
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                part = target.with_name(target.name + ".part")
                with opened.open(entry["name"]) as source, part.open("xb") as sink:
                    shutil.copyfileobj(source, sink, 1 << 20)
                if (
                    part.stat().st_size != entry["size"]
                    or sha256_of(part) != entry["sha256"]
                ):
                    part.unlink()
                    raise SystemExit(
                        f"{entry['path']}: the extracted entry differs from sources.json; deleted"  # noqa: E501
                    )
                part.rename(target)
                emit(f"extracted {entry['path']}")
            elif (
                target.stat().st_size == entry["size"]
                and sha256_of(target) == entry["sha256"]
            ):
                emit(f"kept      {entry['path']}")
            else:
                raise SystemExit(
                    f"{entry['path']} is already there with other content; not overwritten"  # noqa: E501
                )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Extract the zip entries of a round's sources.json to "
            "the paths it records, inside the round's data folder, "
            "and check each entry's size and SHA-256. The zips are "
            "the files with entries of its uploads (ccMixter) and "
            "records (Zenodo). Entries without a path stay in the "
            "zip. An entry already in place is checked and kept; "
            "one with other content stops the run."
        )
    )
    parser.add_argument(
        "--sources", type=Path, required=True, help="the round's sources.json"
    )
    parser.add_argument(
        "--round",
        type=Path,
        required=True,
        help="the round's data folder, which holds the zips",
    )
    parser.add_argument(
        "--only",
        nargs="+",
        metavar="ZIP",
        help=(
            "unpack only these published zip names (file_name of an "
            "upload, key of a record)"
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    sources = json.loads(args.sources.read_text(encoding="utf-8"))
    for archive in zips_of(sources, args.only):
        unpack(archive, args.round)


if __name__ == "__main__":
    main()
