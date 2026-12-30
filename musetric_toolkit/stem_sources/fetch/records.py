# ruff: noqa: PLR2004
from __future__ import annotations

import argparse
import base64
import hashlib
import http.client
import json
import time
import urllib.error
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from musetric_toolkit.stem_sources.fetch.gate import ask
from musetric_toolkit.stem_sources.output import emit

if TYPE_CHECKING:
    from collections.abc import Callable

CHUNK = 1 << 20
REPORT_EVERY_SECONDS = 60
TRANSIENT = (http.client.HTTPException, OSError)


@dataclass(frozen=True)
class Wanted:
    api: str
    key: str
    size: int
    md5: str
    sha256: str | None
    path: str


@dataclass(frozen=True)
class Published:
    size: int
    md5: str
    url: str


@dataclass(frozen=True)
class Site:
    name: str
    api: str
    files_of: Callable[[dict], dict[str, Published]]
    listing: str = ""


@dataclass(frozen=True)
class Hashes:
    size: int
    md5: str
    sha1: str
    sha256: str


@dataclass(frozen=True)
class Patience:
    site: str
    attempts: int
    pause: float

    def wait(self, attempt: int, retry_after: str | None) -> float:
        if retry_after and retry_after.strip().isdigit():
            return max(float(retry_after), self.pause)
        return min(self.pause * 2 ** (attempt - 1), 600.0)


class Refused(Exception):  # noqa: N818
    pass


def retrying(action, what: str, patience: Patience):
    for attempt in range(1, patience.attempts + 1):
        try:
            return action()
        except urllib.error.HTTPError as error:
            if error.code != 429 and error.code < 500:
                raise Refused(
                    f"{what}: {patience.site} answered {error.code} {error.reason}; stopped"  # noqa: E501
                ) from error
            if attempt == patience.attempts:
                raise Refused(
                    f"{what}: {patience.site} answered {error.code} {error.reason} {attempt} times; stopped"  # noqa: E501
                ) from error
            wait = patience.wait(attempt, error.headers.get("Retry-After"))
            emit(
                f"{what}: {patience.site} answered {error.code}; waiting {wait:.0f} s",
                flush=True,
            )
        except TRANSIENT as error:
            if attempt == patience.attempts:
                raise Refused(f"{what}: {error!r} {attempt} times; stopped") from error
            wait = patience.wait(attempt, None)
            emit(f"{what}: {error!r}; waiting {wait:.0f} s before going on", flush=True)
        time.sleep(wait)
    raise Refused(f"{what}: no attempts allowed")


def wanted_files(site: Site, sources: dict, only: list[str] | None) -> list[Wanted]:
    files = [
        Wanted(
            record["api"],
            file["key"],
            file["size"],
            file["md5"],
            file["sha256"],
            file["path"],
        )
        for record in sources["records"]
        if record["api"].startswith(site.api)
        for file in record["files"]
    ]
    if not files:
        raise SystemExit(f"sources.json lists no files of {site.name}")
    if only is None:
        return files
    unknown = set(only) - {file.key for file in files}
    if unknown:
        raise SystemExit(f"no files with keys {sorted(unknown)} in sources.json")
    return [file for file in files if file.key in only]


def published_files(site: Site, api: str, patience: Patience) -> dict[str, Published]:

    def read() -> dict:
        with ask(api + site.listing, {"Accept": "application/json"}) as response:
            return json.loads(response.read().decode("utf-8"))

    return site.files_of(retrying(read, api, patience))


def hashes_of(path: Path) -> Hashes:
    md5, sha1, sha256, size = (
        hashlib.md5(usedforsecurity=False),
        hashlib.sha1(usedforsecurity=False),
        hashlib.sha256(),
        0,
    )
    with path.open("rb") as stream:
        while chunk := stream.read(CHUNK):
            for digest in (md5, sha1, sha256):
                digest.update(chunk)
            size += len(chunk)
    return Hashes(
        size,
        md5.hexdigest(),
        base64.b32encode(sha1.digest()).decode(),
        sha256.hexdigest(),
    )


def published_mismatch(site: str, actual: Hashes, published: Published) -> list[str]:
    problems = []
    if actual.size != published.size:
        problems.append(f"size {actual.size}, {site} publishes {published.size}")
    if actual.md5 != published.md5:
        problems.append(f"MD5 {actual.md5}, {site} publishes {published.md5}")
    return problems


def manifest_mismatch(actual: Hashes, wanted: Wanted) -> list[str]:
    if wanted.sha256 is not None and actual.sha256 != wanted.sha256:
        return [f"SHA-256 {actual.sha256}, sources.json has {wanted.sha256}"]
    return []


def check_manifest(site: str, wanted: Wanted, published: Published) -> None:
    if wanted.size != published.size:
        raise SystemExit(
            f"{wanted.key}: sources.json has size {wanted.size}, {site} publishes {published.size}"  # noqa: E501
        )
    if wanted.md5 != published.md5:
        raise SystemExit(
            f"{wanted.key}: sources.json has MD5 {wanted.md5}, {site} publishes {published.md5}"  # noqa: E501
        )


def check_resumed(site: str, response, have: int, total: int) -> None:
    if have == 0:
        if response.status != 200:
            raise Refused(
                f"{site} answered {response.status} to a request for the whole file; stopped"  # noqa: E501
            )
        return
    expected = f"bytes {have}-{total - 1}/{total}"
    if response.status != 206 or response.headers.get("Content-Range", "") != expected:
        raise Refused(
            f"asked for bytes {have}- and {site} answered {response.status} with Content-Range {response.headers.get('Content-Range')!r}; the partial file is kept, stopped"  # noqa: E501
        )


def transfer(site: str, published: Published, part: Path) -> None:
    have = part.stat().st_size if part.exists() else 0
    if have > published.size:
        raise Refused(
            f"{part} holds {have} bytes, more than the {published.size} {site} publishes; not touched"  # noqa: E501
        )
    if have == published.size:
        return
    headers = {"Range": f"bytes={have}-"} if have else {}
    started, last_report, at_start = (time.monotonic(), time.monotonic(), have)
    with ask(published.url, headers) as response, part.open("ab") as sink:
        check_resumed(site, response, have, published.size)
        while chunk := response.read(CHUNK):
            sink.write(chunk)
            have += len(chunk)
            now = time.monotonic()
            if now - last_report >= REPORT_EVERY_SECONDS:
                rate = (have - at_start) / (now - started) / 1000000.0
                emit(
                    f"  {part.name}: {have / 1000000000.0:.2f} of {published.size / 1000000000.0:.2f} GB ({100 * have / published.size:.1f}%), {rate:.1f} MB/s",  # noqa: E501
                    flush=True,
                )
                last_report = now
    if have != published.size:
        raise ConnectionError(f"the transfer ended at {have} of {published.size} bytes")


def fetch(
    wanted: Wanted, published: Published, out: Path, patience: Patience
) -> tuple[str, Hashes]:
    check_manifest(patience.site, wanted, published)
    target = out / wanted.path
    if target.exists():
        present = hashes_of(target)
        problems = published_mismatch(
            patience.site, present, published
        ) + manifest_mismatch(present, wanted)
        if problems:
            raise SystemExit(
                f"{wanted.path} is already there with other content ({'; '.join(problems)}); not overwritten"  # noqa: E501
            )
        return ("kept", present)
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    if part.exists():
        emit(f"resuming {wanted.key} from byte {part.stat().st_size}", flush=True)
    retrying(lambda: transfer(patience.site, published, part), wanted.key, patience)
    fetched = hashes_of(part)
    problems = published_mismatch(patience.site, fetched, published)
    if problems:
        part.unlink()
        raise SystemExit(
            f"{wanted.path}: {'; '.join(problems)}; the download was deleted"
        )
    problems = manifest_mismatch(fetched, wanted)
    if problems:
        raise SystemExit(
            f"{wanted.path}: matches {patience.site} but {'; '.join(problems)}; left as {part.name}"  # noqa: E501
        )
    if target.exists():
        raise SystemExit(
            f"{wanted.path} appeared during the download; {part.name} is kept and nothing is overwritten"  # noqa: E501
        )
    part.rename(target)
    return ("fetched", fetched)


def parse_args(description: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=f"{description} The files are downloaded into the round's data folder, each to its path there, one file at a time over one connection, headless. A partial download (<file>.part) is resumed with an HTTP Range request. Every file is checked against the size and MD5 that the site publishes and against the size and SHA-256 of sources.json; a SHA-256 of null in sources.json is not checked and the measured value is printed to be recorded. A file already in place with the right content is kept; one with other content stops the run and is never overwritten. Rate limits (429) and server errors wait as the site asks, then go on from where the transfer stopped; any other refusal stops the run."  # noqa: E501
    )
    parser.add_argument(
        "--sources", type=Path, required=True, help="the round's sources.json"
    )
    parser.add_argument(
        "--out", type=Path, required=True, help="the round's data folder"
    )
    parser.add_argument(
        "--only",
        nargs="+",
        metavar="KEY",
        help="fetch only these file keys, such as masters_stereo.zip",
    )
    parser.add_argument(
        "--pause",
        type=float,
        default=10.0,
        help=(
            "seconds to wait between files and before the first "
            "retry, doubled on each further retry (default 10); "
            "gate.py waits longer where the site asks for it"
        ),
    )
    parser.add_argument(
        "--attempts",
        type=int,
        default=8,
        help="attempts per request or transfer before the run stops (default 8)",
    )
    return parser.parse_args()


def run(site: Site, description: str) -> None:
    args = parse_args(description)
    patience = Patience(site.name, args.attempts, args.pause)
    sources = json.loads(args.sources.read_text(encoding="utf-8"))
    files = wanted_files(site, sources, args.only)
    records: dict[str, dict[str, Published]] = {}
    unrecorded = []
    try:
        for index, wanted in enumerate(files):
            if wanted.api not in records:
                records[wanted.api] = published_files(site, wanted.api, patience)
            published = records[wanted.api].get(wanted.key)
            if published is None:
                raise SystemExit(f"{wanted.api} publishes no file {wanted.key}")
            state, hashes = fetch(wanted, published, args.out, patience)
            emit(
                f"{state:7} {wanted.path}  {hashes.size} bytes  md5 {hashes.md5}  sha256 {hashes.sha256}",  # noqa: E501
                flush=True,
            )
            if wanted.sha256 is None:
                unrecorded.append(wanted.key)
            if state == "fetched" and index + 1 < len(files):
                time.sleep(args.pause)
    except Refused as refusal:
        raise SystemExit(str(refusal)) from refusal
    if unrecorded:
        emit(
            f"SHA-256 not yet in sources.json for {', '.join(unrecorded)}; record the values above"  # noqa: E501
        )
