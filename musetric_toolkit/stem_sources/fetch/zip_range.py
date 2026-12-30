# ruff: noqa: PLR2004
from __future__ import annotations

import argparse
import http.client
import io
import json
import re
import struct
import time
import urllib.error
import zipfile
import zlib
from hashlib import sha256
from pathlib import Path

from musetric_toolkit.stem_sources.fetch.gate import ask
from musetric_toolkit.stem_sources.output import emit

STEP = 4 << 20
READ_THROUGH = 8 << 20
ATTEMPTS = 6
WRAP = 1 << 32
MAGIC = b"PK\x03\x04"
HEADER = 30
UTF_8 = 2048


class Remote(io.RawIOBase):

    def __init__(self, url: str) -> None:
        self.url, self.at, self.stream, self.stream_at = (url, 0, None, 0)
        with self.part("bytes=0-0") as answer:
            self.size = int(answer.headers["Content-Range"].rsplit("/", 1)[1])

    def part(self, wanted: str):
        for attempt in range(1, ATTEMPTS + 1):
            try:
                answer = ask(self.url, {"Range": wanted})
                if answer.status != 206:
                    raise SystemExit(
                        f"{self.url} answered {answer.status} to a request for a part"
                    )
                return answer
            except OSError as error:
                if isinstance(error, urllib.error.HTTPError) and error.code not in (
                    429,
                    500,
                    502,
                    503,
                    504,
                ):
                    raise
                emit(f"{error!r}, waiting", flush=True)
                time.sleep(20 * attempt)
        raise SystemExit("no answer")

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.at

    def seek(self, offset: int, whence: int = 0) -> int:
        self.at = offset + (0, self.at, self.size)[whence]
        return self.at

    def leave_stream(self) -> None:
        if self.stream is not None:
            self.stream.close()
        self.stream = None

    def close(self) -> None:
        self.leave_stream()
        super().close()

    def go_to(self, at: int) -> None:
        if self.stream is not None and 0 <= at - self.stream_at <= READ_THROUGH:
            self.stream_at += len(self.stream.read(at - self.stream_at))
        if self.stream is None or self.stream_at != at:
            self.leave_stream()
            self.stream, self.stream_at = (self.part(f"bytes={at}-{self.size - 1}"), at)

    def readinto(self, buffer) -> int:
        length = min(len(buffer), self.size - self.at)
        if length <= 0:
            return 0
        for _ in range(ATTEMPTS):
            try:
                self.go_to(self.at)
                data = self.stream.read(length)
            except (http.client.HTTPException, OSError) as error:
                emit(f"{error!r}, asking again from byte {self.at}", flush=True)
                data = b""
            if data:
                buffer[: len(data)] = data
                self.at += len(data)
                self.stream_at = self.at
                return len(data)
            self.leave_stream()
        raise SystemExit(f"{self.url} gives nothing from byte {self.at}")


def addresses(infos: list[zipfile.ZipInfo]) -> list[int]:
    turns, before, found = (0, 0, [])
    for info in infos:
        at = info.header_offset % WRAP
        turns += at < before
        before = at
        found.append(turns * WRAP + at)
    return found


def read_member(stream, info: zipfile.ZipInfo, in_order: int) -> bytes:
    name = info.orig_filename.encode("utf-8" if info.flag_bits & UTF_8 else "cp437")
    for at in dict.fromkeys((info.header_offset, in_order)):
        stream.seek(at)
        header = stream.read(HEADER + len(name))
        if header.startswith(MAGIC) and header.endswith(name):
            stream.seek(
                at + HEADER + sum(struct.unpack("<HH", header[HEADER - 4 : HEADER]))
            )
            data = stream.read(info.compress_size)
            return (
                data
                if info.compress_type == zipfile.ZIP_STORED
                else zlib.decompress(data, -zlib.MAX_WBITS)
            )
    raise zipfile.BadZipFile(f"{info.filename}: no header where the zip says")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "List a zip on a site that serves parts of files, or "
            "take single files out of it without the rest; the CRC "
            "of each is checked. What lies together is read in one "
            "request, since a site may ask for a pause between two. "
            "A zip over 4 GB may give addresses that start anew at "
            "4 GB, as those made by macOS do; it is read too."
        )
    )
    parser.add_argument("url")
    parser.add_argument("--match", default=".")
    parser.add_argument("--out")
    options = parser.parse_args()
    stream = io.BufferedReader(Remote(options.url), STEP)
    infos = zipfile.ZipFile(stream).infolist()
    chosen = [
        (info, at)
        for info, at in zip(infos, addresses(infos), strict=False)
        if re.search(options.match, info.filename) and (not info.is_dir())
    ]
    for info, at in chosen:
        if not options.out:
            emit(info.file_size, f"{info.CRC:08x}", info.filename)
            continue
        target = Path(options.out) / info.filename.rsplit("/", 1)[-1]
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            data = read_member(stream, info, at)
            if zlib.crc32(data) != info.CRC:
                raise SystemExit(f"{info.filename}: wrong CRC")
            target.write_bytes(data)
        emit(
            json.dumps(
                {
                    "member": info.filename,
                    "size": info.file_size,
                    "crc32": f"{info.CRC:08x}",
                    "sha256": sha256(target.read_bytes()).hexdigest(),
                    "file": target.name,
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
