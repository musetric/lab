import argparse
import json
import os
import re
import signal
import struct
import sys
import tempfile
import threading
from dataclasses import dataclass
from datetime import UTC, datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import TextIO
from urllib.parse import unquote, urlsplit

from musetric_toolkit.stem_review.listening.pages import PAGES, WEB

HOST = "127.0.0.1"
DEFAULT_PORT = 8765
PAGE_INDEX = "index.html"
META_ROUTE = "/meta.json"
DATA_ROUTE = "/data/"
ANSWERS_ROUTE = "/api/answers"
LOG_SUFFIX = ".log.jsonl"
DATA_SUFFIXES = (".flac", ".wav", ".json", ".bin")
CONTENT_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".flac": "audio/flac",
    ".wav": "audio/wav",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".webp": "image/webp",
    ".bin": "application/octet-stream",
}
RANGE_PATTERN = re.compile(r"bytes=(\d*)-(\d*)")
CHUNK_BYTES = 1 << 16
MAX_BODY_BYTES = 1 << 20
LISTEN_BACKLOG = 128
DISCONNECTS = (BrokenPipeError, ConnectionAbortedError, ConnectionResetError)
FLAC_MARKER = b"fLaC"
MIN_FRAME_HEADER = 6
CONTINUATION = 0x80
MULTIBYTE = 0xC0
INVALID_PREFIX = 0xFE
FLAC_SYNC = b"\xff\xf8"
FLAC_STREAMINFO = 0
FLAC_PADDING = 1
FLAC_SEEKTABLE = 3
FLAC_LAST_BLOCK = 0x80
FLAC_BLOCK_HEADER_BYTES = 4
FLAC_FRAME_HEADER_MAX_BYTES = 16
FLAC_BLOCK_SIZE_BYTES = {6: 1, 7: 2}
FLAC_RATE_BYTES = {12: 1, 13: 2, 14: 2}
FLAC_SEEK_POINT = struct.Struct(">QQH")
SEEK_POINT_SECONDS = 1


def report(message: str, file: TextIO | None = None) -> None:
    stream = file if file is not None else sys.stdout
    stream.write(message + "\n")
    stream.flush()


def utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")


class RangeNotSatisfiableError(Exception):
    pass


def byte_range(header: str | None, size: int) -> tuple[int, int] | None:
    if header is None:
        return None
    match = RANGE_PATTERN.fullmatch(header.strip())
    if match is None:
        return None
    first, last = match.groups()
    if first == "" and last == "":
        return None
    if first == "":
        length = int(last)
        if length == 0 or size == 0:
            raise RangeNotSatisfiableError
        return max(0, size - length), size - 1
    start = int(first)
    if last and int(last) < start:
        return None
    if start >= size:
        raise RangeNotSatisfiableError
    return start, min(int(last), size - 1) if last else size - 1


def file_inside(root: Path, relative: str, suffixes: tuple[str, ...]) -> Path | None:
    candidate = (root / relative).resolve()
    if not candidate.is_relative_to(root) or not candidate.is_file():
        return None
    if candidate.suffix.lower() not in suffixes:
        return None
    return candidate


def crc8_table() -> bytes:
    table = bytearray(256)
    for value in range(256):
        crc = value
        for _ in range(8):
            crc = ((crc << 1) ^ 0x07) & 0xFF if crc & 0x80 else (crc << 1) & 0xFF
        table[value] = crc
    return bytes(table)


CRC8 = crc8_table()


def crc8(data: bytes) -> int:
    crc = 0
    for byte in data:
        crc = CRC8[crc ^ byte]
    return crc


class SeekTableUnavailableError(Exception):
    pass


@dataclass(frozen=True)
class FlacBlock:
    kind: int
    offset: int
    length: int


@dataclass(frozen=True)
class Patch:
    offset: int
    data: bytes

    def apply(self, chunk: bytes, position: int) -> bytes:
        first = max(position, self.offset)
        last = min(position + len(chunk), self.offset + len(self.data))
        if first >= last:
            return chunk
        patched = bytearray(chunk)
        patched[first - position : last - position] = self.data[
            first - self.offset : last - self.offset
        ]
        return bytes(patched)


def flac_blocks(data: bytes) -> tuple[list[FlacBlock], int]:
    blocks = []
    position = len(FLAC_MARKER)
    while position + FLAC_BLOCK_HEADER_BYTES <= len(data):
        header = data[position]
        length = int.from_bytes(
            data[position + 1 : position + FLAC_BLOCK_HEADER_BYTES], "big"
        )
        blocks.append(FlacBlock(header & ~FLAC_LAST_BLOCK, position, length))
        position += FLAC_BLOCK_HEADER_BYTES + length
        if header & FLAC_LAST_BLOCK:
            return blocks, position
    raise SeekTableUnavailableError("its metadata blocks end without a last block")


def flac_frame_number(data: bytes, position: int) -> int | None:
    head = data[position : position + FLAC_FRAME_HEADER_MAX_BYTES]
    if len(head) < MIN_FRAME_HEADER or head[:2] != FLAC_SYNC:
        return None
    lead = head[4]
    if lead < CONTINUATION:
        value, extra = lead, 0
    elif MULTIBYTE <= lead < INVALID_PREFIX:
        extra = 1
        while lead & (0x40 >> extra):
            extra += 1
        value = lead & ((0x40 >> extra) - 1)
    else:
        return None
    cursor = 5 + extra
    for byte in head[5:cursor]:
        if byte & MULTIBYTE != CONTINUATION:
            return None
        value = (value << 6) | (byte & 0x3F)
    cursor += FLAC_BLOCK_SIZE_BYTES.get(head[2] >> 4, 0) + FLAC_RATE_BYTES.get(
        head[2] & 0x0F, 0
    )
    if len(head) <= cursor or crc8(head[:cursor]) != head[cursor]:
        return None
    return value


def flac_seek_patch(data: bytes) -> Patch | None:
    if not data.startswith(FLAC_MARKER):
        raise SeekTableUnavailableError("it does not start with fLaC")
    blocks, first_frame = flac_blocks(data)
    if any(block.kind == FLAC_SEEKTABLE for block in blocks):
        return None
    if blocks[0].kind != FLAC_STREAMINFO or blocks[-1].kind != FLAC_PADDING:
        raise SeekTableUnavailableError(
            "its metadata does not end with a PADDING block to hold the table"
        )
    info = data[
        blocks[0].offset
        + FLAC_BLOCK_HEADER_BYTES : blocks[0].offset
        + FLAC_BLOCK_HEADER_BYTES
        + blocks[0].length
    ]
    smallest = int.from_bytes(info[0:2], "big")
    block_size = int.from_bytes(info[2:4], "big")
    rate = int.from_bytes(info[10:13], "big") >> 4
    total = int.from_bytes(info[13:18], "big") & ((1 << 36) - 1)
    padding = blocks[-1]
    capacity = (padding.length - FLAC_BLOCK_HEADER_BYTES) // FLAC_SEEK_POINT.size
    if smallest != block_size or rate == 0 or total == 0 or capacity < 1:
        raise SeekTableUnavailableError(
            "it has a variable block size, no length or too little padding"
        )
    step = max(SEEK_POINT_SECONDS * rate, -(-total // capacity))
    points = []
    expected = 0
    next_point = 0
    position = data.find(FLAC_SYNC, first_frame)
    while position >= 0:
        if flac_frame_number(data, position) != expected:
            position = data.find(FLAC_SYNC, position + 1)
            continue
        sample = expected * block_size
        if sample >= next_point:
            points.append(
                FLAC_SEEK_POINT.pack(
                    sample, position - first_frame, min(block_size, total - sample)
                )
            )
            next_point = sample + step
        expected += 1
        position = data.find(FLAC_SYNC, position + 2)
    if expected != -(-total // block_size) or len(points) > capacity:
        raise SeekTableUnavailableError(
            f"found {expected} frames, expected {-(-total // block_size)}"
        )
    table = b"".join(points)
    rest = padding.length - FLAC_BLOCK_HEADER_BYTES - len(table)
    block = (
        bytes([FLAC_SEEKTABLE])
        + len(table).to_bytes(3, "big")
        + table
        + bytes([FLAC_LAST_BLOCK | FLAC_PADDING])
        + rest.to_bytes(3, "big")
        + bytes(rest)
    )
    return Patch(padding.offset, block)


class SeekTables:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.patches: dict[Path, tuple[tuple[int, int], Patch | None]] = {}

    def patch(self, path: Path) -> Patch | None:
        stat = path.stat()
        version = (stat.st_size, stat.st_mtime_ns)
        with self.lock:
            cached = self.patches.get(path)
            if cached is not None and cached[0] == version:
                return cached[1]
            try:
                patch = flac_seek_patch(path.read_bytes())
            except SeekTableUnavailableError as reason:
                report(
                    f"{path}: no seek table ({reason}), seeks may hang",
                    file=sys.stderr,
                )
                patch = None
            self.patches[path] = (version, patch)
            return patch


class AnswerConflictError(Exception):
    def __init__(self, revision: int) -> None:
        super().__init__(f"the answers file is at revision {revision}")
        self.revision = revision


def checked_answers(value: object) -> dict[str, str]:
    if not isinstance(value, dict):
        raise ValueError("answers must be an object")
    for key, answer in value.items():
        if not isinstance(answer, str) or answer == "":
            raise ValueError(f"answer {key!r} must be a non-empty string")
    return dict(value)


def checked_revision(value: object) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError("revision must be a non-negative integer")
    return value


class AnswerBook:
    session: str | None = None

    def __init__(self, path: Path) -> None:
        self.path = path
        self.log_path = path.with_name(path.stem + LOG_SUFFIX)
        self.lock = threading.Lock()
        self.revision = 0
        self.saved: str | None = None
        self.answers: dict[str, str] = {}
        if path.exists():
            stored = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(stored["saved"], str):
                raise ValueError("saved must be a string")
            self.revision = checked_revision(stored["revision"])
            self.saved = stored["saved"]
            self.answers = checked_answers(stored["answers"])

    def state(self) -> dict:
        return {
            "revision": self.revision,
            "saved": self.saved,
            "answers": dict(self.answers),
            "file": str(self.path),
        }

    def snapshot(self) -> dict:
        with self.lock:
            return self.state()

    def replace(
        self, revision: int, answers: dict[str, str]
    ) -> tuple[dict, dict | None]:
        with self.lock:
            if revision != self.revision:
                raise AnswerConflictError(self.revision)
            changed = {
                key: value
                for key, value in sorted(answers.items())
                if self.answers.get(key) != value
            }
            removed = sorted(key for key in self.answers if key not in answers)
            if not changed and not removed:
                return self.state(), None
            saved = utc_now()
            change = {
                "time": saved,
                "revision": self.revision + 1,
                "set": changed,
                "removed": removed,
            }
            if self.path.exists():
                current = json.loads(self.path.read_text(encoding="utf-8"))
                if (
                    current.get("revision") != self.revision
                    or current.get("answers") != self.answers
                ):
                    raise AnswerConflictError(checked_revision(current.get("revision")))
            elif self.revision:
                raise AnswerConflictError(self.revision)
            offset = self.log_path.stat().st_size if self.log_path.exists() else 0
            try:
                self.append_log(change)
                self.write(
                    {
                        "revision": self.revision + 1,
                        "saved": saved,
                        "answers": dict(sorted(answers.items())),
                    }
                )
            except OSError:
                if self.log_path.exists():
                    with self.log_path.open("r+b") as stream:
                        stream.truncate(offset)
                        os.fsync(stream.fileno())
                raise
            self.revision += 1
            self.saved = saved
            self.answers = dict(answers)
            return self.state(), change

    def append_log(self, change: dict) -> None:
        with self.log_path.open("a", encoding="utf-8", newline="\n") as log:
            log.write(json.dumps(change, ensure_ascii=False) + "\n")
            log.flush()
            os.fsync(log.fileno())

    def write(self, data: dict) -> None:
        handle, temporary = tempfile.mkstemp(
            prefix=self.path.name + ".", suffix=".partial", dir=self.path.parent
        )
        try:
            with os.fdopen(handle, "w", encoding="utf-8", newline="\n") as file:
                file.write(json.dumps(data, ensure_ascii=False, indent=1) + "\n")
                file.flush()
                os.fsync(file.fileno())
            os.replace(temporary, self.path)
        except BaseException:
            Path(temporary).unlink(missing_ok=True)
            raise


@dataclass(frozen=True)
class Site:
    page: str
    painter: Path
    mounts: dict[str, Path]
    read_only: bool = False

    def asset(self, relative: str) -> Path | None:
        if relative == "built/painter.js":
            return self.painter if self.painter.is_file() else None
        asset = PAGES[self.page].get(relative)
        return WEB / asset if asset else None

    def media(self, root: Path, relative: str) -> Path | None:
        if any(c in relative for c in ("\\", ":", "\x00")) or any(
            part in {"..", ".", ""} for part in relative.split("/")
        ):
            return None
        first, sep, rest = relative.partition("/")
        if sep and first in self.mounts:
            relative = rest
            root = self.mounts[first]
        if not relative.startswith(("clips/", "layers/")) and relative != "words.json":
            return None
        if self.page == "builder" and relative.startswith("clips/images/"):
            return file_inside(root, relative, (".png", ".jpg", ".webp"))
        return file_inside(root, relative, DATA_SUFFIXES)


def parse_mounts(values: list[str]) -> dict[str, Path]:
    mounts = {}
    for value in values:
        name, separator, directory = value.partition("=")
        if (
            not separator
            or not directory
            or not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_-]*", name)
            or name in mounts
            or name in {"clips", "layers"}
        ):
            raise ValueError(f"invalid or duplicate mount {name!r}")
        path = Path(directory).resolve()
        if not path.is_dir():
            raise ValueError(f"missing mount folder {path}")
        mounts[name] = path
    return mounts


class ListeningServer(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = LISTEN_BACKLOG
    allow_reuse_address = os.name != "nt"

    def __init__(
        self, port: int, meta: Path, data: Path, book: AnswerBook, site: Site
    ) -> None:
        super().__init__((HOST, port), ListeningHandler)
        self.meta = meta
        self.data = data
        self.book = book
        self.site = site
        self.verbose = False
        self.seek_tables = SeekTables()
        self.hosts = {f"{HOST}:{self.server_port}", f"localhost:{self.server_port}"}

    @property
    def url(self) -> str:
        return f"http://{HOST}:{self.server_port}/"

    def handle_error(self, request, client_address) -> None:
        if isinstance(sys.exc_info()[1], DISCONNECTS):
            return
        super().handle_error(request, client_address)


class ListeningHandler(BaseHTTPRequestHandler):
    server: ListeningServer
    protocol_version = "HTTP/1.1"
    server_version = "musetric-stem-listening"

    def log_message(self, format: str, *args) -> None:
        if self.server.verbose:
            super().log_message(format, *args)

    def log_error(self, format: str, *args) -> None:
        report(f"{self.command} {self.path}: {format % args}", file=sys.stderr)

    def do_GET(self) -> None:
        self.answer_read(head=False)

    def do_HEAD(self) -> None:
        self.answer_read(head=True)

    def do_PUT(self) -> None:
        if not self.host_allowed():
            return
        if self.route() != ANSWERS_ROUTE or self.server.site.read_only:
            self.refuse(HTTPStatus.METHOD_NOT_ALLOWED)
            return
        self.receive_answers()

    def receive_answers(self) -> None:
        length = self.headers.get("Content-Length")
        if length is None or not length.isdigit():
            self.refuse(HTTPStatus.LENGTH_REQUIRED)
            return
        if int(length) > MAX_BODY_BYTES:
            self.refuse(HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
            return
        body = self.rfile.read(int(length))
        try:
            request = json.loads(body.decode("utf-8"))
            if not isinstance(request, dict):
                raise ValueError("the body must be an object")
            if self.server.book.session != request.get("session"):
                raise AnswerConflictError(self.server.book.revision)
            revision = checked_revision(request.get("revision"))
            answers = checked_answers(request.get("answers"))
            state, change = self.server.book.replace(revision, answers)
        except ValueError as error:
            self.send_json(HTTPStatus.BAD_REQUEST, {"error": str(error)})
            return
        except AnswerConflictError as conflict:
            self.send_json(
                HTTPStatus.CONFLICT,
                {"error": str(conflict), "revision": conflict.revision},
            )
            return
        except OSError as error:
            self.log_error("%s", error)
            self.send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(error)})
            return
        if change is not None:
            report(
                f"revision {change['revision']} saved: {len(change['set'])} "
                f"set, {len(change['removed'])} removed",
            )
        self.send_json(HTTPStatus.OK, state)

    def route(self) -> str:
        return unquote(urlsplit(self.path).path)

    def refuse(self, status: HTTPStatus, message: str | None = None) -> None:
        self.close_connection = True
        self.send_error(status, message)

    def host_allowed(self) -> bool:
        if self.headers.get("Host") in self.server.hosts:
            return True
        self.refuse(HTTPStatus.FORBIDDEN, "unknown Host header")
        return False

    def answer_read(self, head: bool) -> None:
        if not self.host_allowed():
            return
        route = self.route()
        if route == ANSWERS_ROUTE:
            state = self.server.book.snapshot()
            if self.server.site.read_only:
                state["read_only"] = True
            self.send_json(HTTPStatus.OK, state, head)
            return
        if route == META_ROUTE:
            self.send_file(self.server.meta, head)
            return
        if route.startswith(DATA_ROUTE):
            path = self.server.site.media(self.server.data, route[len(DATA_ROUTE) :])
        else:
            path = self.server.site.asset(route.lstrip("/") or PAGE_INDEX)
        if path is None:
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        self.send_file(path, head)

    def send_json(self, status: HTTPStatus, data: dict, head: bool = False) -> None:
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", CONTENT_TYPES[".json"])
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        if not head:
            self.wfile.write(body)

    def send_file(self, path: Path, head: bool) -> None:
        size = path.stat().st_size
        try:
            span = byte_range(self.headers.get("Range"), size)
        except RangeNotSatisfiableError:
            self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
            self.send_header("Content-Range", f"bytes */{size}")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        start, end = span if span is not None else (0, size - 1)
        length = end - start + 1
        self.send_response(
            HTTPStatus.OK if span is None else HTTPStatus.PARTIAL_CONTENT
        )
        self.send_header("Content-Type", CONTENT_TYPES[path.suffix.lower()])
        self.send_header("Content-Length", str(length))
        self.send_header("Accept-Ranges", "bytes")
        if span is not None:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        if head:
            return
        patch = (
            self.server.seek_tables.patch(path)
            if path.suffix.lower() == ".flac"
            and self.server.site.page
            in {
                "base",
                "queue",
                "words",
                "layers",
                "versions",
                "sheet",
                "bands",
                "places",
                "marks",
                "single",
            }
            else None
        )
        with path.open("rb") as file:
            file.seek(start)
            position = start
            remaining = length
            while remaining > 0:
                chunk = file.read(min(CHUNK_BYTES, remaining))
                if not chunk:
                    break
                self.wfile.write(patch.apply(chunk, position) if patch else chunk)
                position += len(chunk)
                remaining -= len(chunk)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Serve the listening page of a round on 127.0.0.1 and save "
            "every answer of the listener to a file. "
            "The page comes from Lab, the metadata from the local round, the audio, "
            "clips/manifest.json and clips/spectrograms from the round's "
            "data folder. GET /api/answers returns the answers; "
            "PUT /api/answers replaces the answers file atomically and "
            "appends the change with its UTC time "
            f"to <answers name>{LOG_SUFFIX} next to it. A FLAC file without "
            f"a SEEKTABLE whose metadata ends with a "
            "PADDING block, as ffmpeg writes it, is served with a seek "
            "table of one point per second written into "
            "that padding: the same size, the same frames and the same "
            "audio, so that Chromium seeks by the table; "
            "without one it can hang seeking into a silent end of a long "
            "file. The file on disk is not changed. "
            "It opens no browser and no window: open the printed URL. Ctrl+C stops it."
        )
    )
    parser.add_argument("--read-only", action="store_true")
    parser.add_argument(
        "--page", choices=sorted(PAGES.keys() - {"builder"}), default="base"
    )
    parser.add_argument(
        "--painter",
        type=Path,
        required=True,
        help="The compiled spectrogram worker outside the repository",
    )
    parser.add_argument(
        "--mount", action="append", default=[], metavar="NAME=DIRECTORY"
    )
    parser.add_argument(
        "--log-level", choices=("debug", "info", "warn", "error"), default="info"
    )
    parser.add_argument(
        "--port",
        type=int,
        default=DEFAULT_PORT,
        help=f"port on {HOST}; 0 picks a free one (default: {DEFAULT_PORT})",
    )
    parser.add_argument(
        "--meta", type=Path, required=True, help="the local listen-meta.json"
    )
    parser.add_argument(
        "--data",
        type=Path,
        required=True,
        help="local round folder containing clips/manifest.json",
    )
    parser.add_argument(
        "--answers",
        type=Path,
        required=True,
        help="path to the local answers file",
    )
    return parser.parse_args()


def stop_on_break() -> None:
    if hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, signal.default_int_handler)


def main_cli() -> None:
    args = parse_args()
    if not args.painter.is_file() or args.painter.suffix != ".js":
        raise SystemExit("Supply the compiled worker with --painter")
    try:
        site = Site(
            args.page, args.painter.resolve(), parse_mounts(args.mount), args.read_only
        )
    except ValueError as error:
        raise SystemExit(str(error)) from error
    meta = args.meta.resolve()
    data = args.data.resolve()
    answers = args.answers.resolve()
    if not meta.is_file():
        raise SystemExit(f"no metadata file {meta}")
    if not data.is_dir():
        raise SystemExit(f"no data folder {data}")
    if (
        answers == meta
        or answers.suffix != ".json"
        or any(
            answers.is_relative_to(root / "clips")
            or answers.is_relative_to(root / "layers")
            or answers == root / "words.json"
            for root in (data, *site.mounts.values())
        )
    ):
        raise SystemExit("Choose a separate answers file outside the served media")
    if not answers.parent.is_dir():
        raise SystemExit(f"no folder {answers.parent} for the answers file")
    try:
        book = AnswerBook(answers)
    except (ValueError, KeyError, TypeError) as error:
        raise SystemExit(f"cannot read the answers file {answers}: {error}") from error
    try:
        server = ListeningServer(args.port, meta, data, book, site)
    except OSError as error:
        raise SystemExit(f"cannot listen on {HOST}:{args.port}: {error}") from error
    server.verbose = args.log_level == "debug"
    stop_on_break()
    report(f"Listening page: {server.url}")
    report(
        f"Answers file: {answers} (revision {book.revision}, "
        f"{len(book.answers)} answers)",
    )
    report("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    report("Stopped.")


if __name__ == "__main__":
    main_cli()
