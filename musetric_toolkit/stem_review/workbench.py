from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import threading
from datetime import UTC, datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import soundfile as sf

MAX_BODY = 16384
NOTE_LIMIT = 2048
MAX_SECONDS = 60
HOST = "127.0.0.1"
VALUES = frozenset(("accept", "uncertain", "reject", "undo"))
KEY = re.compile(r"^[a-zA-Z0-9_-]+$")


def digest(file: Path) -> str:
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def encode(item: object) -> bytes:
    return json.dumps(item, ensure_ascii=False, allow_nan=False).encode()


class Session:
    def __init__(self, folder: Path) -> None:
        self.folder = folder.resolve()
        self.items = {}
        self.journal = self.folder / "votes.jsonl"
        self.lock = threading.Lock()
        self.hashes = {}
        self.revision = None
        self.refresh()

    def refresh(self) -> None:
        path = self.folder / "queue.json"
        with self.lock:
            version = path.stat().st_mtime_ns
            if version != self.revision:
                records = json.loads(path.read_text(encoding="utf-8"))
                items = {r["id"]: r for r in records}
                if len(items) != len(records) or any(
                    not KEY.fullmatch(k) for k in items
                ):
                    raise ValueError("Invalid review index")
                self.items = items
                self.revision = version

    def summary(self) -> list[dict]:
        return [item["summary"] for item in self.items.values()]

    def votes(self) -> list[dict]:
        with self.lock:
            if not self.journal.exists():
                return []
            return [
                json.loads(x)
                for x in self.journal.read_text(encoding="utf-8").splitlines()
                if x
            ]

    def layer(self, key: str, mode: str) -> tuple[Path, str]:
        meta = self.items[key]["layers"][mode]
        path = Path(meta["file"])
        stamp = path.stat()
        token = (path, stamp.st_mtime_ns, stamp.st_size)
        if token not in self.hashes:
            self.hashes[token] = digest(path)
        if self.hashes[token] != meta["sha256"]:
            raise ValueError("Layer changed after preparation")
        return path, meta["sha256"]

    def details(self, key: str) -> dict:
        item = self.items[key]
        return {
            **item["data"],
            **item["summary"],
            "layers": {k: v["sha256"] for k, v in item["layers"].items()},
            "images": list(item["images"]),
        }

    def audio(self, key: str, mode: str, start: int, end: int) -> bytes:
        path, _ = self.layer(key, mode)
        item = self.items[key]["summary"]
        with sf.SoundFile(path) as stream:
            if (
                stream.samplerate != item["rate"]
                or stream.frames != item["frames"]
                or not 0 <= start < end <= stream.frames
                or end - start > stream.samplerate * MAX_SECONDS
            ):
                raise ValueError("Invalid interval or audio format")
            stream.seek(start)
            out = io.BytesIO()
            sf.write(
                out,
                stream.read(end - start, dtype="float32"),
                stream.samplerate,
                format="WAV",
                subtype="FLOAT",
            )
            return out.getvalue()

    def vote(self, payload: dict) -> dict:
        uid, mode = payload["id"], payload["mode"]
        item = self.items[uid]["summary"]
        _, fingerprint = self.layer(uid, mode)
        start, end = payload["start"], payload["end"]
        note = payload["note"]
        if (
            not isinstance(note, str)
            or len(note) > NOTE_LIMIT
            or type(start) is not int
            or type(end) is not int
            or not 0 <= start < end <= item["frames"]
            or payload["sha256"] != fingerprint
            or payload["value"] not in VALUES
        ):
            raise ValueError("Invalid vote or stale audio")
        vote = dict(
            id=uid,
            mode=mode,
            sha256=fingerprint,
            start=start,
            end=end,
            rate=item["rate"],
            value=payload["value"],
            note=note.strip(),
            created=datetime.now(UTC).isoformat(),
        )
        with self.lock, self.journal.open("ab") as f:
            f.write(encode(vote) + b"\n")
            f.flush()
            os.fsync(f)
        return vote

    def resource(self, path: str) -> tuple[bytes, str]:
        self.refresh()
        parts = urlsplit(path)
        if parts.path == "/":
            return (self.folder / "index.html").read_bytes(), "text/html; charset=utf-8"
        if parts.path == "/queue":
            return encode(self.summary()), "application/json"
        if parts.path == "/votes":
            return encode(self.votes()), "application/json"
        if parts.path.startswith("/track/"):
            return (
                encode(self.details(parts.path.removeprefix("/track/"))),
                "application/json",
            )
        category, key, tag = parts.path.strip("/").split("/")
        if category == "plot":
            return Path(self.items[key]["images"][tag]).read_bytes(), "image/png"
        if category == "audio":
            args = parse_qs(parts.query)
            return (
                self.audio(key, tag, int(args["start"][0]), int(args["end"][0])),
                "audio/wav",
            )
        raise KeyError(path)


class LocalReview(ThreadingHTTPServer):
    def __init__(self, session: Session, port: int) -> None:
        self.session = session
        super().__init__((HOST, port), Handler)
        self.host = f"{HOST}:{self.server_port}"
        self.origin = f"http://{self.host}"


class Handler(BaseHTTPRequestHandler):
    server: LocalReview

    def log_message(self, format: str, *args: object) -> None:
        pass

    def send(self, data: bytes, kind: str) -> None:
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; script-src 'self' 'unsafe-inline'; "
            "style-src 'self' 'unsafe-inline'; object-src 'none'; "
            "frame-ancestors 'none'; base-uri 'none'; form-action 'none'",
        )
        self.end_headers()
        self.wfile.write(data)

    def allowed(self) -> bool:
        return (
            self.headers.get("Host") == self.server.host
            and self.headers.get("Origin", self.server.origin) == self.server.origin
        )

    def do_GET(self) -> None:
        if not self.allowed():
            self.send_error(HTTPStatus.FORBIDDEN)
            return
        try:
            self.send(*self.server.session.resource(self.path))
        except (ConnectionResetError, BrokenPipeError):
            return
        except (ValueError, KeyError, IndexError, OSError, TypeError):
            self.send_error(HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        if (
            not self.allowed()
            or self.headers.get("Origin") != self.server.origin
            or self.path != "/votes"
            or self.headers.get_content_type() != "application/json"
        ):
            self.send_error(HTTPStatus.FORBIDDEN)
            return
        try:
            length = int(self.headers["Content-Length"])
            if not 0 < length <= MAX_BODY:
                raise ValueError("Invalid body length")
            self.server.session.refresh()
            self.send(
                encode(self.server.session.vote(json.loads(self.rfile.read(length)))),
                "application/json",
            )
        except (ValueError, KeyError, TypeError):
            self.send_error(HTTPStatus.BAD_REQUEST)


def main_cli() -> None:
    parser = argparse.ArgumentParser(
        description="Review a local queue of isolated recordings."
    )
    parser.add_argument("folder", type=Path)
    parser.add_argument("--port", type=int, default=8841)
    args = parser.parse_args()
    with LocalReview(Session(args.folder), args.port) as server:
        server.serve_forever()


if __name__ == "__main__":
    main_cli()
