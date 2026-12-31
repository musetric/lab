import argparse
import json
import re
import threading
from collections import defaultdict
from collections.abc import Iterator
from html import escape
from http import HTTPStatus
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import quote, urlsplit

from musetric_toolkit.stem_review.listening.builder.results import RoundBook
from musetric_toolkit.stem_review.listening.builder.rounds import verify
from musetric_toolkit.stem_review.listening.catalog import fields
from musetric_toolkit.stem_review.listening.main_cli import (
    HOST,
    AnswerBook,
    ListeningServer,
    Site,
    parse_mounts,
)
from musetric_toolkit.stem_review.listening.pages import PAGES

TEMPLATE = Path(__file__).with_name("library.html")


def read_plans(path: Path) -> dict:
    plans = json.loads(path.read_bytes())
    ports = set()
    writers = set()
    for key, plan in plans.items():
        if not re.fullmatch(r"[\w-]+", key) or plan["page"] not in PAGES:
            raise ValueError(f"Invalid round {key}")
        if plan["page"] == "builder":
            folder = Path(plan["data"]).resolve()
            plan.update(
                meta=str(folder / "meta.json"), answers=str(folder / "answers.json")
            )
            plan.setdefault("painter", str(folder / "painter.js"))
        if plan["port"] in ports:
            raise ValueError(f"Duplicate port for {key}")
        ports.add(plan["port"])
        path = Path(plan["answers"]).resolve()
        if not plan.get("readonly"):
            if path in writers:
                raise ValueError(f"Duplicate writer for {key}")
            writers.add(path)
    return plans


def log_entries(book: AnswerBook) -> dict:
    changes = defaultdict(list)
    if book.log_path.exists():
        with book.log_path.open(encoding="utf-8") as stream:
            for line in stream:
                change = json.loads(line)
                when = f"{change['revision']} · {change['time']}"
                for key, value in change["set"].items():
                    changes[key].append(f"{when} · {value}")
                for key in change["removed"]:
                    changes[key].append(f"{when} · [removed]")
    return changes


def comment_lines(notes: list, item: dict) -> Iterator[str]:
    fields = {q["id"]: q["text"] for q in item["questions"]}
    parts = {part["file"]: part["name"] for part in item["parts"]}
    for note in notes:
        title = fields.get(note["question"], "Track" if parts else "Item")
        yield " · ".join([title, *note["labels"], note["text"]])
        for marker in note["markers"]:
            labels = []
            if timing := marker["time"]:
                rate = item["bounds"]["rate"]
                labels.append(f"{timing['start'] / rate:.3f} s")
                if timing["end"] is not None:
                    labels.append(f"{timing['end'] / rate:.3f} s")
            if mix := marker["mix"]:
                layers = mix["layers"]
                labels.extend(parts[key] for key in layers)
                if not layers:
                    labels.append("Muted")
                if mix["version"] and mix["version"] not in layers:
                    labels.append(parts[mix["version"]])
            yield "    " + " · ".join(labels)


def round_rows(name: str, plan: dict, previous: dict) -> Iterator[str]:
    book = AnswerBook(Path(plan["answers"]))
    meta = json.loads(Path(plan["meta"]).read_bytes())
    index = fields(meta)
    changes = log_entries(book)
    for key in dict.fromkeys([*book.answers, *changes]):
        binding = index.get(key.removesuffix(".note"))
        destination = name
        if not binding and key in previous:
            destination, binding = previous[key]
        label = escape(f"{name} · {key}")
        if binding:
            link = f"/open/{destination}#{quote(binding['item'],safe='')}"
            label = f'<a href="{link}">{label}</a>'
            if destination != name:
                label += " · earlier version"
        value = book.answers.get(key, "[removed]")
        if (
            binding
            and destination == name
            and binding["kind"] == "comments"
            and key in book.answers
        ):
            item = next(i for i in meta["items"] if i["id"] == binding["item"])
            value = "\n".join(comment_lines(json.loads(value), item))
        value = escape(value)
        history = changes.get(key, [])
        details = escape("\n".join(history))
        yield (
            f"<article><div>{label}</div><p>{value}</p>"
            f"<details><summary>Edits ({len(history)})</summary>"
            f"<pre>{details}</pre></details></article>"
        )


def render(plans: dict) -> bytes:
    buttons = []
    previous = defaultdict(dict)
    for key, plan in plans.items():
        label = escape(plan.get("label", key))
        if plan.get("readonly"):
            label += " · read only"
            index = fields(json.loads(Path(plan["meta"]).read_bytes()))
            source = plan.get("earlier_for")
            for field in AnswerBook(Path(plan["answers"])).answers:
                previous[source][field] = (key, index[field])
        buttons.append(f'<a href="/open/{key}">{label}</a>')
    entries = "".join(
        row
        for key, plan in plans.items()
        if not plan.get("readonly")
        for row in round_rows(key, plan, previous[key])
    )
    template = TEMPLATE.read_text(encoding="utf-8")
    return (
        template.replace("{{ROUND_LINKS}}", "".join(buttons))
        .replace("{{ANSWER_ROWS}}", entries)
        .encode()
    )


def site_for(plan: dict) -> Site:
    mounts = parse_mounts([f"{k}={v}" for k, v in plan.get("mounts", {}).items()])
    return Site(
        plan["page"], Path(plan["painter"]), mounts, plan.get("readonly", False)
    )


class Library(ThreadingHTTPServer):
    def __init__(self, port: int, plans: dict) -> None:
        super().__init__((HOST, port), Handler)
        self.plans = plans
        self.lock = threading.Lock()
        self.rounds: dict[str, ListeningServer] = {}

    def open_round(self, key: str) -> str:
        plan = self.plans[key]
        answers = Path(plan["answers"]).resolve()
        port = plan["port"]
        with self.lock:
            if key in self.rounds:
                return self.rounds[key].url
            folder = Path(plan["data"]).resolve()
            book = (
                RoundBook(folder, verify(folder))
                if plan["page"] == "builder"
                else AnswerBook(answers)
            )
            try:
                server = ListeningServer(
                    port,
                    Path(plan["meta"]),
                    folder,
                    book,
                    site_for(plan),
                )
            except OSError:
                return existing(port, answers)
            self.rounds[key] = server
            threading.Thread(target=server.serve_forever, daemon=True).start()
            return server.url

    def server_close(self) -> None:
        super().server_close()
        for server in getattr(self, "rounds", {}).values():
            server.shutdown()
            server.server_close()


def existing(port: int, answers: Path) -> str:
    connection = HTTPConnection(HOST, port, timeout=3)
    try:
        connection.request("GET", "/api/answers")
        response = connection.getresponse()
        if (
            response.status == HTTPStatus.OK
            and Path(json.loads(response.read())["file"]).resolve() == answers
        ):
            return f"http://{HOST}:{port}/"
        raise OSError("Port in use by another service")
    finally:
        connection.close()


class Handler(BaseHTTPRequestHandler):
    server: Library

    def do_GET(self) -> None:
        if self.headers.get("Host") != f"{HOST}:{self.server.server_port}":
            self.send_error(HTTPStatus.FORBIDDEN)
            return
        requested = urlsplit(self.path).path
        if requested == "/":
            body = render(self.server.plans)
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Referrer-Policy", "no-referrer")
            self.end_headers()
            self.wfile.write(body)
            return
        key = requested.removeprefix("/open/")
        if not requested.startswith("/open/") or key not in self.server.plans:
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        try:
            url = self.server.open_round(key)
        except (OSError, ValueError, KeyError):
            self.send_error(HTTPStatus.CONFLICT, "Check the round files and port")
            return
        self.send_response(HTTPStatus.SEE_OTHER)
        self.send_header("Location", url)
        self.send_header("Cache-Control", "no-store")
        self.end_headers()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Search answers and reopen local rounds."
    )
    parser.add_argument("--rounds", type=Path, required=True)
    parser.add_argument("--port", type=int, required=True)
    args = parser.parse_args()
    with Library(args.port, read_plans(args.rounds)) as server:
        server.serve_forever()


if __name__ == "__main__":
    main()
