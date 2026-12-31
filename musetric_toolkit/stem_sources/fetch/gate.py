# ruff: noqa: S310, PLR0913, PLR2004
from __future__ import annotations

import argparse
import json
import posixpath
import re
import sqlite3
import sys
import time
import urllib.error
import urllib.request
from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import date, datetime
from fnmatch import fnmatchcase
from typing import TYPE_CHECKING
from urllib.parse import quote, unquote, urlsplit

from musetric_toolkit.stem_sources.locations import (
    STEM_AUDIO,
    STEM_PROJECT,
    project_file,
)
from musetric_toolkit.stem_sources.output import emit

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

NAME = "separator-fetch"
AGENT = f"{NAME}/1.0 (one request at a time)"
AI_CRAWLERS = (
    "claudebot",
    "claude-user",
    "claude-web",
    "anthropic-ai",
    "gptbot",
    "ccbot",
)
SITES = STEM_PROJECT / "tools" / "fetch" / "sites.json"
STORE = STEM_AUDIO / "gate.sqlite"
UNRESERVED = re.compile("[A-Za-z0-9._~-]")
WHOLE_ASCII = "".join(map(chr, range(33, 127)))
SAY_FROM_SECONDS = 60
TABLES = (
    (
        "CREATE TABLE IF NOT EXISTS robots (host TEXT, day "
        "TEXT, asked TEXT, status INTEGER, text TEXT, PRIMARY "
        "KEY (host, day))"
    ),
    "CREATE TABLE IF NOT EXISTS turns (host TEXT PRIMARY KEY, next REAL)",
)


class Closed(SystemExit):
    pass


@dataclass(frozen=True)
class Site:
    site: str
    hosts: tuple[str, ...]
    read: str | None
    terms: tuple[str, ...]
    programs: str
    training: str
    pause: float
    closed: str | None = None
    paths: tuple[str, ...] = ("/",)

    def refusal(self) -> str | None:
        if self.closed:
            return self.closed
        if self.read is None:
            return "its terms of use were not read"
        forbidden = [
            what
            for what, word in (("programs", self.programs), ("training", self.training))
            if word == "forbidden"
        ]
        return (
            f"its terms, read on {self.read}, forbid {' and '.join(forbidden)}"
            if forbidden
            else None
        )


@dataclass(frozen=True)
class Robots:
    rules: tuple[tuple[str, bool], ...]
    pause: float
    training: bool

    def allows(self, target: str) -> bool:
        if target == "/robots.txt":
            return True
        found = [
            (len(pattern), allowed)
            for pattern, allowed in self.rules
            if matches(pattern, target)
        ]
        return max(found)[1] if found else True


def octets(text: str) -> str:

    def plain(found: re.Match) -> str:
        letter = chr(int(found[1], 16))
        return letter if UNRESERVED.fullmatch(letter) else found[0].upper()

    return re.sub("%([0-9A-Fa-f]{2})", plain, quote(text, safe=WHOLE_ASCII))


def matches(pattern: str, target: str) -> bool:
    ends = pattern.endswith("$")
    parts = map(re.escape, pattern.removesuffix("$").split("*"))
    return (
        re.match(".*?".join(parts) + ("\\Z" if ends else ""), target, re.S) is not None
    )


def target_of(url: str) -> str:
    parts = urlsplit(url)
    return octets((parts.path or "/") + (f"?{parts.query}" if parts.query else ""))


def groups_of(text: str) -> list[tuple[list[str], list[tuple[str, str]]]]:
    groups: list[tuple[list[str], list[tuple[str, str]]]] = []
    for line in text.removeprefix("\ufeff").splitlines():
        key, colon, value = line.split("#", 1)[0].partition(":")
        key, value = (key.strip().lower(), value.strip())
        if not colon:
            continue
        if key == "user-agent":
            if not groups or groups[-1][1]:
                groups.append(([], []))
            groups[-1][0].append(value.lower())
        elif groups and key in ("allow", "disallow", "crawl-delay", "content-signal"):
            groups[-1][1].append((key, value))
    return groups


def rules_of(lines: list[tuple[str, str]]) -> tuple[tuple[str, bool], ...]:
    return tuple(
        (
            (octets(value), key == "allow")
            for key, value in lines
            if key in ("allow", "disallow") and value
        )
    )


def parse(text: str) -> Robots:
    groups = groups_of(text)

    def lines_for(name: str) -> list[tuple[str, str]]:
        return [line for names, lines in groups if name in names for line in lines]

    lines = lines_for(NAME) or lines_for("*")
    shut_to_ai = any(
        not Robots(rules_of(lines_for(name)), 0.0, True).allows("/")
        for name in AI_CRAWLERS
    )
    delays = [
        float(value)
        for key, value in lines
        if key == "crawl-delay" and re.fullmatch("\\d+(\\.\\d+)?", value)
    ]
    signals = [
        re.sub("\\s", "", value.lower())
        for key, value in lines
        if key == "content-signal"
    ]
    against = shut_to_ai or any(
        "ai-train=no" in signal.split(",") for signal in signals
    )
    return Robots(rules_of(lines), max(delays, default=0.0), not against)


def read_sites(path: Path = SITES) -> list[Site]:
    holds = "a row for each site that may be asked, with its hosts and terms"
    return [
        Site(
            **{
                key: tuple(value) if isinstance(value, list) else value
                for key, value in line.items()
            }
        )
        for line in json.loads(project_file(path, holds).read_text(encoding="utf-8"))
    ]


class Redirects(urllib.request.HTTPRedirectHandler):

    def __init__(self, gate: Gate) -> None:
        self.gate = gate

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        self.gate.enter(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


class Gate:

    def __init__(self, sites: list[Site], store: Path) -> None:
        self.sites, self.store = (sites, store)
        self.opener = urllib.request.build_opener(Redirects(self))

    @contextmanager
    def opened(self) -> Iterator[sqlite3.Connection]:
        self.store.parent.mkdir(parents=True, exist_ok=True)
        with closing(
            sqlite3.connect(self.store, timeout=120, isolation_level=None)
        ) as store:
            for table in TABLES:
                store.execute(table)
            yield store

    def site_of(self, url: str) -> Site:
        host = urlsplit(url).hostname or ""
        found = [
            (len(pattern), site)
            for site in self.sites
            for pattern in site.hosts
            if fnmatchcase(host, pattern)
        ]
        if urlsplit(url).scheme not in ("http", "https") or not found:
            raise Closed(
                f"{url}: {host or 'no host'} has no line in {SITES.name}; read its robots.txt and its terms of use first"  # noqa: E501
            )
        site = max(found, key=lambda one: one[0])[1]
        path = posixpath.normpath(unquote(urlsplit(url).path) or "/") + "/"
        if not path.startswith(site.paths):
            raise Closed(
                f"{url}: {SITES.name} opens {host} only under {', '.join(site.paths)}, for {site.site}"  # noqa: E501
            )
        return site

    def kept(self, host: str, today: str) -> str | None:
        with self.opened() as store:
            found = store.execute(
                "SELECT text FROM robots WHERE host = ? AND day = ?", (host, today)
            ).fetchone()
            if found and (not found[0].strip()):
                found = (
                    store.execute(
                        (
                            "SELECT text FROM robots WHERE host = ? AND trim(text) "
                            "!= '' ORDER BY day DESC LIMIT 1"
                        ),
                        (host,),
                    ).fetchone()
                    or found
                )
        return found[0] if found else None

    def robots_of(self, url: str, pause: float) -> Robots:
        parts = urlsplit(url)
        host, today = (parts.netloc.lower(), date.today().isoformat())
        text = self.kept(host, today)
        if text is None:
            self.wait_turn(host, pause)
            text = self.kept(host, today)
        if text is None:
            self.keep_robots(f"{parts.scheme}://{host}/robots.txt", host, today)
            text = self.kept(host, today)
        return parse(text)

    def keep_robots(self, url: str, host: str, today: str) -> None:
        if urlsplit(url).scheme not in ("http", "https"):
            raise ValueError("Expected an HTTP URL")
        try:
            with urllib.request.urlopen(
                urllib.request.Request(url, headers={"User-Agent": AGENT}),
                timeout=60,
            ) as answer:
                status, text = (
                    answer.status,
                    answer.read(1 << 20).decode("utf-8", "replace"),
                )
        except urllib.error.HTTPError as error:
            error.close()
            if error.code == 429 or error.code >= 500:
                raise
            if error.code not in (404, 410):
                raise Closed(
                    f"{url} answered {error.code}; nothing is asked of a site that does not show its rules"  # noqa: E501
                ) from error
            status, text = (error.code, "")
        with self.opened() as store:
            store.execute(
                "INSERT OR REPLACE INTO robots VALUES (?, ?, ?, ?, ?)",
                (
                    host,
                    today,
                    datetime.now().isoformat(timespec="seconds"),
                    status,
                    text,
                ),
            )

    def check(self, url: str) -> float:
        site = self.site_of(url)
        refusal = site.refusal()
        if refusal:
            raise Closed(f"{url}: closed to our programs, {site.site}: {refusal}")
        robots = self.robots_of(url, site.pause)
        if not robots.allows(target_of(url)):
            raise Closed(
                f"{url}: the robots.txt of {urlsplit(url).netloc} disallows this address to programs"  # noqa: E501
            )
        if not robots.training:
            raise Closed(
                f"{url}: the robots.txt of {urlsplit(url).netloc} says ai-train=no or shuts the crawlers of AI out by name"  # noqa: E501
            )
        return max(site.pause, robots.pause)

    def wait_turn(self, host: str, pause: float) -> None:
        with self.opened() as store:
            store.execute("BEGIN IMMEDIATE")
            now = time.time()
            booked = store.execute(
                "SELECT next FROM turns WHERE host = ?", (host,)
            ).fetchone()
            turn = max(now, booked[0]) if booked else now
            store.execute(
                "INSERT OR REPLACE INTO turns VALUES (?, ?)", (host, turn + pause)
            )
            store.execute("COMMIT")
        if turn - now >= SAY_FROM_SECONDS:
            emit(
                f"{host}: waiting {turn - now:.0f} s for our turn",
                file=sys.stderr,
                flush=True,
            )
        time.sleep(turn - now)

    def enter(self, url: str) -> None:
        self.wait_turn(urlsplit(url).netloc.lower(), self.check(url))

    def ask(
        self, url: str, headers: dict[str, str] | None = None, timeout: float = 120
    ):
        self.enter(url)
        return self.opener.open(
            urllib.request.Request(
                url, headers={**(headers or {}), "User-Agent": AGENT}
            ),
            timeout=timeout,
        )


def ask(url: str, headers: dict[str, str] | None = None, timeout: float = 120):
    return Gate(read_sites(), STORE).ask(url, headers, timeout)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=f"Say whether a program of ours may ask an address, without asking it. Every fetch of the repository goes through ask() of this file. It refuses a host without a line in {SITES.name}, where the date stands on which the terms of use were read and what they say of programs and of training; a host whose terms forbid either; an address that robots.txt disallows by RFC 9309; a host whose robots.txt says ai-train=no, shuts ClaudeBot, GPTBot or CCBot out of the whole site, or is refused to us. While robots.txt cannot be read for another reason, such as a failed connection, that error is raised and nothing else is asked of the host. It waits for the longer of the site's crawl delay and the pause of its line, for all our processes together, and checks every address that a site redirects to in the same way. A refusal ends the program. The robots.txt of each host is read once a day and kept with its date in {STORE.name} beside the data of the rounds."  # noqa: E501
    )
    parser.add_argument("url", nargs="+")
    asked = parser.parse_args().url
    gate = Gate(read_sites(), STORE)
    refusals = 0
    for url in asked:
        try:
            emit(f"open, {gate.check(url):g} s between requests: {url}")
        except Closed as refusal:
            refusals += 1
            emit(f"closed: {refusal}")
    sys.exit(1 if refusals else 0)


if __name__ == "__main__":
    main()
