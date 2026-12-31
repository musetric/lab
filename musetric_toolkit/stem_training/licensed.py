from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from musetric_toolkit.stem_sources.fetch import authors
from musetric_toolkit.stem_training.manifest import (
    AUTHORS_FILE,
    CATALOG,
    checked_pin,
    say,
    write_rows,
)

REGISTER = CATALOG / "licensed_recordings.json"
FIELDS = ("sha256", "person", "licence", "page")
OPEN = re.compile(
    r"(?:CC0(?: 1\.0)?(?: Universal)?"
    r"|CC BY(?:-SA)? [1-4]\.\d(?: International| Unported)?"
    r"|Creative Commons CC0 1\.0"
    r"|Creative Commons Attribution(?:-ShareAlike)? [1-4]\.\d"
    r"(?: International| Unported)?"
    r"|Public Domain Mark 1\.0)"
    r"(?:, https?://creativecommons\.org/"
    r"(?:licenses/by(?:-sa)?/[1-4]\.\d|publicdomain/(?:zero|mark)/1\.0)/?)?"
)


def recordings_of(row: dict) -> list[str]:
    return row.get("made_from") or [row.get("sha256", "")]


def people_of(row: dict) -> set[str]:
    return {authors.plain(name) for name in (row["person"], *row.get("people", ()))}


def checked(rows: list[dict], known: dict[str, dict]) -> dict[str, dict]:
    shut = {
        page
        for entry in known.values()
        if entry["state"] in authors.SHUT
        for page in entry.get("pages", ())
    }
    register = {}
    for row in rows:
        checked_pin(row)
        if set(row) != set(FIELDS) or not all(row[key] for key in FIELDS):
            raise SystemExit(f"a registered recording needs {', '.join(FIELDS)}: {row}")
        person, page = authors.plain(row["person"]), row["page"]
        if not OPEN.fullmatch(row["licence"]):
            raise SystemExit(f"{person}: not an open licence: {row['licence']}")
        if not page.startswith("https://"):
            raise SystemExit(f"{person}: not the page of a recording: {page}")
        if known.get(person, {}).get("state") in authors.SHUT or page in shut:
            raise SystemExit(f"{person} does not allow it, whatever the licence says")
        if register.setdefault(row["sha256"], row) != row:
            raise SystemExit(f"registered twice: {row['sha256']}")
    return register


def registered(known: dict[str, dict]) -> dict[str, dict]:
    return checked(authors.load(REGISTER), known) if REGISTER.is_file() else {}


def by_licence_alone(rows: list[dict], known: dict[str, dict]) -> set[str]:
    register, alone, shut, missing = (registered(known), set(), set(), set())
    for row in rows:
        for person in people_of(row):
            if (entry := known.get(person)) is not None:
                shut |= {person} if entry["state"] in authors.SHUT else set()
            elif all(
                authors.plain(register.get(sha, {}).get("person", "")) == person
                for sha in recordings_of(row)
            ):
                alone.add(person)
            else:
                missing.add(person)
    if shut:
        raise SystemExit(
            f"contributor not cleared for training: {', '.join(sorted(shut))}"
        )
    if missing:
        raise SystemExit(
            f"contributor not cleared for training: {', '.join(sorted(missing))}: no "
            f"entry in {AUTHORS_FILE.name} and no open licence of the recording in "
            f"{REGISTER.name}; licensed.py registers it"
        )
    return alone


def rows_for(
    listed: list[dict],
    known: dict[str, dict],
    people: set[str] | None,
    licence: str | None,
    page: str | None,
) -> list[dict]:
    found = {}
    for row in listed:
        person = row["person"]
        if authors.plain(person) in known or (
            people is not None and person not in people
        ):
            continue
        for sha in recordings_of(row):
            found[sha] = {
                "sha256": sha,
                "person": person,
                "licence": row.get("licence") or licence or "",
                "page": row.get("page") or page or "",
            }
    return list(found.values())


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Register the recordings of a list whose people have no entry in "
            f"{AUTHORS_FILE.name}, by the open licence under which each was "
            "published. Says who they are and which licence stands on which page; "
            f"writes {REGISTER.name} only with --write, after somebody has read "
            "them. An author who forbids training or is held is never registered."
        )
    )
    parser.add_argument("list", type=Path, help="a list of noises or of clean takes")
    parser.add_argument(
        "--half", default="learning", help="whose recordings, learning if left out"
    )
    parser.add_argument(
        "--person",
        action="append",
        help="only this person of the list; may be given several times",
    )
    parser.add_argument(
        "--licence", help="for recordings whose row names none, with --person"
    )
    parser.add_argument("--page", help="where that licence stands, with --person")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args(argv)
    if (args.licence or args.page) and not args.person:
        raise SystemExit("--licence and --page speak of the people named by --person")
    told = authors.load(args.list)
    listed = (
        told
        if isinstance(told, list)
        else next(rows for rows in told.values() if isinstance(rows, list))
    )
    known = authors.entries(authors.load(AUTHORS_FILE))
    rows = rows_for(
        [row for row in listed if row["half"] == args.half],
        known,
        set(args.person) if args.person else None,
        args.licence,
        args.page,
    )
    earlier = authors.load(REGISTER) if REGISTER.is_file() else []
    checked([*earlier, *rows], known)
    for (person, licence, page), count in sorted(
        Counter((row["person"], row["licence"], row["page"]) for row in rows).items()
    ):
        say(f"{person}: {count}, {licence}, {page}")
    held = {json.dumps(row, sort_keys=True) for row in earlier}
    new = [row for row in rows if json.dumps(row, sort_keys=True) not in held]
    if args.write:
        write_rows(REGISTER, [*earlier, *new])
    say(
        f"{len({row['person'] for row in rows})} people, {len(new)} recordings "
        f"{'written to' if args.write else 'not yet in'} {REGISTER}"
    )


if __name__ == "__main__":
    main()
