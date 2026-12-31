from __future__ import annotations

import json
import tempfile
from pathlib import Path
from urllib.parse import urlsplit

from musetric_toolkit.stem_review.listening.build_manifest import write_manifest
from musetric_toolkit.stem_review.listening.builder.forms import (
    check_field,
    identifier,
    only,
    questions,
    strings,
    text,
)
from musetric_toolkit.stem_review.listening.builder.media import (
    digest,
    parts_for,
    pictures,
    render,
    routing,
    track_sources,
)

MAX_REVIEW_ITEMS = 20


def unique(pairs: list) -> dict:
    result = {}
    for name, value in pairs:
        if name in result:
            raise ValueError(f"Repeated property: {name}")
        result[name] = value
    return result


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=unique)


def write(path: Path, data: dict) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(data, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def check_forms(data: dict) -> dict:
    forms = data.get("forms", {})
    if (
        not isinstance(forms, dict)
        or not isinstance(data["items"], list)
        or not data["items"]
    ):
        raise ValueError("Expected a forms object and a nonempty item list")
    for name, fields in forms.items():
        text(name)
        if not isinstance(fields, list) or not fields:
            raise ValueError(f"Missing fields in {name}")
        seen = set()
        for field in fields:
            check_field(field)
            identifier(field["id"], seen)
    return forms


def prepare(plan: Path, out: Path | None = None, *, full: bool = False) -> dict:
    data = read(plan)
    only(data, "title about forms items")
    title = text(data["title"])
    meta = dict(
        title=title,
        summary_title=title,
        about=strings(data.get("about", [])),
        options={},
        part_kinds={"stem": {}},
        items=[],
    )
    forms = check_forms(data)
    if out and len(data["items"]) > MAX_REVIEW_ITEMS and not full:
        raise ValueError(
            "Rank a smaller batch or use --all for an explicit full review"
        )
    cache = {}
    seen = set()
    bindings = {}
    media = {}
    for item in data["items"]:
        only(
            item,
            "id title group artist role url license notes previous context images "
            "forms fields tracks mode boost_db start_frame end_frame origin_frame",
        )
        key = identifier(item["id"], seen)
        try:
            details = {
                k: text(item[k])
                for k in (
                    "title",
                    "group",
                    "artist",
                    "role",
                    "url",
                    "license",
                    "context",
                )
                if k in item
            }
            if "url" in details and urlsplit(details["url"]).scheme not in (
                "https",
                "http",
            ):
                raise ValueError("Source links need HTTP or HTTPS")
            images = pictures(item, plan.parent, out)
            parts = parts_for(item)
            settings = routing(item, parts)
            sources, window = track_sources(item, plan.parent, cache)
            if not (parts or images or "context" in item):
                raise ValueError("Supply tracks, images or reading material")
            bindings[key] = sources
            asked = questions(item, forms, parts, window)
            entry = dict(
                id=key,
                type="set",
                title=key,
                artist=title,
                license="Not specified",
                role="",
                notes=strings(item.get("notes", [])),
                parts=parts,
                gains="Shared",
                said=[{"text": line} for line in strings(item.get("previous", []))],
                questions=asked,
                images=images,
                bounds=window,
                starts_s=window["start"] / window["rate"] if window else 0,
            )
            meta["items"].append(entry | details | settings)
            if out:
                media[key] = render(out, key, parts, sources, window)
        except (ValueError, KeyError, TypeError, RuntimeError, OSError) as error:
            raise ValueError(f"{key}: {error}") from error
    meta["opens"] = meta["items"][0]["id"]
    if out:
        for source, (_, sha) in cache.items():
            if digest(source) != sha:
                raise ValueError(f"Source changed during preparation: {source}")
        manifest = write_manifest(out, media)
        write(out / "sources.json", bindings)
        write(out / "plan.json", data)
        write(out / "meta.json", meta)
        write(
            out / "round.json",
            {
                path.name: digest(path)
                for path in (
                    manifest,
                    out / "sources.json",
                    out / "plan.json",
                    out / "meta.json",
                )
            },
        )
    return meta


def build(plan: Path, folder: Path, *, full: bool = False) -> dict:
    if folder.exists():
        raise FileExistsError(f"Choose a new folder to keep answers separate: {folder}")
    folder.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=folder.parent) as scratch:
        out = Path(scratch) / "round"
        (out / "clips").mkdir(parents=True)
        meta = prepare(plan, out, full=full)
        out.rename(folder)
    return meta


def verify(folder: Path) -> dict:
    hashes = read(folder / "round.json")
    for path in (
        folder / "clips/manifest.json",
        folder / "sources.json",
        folder / "plan.json",
        folder / "meta.json",
    ):
        if digest(path) != hashes[path.name]:
            raise ValueError(f"Round changed: {path}. Build a new round.")
    meta = read(folder / "meta.json")
    media = read(folder / "clips/manifest.json")["items"]
    for item in meta["items"]:
        for file in [*media[item["id"]]["tracks"], *item["images"]]:
            if digest(folder / file["src"]) != file["sha256"]:
                raise ValueError(f"Media changed: {file['src']}")
    return meta
