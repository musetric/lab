from __future__ import annotations

import math
from typing import Any

from musetric_toolkit.stem_review.listening.build_manifest import ITEM_ID_PATTERN

MAX_RATING_SPAN = 10
MAX_LINES = 12
KINDS = ("choice", "multi", "rating", "number", "text", "events")
RESERVED = {
    "con",
    "prn",
    "aux",
    "nul",
    "prototype",
    "constructor",
    "spectrograms",
    "images",
} | {f"{prefix}{i}" for i in range(1, 10) for prefix in ("com", "lpt")}


def only(obj: dict, keys: str) -> None:
    if not isinstance(obj, dict):
        raise ValueError("Expected an object")
    if unknown := obj.keys() - set(keys.split()):
        raise ValueError(f"Unknown properties: {sorted(unknown)}")


def text(value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Expected nonempty text, got {value!r}")
    return value


def identifier(value: str, seen: set[str]) -> str:
    key = text(value).lower()
    if not ITEM_ID_PATTERN.fullmatch(value) or key in RESERVED or key in seen:
        raise ValueError(f"Invalid or repeated ID: {value}")
    seen.add(key)
    return value


def strings(values: list) -> list[str]:
    if not isinstance(values, list):
        raise ValueError("Expected a list of strings")
    return [text(s) for s in values]


def number(value: Any) -> float:
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"Expected a finite number, got {value!r}")
    return value


def frame(value: Any) -> int:
    if type(value) is not int or not 0 <= value < 2**53:
        raise ValueError(f"Invalid frame: {value!r}")
    return value


def check_field(field: dict) -> None:
    kind = field["kind"]
    if kind not in KINDS:
        raise ValueError(f"Unknown field kind: {kind}")
    extra = {
        "choice": "options",
        "multi": "options",
        "events": "options",
        "rating": "min max",
        "number": "min max",
        "text": "lines placeholder",
    }
    only(field, "id kind label tab optional comment help at track " + extra[kind])
    text(field["label"])
    for key in ("tab", "help", "track", "placeholder"):
        if key in field:
            text(field[key])
    for name in ("optional", "comment"):
        if type(field.get(name, False)) is not bool:
            raise ValueError(f"{name} must be a boolean")
    check_values(field, kind)


def check_values(field: dict, kind: str) -> None:
    if kind in ("choice", "multi", "events"):
        options = strings(field["options"])
        if (
            not options
            or len(set(options)) != len(options)
            or any(x != x.strip() or (kind == "multi" and " + " in x) for x in options)
        ):
            raise ValueError(f"Bad options for {field['id']}")
    if kind in ("number", "rating"):
        low, high = number(field["min"]), number(field["max"])
        if high <= low or (
            kind == "rating"
            and (
                type(low) is not int
                or type(high) is not int
                or high - low > MAX_RATING_SPAN
            )
        ):
            raise ValueError("Check bounds or use number for more than eleven ratings")
    if kind == "text" and not 1 <= frame(field.get("lines", 2)) <= MAX_LINES:
        raise ValueError("Use 1 to 12 rows of text")
    if not isinstance(field.get("at", []), list):
        raise ValueError("Jump times must be a list")


def references(
    field: dict, key: str, window: dict, tracks: dict
) -> tuple[list, str | None]:
    at = []
    if field.get("at") or field["kind"] == "events":
        if not window:
            raise ValueError("Events and jump times need audio")
        for t in field.get("at", []):
            pos = round(number(t) * window["rate"]) - window["start"]
            if not 0 <= pos <= window["end"] - window["start"]:
                raise ValueError(f"{key}: time {t} outside the window")
            at.append(pos / window["rate"])
    target = field.get("track")
    if target is not None and (not tracks or (target != "*" and target not in tracks)):
        raise ValueError(f"{key}: unknown track {target}")
    return at, target


def expand(item: dict, forms: dict) -> list[dict]:
    fields = []
    for key in strings(item.get("forms", [])):
        if key not in forms:
            raise ValueError(f"Unknown form: {key}")
        fields.extend(forms[key])
    if not isinstance(item.get("fields", []), list):
        raise ValueError("Expected fields to be a list")
    fields.extend(item.get("fields", []))
    return fields


def questions(item: dict, forms: dict, parts: list, window: dict) -> list[dict]:
    fields = expand(item, forms)
    tracks = {
        part["file"]: part["name"]
        for part in parts
        if part.get("layer") != "difference"
    }
    result = []
    ids = set()
    for field in fields:
        check_field(field)
        key = identifier(field["id"], ids)
        at, target = references(field, key, window, tracks)
        targets = [
            k
            for k in tracks
            if k != parts[0]["file"] or item.get("mode") != "difference"
        ]
        for track in (targets if target == "*" else [target]):
            title = field["label"]
            if track:
                title = tracks[track] + " / " + title
            pid = f"{item['id']}.{key}" + (f".{track}" if track else "")
            result.append(
                {
                    **field,
                    "id": pid,
                    "field": key,
                    "text": title,
                    "track": track,
                    "at": at,
                }
            )
    if not any(not q.get("optional") for q in result):
        raise ValueError("Every item needs at least one required field")
    if any("tab" in q for q in result):
        for q in result:
            q.setdefault("tab", "General")
    return result
