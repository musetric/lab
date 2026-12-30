import json
import re
from collections import Counter
from pathlib import Path

from musetric_data.manifest import MANIFEST, Entry, read_manifest

ROLES = {"lead", "double_harmony", "backing", "instrumental", "fx", "voices"}
STREAMINFO_LENGTH = 34
FLAC_HEADER_LENGTH = 8 + STREAMINFO_LENGTH
FLAC_SAMPLE_BITS = 36
FLAC_RATE_SHIFT = 44
TABLES = ("sources", "recordings", "tracks", "annotations")
IDENTIFIER = re.compile("[a-z0-9][a-z0-9_-]*")
FIELDS = {
    "sources": {"id", "url", "license", "title", "credit"},
    "recordings": {"id", "title", "sample_rate", "samples"},
    "tracks": {"id", "recording", "sources", "role", "path", "sha256"},
    "annotations": {
        "id",
        "track",
        "sha256",
        "kind",
        "label",
        "method",
        "scope",
        "start_sample",
        "end_sample",
    },
}


def table(root: Path, name: str) -> dict[str, dict]:
    rows = {}
    with (root / "metadata" / f"{name}.jsonl").open(encoding="utf-8") as lines:
        for number, line in enumerate(lines, 1):
            row = json.loads(line)
            if not isinstance(row, dict) or row.keys() != FIELDS[name]:
                raise ValueError(f"{name}:{number}: unexpected or missing fields")
            key = row["id"]
            if not isinstance(key, str) or not IDENTIFIER.fullmatch(key) or key in rows:
                raise ValueError(f"{name}:{number}: invalid or duplicate ID")
            rows[key] = row
    if not rows and name != "annotations":
        raise ValueError(f"Empty {name} table")
    return rows


def check_recordings(recordings: dict, sources: dict) -> None:
    for source in sources.values():
        if not all(isinstance(v, str) and v.strip() for v in source.values()):
            raise ValueError(f"Missing source information for {source['id']}")
    for key, row in recordings.items():
        if not isinstance(row["title"], str) or not row["title"].strip():
            raise ValueError(f"Missing title for {key}")
        for field in ("sample_rate", "samples"):
            if type(row[field]) is not int or row[field] < 1:
                raise ValueError(f"Invalid {field} for {key}")


def track_path(row: dict, recordings: dict, sources: dict) -> str:
    key, role, recording = row["id"], row["role"], row["recording"]
    if not isinstance(role, str) or role not in ROLES:
        raise ValueError(f"Unsupported audio role for {key}")
    if not isinstance(recording, str) or recording not in recordings:
        raise ValueError(f"Unknown recording for {key}")
    parents = row["sources"]
    if (
        not isinstance(parents, list)
        or not parents
        or any(
            not isinstance(source, str) or source not in sources for source in parents
        )
    ):
        raise ValueError(f"Unknown or missing sources for {key}")
    path = f"audio/{role}/{recording}/{key}.flac"
    if row["path"] != path:
        raise ValueError(f"Expected {path} for {key}")
    return path


def check_annotation(row: dict, tracks: dict, recordings: dict) -> None:
    key, target = row["id"], row["track"]
    if not isinstance(target, str) or target not in tracks:
        raise ValueError(f"Unknown track for {key}")
    track = tracks[target]
    if row["sha256"] != track["sha256"]:
        raise ValueError(f"Annotation {key} refers to different audio")
    for field in ("kind", "label", "method"):
        if not isinstance(row[field], str) or not IDENTIFIER.fullmatch(row[field]):
            raise ValueError(f"Invalid {field} for {key}")
    start, end = row["start_sample"], row["end_sample"]
    length = recordings[track["recording"]]["samples"]
    if row["scope"] == "track" and start is None and end is None:
        return
    if (
        row["scope"] != "interval"
        or type(start) is not int
        or type(end) is not int
        or not 0 <= start < end <= length
    ):
        raise ValueError(f"Invalid annotation boundaries for {key}")


def check_audio(path: Path, recording: dict) -> None:
    with path.open("rb") as stream:
        header = stream.read(FLAC_HEADER_LENGTH)
    if (
        len(header) != FLAC_HEADER_LENGTH
        or header[:4] != b"fLaC"
        or header[4] & 0x7F
        or int.from_bytes(header[5:8], "big") != STREAMINFO_LENGTH
        or path.stat().st_size <= FLAC_HEADER_LENGTH
    ):
        raise ValueError(f"Expected FLAC with STREAMINFO: {path}")
    info = int.from_bytes(header[18:26], "big")
    sample_rate = info >> FLAC_RATE_SHIFT
    samples = info & ((1 << FLAC_SAMPLE_BITS) - 1)
    if sample_rate != recording["sample_rate"] or samples != recording["samples"]:
        raise ValueError(f"Time base does not match recording for {path}")


def check_payload(root: Path, expected: set[str]) -> None:
    actual = set()
    for path in root.rglob("*"):
        if path.is_symlink() or getattr(path.lstat(), "st_reparse_tag", 0):
            raise ValueError(f"Linked path in export folder: {path}")
        if path.is_file():
            actual.add(path.relative_to(root).as_posix())
        elif not path.is_dir():
            raise ValueError(f"Unexpected file type: {path}")
    if actual != expected:
        raise ValueError(
            f"Unexpected or missing files: {sorted(actual ^ expected)[:5]}"
        )


def read_catalog(root: Path, entries: dict[str, Entry]) -> tuple[dict, dict, dict]:
    expected = {f"metadata/{name}.jsonl" for name in TABLES}
    if not expected.issubset(entries):
        raise ValueError("Manifest is missing one or more catalog tables")
    for name in sorted(expected):
        if entries[name].inspect(root, verify=True) != "verified":
            raise ValueError(f"File verification failed for {name}")
    sources, recordings, tracks, annotations = (table(root, name) for name in TABLES)
    check_recordings(recordings, sources)
    for track in tracks.values():
        path = track_path(track, recordings, sources)
        if path not in entries or entries[path].digest != track["sha256"]:
            raise ValueError(f"Missing or inconsistent checksum for {path}")
        expected.add(path)
    if expected != entries.keys():
        raise ValueError("Manifest must contain only catalog tables and declared audio")
    for row in annotations.values():
        check_annotation(row, tracks, recordings)
    return recordings, tracks, annotations


def select_tracks(
    folder: Path, roles: set[str], recording_ids: set[str], *, require_all: bool
) -> dict:
    root = folder.resolve(strict=True)
    entries = {entry.name: entry for entry in read_manifest(root)}
    recordings, tracks, _ = read_catalog(root, entries)
    if unknown := recording_ids - recordings.keys():
        raise ValueError(f"Unknown recordings: {sorted(unknown)}")
    grouped: dict[str, list[dict]] = {}
    for track in tracks.values():
        key = track["recording"]
        if recording_ids and key not in recording_ids:
            continue
        if not roles or track["role"] in roles:
            grouped.setdefault(key, []).append(track)
    selected = []
    for key, rows in grouped.items():
        if require_all and not roles.issubset({row["role"] for row in rows}):
            continue
        selected.append({**recordings[key], "tracks": rows})
    return {"recordings": selected}


def noise_marks(folder: Path) -> dict:
    root = folder.resolve(strict=True)
    entries = {entry.name: entry for entry in read_manifest(root)}
    recordings, tracks, annotations = read_catalog(root, entries)
    marks = []
    for row in annotations.values():
        if row["kind"] != "noise":
            continue
        track = tracks[row["track"]]
        recording = recordings[track["recording"]]
        marks.append(
            {
                **row,
                "recording": recording["id"],
                "sample_rate": recording["sample_rate"],
                "role": track["role"],
                "path": track["path"],
            }
        )
    return {"marks": marks}


def check_multitracks(folder: Path) -> dict:
    root = folder.resolve(strict=True)
    entries = {entry.name: entry for entry in read_manifest(root)}
    check_payload(root, set(entries) | {MANIFEST})
    recordings, tracks, annotations = read_catalog(root, entries)
    for track in tracks.values():
        path = track["path"]
        check_audio(root / path, recordings[track["recording"]])
        if entries[path].inspect(root, verify=True) != "verified":
            raise ValueError(f"File verification failed for {path}")
    return {
        "recordings": len(recordings),
        "tracks": len(tracks),
        "roles": Counter(t["role"] for t in tracks.values()),
        "annotations": Counter(a["kind"] for a in annotations.values()),
    }
