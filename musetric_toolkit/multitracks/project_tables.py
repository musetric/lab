from __future__ import annotations

import json
import shutil
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

from musetric_toolkit.denoise_audio.audio_io import digest
from musetric_toolkit.stem_sources.fetch.authors import OPEN, SHUT, UNKNOWN

TABLES: dict[str, tuple[str, tuple[str, ...]]] = {
    "tracks": (
        "aligned/metadata/tracks.jsonl",
        ("id", "recording", "role", "path", "sha256"),
    ),
    "files": (
        "metadata/files.jsonl",
        ("id", "recording_ids", "kind", "path", "sha256", "artist"),
    ),
    "usage": (
        "metadata/usage.jsonl",
        ("experiment", "track", "side", "basis", "reason", "contributors"),
    ),
    "decisions": (
        "metadata/decisions.jsonl",
        ("recording", "track", "applies_to", "decision", "action", "reason"),
    ),
    "events": (
        "metadata/events.jsonl",
        ("track", "target", "labels", "evidence_types", "restrictions", "summary"),
    ),
    "noise_intervals": (
        "metadata/noise_intervals.jsonl",
        ("recording", "track", "file_id", "sha256", "kind", "start_s", "end_s"),
    ),
    "processing": ("metadata/processing.jsonl", ("id", "recording", "role")),
    "repeats": (
        "metadata/repeats.jsonl",
        ("id", "recording", "role", "sha256", "shift_allowed", "reason", "places"),
    ),
    "computed_stems": (
        "metadata/computed_stems.jsonl",
        ("id", "sha256", "operations", "unexplained_db", "summary"),
    ),
    "author_pages": (
        "metadata/author_pages.jsonl",
        ("id", "name", "also", "state", "read_on", "pages", "note", "tracks"),
    ),
    "music": ("metadata/music.jsonl", ("id", "gain_db")),
    "rooms": ("metadata/rooms.jsonl", ("id", "sha256", "room_db", "under_db")),
}
OUTSIDE = {
    "outside_steady_noises": (
        "metadata/outside_steady_noises.jsonl",
        (
            *("id", "experiment", "side"),
            *("noise", "kind", "sound", "author", "start_s", "end_s"),
            *("top_hz", "holes", "license", "license_url", "source_page", "page"),
            *("sample_rate", "channels"),
            *("archive", "file", "sha256", "take_channels", "samples_sha256"),
        ),
    ),
    "outside_noises": (
        "metadata/outside_noises.jsonl",
        (
            *("id", "experiment", "side"),
            *("sort", "kind", "sound", "recorder", "start_s", "end_s"),
            *("page", "author", "license", "license_url", "archive", "file", "sha256"),
            *("sample_rate", "channels"),
        ),
    ),
    "outside_rooms": (
        "metadata/outside_rooms.jsonl",
        (
            *("id", "experiment", "side"),
            *("room", "set", "position", "reverb_s", "page", "author"),
            *("license", "license_url", "archive", "inner_archive", "files"),
            *("measurement", "variable", "capsules", "sample_rate", "remove_mean"),
            *("start_sample", "end_sample", "peak", "fade_out_samples"),
            *("echo_from_s", "echo_to_s", "samples_sha256"),
        ),
    ),
}
SOMEWHERE = {
    "files": ("is_alternate", "review_only", "incomplete"),
    "events": ("recipe_rules",),
    "noise_intervals": ("usage", "gain_db", "reason", "training_exclusion"),
    "processing": ("leakage", "manual_review", "joint_assessment", "noise_replays"),
}
STEMS = {
    "lead": "dry_lead",
    "double_harmony": "double_harmony",
    "backing": "backing",
    "voices": "voices",
    "instrumental": "instrumental",
    "fx": "fx",
}
SINGING = ("dry_lead", "double_harmony", "backing", "voices")
LEARNING, TESTING, NEITHER, UNDECIDED = SIDES = (
    "learning",
    "testing",
    "neither",
    "undecided",
)
NOISE, SEPARATION = ("noise_network", "stem_separation")
NOT_READ = "not_read"
PAGES = {NOT_READ: SHUT[1], "no_page_found": UNKNOWN[0], "read": OPEN[1]}


def table(root: Path, name: str) -> list[dict]:
    place, needed = (TABLES | OUTSIDE)[name]
    path = root / place
    if not path.is_file():
        raise ValueError(f"The dataset has no table {place}")
    with path.open(encoding="utf-8") as lines:
        rows = [json.loads(line) for line in lines if line.strip()]
    if not rows:
        raise ValueError(f"{place} is empty")
    for number, row in enumerate(rows, 1):
        if missing := [key for key in needed if key not in row]:
            raise ValueError(f"{place}, row {number}: no field {', '.join(missing)}")
    if missing := [
        key for key in SOMEWHERE.get(name, ()) if not any(key in row for row in rows)
    ]:
        raise ValueError(f"{place}: no row has the field {', '.join(missing)}")
    return rows


@dataclass(frozen=True)
class Dataset:
    root: Path

    @cached_property
    def tracks(self) -> dict[str, dict]:
        rows = {row["id"]: row for row in table(self.root, "tracks")}
        if strange := sorted({row["role"] for row in rows.values()} - STEMS.keys()):
            raise ValueError(f"Unknown roles in tracks.jsonl: {', '.join(strange)}")
        if missing := sorted(rows.keys() - self.files.keys()):
            raise ValueError(f"files.jsonl has no row for {', '.join(missing)}")
        return rows

    @cached_property
    def files(self) -> dict[str, dict]:
        return {row["id"]: row for row in table(self.root, "files")}

    @cached_property
    def usage(self) -> dict[tuple[str, str], dict]:
        rows = table(self.root, "usage")
        known = {(row["experiment"], row["track"]): row for row in rows}
        if len(known) < len(rows):
            raise ValueError("usage.jsonl names a track twice for one experiment")
        if strange := sorted({row["side"] for row in rows} - set(SIDES)):
            raise ValueError(f"Unknown sides in usage.jsonl: {', '.join(strange)}")
        if missing := [key for key in self.tracks if (NOISE, key) not in known]:
            raise ValueError(f"usage.jsonl gives no side to {', '.join(missing)}")
        return known

    @cached_property
    def decisions(self) -> list[dict]:
        return table(self.root, "decisions")

    @cached_property
    def events(self) -> list[dict]:
        return table(self.root, "events")

    @cached_property
    def noise_intervals(self) -> list[dict]:
        return table(self.root, "noise_intervals")

    @cached_property
    def repeats(self) -> list[dict]:
        return table(self.root, "repeats")

    @cached_property
    def processing(self) -> dict[str, dict]:
        return {row["id"]: row for row in table(self.root, "processing")}

    def about_tracks(self, name: str) -> dict[str, dict]:
        rows = {row["id"]: row for row in table(self.root, name)}
        if strange := [
            key
            for key, row in rows.items()
            if self.tracks.get(key, {}).get("sha256") != row["sha256"]
        ]:
            raise ValueError(
                f"{name}.jsonl is about another file than {', '.join(strange)}"
            )
        return rows

    @cached_property
    def computed(self) -> dict[str, dict]:
        return self.about_tracks("computed_stems")

    @cached_property
    def rooms(self) -> dict[str, dict]:
        return self.about_tracks("rooms")

    @cached_property
    def gains(self) -> dict[str, float | None]:
        known = {row["id"]: row["gain_db"] for row in table(self.root, "music")}
        recordings = {track["recording"] for track in self.tracks.values()}
        if missing := sorted(recordings - known.keys()):
            raise ValueError(f"music.jsonl has no row for {', '.join(missing)}")
        return known

    @cached_property
    def authors(self) -> list[dict]:
        rows = table(self.root, "author_pages")
        if strange := sorted({row["state"] for row in rows} - set(PAGES)):
            raise ValueError(
                f"Unknown states in author_pages.jsonl: {', '.join(strange)}"
            )
        return rows

    def authors_of(self, key: str) -> list[dict]:
        return [row for row in self.authors if key in row["tracks"]]

    @cached_property
    def stems(self) -> dict[str, str]:
        names, taken = ({}, set())
        for key in sorted(
            self.tracks, key=lambda key: (bool(self.flag(key, "is_alternate")), key)
        ):
            track = self.tracks[key]
            stem = STEMS[track["role"]]
            if (track["recording"], stem) in taken:
                stem = f"{stem}-{key}"
            taken.add((track["recording"], stem))
            names[key] = stem
        return names

    def flag(self, key: str, name: str) -> bool:
        return self.files[key].get(name) is True

    def voice(self, key: str) -> str:
        return f"{self.tracks[key]['recording']}.{self.stems[key]}"

    def of_recording(self, recording: str) -> list[str]:
        return [
            key for key, track in self.tracks.items() if track["recording"] == recording
        ]

    def performers(self, key: str) -> list[str]:
        if named := self.usage[NOISE, key]["contributors"]:
            return named
        artist = self.files[key]["artist"]
        if not artist:
            raise ValueError(f"{key}: neither its performers nor its artist is named")
        return [f"unnamed performers credited to {artist}"]


@dataclass
class Audio:
    data: Dataset
    folder: Path
    wanted: dict[str, tuple[Path, str]] = field(default_factory=dict)

    def track(self, key: str) -> dict[str, str]:
        track = self.data.tracks[key]
        name = f"stems/{track['recording']}/{self.data.stems[key]}.flac"
        return self.pinned(
            name, self.data.root / "aligned" / track["path"], track["sha256"]
        )

    def source(self, key: str) -> dict[str, str]:
        row = self.data.files[key]
        path = Path(row["path"])
        name = f"originals/{row['recording_ids'][0]}/{key}{path.suffix}"
        return self.pinned(name, self.data.root / path, row["sha256"])

    def pinned(self, name: str, source: Path, sha256: str) -> dict[str, str]:
        self.wanted[name] = (source, sha256)
        return {"file": name, "sha256": sha256}

    def missing(self) -> list[str]:
        return [
            source.relative_to(self.data.root).as_posix()
            for source, _ in self.wanted.values()
            if not source.is_file()
        ]

    def lay(self, *, link: bool) -> None:
        for name, (source, sha256) in self.wanted.items():
            path = source.resolve(strict=True)
            if digest(path) != sha256:
                raise ValueError(f"{source} is not the file that the dataset names")
            target = self.folder / name
            target.parent.mkdir(parents=True, exist_ok=True)
            if link:
                target.hardlink_to(path)
            else:
                shutil.copyfile(path, target)
