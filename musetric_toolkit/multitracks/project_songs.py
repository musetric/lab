from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from musetric_toolkit.multitracks.project_tables import (
    LEARNING,
    NEITHER,
    NOISE,
    NOT_READ,
    PAGES,
    SEPARATION,
    SINGING,
    TESTING,
    UNDECIDED,
    Audio,
    Dataset,
)
from musetric_toolkit.stem_sources.fetch.authors import entries, plain

if TYPE_CHECKING:
    from collections.abc import Iterable

BAND, EFFECT, LEADS = ("instrumental", "fx", ("dry_lead", "voices"))
FLAGS = {
    "review_only": "only for review",
    "is_alternate": "another version of a track of this recording",
    "incomplete": "the published file is incomplete",
}
OMITTED = ("omit_track", "defer_vocal", "defer_example", "alternate_recording")
RESERVED = ("reserve_singer", "reserve_recording")
DECISIONS = {
    "training": (
        *OMITTED,
        "retain_processing",
        "remove_dry_assumption",
        "confirm_dry",
        "skip_interval",
        "reassign_interval",
        "alternate_accompaniment",
    ),
    "evaluation": RESERVED,
    "clean_voice": ("keep_rest",),
}
MOVES = {
    "double or harmony": "double_harmony",
    "backing": "backing",
    "accompaniment": BAND,
}
UNREAD = {**dict.fromkeys(PAGES), NOT_READ: "Nobody has read their pages yet."}
SINGER_INSIDE, NOT_CLEAN = ("lead_vocal_in_accompaniment", "exclude_clean_reference")


@dataclass
class Songs:
    songs: list[dict] = field(default_factory=list)
    guests: list[dict] = field(default_factory=list)
    left_out: list[dict] = field(default_factory=list)


def clock(seconds: float) -> str:
    return f"{int(seconds // 60)}:{seconds % 60:05.2f}"


def once(names: Iterable[str]) -> list[str]:
    return list(dict.fromkeys(names))


def side_of(data: Dataset, key: str) -> tuple[str, str]:
    if row := data.usage.get((SEPARATION, key)):
        return row["side"], row["reason"]
    for other in data.of_recording(data.tracks[key]["recording"]):
        row = data.usage.get((SEPARATION, other))
        if row and row["side"] == TESTING:
            return (
                TESTING,
                f"another part of this recording only tests: {row['reason']}",
            )
    row = data.usage[NOISE, key]
    if row["side"] == UNDECIDED:
        return UNDECIDED, row["reason"]
    return LEARNING, ""


def decided(data: Dataset, purpose: str) -> list[dict]:
    rows = [row for row in data.decisions if row["applies_to"] == purpose]
    if strange := sorted({row["decision"] for row in rows} - set(DECISIONS[purpose])):
        raise ValueError(
            f"Nothing says what these decisions about {purpose} do to a list: "
            f"{', '.join(strange)}"
        )
    return rows


def about(data: Dataset, purpose: str, key: str) -> list[dict]:
    recording = data.tracks[key]["recording"]
    return [
        row
        for row in decided(data, purpose)
        if row["track"] == key or (not row["track"] and row["recording"] == recording)
    ]


def why_not(data: Dataset, key: str) -> str:
    side, reason = side_of(data, key)
    if side == LEARNING and about(data, "evaluation", key):
        raise ValueError(f"{key} is reserved, and usage.jsonl lets it teach")
    why = "; ".join(
        once(
            [
                *([] if side == LEARNING else [f"{side}: {reason}"]),
                *(why for flag, why in FLAGS.items() if data.flag(key, flag)),
                *(
                    row["reason"]
                    for row in about(data, "training", key)
                    if row["decision"] in OMITTED
                ),
                *(
                    row["summary"]
                    for row in data.events
                    if row["track"] == key
                    and SINGER_INSIDE in row["labels"]
                    and NOT_CLEAN in row["restrictions"]
                ),
            ]
        )
    )
    unread = [row["name"] for row in data.authors_of(key) if row["state"] == NOT_READ]
    if unread and not why:
        raise ValueError(
            f"usage.jsonl lets {key} teach, and nobody has read the pages of "
            f"{', '.join(unread)}"
        )
    return why


def moved_to(row: dict) -> str:
    named = [
        stem
        for words, stem in MOVES.items()
        if row["action"].startswith(f"Move this passage to {words} ")
    ]
    if len(named) != 1:
        raise ValueError(f"Nothing says where this passage goes: {row['action']}")
    return named[0]


def treated(data: Dataset, keys: dict[str, str]) -> dict:
    rows = [
        (stem, row)
        for stem, key in keys.items()
        for row in about(data, "training", key)
    ]
    said = {row["decision"] for _, row in rows}
    if {"confirm_dry", "remove_dry_assumption"} <= said:
        raise ValueError(f"{next(iter(keys.values()))}: said to be dry and not dry")
    skipped = once(
        (row["start_s"], row["end_s"])
        for _, row in rows
        if row["decision"] == "skip_interval"
    )
    away: dict[str, dict[str, list]] = {}
    for stem, row in rows:
        if row["decision"] == "reassign_interval":
            places = away.setdefault(stem, {}).setdefault(moved_to(row), [])
            places.append([row["start_s"], row["end_s"]])
    return {
        **({"wet": True} if "retain_processing" in said else {}),
        **({"dry": True} if "confirm_dry" in said else {}),
        **(
            {"skip": [[clock(start), clock(end)] for start, end in sorted(skipped)]}
            if skipped
            else {}
        ),
        **({"away": away} if away else {}),
    }


def heard(data: Dataset, sung: list[str], played: list[str]) -> dict[str, list[str]]:
    return {
        "voices": once(name for key in sung for name in data.performers(key)),
        "band": once(name for key in played for name in data.performers(key)),
    }


def learning_songs(data: Dataset, audio: Audio) -> Songs:
    made = Songs()
    for recording in once(track["recording"] for track in data.tracks.values()):
        found = {key: why_not(data, key) for key in data.of_recording(recording)}
        kept = {data.stems[key]: key for key, why in found.items() if not why}
        singing = {stem: key for stem, key in kept.items() if stem in SINGING}
        band = kept.get(BAND)
        if singing and not set(singing) & set(LEADS):
            found |= dict.fromkeys(singing.values(), "its lead is left out")
            singing = {}
        if singing:
            if "voices" in singing and len(singing) > 1:
                raise ValueError(f"{recording}: a mix of voices beside single voices")
            stems = {**singing, **({BAND: band} if band else {})}
            effects = [
                key for stem, key in kept.items() if stem.partition("-")[0] == EFFECT
            ]
            who = heard(data, list(singing.values()), [band] if band else [])
            made.songs.append(
                {
                    "song": recording,
                    "singer": who["voices"][0],
                    "heard": who,
                    **({"gain_db": gain} if (gain := data.gains[recording]) else {}),
                    "stems": {stem: audio.track(key) for stem, key in stems.items()},
                    **(
                        {"rooms": [audio.track(key) for key in effects]}
                        if effects
                        else {}
                    ),
                    **treated(data, singing),
                }
            )
        elif band:
            made.guests.append(
                {
                    "name": recording,
                    **audio.track(band),
                    "heard": heard(data, [], [band]),
                }
            )
        if not singing:
            found |= {
                key: "its voice is left out"
                for stem, key in kept.items()
                if stem.partition("-")[0] == EFFECT
            }
        made.left_out += [
            {"track": key, "song": recording, "stem": data.stems[key], "why": why}
            for key, why in found.items()
            if why
        ]
    if not made.songs:
        raise ValueError("No recording may teach")
    return made


def reserved(data: Dataset) -> dict[str, list[str]]:
    found: dict[str, list[str]] = {}
    for key, track in data.tracks.items():
        if side_of(data, key)[0] == TESTING:
            found.setdefault(track["recording"], []).append(key)
    return found


def people_on_both_sides(data: Dataset, songs: list[dict]) -> dict[str, dict]:
    teach: dict[str, set[str]] = defaultdict(set)
    tests: dict[str, set[str]] = defaultdict(set)
    for song in songs:
        for name in (*song["heard"]["voices"], *song["heard"]["band"]):
            teach[name].add(song["song"])
    for recording, keys in reserved(data).items():
        for key in keys:
            for name in data.performers(key):
                tests[name].add(recording)
    return {
        name: {"teaches in": sorted(teach[name]), "is tested in": sorted(tests[name])}
        for name in sorted(teach.keys() & tests.keys())
    }


def check_songs(data: Dataset, audio: Audio) -> list[dict]:
    rows = []
    for recording, keys in reserved(data).items():
        kept = {
            data.stems[key]: key
            for key in keys
            if not (data.flag(key, "is_alternate") or data.flag(key, "incomplete"))
        }
        if "dry_lead" in kept:
            kept.pop("voices", None)
        singing = [key for stem, key in kept.items() if stem in SINGING]
        if not singing:
            continue
        asked = [
            *([BAND] if BAND in kept else []),
            *(["voices"] if "voices" in kept or len(singing) > 1 else []),
            *(["lead+fx" if EFFECT in kept else "lead"] if "dry_lead" in kept else []),
            *(["harmony"] if "double_harmony" in kept else []),
            *(["backing"] if "backing" in kept else []),
        ]
        tracks = {
            "dry_lead" if stem == "voices" else stem: audio.track(key)
            for stem, key in kept.items()
        }
        rows.append(
            {
                "song": recording,
                "singer": data.performers(singing[0])[0],
                "truth": "recorded",
                "tracks": {stem: [told["file"]] for stem, told in tracks.items()},
                "asked": asked,
                "why": side_of(data, singing[0])[1],
                "sha256": {told["file"]: told["sha256"] for told in tracks.values()},
            }
        )
    return rows


def second_guard(data: Dataset) -> list[dict]:
    held = reserved(data)
    tracks = [
        {
            "song": recording,
            "track": data.stems[key],
            "sha256": data.tracks[key]["sha256"],
            "why": side_of(data, key)[1],
        }
        for recording, keys in held.items()
        for key in keys
    ]
    pinned = {row["sha256"] for row in tracks}
    sources = [
        {
            "song": row["recording_ids"][0],
            "source": key,
            "sha256": row["sha256"],
            "why": "a source of a recording that only tests",
        }
        for key, row in data.files.items()
        if key not in data.tracks
        and row["recording_ids"]
        and set(row["recording_ids"]) <= held.keys()
        and row["sha256"] not in pinned
    ]
    return tracks + sources


def outlook(data: Dataset) -> dict:
    singers = {
        row["recording"]
        for row in decided(data, "evaluation")
        if row["decision"] == "reserve_singer"
    }
    recordings = []
    for recording, keys in reserved(data).items():
        singing = [key for key in keys if data.stems[key] in SINGING]
        row = {
            "song": recording,
            "only": TESTING,
            "why": side_of(data, keys[0])[1],
        }
        recordings.append(row)
        if recording in singers:
            recordings += [
                {**row, "singer": name}
                for name in once(
                    [*data.performers(singing[0]), data.files[singing[0]]["artist"]]
                )
            ]
    if missing := singers - reserved(data).keys():
        raise ValueError(f"Reserved, but not on the testing side: {sorted(missing)}")
    return {
        "rows": {},
        "out": {},
        "never_kept": [],
        "waits": {},
        "recordings": recordings,
    }


def authors(data: Dataset) -> list[dict]:
    made = [
        {
            "author": row["name"],
            **({"also": row["also"]} if row["also"] else {}),
            "state": PAGES[row["state"]],
            **({"read_on": row["read_on"]} if row["read_on"] else {}),
            "pages": row["pages"],
            **({"note": note} if (note := row["note"] or UNREAD[row["state"]]) else {}),
        }
        for row in data.authors
    ]
    known = entries(made)
    others: dict[str, list[dict]] = {}
    for key in data.tracks:
        for name in data.performers(key):
            if plain(name) not in known:
                others.setdefault(name, []).extend(data.authors_of(key))
    for name, credited in others.items():
        if not credited:
            raise ValueError(f"author_pages.jsonl does not say who stands for {name}")
        strictest = min((row["state"] for row in credited), key=list(PAGES).index)
        made.append(
            {
                "author": name,
                "state": PAGES[strictest],
                "pages": once(page for row in credited for page in row["pages"]),
                "note": "Judged by the authors of the tracks: "
                + ", ".join(once(row["name"] for row in credited)),
            }
        )
    return sorted(made, key=lambda row: plain(row["author"]))


def sides_of_people(data: Dataset) -> dict[str, str]:
    of: dict[str, dict[str, list[str]]] = {}
    for key, track in data.tracks.items():
        side = data.usage[NOISE, key]["side"]
        if side in (LEARNING, TESTING):
            for name in data.performers(key):
                place = f"{track['recording']} {data.stems[key]}"
                of.setdefault(name, {}).setdefault(side, []).append(place)
    if both := [
        f"{name} teaches in {', '.join(sides[LEARNING])} "
        f"and tests in {', '.join(sides[TESTING])}"
        for name, sides in sorted(of.items())
        if len(sides) > 1
    ]:
        raise ValueError(
            "metadata/usage.jsonl puts one person on both sides of the noise "
            f"network, so its test would hear a voice it knows: {'; '.join(both)}"
        )
    return {name: next(iter(sides)) for name, sides in sorted(of.items())}


def looked_at_twice(data: Dataset, key: str) -> str:
    checks = (data.processing[key].get("manual_review") or {}).get("technical_checks")
    return next(
        (
            check["recipe_sha256"]
            for check in checks or ()
            if check["technical_status"] == "both_checks_passed"
            and check["layer"] == "clean"
            and check["binding"] == "cleaned_sha256"
        ),
        "",
    )


def noise_sides(data: Dataset, songs: list[dict]) -> dict:
    listed = {song["song"] for song in songs}
    sides, out, alone = (sides_of_people(data), {}, {})
    for key, track in data.tracks.items():
        row = data.usage[NOISE, key]
        if row["side"] not in (LEARNING, TESTING):
            out[f"{track['recording']} {data.stems[key]}"] = (
                f"{row['side']}: {row['reason']}"
            )
    for recording in once(track["recording"] for track in data.tracks.values()):
        names = once(
            name
            for key in data.of_recording(recording)
            for name in data.performers(key)
        )
        if recording not in listed and len(names) == 1:
            alone[recording] = names[0]
    return {
        "the same person": {},
        "made by": alone,
        "left out": [],
        "headphones not known, and yet clean sound in the noise lesson alone": {
            f"{track['recording']} {data.stems[key]}": (
                "the accompaniment was made after the singing or the pitch was "
                "corrected, so no question about the headphones can be asked"
            )
            for key, track in data.tracks.items()
            if (data.processing[key].get("leakage") or {}).get("group")
            == "cannot be asked"
            and data.usage[NOISE, key]["side"] in (LEARNING, TESTING)
            and looked_at_twice(data, key)
        },
        "fills at most this share of the examples with a voice": {},
        "recordings that stay out": out,
        "headphones under the singing": {},
        "at the rounding of its file": {},
        "clean in the passage he heard, not as a whole": {},
        "instruments whose hum may be meant": {
            row["recording"]: row["reason"]
            for row in data.decisions
            if row["decision"] == "exclude_hum_reference"
        },
        "listened to, never learned from or tested with": sorted(
            recording
            for recording in once(track["recording"] for track in data.tracks.values())
            if {data.usage[NOISE, key]["side"] for key in data.of_recording(recording)}
            == {NEITHER}
        ),
        "sides": sides,
    }
