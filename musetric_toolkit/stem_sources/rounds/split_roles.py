# ruff: noqa: C901, PLR0913
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import shutil
import struct
import tempfile
from pathlib import Path

import numpy as np

from musetric_toolkit.stem_sources.output import emit
from musetric_toolkit.stem_sources.rounds import albumdb

rebuild = albumdb.rebuild
RATE = 44100
FRAME = RATE // 100
ACTIVE_BLOCK = 10
ACTIVE_WITHIN_DB = 24.0
SEARCH_SECONDS = 0.75
SEARCH_FRAMES = 15
LOUD_WITHIN_DB = 20.0
CROSSFADE = FRAME
LOUD_CROSSFADE = RATE // 20
LEAD_SILENT_BELOW_DB = 35.0
TRACK_SOUNDING_WITHIN_DB = 30.0
BRIDGED_DIP_FRAMES = 3
MIN_SILENCE_FRAMES = 25
MIN_TAIL_FRAMES = 25
STEM_GAIN_DB = -10.0
STEM_BITS = 24
FLAC_LEVEL = 8
STEMS = ("dry_lead", "double_harmony", "backing", "instrumental")
STEM_NAMES = {
    "dry_lead": "dry lead",
    "double_harmony": "double and harmony",
    "backing": "backing",
    "instrumental": "instrumental",
}
ROLES = {
    "lead (dry)": "dry_lead",
    "double or harmony of the lead": "double_harmony",
    "backing": "backing",
    "instrumental without voice": "instrumental",
}
SOURCES = {
    "page answer": (
        "The role the listener chose for the track on the "
        "listening page of round 2, as the answers file holds "
        "it."
    ),
    "note": (
        "The owner's note on the track on the same page: the "
        "passages it names, at the song times it gives."
    ),
    "chat decision": (
        "A role the listener decided in chat after the page; "
        "the answers file was changed to it through the "
        "listening server."
    ),
    "song note": (
        "The owner's note on the whole song on the page, "
        "applied where the label says."
    ),
    "check answer": (
        "The owner's answer or note on the check page of the "
        "split (split-meta.json), as its answers file holds it; "
        "check_answers says which revision."
    ),
    "split check": (
        "The owner's answers on the page of rounds/split-check, "
        "passage by passage (verdicts.md there)."
    ),
    "lead check": (
        "The owner's answers on the page of rounds/lead-check "
        "(verdicts.md there): who leads at a place, or how the "
        "stems are; he confirmed the role or corrected it."
    ),
}
LEAD_CHECK_RULE = (
    "The owner's answers on the page of rounds/lead-check, "
    'by their keys in its answers file. The table "The key" '
    "of its README names the files behind voice 1 and voice "
    "2."
)
PHRASES_RULE = (
    "Where a label has phrases, the listener answered "
    "passage by passage on the page of rounds/split-check, "
    "or named the lead of a place on that of "
    "rounds/lead-check: each is a role with the start of "
    "its first and the end of its last phrase, and the "
    "track is cut between them at its quietest 10 ms frame, "
    "over a crossfade of that frame, as he heard it there; "
    "50 ms if that frame is within 20 dB of the track's "
    "active level. With fades_in the passage before fades "
    "out and this one in over the span given, linearly and "
    "with equal gain: there a voice that leads for the "
    "silent main lead meets the main lead, which has "
    "preference (rounds/split-result/README.md)."
)
EFFECTS_CHECK_RULE = (
    "The owner's answers on the page of "
    "rounds/effects-check, by their keys in its answers "
    "file: whether the effect is only the lead's reverb or "
    "echo, and whether the song sounds natural with it."
)
FX_RULE = (
    "The wet return of the lead's time effects, for a song "
    "whose label has fx: the files named there, copied as "
    "they are. tools/rounds/lead_effect.py made them at the "
    "level and the place of this song's dry_lead "
    "(rounds/effects). dry_lead and fx together are the wet "
    "lead. A song without the label has no fx file. not_at "
    "names places where the file is no true effect of the "
    "lead."
)
REST_RULE = (
    "For a song whose label has rest_from, every stem but "
    "dry_lead is built from the Mixed files of its tracks, "
    "with their own effects, in place of the Mixed-Dry "
    "ones, and with the same cuts: so the listener heard "
    "them on the page of rounds/effects-check, and lead, fx "
    "and the rest are the author's mixed song. but names "
    "the tracks that stay Mixed-Dry."
)
CHECK_NAME = "check.json"


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def seconds_of(text: str) -> float:
    minutes, seconds = text.split(":")
    return int(minutes) * 60 + float(seconds)


def clock(seconds: float) -> str:
    milliseconds = round(seconds * 1000)
    return f"{milliseconds // 60000}:{milliseconds % 60000 // 1000:02d}.{milliseconds % 1000:03d}"  # noqa: E501


def rounded(value: float, digits: int):
    return round(float(value), digits) if np.isfinite(value) else str(float(value))


def power_db(power: float) -> float:
    return float(10 * np.log10(power)) if power > 0 else float("-inf")


def frame_power(samples: np.ndarray) -> np.ndarray:
    full = len(samples) // FRAME
    power = np.mean(
        np.square(samples[: full * FRAME].reshape(full, FRAME, samples.shape[1])),
        axis=(1, 2),
    )
    rest = samples[full * FRAME :]
    if len(rest):
        power = np.append(power, np.sum(np.square(rest)) / (FRAME * samples.shape[1]))
    return power


def levels_db(power: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore"):
        return 10 * np.log10(power)


def active_db(power: np.ndarray) -> float:
    count = len(power) // ACTIVE_BLOCK
    blocks = power[: count * ACTIVE_BLOCK].reshape(count, ACTIVE_BLOCK).mean(axis=1)
    kept = blocks[blocks >= blocks.max() * 10 ** (-ACTIVE_WITHIN_DB / 10)]
    return power_db(float(kept.mean()))


def crossfade_record(start: int, length: int) -> dict:
    return {
        "cut_seconds": round((start + length / 2) / RATE, 4),
        "crossfade": [start, length],
        "crossfade_seconds": round(length / RATE, 3),
    }


def quiet_cut(
    power: np.ndarray, active: float, stated: str, about: bool, source: str
) -> dict:
    centre = round(seconds_of(stated) * RATE)
    reach = round(SEARCH_SECONDS * RATE)
    first = max(0, -(-(centre - reach) // FRAME))
    last = min(len(power) - 1, (centre + reach) // FRAME - 1)
    frames = np.arange(first, last + 1)
    quietest = power[frames].min()
    tied = frames[power[frames] == quietest]
    frame = int(tied[np.argmin(np.abs(tied * FRAME + FRAME / 2 - centre))])
    level = power_db(float(quietest))
    loud = level >= active - LOUD_WITHIN_DB
    start, length = (
        (centre - LOUD_CROSSFADE // 2, LOUD_CROSSFADE)
        if loud
        else (frame * FRAME, CROSSFADE)
    )
    return {
        "stated": stated,
        "stated_seconds": seconds_of(stated),
        "about": about,
        "source": source,
        **crossfade_record(start, length),
        "quietest_db": rounded(level, 2),
        "loud": bool(loud),
    }


def tail_cut(power: np.ndarray, active: float, frame: int) -> dict:
    level = power_db(float(power[frame]))
    loud = level >= active - LOUD_WITHIN_DB
    length = LOUD_CROSSFADE if loud else CROSSFADE
    return {
        "stated": None,
        "rule": "tail",
        "source": "song note",
        "lead_end_seconds": round(frame * FRAME / RATE, 4),
        **crossfade_record(frame * FRAME - length // 2, length),
        "level_db": rounded(level, 2),
        "loud": bool(loud),
    }


def stated_plan(
    label: dict, role: str
) -> tuple[list[tuple[str, str]], list[tuple[str, bool]]]:
    stated = sorted(
        label.get("stated", []),
        key=lambda passage: seconds_of(passage["from"]) if passage["from"] else 0.0,
    )
    roles, boundaries, position = ([], [], 0.0)
    for passage in stated:
        start = seconds_of(passage["from"]) if passage["from"] else 0.0
        end = seconds_of(passage["to"]) if passage["to"] else float("inf")
        if end <= start or start < position or (passage["from"] is None and roles):
            raise SystemExit(
                f"the stated passage {passage} is empty or overlaps another"
            )
        about = bool(passage.get("about", False))
        if passage["from"]:
            if start > position or not roles:
                roles.append((role, label["source"]))
            boundaries.append((passage["from"], about))
        roles.append((passage["role"], "note"))
        if passage["to"]:
            boundaries.append((passage["to"], about))
        position = end
    if position != float("inf"):
        roles.append((role, label["source"]))
    for (first, _), (second, _) in itertools.pairwise(roles):
        if first == second:
            raise SystemExit(
                f"the stated passages of {label} give the same role on both sides of a cut"  # noqa: E501
            )
    if len(roles) != len(boundaries) + 1:
        raise SystemExit(
            f"the stated passages of {label} do not join: {roles} against {boundaries}"
        )
    return (roles, boundaries)


def passages_of(
    roles: list[tuple[str, str]], cuts: list[dict], samples: int
) -> list[dict]:
    edges = [0.0] + [cut["cut_seconds"] for cut in cuts] + [round(samples / RATE, 4)]
    return [
        {
            "role": role,
            "from_seconds": edges[index],
            "to_seconds": edges[index + 1],
            "source": source,
        }
        for index, (role, source) in enumerate(roles)
    ]


def cut_place(power: np.ndarray, active: float, edge: dict) -> dict:
    first, last = (round(edge["from"] * 100), round(edge["to"] * 100))
    if edge["to"] - edge["from"] < 2 * SEARCH_FRAMES / 100:
        first, last = (first - SEARCH_FRAMES, last + SEARCH_FRAMES)
    frames = np.arange(max(first, 0), min(last, len(power) - 1) + 1)
    quietest = power[frames].min()
    tied = frames[power[frames] == quietest]
    frame = int(tied[np.argmin(np.abs(tied - (first + last) / 2))])
    level = power_db(float(quietest))
    loud = level >= active - LOUD_WITHIN_DB
    length = LOUD_CROSSFADE if loud else CROSSFADE
    start = frame * FRAME + (FRAME - length) // 2
    return {
        **crossfade_record(start, length),
        "quietest_db": rounded(level, 1),
        "loud": bool(loud),
    }


def edges_of(passages: list[dict]) -> list[dict]:
    return [
        {"from": one["to"], "to": other["from"]}
        for one, other in itertools.pairwise(passages)
    ]


def handover(text: str, source: str) -> dict:
    start, end = (round(seconds_of(edge) * RATE) for edge in text.split("-"))
    return {
        "stated": None,
        "rule": "handover",
        "source": source,
        **crossfade_record(start, end - start),
        "loud": False,
    }


def phrase_edge(power: np.ndarray, active: float, edge: dict, source: str) -> dict:
    return {
        "stated": None,
        "rule": "phrase edge",
        "source": source,
        "between": [clock(edge["from"]), clock(edge["to"])],
        **cut_place(power, active, edge),
    }


def phrase_plan(
    phrases: list[dict], source: str, power: np.ndarray, active: float, samples: int
) -> dict:
    spans = [
        {edge: seconds_of(phrase[edge]) for edge in ("from", "to")}
        for phrase in phrases
    ]
    cuts = [
        (
            handover(phrase["fades_in"], source)
            if "fades_in" in phrase
            else phrase_edge(power, active, edge, source)
        )
        for edge, phrase in zip(edges_of(spans), phrases[1:], strict=False)
    ]
    roles = [(phrase["role"], source) for phrase in phrases]
    return {"cuts": cuts, "passages": passages_of(roles, cuts, samples)}


def role_at(track: dict, seconds: float) -> str:
    return next(
        passage["role"]
        for passage in track["passages"]
        if passage["from_seconds"] <= seconds < passage["to_seconds"]
    )


def check_cuts(name: str, cuts: list[dict], samples: int) -> None:
    previous = 0
    for cut in cuts:
        start, length = cut["crossfade"]
        if start < previous or start + length > samples:
            raise SystemExit(
                f"{name}: the crossfade {cut['crossfade']} overlaps another or leaves the song"  # noqa: E501
            )
        previous = start + length


def lead_by_passage(
    lead_power: np.ndarray, tracks: list[dict], powers: dict
) -> np.ndarray:
    total = lead_power.copy()
    for record in tracks:
        if record["name"] not in powers:
            continue
        for passage in record["passages"]:
            if (passage["role"] == "dry_lead") != (record["role"] == "dry_lead"):
                frames = slice(
                    *(
                        round(passage[edge] * RATE / FRAME)
                        for edge in ("from_seconds", "to_seconds")
                    )
                )
                power = powers[record["name"]][frames]
                total[frames] += power if passage["role"] == "dry_lead" else -power
    return np.maximum(total, 0.0)


def leads(record: dict) -> bool:
    return any(passage["role"] == "dry_lead" for passage in record["passages"])


def true_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    padded = np.concatenate([[False], mask, [False]])
    changes = np.flatnonzero(padded[1:] != padded[:-1])
    return list(zip(changes[::2].tolist(), changes[1::2].tolist(), strict=False))


def bridged(mask: np.ndarray, gap: int) -> np.ndarray:
    filled = mask.copy()
    runs = true_runs(mask)
    for (_, end), (start, _) in itertools.pairwise(runs):
        if start - end <= gap:
            filled[end:start] = True
    return filled


def lead_phrase_ends(
    lead_power: np.ndarray, lead_active: float
) -> list[tuple[int, int | None]]:
    sounding = levels_db(lead_power) >= lead_active - LEAD_SILENT_BELOW_DB
    runs = true_runs(sounding)
    ends = [
        (end, start)
        for (_, end), (start, _) in itertools.pairwise(runs)
        if start - end >= MIN_SILENCE_FRAMES
    ]
    last = runs[-1][1]
    if len(sounding) - last >= MIN_SILENCE_FRAMES:
        ends.append((last, None))
    return ends


def tail_candidates(
    track: dict, power: np.ndarray, ends: list[tuple[int, int | None]]
) -> list[dict]:
    sounding = bridged(
        levels_db(power) >= track["active_level_db"] - TRACK_SOUNDING_WITHIN_DB,
        BRIDGED_DIP_FRAMES,
    )
    found = []
    for end, next_start in ends:
        if (
            end == 0
            or end >= len(sounding)
            or (not (sounding[end - 1] and sounding[end]))
        ):
            continue
        if role_at(track, end * FRAME / RATE) != "double_harmony":
            continue
        limit = len(sounding) if next_start is None else next_start
        silent = np.flatnonzero(~sounding[end:limit])
        stop = end + int(silent[0]) if len(silent) else limit
        if stop - end < MIN_TAIL_FRAMES:
            continue
        until = (
            "it stops"
            if len(silent)
            else "the lead returns" if next_start is not None else "the song ends"
        )
        found.append(
            {
                "track": track["name"],
                "start_seconds": round(end * FRAME / RATE, 2),
                "length_seconds": round((stop - end) * FRAME / RATE, 2),
                "until": until,
            }
        )
    return found


def song_records(tools, recipe, clip: dict, song_label: dict, round_dir: Path) -> dict:
    labels = {track["name"]: track["label"] for track in song_label["tracks"]}
    names = [track["name"] for track in clip["tracks"]]
    if sorted(labels) != sorted(names):
        raise SystemExit(
            f"{clip['id']}: the labels name {sorted(labels)}, the recipe {sorted(names)}"  # noqa: E501
        )
    samples = clip["samples"]
    powers, lead, tracks = ({}, None, [])
    for track in clip["tracks"]:
        label = labels[track["name"]]
        role = ROLES[label["page_answer"]]
        record = {"name": track["name"], "label": label, "role": role}
        if track["role"] == "vocal":
            audio = rebuild.song_track(tools, recipe, clip, track, round_dir)
            powers[track["name"]] = frame_power(audio)
            if role == "dry_lead":
                lead = audio if lead is None else lead + audio
            del audio
            record["active_level_db"] = round(active_db(powers[track["name"]]), 2)
        else:
            record["sources"] = len(track["sources"])
        roles, boundaries = stated_plan(label, role)
        if (boundaries or "phrases" in label) and track["role"] != "vocal":
            raise SystemExit(f"{clip['id']} {track['name']}: only a vocal track is cut")
        cuts = [
            quiet_cut(
                powers[track["name"]], record["active_level_db"], stated, about, "note"
            )
            for stated, about in boundaries
        ]
        record["cuts"] = cuts
        record["passages"] = passages_of(roles, cuts, samples)
        if "phrases" in label:
            record.update(
                phrase_plan(
                    label["phrases"],
                    label["source"],
                    powers[track["name"]],
                    record["active_level_db"],
                    samples,
                )
            )
        tracks.append(record)
    lead_power = frame_power(lead)
    del lead
    lead_active = round(active_db(lead_power), 2)
    ends = lead_phrase_ends(lead_by_passage(lead_power, tracks, powers), lead_active)
    song_label_record = song_label.get("label", {})
    song = {
        "id": clip["id"],
        "song": clip["song"],
        "samples": samples,
        "first_training_set": "lifted"
        in song_label_record.get("set_aside", {"lifted": None}),
    }
    if "label" in song_label:
        song["label"] = song_label["label"]
    song["lead"] = {
        "tracks": [record["name"] for record in tracks if leads(record)],
        "active_level_db": lead_active,
        "last_phrase_end_seconds": (
            round(ends[-1][0] * FRAME / RATE, 4) if ends[-1][1] is None else None
        ),
    }
    if song_label_record.get("stated"):
        song["stated"] = [
            apply_song_passage(song, tracks, powers, passage)
            for passage in song_label_record["stated"]
        ]
    if song_label_record.get("tail_rule"):
        apply_tail_rule(song, tracks, powers, ends)
        if (
            song_label_record["tail_rule"].get("superseded_by")
            and song["tail_rule"]["tracks"]
        ):
            raise SystemExit(
                f"{clip['id']}: the tail rule is marked superseded but still moves {song['tail_rule']['tracks']}"  # noqa: E501
            )
    for record in tracks:
        check_cuts(f"{clip['id']} {record['name']}", record["cuts"], samples)
    song["tracks"] = tracks
    song["tail_candidates"] = [
        candidate
        for record in tracks
        if record["name"] in powers
        for candidate in tail_candidates(record, powers[record["name"]], ends)
    ]
    song["tail_candidates"].sort(
        key=lambda candidate: (candidate["start_seconds"], candidate["track"])
    )
    return song


def apply_song_passage(
    song: dict, tracks: list[dict], powers: dict, passage: dict
) -> dict:
    if passage["from"] is None or passage["to"] is not None:
        raise SystemExit(
            f"{song['id']}: a stated passage of the whole song runs from a time to the end, not {passage}"  # noqa: E501
        )
    start = seconds_of(passage["from"])
    moved, silent = ([], [])
    for record in tracks:
        power = powers.get(record["name"])
        if power is None or role_at(record, start) != passage["of_role"]:
            continue
        cut = quiet_cut(
            power,
            record["active_level_db"],
            passage["from"],
            bool(passage.get("about", False)),
            passage["source"],
        )
        if not np.any(power[cut["crossfade"][0] // FRAME :] > 0):
            silent.append(record["name"])
            continue
        if any(
            existing["cut_seconds"] >= cut["cut_seconds"] for existing in record["cuts"]
        ):
            raise SystemExit(
                f"{song['id']} {record['name']}: the passage from {passage['from']} crosses a cut"  # noqa: E501
            )
        roles = [
            (existing["role"], existing["source"]) for existing in record["passages"]
        ]
        if roles[-1][0] != passage["of_role"]:
            raise SystemExit(
                f"{song['id']} {record['name']}: not {passage['of_role']} at {passage['from']}"  # noqa: E501
            )
        record["cuts"].append(cut)
        record["passages"] = passages_of(
            roles + [(passage["role"], passage["source"])],  # noqa: RUF005
            record["cuts"],
            song["samples"],
        )
        moved.append(record["name"])
    return {
        "from_seconds": start,
        "of_role": passage["of_role"],
        "role": passage["role"],
        "tracks": moved,
        "silent_after_the_cut": silent,
    }


def apply_tail_rule(
    song: dict, tracks: list[dict], powers: dict, ends: list[tuple[int, int | None]]
) -> None:
    last, after = ends[-1]
    if after is not None:
        raise SystemExit(
            f"{song['id']}: the lead sounds until the end, so it has no last phrase to follow"  # noqa: E501
        )
    moved = []
    for record in tracks:
        power = powers.get(record["name"])
        if (
            power is None
            or role_at(record, last * FRAME / RATE) != "double_harmony"
            or (not np.any(power[last:] > 0))
        ):
            continue
        cut = tail_cut(power, record["active_level_db"], last)
        roles = [(passage["role"], passage["source"]) for passage in record["passages"]]
        index = sum(
            1
            for existing in record["cuts"]
            if existing["cut_seconds"] < cut["cut_seconds"]
        )
        record["cuts"].insert(index, cut)
        roles.insert(index + 1, ("backing", "song note"))
        record["passages"] = passages_of(roles, record["cuts"], song["samples"])
        moved.append(record["name"])
    song["tail_rule"] = {
        "lead_last_phrase_end_seconds": round(last * FRAME / RATE, 4),
        "tracks": moved,
    }


def check_answers(labels: dict, answers_path: Path) -> None:
    stored = read_json(answers_path)
    answers = stored["answers"]
    wrong = []
    for song in labels["songs"]:
        for track in song["tracks"]:
            key = f"set{song['id']}.{track['name']}.0"
            if answers.get(key) != track["label"]["page_answer"]:
                wrong.append(
                    f"{key}: the labels say {track['label']['page_answer']!r}, the answers file {answers.get(key)!r}"  # noqa: E501
                )
    if wrong:
        raise SystemExit(
            "the labels differ from the answers file:\n" + "\n".join(wrong)
        )
    emit(
        f"every page answer of the labels is in {answers_path}, revision {stored['revision']}",  # noqa: E501
        flush=True,
    )


def check_answer_labels(labels: dict) -> list[tuple[str, dict]]:
    found = []
    for song in labels["songs"]:
        label = song.get("label", {})
        for entry in label.get("stated", []) + (
            [label["set_aside"]] if "set_aside" in label else []
        ):
            if entry["source"] == "check answer":
                found.append((song["id"], entry))
    return found


def check_split_answers(labels: dict, answers_path: Path) -> None:
    stored = read_json(answers_path)
    answers = stored["answers"]
    wrong = []
    for identifier, entry in check_answer_labels(labels):
        for key, value in entry["answers"].items():
            if answers.get(key) != value:
                wrong.append(
                    f"{identifier} {key}: the labels say {value!r}, the answers file {answers.get(key)!r}"  # noqa: E501
                )
        if not answers.get(entry["note_key"]):
            wrong.append(
                f"{identifier}: no note under {entry['note_key']} in the answers file"
            )
    if wrong:
        raise SystemExit(
            "the labels differ from the check's answers file:\n" + "\n".join(wrong)
        )
    emit(
        f"every answer of the check the labels cite is in {answers_path}, revision {stored['revision']}",  # noqa: E501
        flush=True,
    )


def check_passage_answers(given: dict[str, dict], path: Path) -> None:
    stored = read_json(path)
    wrong = [
        f"{song} {key}: the labels say {value!r}, the answers file {stored['answers'].get(key)!r}"  # noqa: E501
        for song, answers in given.items()
        for key, value in answers.items()
        if stored["answers"].get(key) != value
    ]
    if wrong:
        raise SystemExit(
            "the labels differ from the page's answers file:\n" + "\n".join(wrong)
        )
    emit(
        f"every answer the labels cite from that page is in {path}, revision {stored['revision']}",  # noqa: E501
        flush=True,
    )


def settings() -> dict:
    return {
        "stems": {
            "names": list(STEMS),
            "roles": ROLES,
            "gain_db": STEM_GAIN_DB,
            "format": {
                "codec": "flac",
                "compression_level": FLAC_LEVEL,
                "bits": STEM_BITS,
                "rate": RATE,
                "channels": 2,
            },
            "steps": [
                (
                    "Every track of a song is decoded as recipe.json's "
                    "song_steps say, at the level of its Mixed-Dry files, "
                    "or of its Mixed files where rest_from says so: no song "
                    "gain."
                ),
                (
                    "A track adds to the stem of its role in each of its "
                    "passages. At a cut the passage before it fades out and "
                    "the one after it fades in over the crossfade, linearly "
                    "and with equal gain, so the two always add up to the "
                    "track."
                ),
                f"Every stem of every song is multiplied by one gain, {STEM_GAIN_DB:g} dB, because the instrumental sums peak above full scale (up to +9.2 dBFS) and a 24-bit file cannot hold them; the stems keep the levels of the Mixed-Dry tracks against each other and across the songs.",  # noqa: E501
                (
                    "Each stem is rounded to 24 bits without dither and "
                    "written as FLAC; a stem without any sound in a song is "
                    "not written, its target is zero."
                ),
            ],
            "fx": FX_RULE,
            "rest_from": REST_RULE,
            "not_built": {
                "noise": "Empty for these songs: none of them has an added noise layer."
            },
        },
        "sources": SOURCES,
        "active_level": f"""The RMS of a track over its active 100 ms frames, those within {ACTIVE_WITHIN_DB:g} dB of its loudest 100 ms frame, as the README's "active".""",  # noqa: E501
        "cutting": {
            "frame_seconds": FRAME / RATE,
            "search_seconds": SEARCH_SECONDS,
            "crossfade_seconds": CROSSFADE / RATE,
            "loud_within_db": LOUD_WITHIN_DB,
            "loud_crossfade_seconds": LOUD_CROSSFADE / RATE,
            "rule": (
                "A stated time is the listener's, by ear. Each track is "
                "cut at its own quietest 10 ms frame (RMS over both "
                "channels) of those lying wholly within 0.75 s of the "
                "stated time, the nearest to it among equals; the "
                "crossfade is that frame. If that frame is within 20 dB "
                "of the track's active level, the track is cut at the "
                "stated time with a 50 ms crossfade centred on it, and "
                "the cut is marked loud."
            ),
            "phrases": PHRASES_RULE,
        },
        "song_passages": (
            "A passage stated in a song's label, from a time to the "
            "end, applies to every track that has the label's "
            "of_role at that time: each is cut at that time as the "
            "cutting rule says, and what follows goes to the "
            "passage's role. A track without any sound from its cut "
            "on is left whole and listed as silent after the cut. "
            "Applied after the passages of the tracks' own labels "
            "and before the tail rule."
        ),
        "tail_rule": (
            "Where a song's label says so: the end of the lead's "
            "last phrase is the start of its last silence (the lead "
            "as in tail_candidates); every track that is double and "
            "harmony there and holds any sound after it is cut "
            "exactly there, and what follows goes to backing. The "
            "crossfade is centred on the cut, 10 ms, or 50 ms if "
            "the track's 10 ms frame after the cut is within 20 dB "
            "of its active level. A rule marked superseded_by must "
            "move no track."
        ),
        "first_training_set": (
            "False for a song whose label sets it aside, unless it "
            "says why that is lifted: its labels, roles and stems "
            "are kept, but it does not enter the first training "
            "set."
        ),
        "lead_check": LEAD_CHECK_RULE,
        "effects_check": EFFECTS_CHECK_RULE,
        "tail_candidates": {
            "lead": (
                "The sum of the song's dry_lead tracks, passage by passage "
                "where a label has phrases."
            ),
            "lead_silent_below_db": LEAD_SILENT_BELOW_DB,
            "track_sounding_within_db": TRACK_SOUNDING_WITHIN_DB,
            "bridged_dip_seconds": BRIDGED_DIP_FRAMES * FRAME / RATE,
            "min_silence_seconds": MIN_SILENCE_FRAMES * FRAME / RATE,
            "min_tail_seconds": MIN_TAIL_FRAMES * FRAME / RATE,
            "rule": (
                "In 10 ms frames, the lead is silent more than 35 dB "
                "below its active level, and a track sounds within 30 "
                "dB of its own active level, dips of up to 30 ms "
                "bridged. A lead phrase ends where a silence of the "
                "lead of at least 250 ms starts. A candidate is a track "
                "that is double and harmony there, sounds in the frames "
                "on both sides of that point, and keeps sounding at "
                "least 250 ms into the silence; its length runs until "
                "it stops, the lead returns or the song ends. "
                "Candidates are listed for the listener and not "
                "applied."
            ),
        },
    }


def write_roles(args: argparse.Namespace) -> None:  # noqa: PLR0912
    labels = read_json(args.labels)
    data = read_json(args.recipe)
    recipe = rebuild.Recipe(data)
    tools = albumdb.ffmpeg_tools(args.ffmpeg, data["ffmpeg"])
    clips = {clip["id"]: clip for clip in data["clips"]}
    if sorted(song["id"] for song in labels["songs"]) != sorted(clips):
        raise SystemExit(
            f"{args.labels} labels songs {[song['id'] for song in labels['songs']]}, the recipe {sorted(clips)}"  # noqa: E501
        )
    for song in labels["songs"]:
        for track in song["tracks"]:
            label = track["label"]
            if label["page_answer"] not in ROLES or label["source"] not in SOURCES:
                raise SystemExit(
                    f"{song['id']} {track['name']}: unknown page answer or source in {label}"  # noqa: E501
                )
            for passage in label.get("stated", []) + label.get("phrases", []):
                if passage["role"] not in STEMS:
                    raise SystemExit(
                        f"{song['id']} {track['name']}: unknown role in {passage}"
                    )
        song_label = song.get("label", {})
        for passage in song_label.get("stated", []):
            if (
                passage["role"] not in STEMS
                or passage["of_role"] not in STEMS
                or passage["source"] not in SOURCES
            ):
                raise SystemExit(f"{song['id']}: unknown role or source in {passage}")
        if (
            "set_aside" in song_label
            and song_label["set_aside"]["source"] not in SOURCES
        ):
            raise SystemExit(
                f"{song['id']}: unknown source in {song_label['set_aside']}"
            )
    if args.answers:
        check_answers(labels, args.answers)
    if check_answer_labels(labels) and (not args.check_answers):
        raise SystemExit(
            "the labels cite answers of the check of the split; "
            "give its answers file as --check-answers"
        )
    if args.check_answers:
        check_split_answers(labels, args.check_answers)
    for key, path in (
        ("split_check", args.passage_answers),
        ("split_result", args.result_answers),
        ("lead_check", args.lead_answers),
        ("effects_check", args.effects_answers),
    ):
        if path:
            check_passage_answers(
                {
                    song["id"]: song["label"][key]
                    for song in labels["songs"]
                    if key in song.get("label", {})
                },
                path,
            )
    vocal = [
        {
            **clip,
            "tracks": [track for track in clip["tracks"] if track["role"] == "vocal"],
        }
        for clip in data["clips"]
    ]
    rebuild.check_inputs(vocal, read_json(args.sources), args.round)
    songs = []
    for song_label in sorted(labels["songs"], key=lambda song: song["id"]):
        song = song_records(
            tools, recipe, clips[song_label["id"]], song_label, args.round
        )
        cuts = sum(len(track["cuts"]) for track in song["tracks"])
        emit(
            f"{song['id']}: {cuts} cuts, {len(song['tail_candidates'])} tail candidates",  # noqa: E501
            flush=True,
        )
        songs.append(song)
    roles = {
        key: labels[key]
        for key in ("round", "about", "recipe", "answers", "check_answers")
        if key in labels
    }
    roles.update(settings())
    roles["songs"] = songs
    albumdb.write_text(args.out, albumdb.compact(roles) + "\n")


def add_track(stems: dict[str, np.ndarray], audio: np.ndarray, record: dict) -> None:
    roles = [passage["role"] for passage in record["passages"]]
    if len(roles) != len(record["cuts"]) + 1:
        raise SystemExit(
            f"{record['name']}: {len(roles)} passages for {len(record['cuts'])} cuts"
        )
    check_cuts(record["name"], record["cuts"], len(audio))
    position = 0
    for index, cut in enumerate(record["cuts"]):
        start, length = cut["crossfade"]
        stems[roles[index]][position:start] += audio[position:start]
        rise = ((np.arange(length) + 0.5) / length)[:, None]
        piece = audio[start : start + length]
        stems[roles[index]][start : start + length] += piece * (1.0 - rise)
        stems[roles[index + 1]][start : start + length] += piece * rise
        position = start + length
    stems[roles[-1]][position:] += audio[position:]


def wav_24(ints: np.ndarray) -> tuple[bytes, bytes]:
    data = (
        np.ascontiguousarray(ints, dtype="<i4")
        .view(np.uint8)
        .reshape(-1, 4)[:, :3]
        .tobytes()
    )
    channels = ints.shape[1]
    header = (
        b"RIFF"
        + struct.pack("<I", 36 + len(data))
        + b"WAVE"
        + b"fmt "
        + struct.pack(
            "<IHHIIHH",
            16,
            1,
            channels,
            RATE,
            RATE * channels * 3,
            channels * 3,
            STEM_BITS,
        )
        + b"data"
        + struct.pack("<I", len(data))
    )
    return (header, data)


def pcm24_md5(tools, path: Path) -> str:
    out = (
        tools.run(
            [
                "-hide_banner",
                "-nostdin",
                "-v",
                "error",
                "-i",
                str(path),
                "-map",
                "0:a:0",
                "-c:a",
                "pcm_s24le",
                "-f",
                "md5",
                "-",
            ]
        )
        .stdout.decode()
        .strip()
    )
    return out.removeprefix("MD5=")


def write_stem(tools, path: Path, ints: np.ndarray) -> str:
    header, data = wav_24(ints)
    path.parent.mkdir(parents=True, exist_ok=True)
    tools.run(
        [
            "-hide_banner",
            "-nostdin",
            "-v",
            "error",
            "-n",
            "-f",
            "wav",
            "-i",
            "pipe:0",
            "-map",
            "0:a:0",
            "-map_metadata",
            "-1",
            "-fflags",
            "+bitexact",
            "-flags:a",
            "+bitexact",
            "-c:a",
            "flac",
            "-compression_level",
            str(FLAC_LEVEL),
            str(path),
        ],
        header + data,
    )
    written, decoded = (
        hashlib.md5(data, usedforsecurity=False).hexdigest(),
        pcm24_md5(tools, path),
    )
    if written != decoded:
        raise SystemExit(f"{path}: decodes to PCM md5 {decoded}, written {written}")
    return written


def relative_db(error: np.ndarray, reference: np.ndarray) -> float:
    return albumdb.db(albumdb.rms(error)) - albumdb.db(albumdb.rms(reference))


def copied_effects(tools, label: dict, root: Path, folder: Path) -> dict[str, dict]:
    reports = {}
    for name, effect in label.get("fx", {}).items():
        path = folder / f"{name}.flac"
        shutil.copyfile(root / effect["file"], path)
        audio = rebuild.decode(
            tools, rebuild.Recipe({"resample": f"aresample={RATE}"}), path
        )
        reports[name] = {
            "file": f"{folder.name}/{path.name}",
            "pcm_md5": pcm24_md5(tools, path),
            "channels": (
                "dual-mono" if np.array_equal(audio[:, 0], audio[:, 1]) else "stereo"
            ),
            "peak_dbfs": rounded(albumdb.db(float(np.max(np.abs(audio)))), 2),
        }
    return reports


def rest_track(track: dict, rest: dict) -> dict:
    if track["name"] in rest["but"]:
        return track
    return {
        **track,
        "sources": [
            {
                **source,
                "path": source["path"].replace(
                    "/stems_mixed_dry/", f"/{rest['folder']}/"
                ),
            }
            for source in track["sources"]
        ],
    }


def rest_audio(tools, recipe, clip: dict, track: dict, round_dir: Path) -> np.ndarray:
    total = np.zeros((clip["samples"], 2))
    for source in track["sources"]:
        samples = rebuild.decode(tools, recipe, round_dir / source["path"])
        if len(samples) != clip["samples"]:
            raise SystemExit(
                f"{source['path']}: {len(samples)} samples, the recipe says {clip['samples']}"  # noqa: E501
            )
        total += samples
    return total


def rest_from(song: dict) -> dict | None:
    return song.get("label", {}).get("rest_from")


def song_sums(
    tools, recipe, clip: dict, song: dict, round_dir: Path
) -> tuple[dict, np.ndarray, np.ndarray | None]:
    records, rest = (
        {track["name"]: track for track in song["tracks"]},
        rest_from(song),
    )
    stems, total = (
        {name: np.zeros((clip["samples"], 2)) for name in STEMS},
        np.zeros((clip["samples"], 2)),
    )
    for track in clip["tracks"]:
        audio = rebuild.song_track(tools, recipe, clip, track, round_dir)
        total += audio
        add_track(stems, audio, records[track["name"]])
    if rest is None:
        return (stems, total, None)
    mixed, whole = (
        {name: np.zeros_like(total) for name in STEMS},
        np.zeros_like(total),
    )
    for track in clip["tracks"]:
        audio = rest_audio(tools, recipe, clip, rest_track(track, rest), round_dir)
        whole += audio
        add_track(mixed, audio, records[track["name"]])
    mixed["dry_lead"] = stems["dry_lead"]
    return (mixed, sum(mixed.values()), whole)


def with_effect(
    tools, folder: Path, decoded: np.ndarray, whole: np.ndarray, factor: float
) -> dict:
    effect = rebuild.decode(
        tools, rebuild.Recipe({"resample": f"aresample={RATE}"}), folder / "fx.flac"
    )
    return {
        "lead_fx_and_rest_against_the_mixed_song_db": rounded(
            relative_db((decoded + effect) / factor - whole, whole), 1
        )
    }


def song_stems(
    tools,
    recipe,
    clip: dict,
    song: dict,
    round_dir: Path,
    out_dir: Path,
    gain_db: float,
) -> dict:
    samples = clip["samples"]
    stems, total, whole = song_sums(tools, recipe, clip, song, round_dir)
    summed = sum(stems.values())
    float_error = float(np.max(np.abs(summed - total)))
    del summed
    factor = 10 ** (gain_db / 20)
    scale = 1 << STEM_BITS - 1
    report = {"id": clip["id"], "stems": {}}
    decoded_sum = np.zeros((samples, 2))
    for name in STEMS:
        if not np.any(stems[name]):
            report["stems"][name] = {"absent": True}
            continue
        ints = np.round(stems.pop(name) * factor * scale)
        peak = float(np.max(np.abs(ints)))
        if ints.max() > scale - 1 or ints.min() < -scale:
            raise SystemExit(
                f"{clip['id']} {name}: peaks at {peak / scale:.4f} of full scale after {gain_db:g} dB"  # noqa: E501
            )
        ints = ints.astype(np.int32)
        path = out_dir / clip["id"] / f"{name}.flac"
        md5 = write_stem(tools, path, ints)
        decoded_sum += ints / scale
        dual = bool(np.array_equal(ints[:, 0], ints[:, 1]))
        report["stems"][name] = {
            "file": f"{clip['id']}/{name}.flac",
            "pcm_md5": md5,
            "channels": "dual-mono" if dual else "stereo",
            "peak_dbfs": rounded(albumdb.db(peak / scale), 2),
            "peak_dbfs_at_mixed_dry_level": rounded(
                albumdb.db(peak / scale / factor), 2
            ),
        }
        del ints
    error = decoded_sum / factor - total
    report["sum_check"] = {
        "float_max_abs_error": float_error,
        "error_db": rounded(relative_db(error, total), 1),
        "max_abs_error_dbfs": rounded(albumdb.db(float(np.max(np.abs(error)))), 1),
        "mixed_dry_sum_peak_dbfs": rounded(albumdb.db(float(np.max(np.abs(total)))), 2),
    }
    report["stems"].update(
        copied_effects(
            tools, song.get("label", {}), round_dir.parent, out_dir / clip["id"]
        )
    )
    if whole is not None:
        report["mixed_check"] = with_effect(
            tools, out_dir / clip["id"], decoded_sum, whole, factor
        )
    return report


def write_stems(args: argparse.Namespace) -> None:
    roles = read_json(args.roles)
    data = read_json(args.recipe)
    recipe = rebuild.Recipe(data)
    tools = albumdb.ffmpeg_tools(args.ffmpeg, data["ffmpeg"])
    clips = {clip["id"]: clip for clip in data["clips"]}
    songs = [
        song for song in roles["songs"] if not args.only or song["id"] in args.only
    ]
    if args.only and len(songs) != len(set(args.only)):
        raise SystemExit(
            f"no songs {sorted(set(args.only) - {song['id'] for song in songs})} in {args.roles}"  # noqa: E501
        )
    present = [
        str(args.out / song["id"]) for song in songs if (args.out / song["id"]).exists()
    ]
    if present:
        raise SystemExit(f"{present} already exist; nothing is overwritten")
    rebuild.check_inputs(
        [clips[song["id"]] for song in songs], read_json(args.sources), args.round
    )
    rebuild.check_inputs(
        [
            {
                **clips[song["id"]],
                "tracks": [
                    rest_track(track, rest_from(song))
                    for track in clips[song["id"]]["tracks"]
                ],
            }
            for song in songs
            if rest_from(song)
        ],
        read_json(args.sources),
        args.round,
    )
    gain_db = roles["stems"]["gain_db"]
    check_path = args.out / CHECK_NAME
    kept = []
    if args.only and check_path.exists():
        previous = read_json(check_path)
        if previous["gain_db"] != gain_db:
            raise SystemExit(
                f"{check_path} is at {previous['gain_db']} dB, roles.json at {gain_db} dB"  # noqa: E501
            )
        kept = [report for report in previous["songs"] if report["id"] not in args.only]
    reports = []
    for song in songs:
        report = song_stems(
            tools, recipe, clips[song["id"]], song, args.round, args.out, gain_db
        )
        check = report["sum_check"]
        written = [
            name for name, stem in report["stems"].items() if not stem.get("absent")
        ]
        emit(
            f"{song['id']}: {', '.join(written)}; the stems sum to the tracks within {check['error_db']} dB (largest error {check['max_abs_error_dbfs']} dBFS, before rounding {check['float_max_abs_error']:.1e})",  # noqa: E501
            flush=True,
        )
        reports.append(report)
    reports = sorted(kept + reports, key=lambda report: report["id"])
    albumdb.write_text(
        check_path, json.dumps({"gain_db": gain_db, "songs": reports}, indent=1) + "\n"
    )


def song_notes(song: dict, gain_db: float) -> list[str]:  # noqa: PLR0912
    notes = []
    whole = {}
    for track in song["tracks"]:
        if track["name"] == "instrumental":
            continue
        if not track["cuts"]:
            whole.setdefault(track["role"], []).append(f"`{track['name']}`")
            continue
        parts = []
        for passage in track["passages"]:
            start = (
                "the start"
                if passage["from_seconds"] == 0
                else clock(passage["from_seconds"])
            )
            end = (
                "the end"
                if passage["to_seconds"] == round(song["samples"] / RATE, 4)
                else clock(passage["to_seconds"])
            )
            parts.append(f"{STEM_NAMES[passage['role']]} from {start} to {end}")
        stated = [cut["stated"] for cut in track["cuts"] if cut["source"] == "note"]
        checked = [
            ("about " if cut["about"] else "") + cut["stated"]
            for cut in track["cuts"]
            if cut["source"] == "check answer"
        ]
        reasons = []
        if stated:
            reasons.append(
                ("his times " if len(stated) > 1 else "his time ") + ", ".join(stated)
            )
        if checked:
            reasons.append("his answer on this check, from " + ", ".join(checked))
        if any(cut["source"] == "split check" for cut in track["cuts"]):
            reasons.append("his answers on the split check")
        if any(cut.get("rule") == "tail" for cut in track["cuts"]):
            reasons.append(
                "the tail after the lead's last phrase, by his note on the song"
            )
        notes.append(
            f"`{track['name']}`: " + "; ".join(parts) + f" ({'; '.join(reasons)})."
        )
    for role in STEMS[:3]:
        if role in whole:
            notes.append(
                f"Whole tracks in {STEM_NAMES[role]}: {', '.join(whole[role])}."
            )
    if song["tail_candidates"]:
        listed = "; ".join(
            f"`{candidate['track']}` at {clock(candidate['start_seconds'])} for {candidate['length_seconds']:.2f} s"  # noqa: E501
            for candidate in song["tail_candidates"]
        )
        notes.append(
            f"Possible tails left alone that were not moved, for listening: {listed}."
        )
    cuts = [cut for track in song["tracks"] for cut in track["cuts"]]
    stated = [cut for cut in cuts if cut["stated"]]
    loud = [cut for cut in stated if cut["loud"]]
    tails = [cut for cut in cuts if cut.get("rule") == "tail"]
    text = (
        "A cut at one of his times lies at the quietest 10 ms "
        "of its track within 0.75 s of that time, with a 10 ms "
        "crossfade, so that no note is cut in two"
    )
    if loud:
        text += f"; {len(loud)} of {len(stated)} found no quiet point and are cut at his time with a 50 ms crossfade"  # noqa: E501
    if tails:
        held = sum(1 for cut in tails if cut["loud"])
        text += "; a tail is cut exactly where the lead's last phrase ends"
        if held:
            text += f", with a 50 ms crossfade where the track still sings there ({held} of {len(tails)})"  # noqa: E501
    notes.append(
        text
        + f". roles.json and split.md list every cut. The training stems are {albumdb.page_signed(gain_db, 0)} dB from the Mixed-Dry level; this page plays them at round 2's gain of the song, so the levels are those of the round 2 page."  # noqa: E501
    )
    return notes


def stem_about(song: dict, stem: str) -> str:
    if stem == "instrumental":
        instrumental = next(
            track for track in song["tracks"] if track["name"] == "instrumental"
        )
        return f"the sum of the song's {instrumental['sources']} non-vocal Mixed-Dry tracks"  # noqa: E501
    whole = [
        track["name"]
        for track in song["tracks"]
        if not track["cuts"] and track["role"] == stem
    ]
    split = [
        track["name"]
        for track in song["tracks"]
        if track["cuts"]
        and any(passage["role"] == stem for passage in track["passages"])
    ]
    text = ", ".join(f"`{name}`" for name in whole)
    if split:
        text += (
            (" and " if text else "")
            + "passages of "
            + ", ".join(f"`{name}`" for name in split)
        )
    return text


def page_questions(identifier: str) -> list[dict]:
    return [
        {
            "id": f"{identifier}.q1",
            "text": (
                "Is anything in double and harmony that should be "
                "backing, or the other way round?"
            ),
            "parts": [
                {"kind": "radio", "options": "yn"},
                {
                    "kind": "text",
                    "label": "where: which stem, at which seconds",
                    "placeholder": "backing at 1:24 is a double",
                    "optional": True,
                },
            ],
        },
        {
            "id": f"{identifier}.notes",
            "text": "Notes",
            "optional": True,
            "parts": [{"kind": "notes"}],
        },
    ]


def page_item(clip: dict, song: dict, measured: dict, gain_db: float) -> dict:
    parts = [
        {
            "file": stem,
            "name": STEM_NAMES[stem],
            "kind": "instrumental" if stem == "instrumental" else "vocal",
            "sub": albumdb.part_sub(measured["tracks"][stem]),
            "about": stem_about(song, stem),
        }
        for stem in STEMS
    ]
    gains = f"every stem {albumdb.page_signed(clip['gain']['db'], 2)} dB from the Mixed-Dry level, round 2's gain of the song (one number for all four); all stems together reach {albumdb.page_signed(measured['reached']['I'], 1)} LUFS, true peak {albumdb.page_signed(measured['reached']['TP'], 1)} dBTP"  # noqa: E501
    return {
        "id": clip["id"],
        "type": "set",
        "dir": clip["id"],
        "role": "song: the four stems of the split",
        "artist": "Tom McKenzie",
        "title": f"“{albumdb.song_title(clip['song'])}”",
        "url": albumdb.record_url(),
        "license": albumdb.LICENCE,
        "window": "the whole song",
        "gains": gains,
        "notes": song_notes(song, gain_db),
        "parts": parts,
        "questions": page_questions(clip["id"]),
    }


def page_options() -> dict:
    return {"yn": ["yes", "no", "don't know"]}


def part_kinds() -> dict:
    question = "Does it hold anything that belongs to another stem?"
    return {
        "vocal": {
            "question": question,
            "options": "yn",
            "note": "what, and where",
            "note_placeholder": "a double phrase at 1:24…",
        },
        "instrumental": {
            "question": question,
            "options": "yn",
            "note": "what, and where",
            "note_placeholder": "a voice at 2:10…",
        },
    }


def write_page(args: argparse.Namespace) -> None:
    roles = read_json(args.roles)
    data = read_json(args.recipe)
    recipe = rebuild.Recipe(data)
    tools = albumdb.ffmpeg_tools(args.ffmpeg, data["ffmpeg"])
    clips = {clip["id"]: clip for clip in data["clips"]}
    songs = [
        song
        for song in roles["songs"]
        if any(track["cuts"] for track in song["tracks"])
    ]
    gain_db = roles["stems"]["gain_db"]
    present = [
        str(args.data / "clips" / song["id"])
        for song in songs
        if (args.data / "clips" / song["id"]).exists()
    ]
    if present:
        raise SystemExit(f"{present} already exist; nothing is overwritten")
    args.data.mkdir(parents=True, exist_ok=True)
    items = []
    with tempfile.TemporaryDirectory(dir=args.data, prefix=".stage-") as stage_name:
        stage = Path(stage_name)
        for song in songs:
            clip = clips[song["id"]]
            factor = 10 ** ((clip["gain"]["db"] - gain_db) / 20)
            for stem in STEMS:
                source = args.stems / song["id"] / f"{stem}.flac"
                if not source.is_file():
                    raise SystemExit(
                        f"{source}: the page plays all four stems of a song with a split"  # noqa: E501
                    )
                samples = rebuild.decode(tools, recipe, source)
                dual = bool(np.array_equal(samples[:, 0], samples[:, 1]))
                wav = stage / f"{song['id']}-{stem}.wav"
                rebuild.write_dithered(
                    tools,
                    recipe,
                    wav,
                    (samples[:, :1] if dual else samples) * factor,
                    dual,
                )
                rebuild.to_flac(
                    tools,
                    recipe,
                    wav,
                    args.data / "clips" / song["id"] / f"{stem}.flac",
                )
                del samples
            page_clip = {
                "id": song["id"],
                "folder": f"clips/{song['id']}",
                "tracks": [{"name": stem} for stem in STEMS],
                "gain": {"db": clip["gain"]["db"], "limited_by_true_peak": False},
            }
            measured = albumdb.clip_report(tools, recipe, args.data, page_clip, stage)
            items.append(page_item(clip, song, measured, gain_db))
            emit(
                f"{song['id']}: page tracks at {clip['gain']['db']:+.2f} dB, together {measured['reached']['I']} LUFS",  # noqa: E501
                flush=True,
            )
    meta = {
        "title": "Round 2 split: double and harmony against backing",
        "summary_title": "Round 2 split: answers to the check of the split",
        "options": page_options(),
        "part_kinds": part_kinds(),
        "items": items,
    }
    text = albumdb.render_meta(meta)
    if json.loads(text) != meta:
        raise SystemExit("rendering changed the data")
    albumdb.write_text(args.meta, text)


def signed(value: float, digits: int) -> str:
    return f"{value:+.{digits}f}" if round(value, digits) != 0 else f"{0:.{digits}f}"


def level_text(value) -> str:
    return "silence" if value == "-inf" else f"{value:.1f}"


def cut_rows(roles: dict) -> list[str]:
    rows = [
        (
            "| Item | Track | Source | Stated | Cut | Moved, s | "
            "Level there, dB | Active level, dB | Crossfade, ms |"
        ),
        "| --- | --- | --- | --- | --- | ---: | ---: | ---: | --- |",
    ]
    for song in roles["songs"]:
        for track in song["tracks"]:
            for cut in track["cuts"]:
                if cut["stated"]:
                    stated = cut["stated"] + (", about" if cut["about"] else "")
                    moved = signed(cut["cut_seconds"] - cut["stated_seconds"], 3)
                    level = level_text(cut["quietest_db"])
                elif cut["rule"] == "phrase edge":
                    stated, moved, level = (
                        "between " + " and ".join(cut["between"]),
                        "",
                        level_text(cut["quietest_db"]),
                    )
                elif cut["rule"] == "handover":
                    stated, moved, level = ("meets the lead", "", "")
                else:
                    stated = f"end of the lead, {clock(cut['lead_end_seconds'])}"
                    moved = signed(cut["cut_seconds"] - cut["lead_end_seconds"], 3)
                    level = level_text(cut["level_db"])
                fade = f"{round(cut['crossfade_seconds'] * 1000)}" + (
                    ", loud" if cut["loud"] else ""
                )
                rows.append(
                    f"| {song['id']} | `{track['name']}` | {cut['source']} | {stated} | {clock(cut['cut_seconds'])} | {moved} | {level} | {track['active_level_db']:.1f} | {fade} |"  # noqa: E501
                )
    return rows


def tail_rows(roles: dict) -> list[str]:
    rows = [
        "| Item | Track | Start | Length, s | Until |",
        "| --- | --- | --- | ---: | --- |",
    ]
    for song in roles["songs"]:
        for candidate in song["tail_candidates"]:
            rows.append(
                f"| {song['id']} | `{candidate['track']}` | {clock(candidate['start_seconds'])} | {candidate['length_seconds']:.2f} | {candidate['until']} |"  # noqa: E501
            )
    return rows


def stem_rows(check: dict) -> list[str]:
    names = ("dry_lead", "fx", *STEMS[1:])
    rows = [
        f"| Item | {' | '.join(names)} | Sum error, dB | Largest error, dBFS | Against the Mixed song, dB |",  # noqa: E501
        "| --- | " + "---: | " * (len(names) + 2) + "---: |",
    ]
    for song in check["songs"]:
        peaks = [
            (
                "absent"
                if song["stems"].get(name, {"absent": True}).get("absent")
                else f"{song['stems'][name]['peak_dbfs']:.2f}"
            )
            for name in names
        ]
        result, mixed = (song["sum_check"], song.get("mixed_check"))
        against = (
            f"{mixed['lead_fx_and_rest_against_the_mixed_song_db']:.1f}"
            if mixed
            else ""
        )
        rows.append(
            f"| {song['id']} | "
            + " | ".join(peaks)
            + f" | {result['error_db']:.1f} | {result['max_abs_error_dbfs']:.1f} | {against} |"  # noqa: E501
        )
    return rows


def md5_rows(check: dict) -> list[str]:
    rows = ["| File | Channels | PCM md5 |", "| --- | --- | --- |"]
    for song in check["songs"]:
        for stem in song["stems"].values():
            if not stem.get("absent"):
                rows.append(
                    f"| `{stem['file']}` | {stem['channels']} | `{stem['pcm_md5']}` |"
                )
    return rows


def write_tables(args: argparse.Namespace) -> None:
    roles = read_json(args.roles)
    check = read_json(args.check)
    tables = {
        "the cuts": "\n".join(cut_rows(roles)),
        "the tail candidates": "\n".join(tail_rows(roles)),
        "the stems": "\n".join(stem_rows(check)),
        "the stems' PCM md5": "\n".join(md5_rows(check)),
    }
    albumdb.write_text(args.out, "\n\n".join(tables.values()) + "\n")
    if args.doc is None:
        return
    doc = args.doc.read_text(encoding="utf-8")
    missing = [name for name, table in tables.items() if table not in doc]
    for name in tables:
        emit(f"{('MISSING' if name in missing else 'found'):7}  {name}")
    if missing:
        raise SystemExit(
            f"{len(missing)} of {len(tables)} tables are not in {args.doc} as written"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Split the vocal tracks of round 2's songs by role in "
            "time, from the listener's labels, and build the role "
            "stems from the Mixed-Dry tracks: dry_lead, "
            "double_harmony, backing and instrumental. roles finds "
            "the cuts and writes roles.json, stems writes the stems "
            "as 24-bit FLAC and checks that they sum to the song, "
            "page writes the check page of the songs with a split, "
            "tables writes the tables of split.md. Run them in this "
            "order; each has --help. Everything runs headless and "
            "nothing is played."
        )
    )
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")
    roles = commands.add_parser(
        "roles",
        help="find the cuts and write roles.json",
        description=(
            "Read the labels of every track (the label of each "
            "track in --labels: the page answer, where the role "
            "comes from, the listener's note and the passages it "
            "states, and a song's passages, tail rule and setting "
            "aside), decode the vocal tracks, cut each stated time "
            "at the track's quietest 10 ms within 0.75 s, apply a "
            "song's passages and then its tail rule where its label "
            "asks for them, list the candidate tails of every song "
            "without applying them, and write roles.json. Only the "
            "labels of --labels are read; everything else is "
            "written anew, so the committed roles.json given as "
            "--labels must come out byte for byte the same."
        ),
    )
    roles.add_argument(
        "--labels",
        type=Path,
        required=True,
        help=(
            "a roles.json, or a file of its labels only, to take "
            "the labels from, such as the committed one"
        ),
    )
    roles.add_argument(
        "--recipe", type=Path, required=True, help="the round's recipe.json"
    )
    roles.add_argument(
        "--sources",
        type=Path,
        required=True,
        help="the round's sources.json, to check the inputs",
    )
    roles.add_argument(
        "--round",
        type=Path,
        required=True,
        help="the round's data folder, with the extracted tracks",
    )
    roles.add_argument(
        "--ffmpeg",
        required=True,
        help="ffmpeg executable; ffprobe is taken from the same folder",
    )
    roles.add_argument(
        "--answers",
        type=Path,
        help=(
            "the round's answers file, to check that every page "
            "answer of the labels is in it"
        ),
    )
    roles.add_argument(
        "--passage-answers",
        type=Path,
        help="the answers file of rounds/split-check, to check against",
    )
    roles.add_argument(
        "--result-answers",
        type=Path,
        help="the answers file of rounds/split-result, to check against",
    )
    roles.add_argument(
        "--lead-answers",
        type=Path,
        help="the answers file of rounds/lead-check, to check against",
    )
    roles.add_argument(
        "--effects-answers",
        type=Path,
        help="the answers file of rounds/effects-check, to check against",
    )
    roles.add_argument(
        "--check-answers",
        type=Path,
        help=(
            "the answers file of the check page of the split, to "
            "check every answer of it the labels cite; needed when "
            "they cite one"
        ),
    )
    roles.add_argument(
        "--out", type=Path, required=True, help="the roles.json to write"
    )
    roles.set_defaults(run=write_roles)
    stems = commands.add_parser(
        "stems",
        help="write the stems of every song",
        description=(
            "Decode every track of each song, add each passage of a "
            "track to the stem of its role with the crossfades of "
            "roles.json, multiply by the stems' gain of roles.json, "
            "round to 24 bits and write <out>/<song>/<stem>.flac; a "
            "stem without sound is not written. Each file is "
            "decoded again and its PCM md5 compared with what was "
            "written, and the four stems are checked to sum to the "
            "sum of all the song's tracks. The fx files a song's "
            "label names are copied beside them from the folder "
            "that holds the round's. The md5s, peaks and errors go "
            "to <out>/check.json. No song's folder is overwritten; "
            "to build a song again, move its folder aside first and "
            "give --only."
        ),
    )
    stems.add_argument(
        "--roles", type=Path, required=True, help="the round's roles.json"
    )
    stems.add_argument(
        "--recipe", type=Path, required=True, help="the round's recipe.json"
    )
    stems.add_argument(
        "--sources",
        type=Path,
        required=True,
        help="the round's sources.json, to check the inputs",
    )
    stems.add_argument(
        "--round",
        type=Path,
        required=True,
        help="the round's data folder, with the extracted tracks",
    )
    stems.add_argument(
        "--ffmpeg",
        required=True,
        help="ffmpeg executable; ffprobe is taken from the same folder",
    )
    stems.add_argument(
        "--out",
        type=Path,
        required=True,
        help="the folder of the stems, such as <round>/stems",
    )
    stems.add_argument(
        "--only",
        nargs="+",
        metavar="ID",
        help=(
            "only these songs, such as a01; their entries of an "
            "existing <out>/check.json are replaced and the others "
            "kept"
        ),
    )
    stems.set_defaults(run=write_stems)
    page = commands.add_parser(
        "page",
        help="write the check page of the split",
        description=(
            "For every song with a cut, write its four stems at "
            "round 2's gain of the song into <data>/clips/<song>/, "
            "16-bit with the round's dither as round 2's page, "
            "measure them, and write the listening metadata: one "
            "item per song, every stem on at the start, and the "
            "questions of the check. Build the manifest with "
            "tools/listening/build_manifest.py afterwards. Nothing "
            "is overwritten."
        ),
    )
    page.add_argument(
        "--roles", type=Path, required=True, help="the round's roles.json"
    )
    page.add_argument(
        "--recipe",
        type=Path,
        required=True,
        help="the round's recipe.json, for the song gains",
    )
    page.add_argument(
        "--stems",
        type=Path,
        required=True,
        help="the folder the stems subcommand wrote",
    )
    page.add_argument(
        "--ffmpeg",
        required=True,
        help="ffmpeg executable; ffprobe is taken from the same folder",
    )
    page.add_argument(
        "--data",
        type=Path,
        required=True,
        help="the data folder of the check page, outside git",
    )
    page.add_argument(
        "--meta",
        type=Path,
        required=True,
        help="the listening metadata to write, such as split-meta.json",
    )
    page.set_defaults(run=write_page)
    tables = commands.add_parser(
        "tables",
        help="write the tables of split.md",
        description=(
            "Write split.md's tables as Markdown: every cut with "
            "its stated time, the cut chosen, how far it moved, the "
            "level there and the crossfade; the tail candidates; "
            "the peak of every stem and the sum check of every "
            "song; the PCM md5 of every stem. With --doc, check "
            "that each is in split.md as written."
        ),
    )
    tables.add_argument(
        "--roles", type=Path, required=True, help="the round's roles.json"
    )
    tables.add_argument(
        "--check",
        type=Path,
        required=True,
        help="the check.json the stems subcommand wrote",
    )
    tables.add_argument(
        "--out", type=Path, required=True, help="the Markdown file to write"
    )
    tables.add_argument(
        "--doc", type=Path, help="the round's split.md to check the tables against"
    )
    tables.set_defaults(run=write_tables)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
