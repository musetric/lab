from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

import musetric_toolkit.stem_sources.rounds.role_stems as stems
import musetric_toolkit.stem_sources.rounds.split_check as check
from musetric_toolkit.stem_sources.output import emit

split = stems.split
FULL_SCALE = check.FULL_SCALE
STEM_NAMES = {
    "dry_lead": "lead",
    "double_harmony": "harmony",
    "backing": "backing",
    "instrumental": "instrumental",
}
ROUND_2_GAIN_DB = -split.STEM_GAIN_DB


class Song:

    def __init__(self, args: argparse.Namespace, plan: dict):
        records = args.rounds / f"round-{plan['round']:02d}"
        given = argparse.Namespace(
            recipe=records / "recipe.json",
            ffmpeg=args.ffmpeg,
            round=args.data / f"round-{plan['round']}",
        )
        self.data, clips = stems.open_round(given)
        self.clip = clips[plan["id"]]
        self.samples = self.clip["samples"]
        self.tools = check.Tools(args.ffmpeg)
        roles = split.read_json(records / "roles.json")
        self.tracks = {
            track["name"]: track
            for song in roles["songs"]
            if song["id"] == plan["id"]
            for track in song["tracks"]
        }

    def voice(self, name: str) -> np.ndarray:
        record = self.tracks[name]
        audio = stems.track_audio(self.data, self.clip, record, self.samples)
        return audio - stems.summed(
            stems.held_copies(self.data, self.clip, record, audio), audio
        )

    def stem(self, name: str) -> np.ndarray:
        gain_db = (
            ROUND_2_GAIN_DB + self.clip["gain"]["db"]
            if self.data.folder.name == "round-2"
            else 0.0
        )
        path = self.data.folder / "stems" / self.clip["id"] / f"{name}.flac"
        return stems.rebuild.decode(self.data.tools, self.data.recipe, path) * 10 ** (
            gain_db / 20
        )

    def page(self) -> np.ndarray:
        played = [
            track
            for track in self.clip["tracks"]
            if self.tracks[track["name"]]["role"] != stems.LEFT_OUT
        ]
        return stems.page_sum(self.data, {**self.clip, "tracks": played}, self.samples)


def held(audio: np.ndarray, spans: list[list[str]]) -> np.ndarray:
    power, kept = (split.frame_power(audio), np.zeros_like(audio))
    active = split.active_db(power)
    for start, end in spans:
        first, last = (
            split.quiet_cut(power, active, edge, False, "")["crossfade"][0]
            for edge in (start, end)
        )
        kept[first:last] = audio[first:last]
        rise = ((np.arange(split.CROSSFADE) + 0.5) / split.CROSSFADE)[:, None]
        kept[first : first + split.CROSSFADE] *= rise
        kept[last - split.CROSSFADE : last] *= rise[::-1]
    return kept


def swapped(song: Song, swap: dict) -> dict[str, np.ndarray]:
    lead, other = (song.voice(name) for name in (swap["lead"], swap["other"]))
    lead_piece, other_piece = (held(lead, [swap["span"]]), held(other, [swap["span"]]))
    change = other_piece - lead_piece
    return {
        "lead-b": song.stem("dry_lead") + change,
        "harmony-b": song.stem("double_harmony") - change,
    }


def tracks_of(song: Song, plan: dict) -> dict[str, np.ndarray]:
    found = {
        name: song.stem(name)
        for name in STEM_NAMES
        if (song.data.folder / "stems" / plan["id"] / f"{name}.flac").exists()
    }
    for extra in plan.get("beside", []):
        found[extra["file"]] = held(song.voice(extra["track"]), extra["spans"])
    if "swap" in plan:
        found.update(swapped(song, plan["swap"]))
    return found


def rest_db(page: np.ndarray, tracks: list[np.ndarray]) -> float:
    return round(split.relative_db(sum(tracks) - page, page), 1)


def page_errors(song: Song, tracks: dict[str, np.ndarray]) -> dict:
    page = song.page()
    found = {
        "against_the_page_db": rest_db(
            page, [tracks[name] for name in STEM_NAMES if name in tracks]
        )
    }
    if "lead-b" in tracks:
        found["way_b_against_the_page_db"] = rest_db(
            page, [tracks[name] for name in ("lead-b", "harmony-b", "instrumental")]
        )
    return found


def build_song(args: argparse.Namespace, plan: dict) -> dict:
    song = Song(args, plan)
    tracks = {
        name: np.round(samples * FULL_SCALE)
        for name, samples in tracks_of(song, plan).items()
    }
    if (
        max(float(np.abs(samples).max()) for samples in tracks.values())
        >= FULL_SCALE - 1
    ):
        raise SystemExit(f"{plan['id']}: a track would clip")
    written = {
        name: {
            "seconds": check.sounding_seconds(samples),
            "pcm_md5": song.tools.write(
                args.out / "clips" / plan["id"] / f"{name}.flac", samples
            ),
        }
        for name, samples in tracks.items()
    }
    errors = page_errors(
        song, {name: samples / FULL_SCALE for name, samples in tracks.items()}
    )
    return {"id": plan["id"], "tracks": written, **errors}


def sounds(record: dict, name: str) -> str:
    return f"sounds for {record['tracks'][name]['seconds']:.0f} s"


def page_parts(plan: dict, record: dict) -> list[dict]:
    names, about = ({**STEM_NAMES, **plan.get("names", {})}, plan["about"])
    parts = [
        {
            "file": name,
            "name": names[name],
            "kind": "instrumental" if name == "instrumental" else "played",
            "sub": sounds(record, name),
            "about": about[name],
        }
        for name in STEM_NAMES
        if name in record["tracks"]
    ]
    later = [
        {"file": extra["file"], "name": extra["name"], "about": extra["about"]}
        for extra in plan.get("beside", [])
    ]
    later += [
        {"file": name, "name": names[name], "about": about[name]}
        for name in ("lead-b", "harmony-b")
        if "swap" in plan
    ]
    return parts + [
        {
            **part,
            "kind": "beside",
            "sub": f"off at the start, {sounds(record, part['file'])}",
            "off": True,
        }
        for part in later
    ]


def questions_of(plan: dict) -> list[dict]:
    asked = [check.passage_question(plan, question) for question in plan["questions"]]
    if plan.get("ask_clean", True):
        asked.append(
            {
                "id": f"{plan['id']}.clean",
                "text": "Is the song clean in every stem now?",
                "parts": [
                    check.radio("yn"),
                    check.where_text("comment", "what is still wrong, where"),
                ],
            }
        )
    return [
        *asked,
        {
            "id": f"{plan['id']}.notes",
            "text": "Notes",
            "optional": True,
            "parts": [{"kind": "notes"}],
        },
    ]


def page_item(args: argparse.Namespace, plan: dict, record: dict) -> dict:
    source = check.source_item(args.rounds, plan)
    kept = {key: source[key] for key in ("artist", "title", "url", "license")}
    same = f"as on the page of round {plan['round']}, so lead, harmony, backing and instrumental together sound as they did there"  # noqa: E501
    return {
        "id": plan["id"],
        "type": "set",
        "dir": plan["id"],
        "role": plan["role"],
        **kept,
        "window": "the whole song",
        "gains": plan.get("gains", same),
        "cuts": plan["cuts"],
        "notes": source["notes"][:1],
        "parts": page_parts(plan, record),
        "questions": questions_of(plan),
    }


def replaced(path: Path, value) -> None:
    partial = path.with_name(f"{path.name}.part")
    check.write_json(partial, value)
    os.replace(partial, path)


def built_before(args: argparse.Namespace) -> dict[str, tuple[dict, dict]]:
    if not args.only:
        return {}
    records, items = (
        split.read_json(args.records)["songs"],
        split.read_json(args.meta)["items"],
    )
    return {
        record["id"]: (record, item)
        for record, item in zip(records, items, strict=True)
        if record["id"] not in args.only
    }


def built_song(args: argparse.Namespace, song: dict) -> tuple[dict, dict]:
    record = build_song(args, song)
    emit(json.dumps(record), flush=True)
    return (record, page_item(args, song, record))


def build(args: argparse.Namespace) -> None:
    plan, before = (split.read_json(args.plan), built_before(args))
    records, items = zip(
        *(before.get(song["id"]) or built_song(args, song) for song in plan["songs"]),
        strict=False,
    )
    replaced(
        args.records,
        {
            "about": (
                "What split_result.py wrote for the page: each track's "
                "PCM, how long it sounds, and the song's tracks against "
                "the clips of its round's page."
            ),
            "songs": records,
        },
    )
    replaced(args.meta, {**plan["page"], "items": items})


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build the page that plays the songs built by the split "
            "check: their stems, the voices to compare a lead with, "
            "and the questions of plan.json. Plays nothing."
        )
    )
    parser.add_argument(
        "--plan",
        type=Path,
        required=True,
        help="plan.json: the songs, their lines and questions",
    )
    parser.add_argument(
        "--rounds",
        type=Path,
        required=True,
        help="the folder with round-NN/recipe.json and roles.json",
    )
    parser.add_argument(
        "--data",
        type=Path,
        required=True,
        help="the folder with round-N, their clips and stems",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="the page's data folder; clips/<song> are written into it",
    )
    parser.add_argument(
        "--records", type=Path, required=True, help="records.json to write"
    )
    parser.add_argument(
        "--meta", type=Path, required=True, help="the page's metadata to write"
    )
    parser.add_argument(
        "--ffmpeg",
        required=True,
        help="ffmpeg executable; ffprobe is taken from the same folder",
    )
    parser.add_argument(
        "--only",
        nargs="+",
        metavar="ID",
        help=(
            "build only these songs and keep the others as "
            "--records and --meta have them"
        ),
    )
    return parser.parse_args()


if __name__ == "__main__":
    build(parse_args())
