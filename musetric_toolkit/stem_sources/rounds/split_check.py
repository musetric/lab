# ruff: noqa: S603
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from musetric_toolkit.stem_sources.output import emit
from musetric_toolkit.stem_sources.rounds import role_stems, split_roles

RATE = split_roles.RATE
FRAME = split_roles.FRAME
FULL_SCALE = 32768
SILENT_LEAD = "the lead is silent there"
LEAST_SILENT_SHARE = 0.5
UNDECIDED = "undecided"
SAME_SPAN_SECONDS = 1.0


@dataclass(frozen=True)
class Tools:
    ffmpeg: str

    def decoded(self, path: Path) -> np.ndarray:
        command = [
            self.ffmpeg,
            "-v",
            "error",
            "-i",
            str(path),
            "-map",
            "0:a:0",
            "-f",
            "s16le",
            "-c:a",
            "pcm_s16le",
            "-",
        ]
        raw = subprocess.run(command, capture_output=True, check=True).stdout
        return np.frombuffer(raw, "<i2").reshape(-1, 2).astype(np.float64)

    def write(self, path: Path, samples: np.ndarray) -> str:
        data = samples.astype("<i2").tobytes()
        path.parent.mkdir(parents=True, exist_ok=True)
        command = [
            self.ffmpeg,
            "-hide_banner",
            "-nostdin",
            "-v",
            "error",
            "-y",
            "-f",
            "s16le",
            "-ar",
            str(RATE),
            "-ac",
            "2",
            "-i",
            "pipe:0",
            "-map_metadata",
            "-1",
            "-fflags",
            "+bitexact",
            "-flags:a",
            "+bitexact",
            "-c:a",
            "flac",
            "-compression_level",
            str(split_roles.FLAC_LEVEL),
            str(path),
        ]
        subprocess.run(command, input=data, capture_output=True, check=True)
        if self.decoded(path).astype("<i2").tobytes() != data:
            raise SystemExit(f"{path} does not decode to the samples written")
        return hashlib.md5(data, usedforsecurity=False).hexdigest()


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value) -> None:
    path.write_text(
        json.dumps(value, indent=1, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def cut_record(name: str, passages: list[dict], audio: np.ndarray) -> dict:
    power = split_roles.frame_power(audio / FULL_SCALE)
    active = split_roles.active_db(power)
    cuts = [
        split_roles.cut_place(power, active, edge)
        for edge in split_roles.edges_of(passages)
    ]
    split_roles.check_cuts(name, cuts, len(audio))
    return {
        "name": name,
        "active_level_db": round(active, 1),
        "passages": passages,
        "cuts": cuts,
    }


def holds(entry: dict, file: str, middle: float) -> bool:
    if file not in entry["files"]:
        return False
    spans = entry.get("spans")
    return spans is None or any(
        (
            split_roles.seconds_of(start) <= middle <= split_roles.seconds_of(end)
            for start, end in spans
        )
    )


def entry_of(song: dict, file: str, phrase: dict) -> dict:
    middle = (phrase["from_seconds"] + phrase["to_seconds"]) / 2
    found = next(
        (entry for entry in song["passages"] if holds(entry, file, middle)), None
    )
    if found is None:
        raise SystemExit(
            f"{song['id']} {file}: no passage of the plan holds the phrase at {split_roles.clock(middle)}"  # noqa: E501
        )
    return found


def undecided_track(song: dict, file: str) -> str:
    return next(
        track["id"] for track in song["tracks"] if file in track.get("undecided", [])
    )


def passages_of(song: dict, file: str, phrases: list[dict]) -> list[dict]:
    found = []
    for phrase in phrases:
        entry = entry_of(song, file, phrase)
        same = {
            "role": entry.get("role") or undecided_track(song, file),
            "why": entry.get("why") or entry["question"],
        }
        near = found and phrase["from_seconds"] - found[-1]["to"] <= SAME_SPAN_SECONDS
        if (
            near
            and found[-1]["role"] == same["role"]
            and (found[-1]["why"] == same["why"])
        ):
            found[-1]["to"] = phrase["to_seconds"]
        else:
            found.append(
                {"from": phrase["from_seconds"], "to": phrase["to_seconds"], **same}
            )
    return found


def joined(passages: list[dict]) -> list[dict]:
    kept = []
    for passage in passages:
        if kept and kept[-1]["role"] == passage["role"]:
            kept[-1]["to"] = passage["to"]
        else:
            kept.append({key: passage[key] for key in ("from", "to", "role")})
    return kept


def silent_share(
    power: np.ndarray, silences: list[tuple[int, int]], passage: dict
) -> float:
    start, end = (round(passage["from"] * 100), round(passage["to"] * 100))
    sounding = (
        split_roles.levels_db(power)
        >= split_roles.active_db(power) - split_roles.TRACK_SOUNDING_WITHIN_DB
    )
    silent = np.zeros(len(power), bool)
    for first, last in silences:
        silent[first:last] = True
    return float(
        (sounding & silent)[start:end].sum() / max(sounding[start:end].sum(), 1)
    )


def check_silence(
    where: str, power: np.ndarray, silences: list[tuple[int, int]], passages: list[dict]
) -> None:
    for passage in passages:
        if passage["why"] != SILENT_LEAD:
            continue
        passage["lead_silent_share"] = round(silent_share(power, silences, passage), 2)
        if passage["lead_silent_share"] < LEAST_SILENT_SHARE:
            raise SystemExit(
                f"{where} at {split_roles.clock(passage['from'])}: the lead is silent in {passage['lead_silent_share']:.0%} of it"  # noqa: E501
            )


@dataclass(frozen=True)
class Folder:
    tools: Tools
    path: Path
    samples: int

    def audio(self, file: str) -> np.ndarray:
        found = self.tools.decoded(self.path / f"{file}.flac")[: self.samples]
        return np.pad(found, ((0, self.samples - len(found)), (0, 0)))

    def whole(self, files: list[str]) -> np.ndarray:
        return sum((self.audio(file) for file in files), np.zeros((self.samples, 2)))


def open_folder(tools: Tools, data: Path, song: dict) -> Folder:
    path = data / f"round-{song['round']}" / "clips" / song["id"]
    samples = max(
        len(tools.decoded(path / f"{file}.flac"))
        for track in song["tracks"]
        for file in track["files"]
    )
    if "end" in song:
        samples = min(samples, round(split_roles.seconds_of(song["end"]) * RATE))
    return Folder(tools, path, samples)


def track_files(song: dict, name: str) -> list[str]:
    return next((track["files"] for track in song["tracks"] if track["id"] == name), [])


def parts_of(song: dict) -> list[str]:
    return [file for track in song["tracks"] for file in track.get("undecided", [])]


def split_parts(
    folder: Folder, song: dict, phrases: dict, tracks: dict[str, np.ndarray]
) -> list[dict]:
    lead = split_roles.frame_power(folder.whole(track_files(song, "lead")) / FULL_SCALE)
    silences = role_stems.lead_silences(lead, split_roles.active_db(lead))
    records = []
    for file in parts_of(song):
        audio = folder.audio(file)
        passages = passages_of(song, file, phrases[file])
        check_silence(
            f"{song['id']} {file}",
            split_roles.frame_power(audio / FULL_SCALE),
            silences,
            passages,
        )
        record = cut_record(file, joined(passages), audio)
        split_roles.add_track(tracks, audio, record)
        records.append({**record, "passages": passages})
    return records


def largest_error(folder: Folder, song: dict, tracks: dict[str, np.ndarray]) -> float:
    files = [file for track in song["tracks"] for file in track["files"]] + parts_of(
        song
    )
    return float(np.abs(sum(tracks.values()) - folder.whole(files)).max())


def sounding_seconds(samples: np.ndarray) -> float:
    power = split_roles.frame_power(samples / FULL_SCALE)
    levels = split_roles.levels_db(power)
    return round(
        float(
            (levels > split_roles.active_db(power) - split_roles.LOUD_WITHIN_DB).sum()
            / 100
        ),
        1,
    )


def build_song(
    tools: Tools, args: argparse.Namespace, song: dict, phrases: dict
) -> dict:
    folder = open_folder(tools, args.data, song)
    tracks = {track["id"]: folder.whole(track["files"]) for track in song["tracks"]}
    parts = split_parts(folder, song, phrases, tracks) if parts_of(song) else []
    tracks = {name: np.round(samples) for name, samples in tracks.items()}
    if (
        max(float(np.abs(samples).max()) for samples in tracks.values())
        >= FULL_SCALE - 1
    ):
        raise SystemExit(f"{song['id']}: a track would clip")
    empty = [name for name, samples in tracks.items() if not samples.any()]
    if empty:
        raise SystemExit(f"{song['id']}: nothing sounds in {', '.join(empty)}")
    written = {
        name: {
            "seconds": sounding_seconds(samples),
            "pcm_md5": tools.write(
                args.out / "clips" / song["id"] / f"{name}.flac", samples
            ),
        }
        for name, samples in tracks.items()
    }
    return {
        "id": song["id"],
        "samples": folder.samples,
        "tracks": written,
        "largest_error_steps": round(largest_error(folder, song, tracks), 3),
        "parts": parts,
    }


def spoken(names: list[str]) -> str:
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"


def page_clock(seconds: float) -> str:
    return f"{int(seconds + 0.5) // 60}:{int(seconds + 0.5) % 60:02d}"


def wide_spans(spans: list[tuple[float, float]]) -> list[tuple[float, float]]:
    kept = []
    for start, end in sorted(spans):
        if kept and start <= kept[-1][1] + SAME_SPAN_SECONDS:
            kept[-1] = (kept[-1][0], max(kept[-1][1], end))
        else:
            kept.append((start, end))
    return kept


def times(spans: list[tuple[float, float]]) -> str:
    return ", ".join(
        (
            f"{page_clock(start)} to {page_clock(end)}"
            for start, end in wide_spans(spans)
        )
    )


def spans_of(
    record: dict, files: list[str], role: str, why: str
) -> list[tuple[float, float]]:
    return [
        (passage["from"], passage["to"])
        for part in record["parts"]
        if part["name"] in files
        for passage in part["passages"]
        if passage["role"] == role and passage["why"] == why
    ]


def settled_line(entry: dict, record: dict, names: dict[str, str]) -> str:
    files = spoken([names[file] for file in entry["files"]])
    where = (
        f"{files} at {times(spans_of(record, entry['files'], entry['role'], entry['why']))}"  # noqa: E501
        if "spans" in entry
        else f"the rest of {files}"
    )
    return f"In {entry['role']}: {where}. Why: {entry['why']}."


def whole_lines(song: dict, names: dict[str, str]) -> list[str]:
    return [
        f"In {name}: {spoken([names[file] for file in track_files(song, name)])}, whole. Why: your answers in round {song['round']}."  # noqa: E501
        for name in ("harmony", "backing")
        if track_files(song, name)
    ]


def cut_lines(song: dict, record: dict, names: dict[str, str]) -> list[str]:
    asked = [
        (passage["from"], passage["to"])
        for part in record["parts"]
        for passage in part["passages"]
        if passage["role"].startswith(UNDECIDED)
    ]
    return (
        whole_lines(song, names)
        + [
            settled_line(entry, record, names)
            for entry in song["passages"]
            if "role" in entry
        ]
        + [
            f"Not decided, for you to say: {times(asked)}. There the voices play in the tracks named undecided."  # noqa: E501
        ]
    )


def note_lines(song: dict, record: dict, names: dict[str, str]) -> list[str]:
    lines = [
        f"{track['name']}: {spoken([names[file] for file in track['files']])}, whole."
        for track in song["tracks"]
        if track["files"] and track["id"] != "instrumental"
    ]
    for part in record["parts"]:
        spans = [
            f"{split_roles.clock(passage['from'])} to {split_roles.clock(passage['to'])} "  # noqa: E501
            + (
                f"question {passage['why'][1:]}"
                if passage["role"].startswith(UNDECIDED)
                else passage["role"]
            )
            for passage in part["passages"]
        ]
        lines.append(f"{names[part['name']]}: {'; '.join(spans)}.")
    return lines


def radio(options: str) -> dict:
    return {"kind": "radio", "options": options}


def where_text(label: str, placeholder: str) -> dict:
    return {
        "kind": "text",
        "label": label,
        "placeholder": placeholder,
        "optional": True,
    }


def comment() -> dict:
    return where_text("comment", "")


def passage_question(song: dict, asked: dict) -> dict:
    question = {
        "id": f"{song['id']}.{asked['id']}",
        "text": asked["text"],
        "at": [split_roles.seconds_of(time) for time in asked["at"]],
        "parts": [
            radio(asked["options"]),
            where_text(*asked["note"]) if "note" in asked else comment(),
        ],
    }
    if asked.get("optional"):
        question["optional"] = True
    return question


def song_questions(song: dict) -> list[dict]:
    found = [passage_question(song, asked) for asked in song["questions"]]
    if song.get("standard", True):
        found += [
            {
                "id": f"{song['id']}.wrong",
                "text": (
                    "Leaving the undecided passages aside, is there "
                    "anything in the wrong track?"
                ),
                "parts": [
                    radio("yn"),
                    where_text(
                        "where: which track, at which seconds",
                        "a harmony phrase in backing at 1:24",
                    ),
                ],
            },
            {
                "id": f"{song['id']}.clean",
                "text": (
                    "Once the undecided passages go where you say, is the "
                    "song clean?"
                ),
                "parts": [radio("yn"), comment()],
            },
        ]
    return found + [  # noqa: RUF005
        {
            "id": f"{song['id']}.notes",
            "text": "Notes",
            "optional": True,
            "parts": [{"kind": "notes"}],
        }
    ]


def about_track(song: dict, track: dict, names: dict[str, str]) -> str:
    settled = any(
        entry.get("role") == track["id"] for entry in song.get("passages", [])
    )
    return spoken(
        [names[file] for file in track["files"] + track.get("undecided", [])]
        + ["the passages named above"] * settled
    )


def page_item(song: dict, record: dict, source: dict) -> dict:
    names = {part["file"]: part["name"] for part in source["parts"]}
    kept = {key: source[key] for key in ("artist", "title", "url", "license")}
    seconds = {name: track["seconds"] for name, track in record["tracks"].items()}
    parts = [
        {
            "file": track["id"],
            "name": track["name"],
            "kind": track["kind"],
            "sub": f"sounds for {seconds[track['id']]:.0f} s",
            "about": about_track(song, track, names),
        }
        for track in song["tracks"]
    ]
    return {
        "id": song["id"],
        "type": "set",
        "dir": song["id"],
        "role": "song: its tracks after the split" if record["parts"] else "song",
        **kept,
        "window": f"0:00 to {song['end']}" if "end" in song else "the whole song",
        "gains": f"as on the page of round {song['round']}, so all tracks together sound as they did there",  # noqa: E501
        "cuts": [song["about"]] if "about" in song else cut_lines(song, record, names),
        "notes": note_lines(song, record, names) + source["notes"][:1],
        "parts": parts,
        "questions": song_questions(song),
    }


def check_plan(song: dict) -> None:
    asked = {
        entry["question"] for entry in song.get("passages", []) if "question" in entry
    }
    listed = {question["id"] for question in song["questions"]}
    if asked - listed or (
        parts_of(song) and listed - asked - set(song.get("without_passage", []))
    ):
        raise SystemExit(
            f"{song['id']}: the questions and the passages of the plan differ: {sorted(asked ^ listed)}"  # noqa: E501
        )


def source_item(rounds: Path, song: dict) -> dict:
    meta = read_json(rounds / f"round-{song['round']:02d}" / "listen-meta.json")
    return next(item for item in meta["items"] if item["id"] == song["id"])


def build(args: argparse.Namespace) -> None:
    plan, phrases, tools = (
        read_json(args.plan),
        read_json(args.phrases),
        Tools(args.ffmpeg),
    )
    records = []
    for song in plan["songs"]:
        check_plan(song)
        records.append(build_song(tools, args, song, phrases.get(song["id"], {})))
        emit(
            song["id"],
            {name: track["seconds"] for name, track in records[-1]["tracks"].items()},
            "largest error",
            records[-1]["largest_error_steps"],
            flush=True,
        )
    items = [
        page_item(song, record, source_item(args.rounds, song))
        for song, record in zip(plan["songs"], records, strict=False)
    ]
    write_json(
        args.records,
        {
            "about": (
                "What split_check.py wrote for the page: the passages "
                "of every part, the cuts between them, and each track's "
                "PCM."
            ),
            "songs": records,
        },
    )
    write_json(args.meta, {**plan["page"], "items": items})


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build the page that checks the split of drifting parts"
    )
    parser.add_argument(
        "--plan",
        type=Path,
        required=True,
        help="plan.json: what is settled, what is asked and the tracks",
    )
    parser.add_argument(
        "--phrases", type=Path, required=True, help="phrases.json of part_roles.py read"
    )
    parser.add_argument(
        "--rounds",
        type=Path,
        required=True,
        help="folder with round-NN/listen-meta.json",
    )
    parser.add_argument(
        "--data",
        type=Path,
        required=True,
        help="folder with round-N/clips/<song>/<file>.flac",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="data folder of the page; clips/<song> are written into it",
    )
    parser.add_argument(
        "--records", type=Path, required=True, help="records.json to write"
    )
    parser.add_argument(
        "--meta", type=Path, required=True, help="the page's metadata to write"
    )
    parser.add_argument("--ffmpeg", required=True)
    return parser.parse_args()


if __name__ == "__main__":
    build(parse_args())
