from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import musetric_toolkit.stem_sources.rounds.lead_in_mix as published
import musetric_toolkit.stem_sources.rounds.split_result as result
from musetric_toolkit.stem_sources.output import emit

check, split = (result.check, result.split)
BEFORE_SECONDS = 8
SAME_WITHIN_STEPS = 0.5
BAND = "instrumental"
VOICES = ("voice-1", "voice-2")
OTHERS = "other-voices"
ORDER = (*VOICES, OTHERS, BAND)


def seconds_of(edge: str) -> float:
    return split.seconds_of(edge)


def place_text(plan: dict) -> str:
    return " to ".join(check.page_clock(seconds_of(edge)) for edge in plan["place"])


def clips_of(args: argparse.Namespace, plan: dict) -> Path:
    return args.data / f"round-{plan['round']}" / "clips" / plan["song"]


def files_of(plan: dict) -> dict[str, list[str]]:
    found = {
        **{name: [file] for name, file in zip(VOICES, plan["voices"], strict=False)},
        OTHERS: plan.get("others", []),
        BAND: [BAND],
    }
    return {name: files for name, files in found.items() if files}


def gains_over_band(
    mix: np.ndarray, lag: int, tracks: dict[str, np.ndarray], start: int, end: int
) -> tuple[dict, float]:
    fitted, page, left = published.levels_at(mix, lag, tracks, start, end)
    gains = {
        name: 10 * float(np.log10(fitted[name] / page[name]))
        for name in fitted
        if page[name] > 0
    }
    return ({name: gain - gains[BAND] for name, gain in gains.items()}, left)


def published_gains(
    args: argparse.Namespace, plan: dict, files: list[str]
) -> tuple[dict[str, float], float]:
    round_folder = args.data / f"round-{plan['round']}"
    tracks = {
        name: published.decoded(args, clips_of(args, plan) / f"{name}.flac")
        for name in files
        if name not in plan.get("not_in_mix", [])
    }
    mix = published.decoded(args, round_folder / plan["mix"])
    count = min(len(track) for track in tracks.values())
    tracks = {name: track[:count] for name, track in tracks.items()}
    lag = published.lag_of(mix, sum(tracks.values()))
    start, end = (round(seconds_of(edge) * published.RATE) for edge in plan["place"])
    there, left = gains_over_band(mix, lag, tracks, start, end)
    whole = (
        {}
        if there.keys() == tracks.keys()
        else gains_over_band(
            mix, lag, tracks, max(0, -lag), min(count, len(mix) - lag)
        )[0]
    )
    return ({**dict.fromkeys(files, 0.0), **whole, **there}, left)


def place_record(args: argparse.Namespace, plan: dict) -> dict:
    tools, groups = (check.Tools(args.ffmpeg), files_of(plan))
    files = [file for group in groups.values() for file in group]
    present = {path.stem for path in clips_of(args, plan).glob("*.flac")}
    if set(files) != present:
        raise SystemExit(
            f"{plan['id']}: the plan and the page of the round differ: {sorted(set(files) ^ present)}"  # noqa: E501
        )
    gains, left = (
        published_gains(args, plan, files)
        if "mix" in plan
        else (dict.fromkeys(files, 0.0), None)
    )
    audio = {
        file: tools.decoded(clips_of(args, plan) / f"{file}.flac") for file in files
    }
    count = max(len(samples) for samples in audio.values())
    tracks = {}
    for name, group in groups.items():
        whole = np.zeros((count, 2))
        for file in group:
            whole[: len(audio[file])] += audio[file] * 10 ** (gains[file] / 20)
        tracks[name] = np.round(whole)
    loudest = max(float(np.abs(samples).max()) for samples in tracks.values())
    if loudest >= check.FULL_SCALE - 1:
        raise SystemExit(f"{plan['id']}: a track would clip")
    written = {
        name: {
            "files": groups[name],
            "seconds": check.sounding_seconds(samples),
            "pcm_md5": tools.write(
                args.out / "clips" / plan["id"] / f"{name}.flac", samples
            ),
        }
        for name, samples in tracks.items()
    }
    record = {"id": plan["id"], "tracks": written}
    if left is not None:
        record |= {
            "gains_db": {file: round(gain, 1) for file, gain in gains.items()},
            "not_explained_db": round(left, 1),
        }
    return record


def place_parts(plan: dict, record: dict) -> list[dict]:
    names = {
        VOICES[0]: "voice 1",
        VOICES[1]: "voice 2",
        OTHERS: "other voices",
        BAND: "instrumental",
        **plan.get("names", {}),
    }
    level = (
        "its level is that of the published song"
        if "mix" in plan
        else f"its level is that of the page of round {plan['round']}"
    )
    about = {name: level for name in ORDER}
    about[OTHERS] = f"every other voice of the song in one track; {level}"
    about |= plan.get("about", {})
    return [
        {
            "file": name,
            "name": names[name],
            "kind": BAND if name == BAND else "played",
            "about": about[name],
        }
        for name in ORDER
        if name in record["tracks"]
    ]


def place_item(args: argparse.Namespace, plan: dict, record: dict) -> dict:
    source = check.source_item(
        args.rounds, {"round": plan["round"], "id": plan["song"]}
    )
    start = max(0, int(seconds_of(plan["place"][0])) - BEFORE_SECONDS)
    asked = {
        "id": f"{plan['id']}.who",
        "text": f"Who leads from {place_text(plan)}?",
        "at": [start],
        "parts": [check.radio(plan["options"]), check.comment()],
    }
    notes = {
        "id": f"{plan['id']}.notes",
        "text": "Notes",
        "optional": True,
        "parts": [{"kind": "notes"}],
    }
    return {
        "id": plan["id"],
        "type": "set",
        "dir": plan["id"],
        "role": "who leads here",
        **{key: source[key] for key in ("artist", "title", "url", "license")},
        "window": "the whole song",
        "gains": plan["gains"],
        "cuts": plan["cuts"],
        "notes": source["notes"][:1],
        "parts": place_parts(plan, record),
        "questions": [asked, notes],
    }


def alone_record(args: argparse.Namespace, plan: dict) -> dict:
    song = result.Song(args, {**plan, "id": plan["song"]})
    apart = (
        float(np.abs(song.stem(plan["alone_stem"]) - song.voice(plan["alone"])).max())
        * check.FULL_SCALE
    )
    if apart > SAME_WITHIN_STEPS:
        raise SystemExit(
            f"{plan['id']}: the stem {plan['alone_stem']} holds more than {plan['alone']}"  # noqa: E501
        )
    written = {}
    for track in plan["tracks"]:
        samples = np.round(song.stem(track["stem"]) * check.FULL_SCALE)
        written[track["file"]] = {
            "seconds": check.sounding_seconds(samples),
            "pcm_md5": song.tools.write(
                args.out / "clips" / plan["id"] / f"{track['file']}.flac", samples
            ),
        }
    return {"id": plan["id"], "tracks": written}


def alone_item(args: argparse.Namespace, plan: dict, record: dict) -> dict:
    source = check.source_item(
        args.rounds, {"round": plan["round"], "id": plan["song"]}
    )
    parts = [
        {
            "file": track["file"],
            "name": track["name"],
            "kind": "beside" if track.get("off") else "played",
            "sub": ("off at the start, " if track.get("off") else "")
            + result.sounds(record, track["file"]),
            "about": track["about"],
            **({"off": True} if track.get("off") else {}),
        }
        for track in plan["tracks"]
    ]
    return {
        "id": plan["id"],
        "type": "set",
        "dir": plan["id"],
        "role": plan["role"],
        **{key: source[key] for key in ("artist", "title", "url", "license")},
        "window": "the whole song",
        "gains": plan["gains"],
        "cuts": plan["cuts"],
        "notes": source["notes"][:1],
        "parts": parts,
        "questions": result.questions_of({**plan, "ask_clean": False}),
    }


def built_item(args: argparse.Namespace, plan: dict) -> tuple[dict, dict]:
    if plan["kind"] == "stems":
        return result.built_song(args, plan)
    record, item = {
        "place": (place_record, place_item),
        "alone": (alone_record, alone_item),
    }[plan["kind"]]
    made = record(args, plan)
    emit(json.dumps(made), flush=True)
    return (made, item(args, plan, made))


def build(args: argparse.Namespace) -> None:
    plan, before = (split.read_json(args.plan), result.built_before(args))
    records, items = zip(
        *(
            before.get(entry["id"]) or built_item(args, entry)
            for entry in plan["items"]
        ),
        strict=False,
    )
    result.replaced(
        args.records,
        {
            "about": (
                "What lead_check.py wrote for the page: each track's "
                "files, PCM and how long it sounds; the gain of each "
                "file over its round's page, the instrumental kept; and "
                "what the fit to the published song leaves at the place "
                "asked about."
            ),
            "songs": records,
        },
    )
    result.replaced(args.meta, {**plan["page"], "items": items})


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build the page that asks who leads at the places of "
            "the lead audit, and plays rebuilt songs with their "
            "stems. Plays nothing."
        )
    )
    parser.add_argument(
        "--plan",
        type=Path,
        required=True,
        help="plan.json: the places, the songs, their lines and questions",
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
        help="the folder with round-N, their clips, stems and originals",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="the page's data folder; clips/<item> are written into it",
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
            "build only these items and keep the others as "
            "--records and --meta have them"
        ),
    )
    return parser.parse_args()


if __name__ == "__main__":
    build(parse_args())
