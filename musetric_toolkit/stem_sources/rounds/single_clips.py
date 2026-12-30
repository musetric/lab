from __future__ import annotations

import argparse
import json
import time
from hashlib import sha256
from pathlib import Path

import numpy as np

from musetric_toolkit.stem_sources.locations import STEM_PROJECT
from musetric_toolkit.stem_sources.output import emit
from musetric_toolkit.stem_sources.rounds.place_clips import (
    LOUDNESS,
    PEAK,
    loudness,
    write,
)
from musetric_toolkit.stem_training import pitch
from musetric_toolkit.stem_training.pitch import (
    CLIMB,
    HOP,
    JUMP,
    ONE_PITCH,
    QUIET,
    SAME_TONE,
    SHORTEST_TONE,
    yin,
)
from musetric_toolkit.stem_training.separate import DATA
from musetric_toolkit.stem_training.song_unet import RATE
from musetric_toolkit.stem_training.voice_levels import read

ROOT = STEM_PROJECT
FADE, PAUSE, EVEN = (round(0.01 * RATE), 0.5, 0.05)
SETS = "sets"
SIDES = {"left": 0, "right": 1}


def singing(wave: np.ndarray) -> np.ndarray:
    pitch, unclear, level = yin(wave)
    clear = (level > QUIET * level.max()) & (unclear < ONE_PITCH)
    cents, marks, start = (
        1200 * np.log2(np.maximum(pitch, 1) / 55),
        np.zeros(len(pitch)),
        None,
    )
    for at in range(len(cents) + 1):
        sounds = at < len(cents) and clear[at]
        if start is not None and (
            not (sounds and abs(cents[at] - cents[at - 1]) < SAME_TONE)
        ):
            if at - start >= SHORTEST_TONE:
                step = np.abs(cents[start + 2 : at] - cents[start : at - 2])
                marks[start:at] = 1
                marks[start + 1 : at - 1] += (step > CLIMB) & (step < JUMP)
            start = None
        if start is None and sounds:
            start = at
    return marks


def sounding(wave: np.ndarray) -> np.ndarray:
    level = yin(wave)[2]
    return (level > QUIET * level.max()).astype(float)


COUNTS = {"singing": singing, "sounding": sounding}


def best_window(wave: np.ndarray, count: str, limit: float) -> tuple[int, float]:
    marks, length = (COUNTS[count](wave), round(limit * pitch.RATE / HOP))
    if len(marks) <= length:
        return (0, round(float(marks.mean()), 3) if len(marks) else 0.0)
    whole = np.concatenate([[0], np.cumsum(marks)])
    sums = whole[length:] - whole[:-length]
    return (
        int(sums.argmax()) * HOP * RATE // pitch.RATE,
        round(float(sums.max() / length), 3),
    )


def faded(sound: np.ndarray) -> np.ndarray:
    slope = np.linspace(0, 1, FADE, dtype=np.float32)
    sound = sound.copy()
    sound[:, :FADE] *= slope
    sound[:, -FADE:] *= slope[::-1]
    return sound


def piece_of(source: dict, item: dict) -> tuple[np.ndarray, dict]:
    path = DATA / source["path"]
    digest = sha256(path.read_bytes()).hexdigest()
    if source.setdefault("sha256", digest) != digest:
        raise SystemExit(f"{item['id']}: {path} is not the file that was written down")
    sound = read(path).numpy()
    if "side" in source:
        sound = np.repeat(sound[SIDES[source["side"]]][None], 2, 0)
    first, last = (
        round(second * RATE)
        for second in source.get("between", [0, sound.shape[1] / RATE])
    )
    sound, limit = (sound[:, first:last], source.get("limit", item["limit"]))
    start, told = (0, {})
    if "count" in item:
        mono = (
            sound.mean(0)[: sound.shape[1] // 4 * 4]
            .reshape(-1, 4)
            .mean(1)
            .astype(np.float64)
        )
        start, share = best_window(mono, item["count"], limit)
        told = {item["count"]: share}
    end = min(sound.shape[1], start + round(limit * RATE))
    return (
        faded(sound[:, start:end]),
        {
            "path": source["path"],
            "sha256": digest,
            "from": round((first + start) / RATE, 3),
            "to": round((first + end) / RATE, 3),
            **told,
        },
    )


def file_of(item: dict) -> str:
    return item.get("file", item["id"])


def decibels(value: float, unit: str) -> str:
    return f"{('-' if value < 0 else '')}{abs(value):.1f} {unit}"


def lone_clip(item: dict, folder: Path) -> dict:
    sounds, pieces, at = ([], [], 0)
    for source in item["sources"]:
        sound, piece = piece_of(dict(source), item)
        if item.get("even"):
            sound = sound * EVEN / max(float(np.sqrt((sound**2).mean())), 1e-06)
        if sounds:
            sounds.append(np.zeros((2, round(PAUSE * RATE)), np.float32))
            at += sounds[-1].shape[1]
        pieces.append(
            {
                "at": round(at / RATE, 2),
                **({"part": source["part"]} if "part" in source else {}),
                **piece,
            }
        )
        sounds.append(sound)
        at += sound.shape[1]
    clip, path = (np.concatenate(sounds, 1), folder / f"{file_of(item)}.flac")
    clip = clip * min(1.0, 0.99 / float(np.abs(clip).max()))
    write(path, clip)
    gain = min(
        10 ** ((LOUDNESS - loudness(path)) / 20), PEAK / float(np.abs(clip).max())
    )
    digest = write(path, clip * gain)
    return {
        "seconds": round(clip.shape[1] / RATE, 2),
        "lufs": round(loudness(path), 1),
        "sha256": digest,
        "pieces": pieces,
    }


def pair_of_clips(item: dict, folder: Path) -> dict:
    solo, piece = piece_of(dict(item["sources"][0]), item)
    band, summed = (np.zeros_like(solo), [])
    for source in item["band"]:
        path = DATA / source["path"]
        digest = sha256(path.read_bytes()).hexdigest()
        if source.get("sha256", digest) != digest:
            raise SystemExit(
                f"{item['id']}: {path} is not the file that was written down"
            )
        first = round(piece["from"] * RATE)
        cut = read(path).numpy()[:, first : first + band.shape[1]]
        band[:, : cut.shape[1]] += cut
        summed.append({"path": source["path"], "sha256": digest})
    band, into = (faded(band), folder / SETS / item["id"])
    into.mkdir(parents=True, exist_ok=True)
    both = into / "solo.flac"
    peak = max(float(np.abs(sound).max()) for sound in (solo, band, solo + band))
    write(both, (solo + band) * 0.99 / peak)
    gain = min(0.99 / peak * 10 ** ((LOUDNESS - loudness(both)) / 20), PEAK / peak)
    digests = {
        name: write(into / f"{name}.flac", sound * gain)
        for name, sound in (("solo", solo), ("band", band))
    }
    return {
        "seconds": round(solo.shape[1] / RATE, 2),
        "gain": round(20 * float(np.log10(gain)), 2),
        "lufs": {name: round(loudness(into / f"{name}.flac"), 1) for name in digests},
        "sha256": digests,
        "pieces": [{"at": 0, **piece}],
        "band": summed,
    }


def clock(second: float) -> str:
    return f"{int(second // 60)}:{second % 60:04.1f}"


def page_item(item: dict, told: dict, questions: list[dict]) -> dict:
    pieces = told["pieces"]
    window = (
        f"{clock(pieces[0]['from'])}-{clock(pieces[0]['to'])}"
        if len(pieces) == 1
        else f"{len(pieces)} takes one after another"
    )
    notes = (
        [", ".join(f"{clock(piece['at'])} {piece['part']}" for piece in pieces)]
        if len(pieces) > 1
        else []
    )
    shown = {
        **{name: item[name] for name in ("role", "artist", "title", "url", "license")},
        "window": window,
        "source": item["source"],
        "notes": notes + item.get("notes", []),
    }
    if "band" in item:
        files = {"solo": item["sources"], "band": item["band"]}
        parts = [
            {
                "file": name,
                "name": item["names"][name],
                "kind": name,
                "sub": decibels(told["lufs"][name], "LUFS"),
                "about": ("the sum of " if len(files[name]) > 1 else "")
                + ", ".join(f"`{Path(source['path']).name}`" for source in files[name]),
            }
            for name in files
        ]
        return {
            "id": item["id"],
            "type": "set",
            "dir": item["id"],
            **shown,
            "gains": f"both tracks {decibels(told['gain'], 'dB')}, every file as it is",
            "parts": parts,
            "questions": [],
        }
    return {
        "id": item["id"],
        "type": "clip",
        "file": file_of(item),
        **shown,
        "questions": [
            {**question, "id": f"{item['id']}.{question['id']}"}
            for question in questions
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Cut one clip of a single player or singer for every "
            "item of a round's singles.json, at one loudness, and "
            "write the round's listen-meta.json. The place of a "
            "clip is where most frames count: 'singing' counts held "
            "and gliding tones, 'sounding' the frames that are not "
            "a pause. An item of several takes lays them one after "
            "another. An item marked 'even' brings its takes to one "
            "level first. An item's 'file' names its clip where "
            "that is not its id, so a clip that is on a page stays "
            "as it is while another one is cut for the same item. "
            "An item with a band becomes two tracks, the solo and "
            "the sum of the band's files, at one gain. Where a "
            "round asks different things of different items, its "
            "questions are lists by name and an item's 'ask' names "
            "its own."
        )
    )
    parser.add_argument(
        "round",
        type=Path,
        help="the round's folder in the repository, with singles.json",
    )
    parser.add_argument("data", type=Path, help="the round's data folder")
    args = parser.parse_args()
    spec = json.loads((args.round / "singles.json").read_text(encoding="utf-8"))
    told_path = args.data / "work" / "clips.json"
    told_path.parent.mkdir(parents=True, exist_ok=True)
    told = (
        json.loads(told_path.read_text(encoding="utf-8")) if told_path.exists() else {}
    )
    for item in spec["items"]:
        asked = sha256(
            json.dumps(
                [
                    item["sources"],
                    item["limit"],
                    item.get("count"),
                    *([item["band"]] if "band" in item else []),
                ],
                sort_keys=True,
            ).encode()
        ).hexdigest()
        if told.get(item["id"], {}).get("asked") == asked:
            continue
        cut = pair_of_clips if "band" in item else lone_clip
        told[item["id"]] = {"asked": asked, **cut(item, args.data / "clips")}
        told_path.write_text(json.dumps(told, indent=1) + "\n", encoding="utf-8")
        emit(
            time.strftime("%H:%M:%S"),
            item["id"],
            item["artist"],
            told[item["id"]]["seconds"],
            "s",
            told[item["id"]]["lufs"],
            "LUFS",
            [piece.get(item.get("count", "")) for piece in told[item["id"]]["pieces"]],
            flush=True,
        )
    meta = {
        **{name: spec[name] for name in ("title", "summary_title", "options")},
        "part_kinds": spec.get("part_kinds", {}),
        "items": [
            page_item(
                item,
                told[item["id"]],
                spec["questions"][item["ask"]] if "ask" in item else spec["questions"],
            )
            for item in spec["items"]
        ],
    }
    (args.round / "listen-meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=1) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    emit(
        f"{len(spec['items'])} items, {sum(told[item['id']]['seconds'] for item in spec['items']) / 60:.1f} min",  # noqa: E501
        flush=True,
    )


if __name__ == "__main__":
    main()
