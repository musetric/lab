from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfilt

from musetric_toolkit.stem_sources.clean.bank import (
    held_noises,
    new_to_the_networks,
    only_to_hear,
)
from musetric_toolkit.stem_sources.eyes import clean_floor, pauses
from musetric_toolkit.stem_sources.eyes.pause_noise import cleaner_tests
from musetric_toolkit.stem_sources.locations import STEM_PROJECT
from musetric_toolkit.stem_sources.output import emit

HERE = STEM_PROJECT / "tools" / "eyes"
CHECK, KINDS = (
    HERE.parent / "train" / "check_songs.json",
    HERE.parent / "train" / "kinds.json",
)
KNOCKS, BESIDE_KNOCK, LEAST_PART = (("knock", "click", "rustle"), 0.15, 1.0)
RESTS_DB, MOST_OF_ONE, LOUDEST_DB = ((-82.0, -30.0), 3, -65.0)
HEARD_HZ, OVER_HZ, SILENT = ((40, 16000), (16000, 22050), 1e-11)


def without(
    parts: list[list[float]], places: list[tuple[float, float]]
) -> list[list[float]]:
    for low, high in sorted(places):
        parts = [
            piece
            for start, end in parts
            for piece in ([start, min(end, low)], [max(start, high), end])
            if piece[1] - piece[0] > 0
        ]
    return [
        [round(start, 2), round(end, 2)]
        for start, end in parts
        if end - start >= LEAST_PART
    ]


def kept_back() -> set[str]:
    return {*held_noises(), *new_to_the_networks(), *only_to_hear()}


def measured(file: str, parts: list[list[float]]) -> tuple[float, float, float]:
    wave, rate = clean_floor.read(pauses.DATA / file)
    wave = wave.mean(1)
    loud = pauses.noise.loudness(wave)
    kept = np.concatenate(
        [wave[round(start * rate) : round(end * rate)] for start, end in parts]
    )
    power = clean_floor.powers(kept)
    heard, over = (
        power[:, (low <= clean_floor.HERTZ) & (high > clean_floor.HERTZ)].sum(1)
        for low, high in (HEARD_HZ, OVER_HZ)
    )
    awake = heard > SILENT
    quietest = heard <= np.percentile(heard[awake], 2)

    def told(level):
        return round(float(10 * np.log10(level / loud + 1e-14)), 1)

    return (
        told(np.percentile(heard[awake], 2)),
        told(np.median(over[awake & quietest])),
        round(float((heard > loud * 0.001).sum()) * clean_floor.HOP / rate, 1),
    )


def in_rests(wave: np.ndarray, loud: float) -> tuple[float, float]:
    size = clean_floor.RATE // 100
    level = 10 * np.log10(
        np.square(
            sosfilt(butter(4, 40, "highpass", fs=clean_floor.RATE, output="sos"), wave)[
                : len(wave) // size * size
            ].reshape(-1, size)
        ).mean(1)
        / loud
        + 1e-14
    )
    rests = level[(level < RESTS_DB[1]) & (level > RESTS_DB[0])]
    return (
        round(float(np.percentile(rests, 10)), 1),
        round(float((level > RESTS_DB[1]).sum()) / 100, 1),
    )


def solo_rows(marks: list[dict], tracks: list[dict], how: str) -> list[dict]:
    known = {
        solo["name"]: (solo["name"], solo["kind"], solo["player"], solo)
        for solo in json.loads(KINDS.read_text(encoding="utf-8"))["solos"]
    }
    players = {song["song"]: ", ".join(song["heard"]["band"]) for song in tracks}
    rows = []
    for mark in marks:
        if mark["track"] in known:
            song, track, player, stem = known[mark["track"]]
        else:
            song, end = mark["track"].split(" ", 1)
            ((track, stem),) = [
                (name, stem)
                for some in tracks
                if some["song"] == song
                for name, stem in some["stems"].items()
                if name.endswith(end)
            ]
            player = players[song]
        data = (pauses.DATA / stem["file"]).read_bytes()
        wave, rate = clean_floor.read(pauses.DATA / stem["file"])
        if rate != clean_floor.RATE:
            raise SystemExit(f"{song} {track} has {rate} samples a second")
        wave = wave.mean(1)
        own, sounds = in_rests(wave, pauses.noise.loudness(wave))
        rows.append(
            {
                "kind": "solo",
                "song": song,
                "track": track,
                "file": stem["file"],
                "sha256": hashlib.sha256(data).hexdigest(),
                "half": mark.get("half", "learning"),
                "sure": mark["sure"],
                "own_db": mark.get("own_db", own),
                "own_db_is": (
                    mark.get("own_from", "the noise in an open rest")
                    if "own_db" in mark
                    else (
                        "at most: the lowest tenth of what is left in its rests "
                        "before they turn black, last tones included"
                    )
                ),
                "why": mark["why"],
                "how": how,
                "held": mark.get("held", False),
                "what": mark["what"],
                "who": player,
                "sounding_s": sounds,
                **({"sounds": mark["parts"]} if "parts" in mark else {}),
            }
        )
    sides = defaultdict(set)
    counts = Counter(row["who"] for row in rows)
    for row in rows:
        sides[row["who"]].add(row["half"])
    wrong = [
        name for name in sides if len(sides[name]) > 1 or counts[name] > MOST_OF_ONE
    ]
    if wrong:
        raise SystemExit(f"in both halves or more than {MOST_OF_ONE} times: {wrong}")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Write the list of the stems that are clean of noise, "
            "from the marks made by looking."
        )
    )
    parser.add_argument("songs", type=Path)
    parser.add_argument("--marks", type=Path, default=HERE / "clean_marks.json")
    parser.add_argument("--map", type=Path, required=True)
    parser.add_argument(
        "--tracks",
        type=Path,
        required=True,
        help="the single tracks of the bands: song, stems and their files",
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    pauses.idle()
    songs = {
        song["song"]: song
        for song in json.loads(args.songs.read_text(encoding="utf-8"))
    }
    marks = json.loads(args.marks.read_text(encoding="utf-8"))
    check = json.loads(CHECK.read_text(encoding="utf-8"))
    singers, held_songs = (
        {song["singer"] for song in check},
        {song["song"] for song in check} | set(cleaner_tests()) | kept_back(),
    )
    knocks = defaultdict(list)
    for line in args.map.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["kind"] in KNOCKS:
            knocks[row["song"], row["track"]].append(
                (row["from"] - BESIDE_KNOCK, row["to"] + BESIDE_KNOCK)
            )
    rows = []
    for mark in marks["clean"]:
        song = songs[mark["song"]]
        stem = song["stems"][mark["track"]]
        band = mark["track"] == "instrumental"
        length = clean_floor.sf.info(pauses.DATA / stem["file"]).duration
        parts = without(
            mark.get("parts", [[0, length]]),
            [] if band else knocks[mark["song"], mark["track"]],
        )
        own, over, sounds = measured(stem["file"], parts)
        testing = mark["song"] in held_songs or (not band and song["singer"] in singers)
        whole = parts == [[0, round(length, 2)]]
        rows.append(
            {
                "kind": "band" if band else "voice",
                "song": mark["song"],
                "track": mark["track"],
                "file": stem["file"],
                "sha256": stem["sha256"],
                "half": "testing" if testing else "learning",
                "sure": mark["sure"],
                "own_db": None if band else mark.get("own_db", own),
                **({"quietest_playing_db": own} if band else {"over_16_khz_db": over}),
                "own_db_is": (
                    "not measured: the proof is why and how"
                    if band
                    else (
                        "the noise in an open rest"
                        if "own_db" in mark
                        else "the quietest fiftieth of what is kept"
                    )
                ),
                "why": mark["why"],
                "how": marks["how"][mark["how"]],
                "held": mark.get("held", False),
                "who": ", ".join(song["heard"]["band"]) if band else song["singer"],
                "sounding_s": sounds,
                **({} if whole else {"sounds": parts}),
            }
        )
    known = {(row["song"], row["track"]) for row in rows}
    tracks = [
        {**song, "heard": songs[song["song"]]["heard"]}
        for song in json.loads(args.tracks.read_text(encoding="utf-8"))
    ]
    rows += solo_rows(marks["solos"], tracks, marks["how"]["solo"])
    left = marks["left out"]
    named = {name for names in left["bands"].values() for name in names}
    bands = {name for name, song in songs.items() if "instrumental" in song["stems"]}
    wrong = bands ^ (named | {song for song, track in known if track == "instrumental"})
    twice = [
        name
        for name, count in Counter(
            [name for names in left["bands"].values() for name in names]
            + [song for song, track in known if track == "instrumental"]
        ).items()
        if count > 1
    ]
    if wrong or twice:
        raise SystemExit(f"bands without one mark: {sorted(wrong)}, with two: {twice}")
    loud = [
        (row["song"], row["track"], row["own_db"])
        for row in rows
        if row["own_db"] is not None and row["own_db"] > LOUDEST_DB
    ]
    if loud:
        raise SystemExit(f"over {LOUDEST_DB} dB: {loud}")
    head = {"kind": "head", "half": "neither", "measure": marks["measure"]}
    args.out.write_text(
        "[\n" + ",\n".join(json.dumps(row) for row in [head, *rows]) + "\n]\n",
        encoding="utf-8",
        newline="\n",
    )
    for half in ("learning", "testing"):
        for kind in ("voice", "band", "solo"):
            some = [row for row in rows if row["kind"] == kind and row["half"] == half]
            emit(
                half,
                kind,
                len(some),
                "stems",
                len({row["song"] for row in some}),
                "songs",
                len({row["who"] for row in some}),
                "people",
                round(sum(row["sounding_s"] for row in some) / 60, 1),
                "min",
            )


if __name__ == "__main__":
    main()
