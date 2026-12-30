# ruff: noqa: PLC0415, PLR2004
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from musetric_toolkit.stem_sources.eyes import (
    pause_calm,
    pause_kinds,
    pause_pieces,
    pauses,
)
from musetric_toolkit.stem_sources.locations import STEM_PROJECT
from musetric_toolkit.stem_sources.output import emit
from musetric_toolkit.stem_sources.sources.leaks import read

HERE = STEM_PROJECT / "tools" / "sources"
RATE = 44100
MOMENT = RATE // 50
VOICED = ("breath", "consonant", "voice")
BESIDE, AFTER_VOICE, AFTER_SINGING = (0.06, 0.15, 0.3)
LEAST, STEP_S, LEVEL_DB = (0.1, 0.05, 6.0)
STROKE_BEFORE, STROKE_AFTER, STROKE_FAR = (0.012, 0.03, 0.25)
ONE_SOURCE = 0.9
OCTAVES_HZ, OVER_FLOOR_DB, LEAST_FLOOR = (
    (30, 100, 300, 800, 2000, 5000, 10000, 20000),
    (8, 8, 6, 6, 6, 6, 6, 5),
    5,
)
NOISE, ALIKE, SHORT_GAP = (
    ("calm noise", "steady noise"),
    "as the noise beside it",
    0.15,
)
LEAK_GAP, LEAK_OVER_DB = (2.0, 10.0)
NAMED = (*VOICED, "tail", "click", "knock")
BAND = "instrumental"
HEARD = {
    "band": "the band, seen from near",
    "another voice": "another voice, seen from near",
}


def map_of(folder: Path, songs: list[dict], root: Path) -> None:
    rows, model = ([], None)
    kept = np.load(pauses.DATA / "eyes" / "pauses" / "learned.npz")
    learned = [
        str(name)
        for name in np.load(pauses.DATA / "eyes" / "pauses" / "told.npz")["names"]
    ]
    model = pause_kinds.forest(kept["told"], kept["kinds"])
    (folder / "frames").mkdir(parents=True, exist_ok=True)
    with (
        (folder / "map.jsonl").open("w", encoding="utf-8") as whole,
        (folder / "calm.jsonl").open("w", encoding="utf-8") as calm,
    ):
        for song in songs:
            for name, stem in song["stems"].items():
                if name == BAND:
                    continue
                pauses.of_voice((song["song"], name, str(root / stem["file"]), folder))
                path = folder / "frames" / f"{song['song']}.{name}.npz"
                pieces = [
                    {
                        "song": song["song"],
                        "track": name,
                        "file": stem["file"],
                        "loud_db": round(float(np.load(path)["loud_db"]), 1),
                        **piece,
                    }
                    for piece in pause_pieces.of_track(path)
                ]
                if not pieces:
                    continue
                values, ranges = pause_kinds.with_behind(folder, pieces)
                told = np.array(
                    [
                        [*(piece["told"][name] for name in learned), value]
                        for piece, value in zip(pieces, values, strict=False)
                    ],
                    "float32",
                )
                chance = model.predict_proba(
                    pause_kinds.beside(
                        told,
                        [*learned, "behind"],
                        np.array([piece["pause"] for piece in pieces]),
                    )
                )
                guessed = [
                    {
                        **{key: value for key, value in piece.items() if key != "told"},
                        "kind": str(model.classes_[line.argmax()]),
                        "sure": float(line.max()),
                        "hz": hz,
                        "db": piece["told"]["level"],
                        "loudest": piece["told"]["loudest"],
                    }
                    for piece, line, hz in zip(pieces, chance, ranges, strict=False)
                ]
                rows = []
                for group in pause_kinds.joined(pause_kinds.settled(guessed)):
                    long = np.array([row["to"] - row["from"] for row in group])
                    rows.append(
                        {
                            **group[0],
                            "to": group[-1]["to"],
                            "db": round(
                                float(
                                    np.average(
                                        [row["db"] for row in group], weights=long
                                    )
                                ),
                                1,
                            ),
                            "sure": round(
                                float(
                                    np.average(
                                        [row["sure"] for row in group], weights=long
                                    )
                                ),
                                2,
                            ),
                        }
                    )
                whole.writelines(json.dumps(row) + "\n" for row in rows)
                calm.writelines(
                    json.dumps(row) + "\n"
                    for row in pause_calm.calm_in(dict(np.load(path)), rows)[0]
                )


def less(
    places: list[tuple[float, float]], away: list[tuple[float, float]]
) -> list[tuple[float, float]]:
    out = []
    for start, end in places:
        parts = [(start, end)]
        for first, last in away:
            parts = [
                part
                for a, b in parts
                for part in (
                    [(a, b)] if last <= a or first >= b else [(a, first), (last, b)]
                )
                if part[1] - part[0] > 0.001
            ]
        out += parts
    return out


def both(
    ones: list[tuple[float, float]], others: list[tuple[float, float]]
) -> list[tuple[float, float]]:
    return [
        (max(a, c), min(b, d))
        for a, b in ones
        for c, d in others
        if min(b, d) - max(a, c) > 0.001
    ]


def spans(marks: np.ndarray, step: float) -> list[tuple[float, float]]:
    return [
        (float(start) * step, float(stop) * step) for start, stop in pauses.runs(marks)
    ]


def steady_rows(rows: list[dict]) -> list[tuple[float, float]]:
    out = []
    for before, row, after in zip(
        [None, *rows[:-1]], rows, [*rows[1:], None], strict=False
    ):
        if row["kind"] == "steady":
            beside = [
                each["kind"] if each and each["pause"] == row["pause"] else "voice"
                for each in (before, after)
            ]
            out.append(
                (
                    row["from"]
                    + (AFTER_VOICE if beside[0] in pause_calm.VOICED else BESIDE),
                    row["to"] - BESIDE,
                )
            )
    return [(start, end) for start, end in out if end > start]


def level_at(wave: np.ndarray, start: float, end: float) -> tuple[float, float]:
    size = round(STEP_S * RATE)
    part = wave[:, round(start * RATE) : round(end * RATE)]
    count = part.shape[1] // size
    if not count:
        return (-200.0, 0.0)
    power = 10 * np.log10(
        np.square(part[:, : count * size]).reshape(len(part), count, size).mean((0, 2))
        + 1e-14
    )
    return (float(np.median(power)), float(power.max() - np.median(power)))


def level_parts(
    wave: np.ndarray, start: float, end: float
) -> list[tuple[float, float]]:
    level, over = level_at(wave, start, end)
    if over <= LEVEL_DB:
        return [(start, end)]
    size = round(STEP_S * RATE)
    part = wave[:, round(start * RATE) : round(end * RATE)]
    count = part.shape[1] // size
    power = 10 * np.log10(
        np.square(part[:, : count * size]).reshape(len(part), count, size).mean((0, 2))
        + 1e-14
    )
    even = [
        (start + first, min(start + last, end))
        for first, last in spans(power <= level + LEVEL_DB, STEP_S)
    ]
    return [
        (first, last)
        for first, last in even
        if last - first >= LEAST and level_at(wave, first, last)[1] <= LEVEL_DB
    ]


def by_octaves(wave: np.ndarray) -> np.ndarray:
    size, hop = (round(2 * STEP_S * RATE), round(STEP_S * RATE))
    window, edges = (
        np.hanning(size).astype(np.float32),
        np.searchsorted(np.fft.rfftfreq(size, 1 / RATE), OCTAVES_HZ),
    )
    out = 0.0
    for channel in np.pad(wave, ((0, 0), (hop // 2, size))):
        frames = np.lib.stride_tricks.sliding_window_view(channel, size)[::hop][
            : wave.shape[1] // hop
        ]
        power = np.concatenate(
            [
                np.abs(np.fft.rfft(frames[at : at + 2000] * window)) ** 2
                for at in range(0, len(frames), 2000)
            ]
        )
        out = out + np.add.reduceat(power, edges, 1)[:, :-1]
    return 10 * np.log10(np.column_stack([out, out.sum(1)]) + 1e-12)


def steps_in(places: list[tuple[float, float]], count: int) -> np.ndarray:
    inside = np.zeros(count, bool)
    for start, end in places:
        inside[
            int(np.ceil(start / STEP_S - 1e-06)) : max(int(end / STEP_S + 1e-06), 0)
        ] = True
    return inside


def as_beside(
    wave: np.ndarray,
    kept: list[dict],
    pause: list[tuple[float, float]],
    voiced: list[tuple[float, float]],
) -> list[dict]:
    known = [(place["from"], place["to"]) for place in kept if place["why"] in NOISE]
    levels = by_octaves(wave)
    noise = steps_in(known, len(levels))
    if noise.sum() < LEAST_FLOOR:
        return kept
    whole, out = (
        np.median(levels[noise], 0),
        [place for place in kept if not place["why"].startswith("leak")],
    )
    for start, end in pause:
        inside = steps_in([(start, end)], len(levels)) & noise
        floor = np.median(levels[inside], 0) if inside.sum() >= LEAST_FLOOR else whole
        alike = (levels <= floor + np.array(OVER_FLOOR_DB)).all(1)
        if inside.any():
            free = [(start + (AFTER_SINGING if start > 0 else 0), end - BESIDE)]
            for stretch in less(both(spans(alike, STEP_S), free), voiced):
                for first, last in (
                    level_parts(wave, *stretch)
                    if stretch[1] - stretch[0] >= LEAST
                    else []
                ):
                    level, over = level_at(wave, first, last)
                    out.append(
                        {
                            "from": round(first, 3),
                            "to": round(last, 3),
                            "why": ALIKE,
                            "db": round(level, 1),
                            "over_db": round(over, 1),
                        }
                    )
        for place in kept:
            if place["why"].startswith("leak") and start <= place["from"] < end:
                louder = less([(place["from"], place["to"])], spans(alike, STEP_S))
                same = less([(place["from"], place["to"])], louder)
                quiet = sum((last - first for first, last in same)) > 0.5 * (
                    place["to"] - place["from"]
                )
                out.append(place | {"why": ALIKE} if quiet else place)
    return out


def without_short_gaps(
    wave: np.ndarray, kept: list[dict], rows: list[dict]
) -> list[dict]:
    noisy, more, last = (
        sorted(
            (place for place in kept if place["why"] in (*NOISE, ALIKE)),
            key=lambda place: place["from"],
        ),
        [],
        None,
    )
    for place in noisy:
        if last and 0 < place["from"] - last["to"] <= SHORT_GAP:
            start, end = (last["to"], place["from"])
            named = any(
                row["from"] < end and row["to"] > start
                for row in rows
                if row["kind"] in NAMED
            )
            level = 10 * np.log10(
                np.square(wave[:, round(start * RATE) : round(end * RATE)]).mean()
                + 1e-14
            )
            if (
                not named
                and any(row["in"][0] <= start and end <= row["in"][1] for row in rows)
                and (level <= max(last["db"], place["db"]) + LEVEL_DB)
            ):
                more.append(
                    {
                        "from": start,
                        "to": end,
                        "why": ALIKE,
                        "db": round(float(level), 1),
                        "over_db": round(float(level) - last["db"], 1),
                    }
                )
        if last is None or place["to"] > last["to"]:
            last = place
    return kept + more


def with_heard_leaks(kept: list[dict], heard: list[dict]) -> list[dict]:
    out = []
    for place in kept:
        source = next(
            (
                one["source"]
                for one in heard
                if place["why"] in (*NOISE, ALIKE)
                and min(place["to"], one["to"]) - max(place["from"], one["from"])
                > 0.5 * (place["to"] - place["from"])
            ),
            None,
        )
        out.append(place | {"why": f"leak of {source}"} if source else place)
    return out


def without_notes_of_a_leak(
    wave: np.ndarray,
    kept: list[dict],
    heard: list[dict],
    rows: list[dict],
    strokes: list[dict],
) -> list[dict]:
    seen_by_two = [
        row
        for row in rows
        if any(
            row["kind"] == mark["kind"]
            and mark["from"] - BESIDE <= row["from"]
            and (row["to"] <= mark["to"] + BESIDE)
            for mark in strokes
        )
    ]
    named = [row for row in rows if row["kind"] in NAMED and row not in seen_by_two]
    more, last, step = ([], None, round(STEP_S * RATE))
    for place in sorted(
        (place for place in kept if place["why"].startswith("leak")),
        key=lambda place: place["from"],
    ):
        start, end = (last["to"] if last else 0.0, place["from"])
        source = next(
            (
                one["source"]
                for one in heard
                if one["from"] <= start and end <= one["to"]
            ),
            None,
        )
        if (
            last
            and source
            and (0.02 <= end - start <= LEAK_GAP)
            and any(row["in"][0] <= start and end <= row["in"][1] for row in rows)
            and (not any(row["from"] < end and row["to"] > start for row in named))
        ):
            struck = any(row["from"] < end and row["to"] > start for row in seen_by_two)
            power = np.square(wave[:, round(start * RATE) : round(end * RATE)]).mean(0)
            loudest = 10 * np.log10(
                max(
                    part.mean()
                    for part in np.array_split(power, max(len(power) // step, 1))
                )
                + 1e-14
            )
            if struck or loudest <= max(last["db"], place["db"]) + LEAK_OVER_DB:
                more.append(
                    {
                        "from": start,
                        "to": end,
                        "why": f"leak of {source}",
                        "db": round(float(10 * np.log10(power.mean() + 1e-14)), 1),
                        "over_db": round(float(loudest) - last["db"], 1),
                    }
                )
        if last is None or place["to"] > last["to"]:
            last = place
    return sorted(kept + more, key=lambda row: row["from"])


def places_in(
    wave: np.ndarray,
    rows: list[dict],
    calm: list[dict],
    strokes: list[dict],
    sources: dict[str, tuple[np.ndarray, float]],
) -> tuple[list[dict], dict]:
    from musetric_toolkit.stem_training import voice_noise
    from musetric_toolkit.stem_training.mover import moved
    from musetric_toolkit.stem_training.voice_noise import (
        by_bands,
        longer,
        without_sung_notes,
    )

    voiced = [
        (row["from"] - BESIDE, row["to"] + BESIDE)
        for row in rows
        if row["kind"] in VOICED
    ] + [(row["from"], row["to"]) for row in rows if row["kind"] == "tail"]
    pause = sorted({tuple(row["in"]) for row in rows})
    inside = [
        (start + (AFTER_SINGING if start > 0 else 0), end - BESIDE)
        for start, end in pause
    ]
    held = voice_noise.pauses(by_bands(wave))[0]
    held = longer(without_sung_notes(held, wave), 5) if held.any() else held
    found = [
        (*place, "calm noise")
        for place in less([(row["from"], row["to"]) for row in calm], voiced)
    ]
    found += [
        (*place, "steady noise")
        for place in less(both(steady_rows(rows), spans(held, MOMENT / RATE)), voiced)
    ]
    if sources:
        gone = moved(wave, sources)
        shown = gone.open[MOMENT // 2 :: MOMENT][: len(gone.to)] > 0.99
        for start, end in less(both(spans(shown, MOMENT / RATE), inside), voiced):
            to = gone.to[
                round(start * RATE / MOMENT) : max(
                    round(end * RATE / MOMENT), round(start * RATE / MOMENT) + 1
                )
            ]
            shares = np.bincount(to, minlength=len(gone.names)) / max(len(to), 1)
            if shares.max(initial=0) >= ONE_SOURCE:
                found.append(
                    (start, end, f"leak of {gone.names[int(shares.argmax())]}")
                )
    kept, lost = ([], defaultdict(float))
    for start, end, why in found:
        if end - start < LEAST:
            lost["too short"] += end - start
            continue
        parts = (
            [(start, end)] if why.startswith("leak") else level_parts(wave, start, end)
        )
        lost["not level"] += end - start - sum((last - first for first, last in parts))
        for first, last in parts:
            level, over = level_at(wave, first, last)
            kept.append(
                {
                    "from": round(first, 3),
                    "to": round(last, 3),
                    "why": why,
                    "db": round(level, 1),
                    "over_db": round(over, 1),
                }
            )
    kept = as_beside(
        wave,
        kept,
        pause,
        voiced
        + [(row["from"], row["to"] + BESIDE) for row in rows if row["kind"] == "tail"],
    )
    kept = without_short_gaps(wave, kept, rows)
    for stroke in strokes:
        far = min(
            (
                max(row["from"] - stroke["to"], stroke["from"] - row["to"])
                for row in rows
                if row["kind"] in VOICED
            ),
            default=9.0,
        )
        at = next(
            (place for place in pause if place[0] <= stroke["at"] <= place[1]), None
        )
        if (
            at
            and far >= STROKE_FAR
            and (stroke["from"] - at[0] >= STROKE_FAR)
            and (at[1] - stroke["to"] >= STROKE_FAR)
        ):
            kept.append(
                {
                    "from": round(stroke["from"] - STROKE_BEFORE, 3),
                    "to": round(stroke["to"] + STROKE_AFTER, 3),
                    "why": stroke["kind"],
                    "db": stroke["db"],
                    "over_db": None,
                }
            )
        else:
            lost["a stroke near the voice"] += stroke["to"] - stroke["from"]
    return (
        sorted(kept, key=lambda row: row["from"]),
        {why: round(seconds, 1) for why, seconds in lost.items()},
    )


def of_voice(task: dict) -> dict:
    pauses.idle()
    root, begun = (Path(task["root"]), time.monotonic())
    wave = read(root / task["file"])
    leaks = Path(task["leaks"]) / f"{task['song']}.{task['voice']}.npz"
    if leaks.exists():
        with np.load(leaks) as parts:
            for name in parts.files:
                wave = wave - parts[name]
    sources = {
        leak["source"]: (read(root / leak["file"]), leak["late_s"])
        for leak in task["sources"]
    }
    kept, lost = (
        places_in(wave, task["rows"], task["calm"], task["strokes"], sources)
        if task["rows"]
        else ([], {})
    )
    kept = without_notes_of_a_leak(
        wave,
        with_heard_leaks(kept, task["heard"]),
        task["heard"],
        task["rows"],
        task["struck"],
    )
    return {
        "song": task["song"],
        "voice": task["voice"],
        "places": kept,
        "left": lost,
        "took_s": round(time.monotonic() - begun),
    }


def main() -> None:  # noqa: C901, PLR0912
    parser = argparse.ArgumentParser(
        description=(
            "Where a voice pauses and what stands there is surely "
            "no voice: calm noise, noise that the map and the noise "
            "tool both call steady, strokes that two judges "
            "confirmed, and moments that the band which leaks in "
            "explains whole. Away from breaths, consonants and last "
            "sounds. Goes on where it stopped."
        )
    )
    parser.add_argument("--songs", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument(
        "--map", type=Path, required=True, help="folder with map.jsonl and calm.jsonl"
    )
    parser.add_argument(
        "--make-map",
        action="store_true",
        help="draw the map of the pauses into that folder first",
    )
    parser.add_argument("--strokes", type=Path, required=True)
    parser.add_argument(
        "--bleed", type=Path, nargs="*", default=[], help="what bleed.py found"
    )
    parser.add_argument(
        "--near",
        type=Path,
        nargs="*",
        default=[],
        help=(
            "marks of somebody who looked from near; where they "
            "name the band or another voice, a pause holds no noise "
            "that may stay in the song"
        ),
    )
    parser.add_argument("--leaks", type=Path, required=True, help="folder of leaks.py")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--without",
        nargs="*",
        default=[],
        help="songs that wait, such as those whose leaks are not taken yet",
    )
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    pauses.idle()
    songs = json.loads(args.songs.read_text(encoding="utf-8"))
    if args.make_map:
        map_of(args.map, songs, args.root)
    rows, calm, strokes, leaks = (defaultdict(list) for _ in range(4))
    for name, into in (("map", rows), ("calm", calm)):
        for line in (
            (args.map / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()
        ):
            row = json.loads(line)
            into[row["song"], row["track"]].append(row)
    for row in json.loads(args.strokes.read_text(encoding="utf-8")):
        strokes[row["song"], row["track"]].append(row)
    for path in args.bleed:
        for row in json.loads(path.read_text(encoding="utf-8")):
            if row.get("found", True):
                leaks[row["song"], row["track"]].append(row)
    near, struck = (defaultdict(list), defaultdict(list))
    for path in args.near:
        for mark in map(json.loads, path.read_text(encoding="utf-8").splitlines()):
            if mark.get("kind") in HEARD:
                near[mark["song"], mark["track"]].append(
                    {
                        "source": HEARD[mark["kind"]],
                        "from": mark["from"],
                        "to": mark["to"],
                    }
                )
            elif mark.get("kind") in ("knock", "click"):
                struck[mark["song"], mark["track"]].append(
                    {edge: mark[edge] for edge in ("kind", "from", "to")}
                )
    done = (
        {
            (row["song"], row["voice"])
            for row in map(
                json.loads, args.out.read_text(encoding="utf-8").splitlines()
            )
        }
        if args.out.exists()
        else set()
    )
    tasks = []
    for song in songs:
        for voice, stem in song["stems"].items():
            key = (song["song"], voice)
            if voice != BAND and key not in done and (song["song"] not in args.without):
                known = [
                    {
                        "source": leak["source"],
                        "file": song["stems"][leak["source"]]["file"],
                        "late_s": (leak.get("delay_ms") or 10.0) / 1000,
                    }
                    for leak in leaks[key]
                    if leak["source"] in song["stems"]
                ]
                tasks.append(
                    {
                        "song": key[0],
                        "voice": voice,
                        "file": stem["file"],
                        "root": str(args.root),
                        "leaks": str(args.leaks),
                        "rows": rows[key],
                        "calm": calm[key],
                        "strokes": strokes[key],
                        "sources": known,
                        "struck": struck[key],
                        "heard": [
                            *near[key],
                            *(
                                {
                                    "source": leak["source"],
                                    **{edge: place[edge] for edge in ("from", "to")},
                                }
                                for leak in leaks[key]
                                if leak["source"] not in song["stems"]
                                for place in leak["places"]
                            ),
                        ],
                    }
                )
    with (
        ProcessPoolExecutor(args.jobs, max_tasks_per_child=20) as pool,
        args.out.open("a", encoding="utf-8", newline="\n") as file,
    ):
        waiting = {pool.submit(of_voice, task): task for task in tasks}
        for count, future in enumerate(as_completed(waiting), 1):
            row = future.result()
            emit(json.dumps(row), file=file, flush=True)
            emit(
                time.strftime("%H:%M:%S"),
                f"{count}/{len(tasks)}",
                row["song"],
                row["voice"],
                round(sum(place["to"] - place["from"] for place in row["places"]), 1),
                "s",
                row["took_s"],
                flush=True,
            )


if __name__ == "__main__":
    main()
