# ruff: noqa: PLR2004
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from musetric_toolkit.stem_sources.eyes import pause_pieces, pauses
from musetric_toolkit.stem_sources.locations import STEM_PROJECT
from musetric_toolkit.stem_sources.output import emit
from musetric_toolkit.stem_sources.rounds import overloads
from musetric_toolkit.stem_sources.sources.leaks import read

HERE = STEM_PROJECT / "tools" / "sources"
BAND = "instrumental"
OF_VOICE = ("breath", "consonant", "voice", "tail")
LEAST_STEADY_S = 1.0
CLEAN_DB = (-40.0, -50.0, -60.0)
WORTH_DB, FLAT, WALL_HZ = (-60.0, 0.05, 16500)
STANDS = 25.0
HIGHEST_LINE_HZ = 200
CLEAN, COVERS, MOST_GAP_S = (-50.0, 0.9, 2)
HIDDEN, DOUBTFUL = (-45.0, -30.0)
HEADPHONES = ("band", "another voice")
SHOWN = (
    "song",
    "voice",
    "kind",
    "in the pair",
    "dirtier than -50 dB before",
    "leak under the singing, dB",
    "leak in the pauses, dB",
    "leak under the singing after, dB",
    "noise, dB",
    "hum lines taken, Hz",
    "strokes",
    "overloaded share",
    "ends at, Hz",
    "sung, s",
    "clean at -50 dB before, s",
    "clean at -50 dB after, s",
    "headphones taken, dBFS",
    "noise taken, dBFS",
    "what set 1 did",
    "to know",
    "what can be done",
)
KINDS = (
    "clean as it is",
    "clean after set 1",
    "pauses clean, noise under the singing",
    "only after B",
    "out",
)


def lines_of(path: Path) -> list[dict]:
    return (
        [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        if path.exists()
        else []
    )


def by_voice(
    rows: list[dict], name: str = "track"
) -> dict[tuple[str, str], list[dict]]:
    out = defaultdict(list)
    for row in rows:
        out[row["song"], row[name]].append(row)
    return out


def flat_share(wave: np.ndarray) -> float:
    return round(float(overloads.flat_share(wave.astype(np.float64))[1]), 4)


def ends_at(level: np.ndarray, singing: np.ndarray) -> int | None:
    if singing.sum() < 50:
        return None
    usual = 10 * np.log10((10 ** (level[singing].astype("float32") / 10)).mean(0))
    high = np.flatnonzero(pauses.CENTRES > 8000)
    falls = [at for at in high[1:] if usual[at - 1] - usual[at] > STANDS]
    return int(pauses.EDGES[falls[0]]) if falls else None


def noise_told(wide: np.ndarray, rows: list[dict]) -> dict:
    steady = [row for row in rows if row["kind"] == "steady"]
    seconds = sum(row["to"] - row["from"] for row in steady)
    if seconds < LEAST_STEADY_S:
        return {"noise_db": None, "steady_s": round(seconds, 1)}
    frames = np.concatenate(
        [
            np.arange(
                round(row["from"] * pauses.FRAMES), round(row["to"] * pauses.FRAMES)
            )
            for row in steady
        ]
    )
    power = 10 ** (wide[frames[frames < len(wide)]] / 10)

    def part(first, last):
        return round(float(np.median(10 * np.log10(power[:, first:last].sum(1)))), 1)

    return {
        "noise_db": part(0, 7),
        "noise_under_100_db": part(0, 1),
        "noise_100_to_800_db": part(1, 3),
        "noise_over_800_db": part(3, 7),
        "steady_s": round(seconds, 1),
    }


def by_seconds(wave: np.ndarray, count: int) -> np.ndarray:
    size = count * pauses.RATE
    return np.square(
        np.pad(wave, (0, max(0, size - len(wave))))[:size]
        .reshape(count, pauses.RATE)
        .astype(np.float64)
    ).mean(1)


def times(db: float | None) -> float:
    return 0.0 if db is None else 10 ** (db / 10)


def covered(places: list[dict], count: int, leak: bool) -> np.ndarray:
    seconds = np.zeros(count)
    for place in places:
        if place["why"].startswith("leak of ") is leak:
            for at in range(int(place["from"]), min(int(np.ceil(place["to"])), count)):
                seconds[at] += min(place["to"], at + 1) - max(place["from"], at)
    return np.minimum(seconds, 1)


def singing_or_not(track: dict, count: int) -> np.ndarray:
    size = count * pauses.FRAMES
    return (
        np.pad(~track["muted"], (0, max(0, size - len(track["muted"]))))[:size]
        .reshape(count, pauses.FRAMES)
        .mean(1)
        > 0.5
    )


def runs_of(marks: np.ndarray, levels: np.ndarray, why: str) -> list[dict]:
    out = []
    for at in np.flatnonzero(marks).tolist():
        if out and at - out[-1]["to"] <= MOST_GAP_S:
            out[-1]["to"] = at + 1
        else:
            out.append({"from": at, "to": at + 1})
    return [
        {
            **one,
            "why": why,
            "db": round(
                float(10 * np.log10(levels[one["from"] : one["to"]].max() + 1e-20)), 1
            ),
        }
        for one in out
    ]


def to_know(row: dict, made: dict | None, seen: list[dict]) -> list[str]:
    known = (
        bool(row["leak_in_pauses"])
        or row["leak_by"] != "none"
        or any(one["kind"] in HEADPHONES for one in seen)
    )
    out = []
    if row["leak_in_pauses"] and row["leak_by"] == "none":
        out.append("leak under the singing unknown")
    if row.get("refused"):
        out.append("the source holds the singer, nothing is subtracted")
    if row["noise_db"] is None:
        out.append("noise not known, no steady pause of a second")
    if known and made and (made["noise"]["rms_dbfs"] is not None):
        out.append("its noise is not proven free of the leak")
    return out


def shown(row: dict, paired: bool) -> list:
    pauses_db = max(
        (one for one in row["leak_in_pauses"].values() if one is not None), default=None
    )
    return [
        row["song"],
        row["voice"],
        row["kind"],
        "yes" if paired else "",
        ", ".join(row["dirtier_than_50_before"]),
        row["leak_loud_db"],
        pauses_db,
        row["leak_left_db"],
        row["noise_db"],
        ", ".join(map(str, row["lines_taken"])),
        row["strokes"],
        row["flat_peaks"],
        row["ends_at_hz"],
        row["sung_whole_s"],
        *row["clean_s"]["-50"],
        *row["taken_dbfs"],
        ", ".join(row["built"] or ["as it was"]),
        ", ".join(row["to_know"]),
        ", ".join(row["can"]),
    ]


def main() -> None:  # noqa: C901, PLR0912, PLR0915
    parser = argparse.ArgumentParser(
        description=(
            "One row for each voice of a list: what is in it that "
            "is not the singer, how loud, and what can be done; and "
            "for each song how many seconds of its singing are "
            "clean before and after."
        )
    )
    parser.add_argument("--songs", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument(
        "--known",
        type=Path,
        required=True,
        help=(
            "a file that names the tables of the earlier searches, and "
            "in refused and not_a_leak the voices that somebody judged"
        ),
    )
    parser.add_argument("--leaks", type=Path, required=True, help="folder of leaks.py")
    parser.add_argument("--built", type=Path, help="rows of build.py")
    parser.add_argument("--places", type=Path, help="what places.py wrote")
    parser.add_argument(
        "--left-db",
        type=float,
        default=-11.0,
        help=(
            "by how much a leak falls under the singing by the "
            "filter alone, the worst of the planted trials"
        ),
    )
    parser.add_argument(
        "--left-by-gate-db",
        type=float,
        default=-2.4,
        help="the same behind a suppressor, by docs/leak-filter.md",
    )
    parser.add_argument(
        "--fell",
        type=Path,
        help=(
            "song/voice and by how much its leak fell, for the "
            "voices whose fall was measured by itself"
        ),
    )
    parser.add_argument(
        "--marks", type=Path, help="where the places that leave the learning go"
    )
    parser.add_argument(
        "--pair", type=Path, help="the list of the songs that the trial draws from"
    )
    parser.add_argument(
        "--readable",
        type=Path,
        help=(
            "where the same table goes for reading, with tabs; the "
            "table by song goes beside it"
        ),
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    pauses.idle()
    known, root = (json.loads(args.known.read_text(encoding="utf-8")), args.root)
    maps, strokes, near = (
        by_voice(lines_of(root / known["map"])),
        by_voice(json.loads((root / known["strokes"]).read_text(encoding="utf-8"))),
        by_voice(
            [
                row
                for path in known["near"]
                for row in lines_of(root / path)
                if "kind" in row
            ]
        ),
    )
    bleed = by_voice(
        [
            row
            for path in known["bleed"]
            if (root / path).exists()
            for row in json.loads((root / path).read_text(encoding="utf-8"))
            if row.get("found", True)
        ]
    )
    under, taken = (
        by_voice(
            [row for path in known["under"] for row in lines_of(root / path)], "voice"
        ),
        by_voice(lines_of(args.leaks / "rows.jsonl"), "voice"),
    )
    noises, rule = (
        by_voice(
            [
                row
                for path in known["noises"]
                for row in json.loads((root / path).read_text(encoding="utf-8"))
            ]
        ),
        by_voice(
            json.loads((root / known["lines"]).read_text(encoding="utf-8")), "stem"
        ),
    )
    quality = {
        (row["name"], row["stem"]): row for row in lines_of(root / known["quality"])
    }
    heard = {
        row["song"]: row
        for row in json.loads(
            (HERE.parents[1] / known["heard"]).read_text(encoding="utf-8")
        )
    }
    marks = by_voice(
        [
            row
            for row in json.loads(
                (HERE.parents[1] / known["marks"]).read_text(encoding="utf-8")
            )
            if row.get("owner")
        ]
    )
    built = (
        {
            (row["song"], one["voice"]): one
            for row in lines_of(args.built)
            for one in row["voices"]
        }
        if args.built
        else {}
    )
    places = (
        {(row["song"], row["voice"]): row["places"] for row in lines_of(args.places)}
        if args.places
        else {}
    )
    fell = json.loads(args.fell.read_text(encoding="utf-8")) if args.fell else {}
    out, marked = ([], [])
    for song in json.loads(args.songs.read_text(encoding="utf-8")):
        for voice, stem in song["stems"].items():
            if voice == BAND:
                continue
            key = (song["song"], voice)
            track = dict(np.load(root / known["frames"] / f"{key[0]}.{voice}.npz"))
            singing = pauses.sung(
                track["level"], track["hz"], track["periodic"], track["lined"]
            )
            loud, wide = (float(track["loud_db"]), pause_pieces.in_wide(track["level"]))
            rows = maps[key]
            row = {
                "song": key[0],
                "voice": voice,
                "seconds": round(len(singing) / pauses.FRAMES, 1),
                "sung_s": round(float(singing.sum()) / pauses.FRAMES, 1),
                "muted_s": round(float(track["muted"].sum()) / pauses.FRAMES, 1),
                "loud_db": round(loud, 1),
                **noise_told(wide, rows),
            }
            others = [
                one for one in rows if one["kind"] not in (*OF_VOICE, "edit", "steady")
            ]
            row["not_told_in_pauses_db"] = (
                round(
                    float(
                        10
                        * np.log10(
                            np.average(
                                [10 ** (one["db"] / 10) for one in others],
                                weights=[one["to"] - one["from"] for one in others],
                            )
                        )
                    ),
                    1,
                )
                if others
                else None
            )
            row["leak_in_pauses"] = {one["source"]: one.get("db") for one in bleed[key]}
            merged = {}
            for one in under[key]:
                merged |= one
            told = taken[key][0]["channels"][0] if taken[key] else None
            found = (
                told["way"]
                if told
                else (
                    "A"
                    if merged.get("found")
                    else "E" if merged.get("found_behind_a_gate") else "none"
                )
            )
            if key in {tuple(one) for one in known["not_a_leak"]}:
                found = "none"
            row["leak_by"] = found
            if found != "none":
                level = (told or merged).get("agreed_by_gate") if found == "E" else None
                level = {"song": level} if level else (told or merged)["agreed"]
                row["leak_under_singing"] = {
                    BAND if source == "song" else source: one
                    for source, one in level.items()
                    if one[0] is not None
                }
                row["refused"] = bool(told and told["refused"]) or key in {
                    tuple(one) for one in known["refused"]
                }
            row["lines"] = [
                [one["value"]["hz"], one["value"]["db"], one["value"]["seen_in"]]
                for one in noises[key]
                if one["kind"] == "line"
            ]
            row["lines_taken"] = [
                hertz
                for one in rule[key]
                if one["passes"]
                for hertz in one["chosen"]
                if hertz < HIGHEST_LINE_HZ
            ]
            row["strokes"] = len(strokes[key])
            row["seen_from_near"] = {
                kind: sum(one["kind"] == kind for one in near[key])
                for kind in sorted({one["kind"] for one in near[key]})
            }
            row["other_finds"] = sorted(
                {one["kind"] for one in noises[key]} - {"line", "floor"}
            )
            of_file = quality.get(key)
            wave = (
                None
                if of_file and "flat_peaks" in of_file
                else read(root / stem["file"]).mean(0)
            )
            row["flat_peaks"] = (
                of_file["flat_peaks"] if wave is None else flat_share(wave)
            )
            row["ends_at_hz"] = (
                of_file["ends_at"] if of_file else ends_at(track["level"], singing)
            )
            row["owner"] = (
                heard.get(key[0], {}).get("words", [])
                if voice in ("dry_lead", "voices")
                else []
            ) + [one["owner"] for one in marks[key]]
            whole = [
                sum(singing[at : at + pauses.FRAMES]) >= pauses.FRAMES / 2
                for at in range(0, len(singing) - pauses.FRAMES + 1, pauses.FRAMES)
            ]
            sung = np.array(whole, bool)
            path = args.leaks / f"{key[0]}.{voice}.npz"
            leak = np.zeros(len(sung))
            if path.exists():
                with np.load(path) as parts:
                    leak = by_seconds(
                        sum(parts[name] for name in parts.files).mean(0), len(sung)
                    )
            elif found != "none":
                leak += 10 ** (
                    (loud + max((one[0] for one in row["leak_under_singing"].values())))
                    / 10
                )
            made, base = (built.get(key), 10 ** (loud / 10))
            by_filter = bool(made) and made["headphones"]["rms_dbfs"] is not None
            row["built"] = (
                None
                if made is None
                else [*made["headphones"].get("why_not", []), *made["noise"]["why_not"]]
                or ["set 1"]
            )
            in_pause = (
                max((times(one) for one in row["leak_in_pauses"].values()), default=0.0)
                * base
            )
            if found == "none":
                leak += in_pause
            hum = (
                0.0
                if not made or made["noise"]["why_not"] or made["steady_db"] is None
                else made["steady_without_hum_db"] - made["steady_db"]
            )
            noise = times(row["noise_db"]) * base
            gone = (
                covered(places.get(key, []), len(sung), True)
                if by_filter
                else np.zeros(len(sung))
            )
            left = np.where(
                gone > 0.9,
                0.0,
                leak
                * (
                    times(
                        fell.get(
                            "/".join(key),
                            args.left_by_gate_db if found == "E" else args.left_db,
                        )
                    )
                    if by_filter and path.exists()
                    else 1.0
                ),
            )
            states = [leak + noise, left + noise * times(hum)]
            row["clean_s"] = {
                f"{limit:.0f}": [
                    int((sung & (state <= base * times(limit))).sum())
                    for state in states
                ]
                for limit in CLEAN_DB
            }
            row["sung_whole_s"], row["noise_known"] = (
                int(sung.sum()),
                row["noise_db"] is not None,
            )
            overloaded = row["flat_peaks"] >= FLAT
            quiet = noise * times(hum) / base
            free = left <= base * times(CLEAN)
            nothing_there = (
                noise <= base * times(WORTH_DB)
                and (not row["strokes"])
                and (in_pause <= base * times(WORTH_DB))
            )
            grades = [
                (leak <= base * times(CLEAN)) & nothing_there,
                free & (quiet <= times(HIDDEN)),
                free & (quiet <= times(DOUBTFUL)),
                np.ones(len(sung), bool),
            ]
            order = np.argmax(np.stack(grades), 0)
            steady_s = row["steady_s"]
            row["steady_cleared"] = (
                round(min(1.0, made["noise_places_s"] / steady_s), 2)
                if made and steady_s >= LEAST_STEADY_S
                else None
            )
            row["kinds_s"] = (
                [0, 0, 0, 0, row["sung_whole_s"]]
                if overloaded
                else [*(int((sung & (order == at)).sum()) for at in range(4)), 0]
            )
            shares = np.cumsum(row["kinds_s"]) >= COVERS * max(row["sung_whole_s"], 1)
            row["kind"] = (
                KINDS[-1]
                if overloaded
                else KINDS[int(np.argmax(shares)) if sung.any() else int(order.max())]
            )
            leaving = runs_of(
                (left > base * times(CLEAN)) & singing_or_not(track, len(sung)),
                left / base,
                "a leak that is not taken: waits for B",
            )
            if leaving:
                marked.append(
                    {
                        "song": key[0],
                        "voice": voice,
                        "seconds": sum(one["to"] - one["from"] for one in leaving),
                        "places": leaving,
                    }
                )
            row["out_s"] = sum(one["to"] - one["from"] for one in leaving)
            row["leak_loud_db"] = (
                round(float(10 * np.log10(leak[sung].mean() + 1e-20)) - loud, 1)
                if sung.any() and leak.any()
                else None
            )
            row["worst_db"] = max(
                [
                    level
                    for level in (
                        row["noise_db"],
                        row["leak_loud_db"],
                        *row["leak_in_pauses"].values(),
                    )
                    if level is not None
                ],
                default=-120.0,
            )
            row["dirtier_than_50_before"] = [
                name
                for name, level in (
                    ("headphones under the singing", row["leak_loud_db"]),
                    (
                        "headphones in the pauses",
                        max(
                            (
                                one
                                for one in row["leak_in_pauses"].values()
                                if one is not None
                            ),
                            default=None,
                        ),
                    ),
                    ("noise", row["noise_db"]),
                )
                if level is not None and level > CLEAN
            ]
            row["leak_left_db"] = (
                round(float(10 * np.log10(left[sung].mean() + 1e-20)) - loud, 1)
                if sung.any() and left.any()
                else None
            )
            row["taken_dbfs"] = [
                made[what]["rms_dbfs"] if made else None
                for what in ("headphones", "noise")
            ]
            row["to_know"] = to_know(row, made, near[key])
            can = []
            if found != "none":
                can.append(
                    "B: the source holds the singer" if row["refused"] else "subtract"
                )
            if row["lines_taken"]:
                can.append("take hum")
            if (
                any(one["kind"] == "steady" for one in rows)
                or row["strokes"]
                or row["leak_in_pauses"]
            ):
                can.append("clear the pauses")
            if (row["noise_db"] or -120) > WORTH_DB:
                can.append("B: noise under the singing")
            if (
                row["leak_in_pauses"]
                and found == "none"
                and (
                    max(level or -120 for level in row["leak_in_pauses"].values())
                    > WORTH_DB
                )
            ):
                can.append("B: a leak that no filter finds under the singing")
            if row["flat_peaks"] >= FLAT:
                can.append("nothing possible: overloaded")
            if (row["ends_at_hz"] or 1000000.0) < WALL_HZ:
                can.append("nothing possible: no treble")
            row["can"] = can or ["nothing needed"]
            out.append(row)
    out.sort(key=lambda row: -row["worst_db"])
    if args.marks:
        args.marks.write_text(
            json.dumps(marked, indent=1) + "\n", encoding="utf-8", newline="\n"
        )
        emit(
            "marked to leave the learning:",
            len(marked),
            "voices,",
            sum(row["seconds"] for row in marked),
            "s",
        )
    for role in ("dry_lead", "voices", "double_harmony", "backing", None):
        rows = [row for row in out if role in (None, row["voice"])]
        emit(
            role or "all",
            len(rows),
            "voices",
            {
                kind: [
                    sum(row["kind"] == kind for row in rows),
                    round(sum(row["kinds_s"][at] for row in rows) / 60, 1),
                ]
                for at, kind in enumerate(KINDS)
            },
            "of",
            round(sum(row["sung_whole_s"] for row in rows) / 60, 1),
            "min; noise not known in",
            round(
                sum(row["sung_whole_s"] for row in rows if not row["noise_known"]) / 60,
                1,
            ),
        )
    args.out.write_text(
        "".join(json.dumps(row) + "\n" for row in out), encoding="utf-8"
    )
    if args.readable:
        paired = (
            {song["song"] for song in json.loads(args.pair.read_text(encoding="utf-8"))}
            if args.pair
            else set()
        )
        lines = [SHOWN, *(shown(row, row["song"] in paired) for row in out)]
        by_song = defaultdict(list)
        for row in out:
            by_song[row["song"]].append(row)
        sums = [
            (
                song,
                "yes" if song in paired else "",
                sum(row["sung_whole_s"] for row in rows),
                *(sum(row["clean_s"]["-50"][when] for row in rows) for when in (0, 1)),
                sum(row["sung_whole_s"] for row in rows if not row["noise_known"]),
            )
            for song, rows in by_song.items()
        ]
        sums = [
            (
                "song",
                "in the pair",
                "sung by all voices, s",
                "clean at -50 dB before, s",
                "after, s",
                "of them with noise not known, s",
            ),
            *sorted(sums, key=lambda row: row[3] / max(row[2], 1)),
        ]
        for path, table in (
            (args.readable, lines),
            (args.readable.with_name(f"{args.readable.stem}-by-song.tsv"), sums),
        ):
            path.write_text(
                "".join(
                    "\t".join("" if cell is None else str(cell) for cell in line) + "\n"
                    for line in table
                ),
                encoding="utf-8",
                newline="\n",
            )

    def levels(name):
        return [row[name] for row in out if row[name] is not None]

    for name in ("not_told_in_pauses_db", "noise_db", "leak_loud_db", "worst_db"):
        emit(
            name,
            len(levels(name)),
            {limit: sum(level > limit for level in levels(name)) for limit in CLEAN_DB},
        )
    emit(
        {
            limit: [sum(row["clean_s"][limit][when] for row in out) for when in (0, 1)]
            for limit in out[0]["clean_s"]
        },
        "of",
        sum(row["sung_whole_s"] for row in out),
        "sung; noise not known in",
        sum(row["sung_whole_s"] for row in out if not row["noise_known"]),
    )
    counts = defaultdict(int)
    for row in out:
        for one in row["can"]:
            counts[one] += 1
    emit(dict(counts))


if __name__ == "__main__":
    main()
