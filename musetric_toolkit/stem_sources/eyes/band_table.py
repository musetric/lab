# ruff: noqa: PLR2004
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

from musetric_toolkit.stem_sources.locations import STEM_PROJECT
from musetric_toolkit.stem_sources.output import emit

HERE = STEM_PROJECT / "tools" / "eyes"
ROOT, TRAIN = (HERE.parents[1], HERE.parent / "train")
CLEAN_DB, HUM_HZ, TOP_HZ = (-65.0, 300, "over 16 kHz")
CLEAN, SEEN, PLAYED, UNKNOWN = (
    "clean",
    "holds noise",
    "noise is played as part of the music",
    "not known",
)
COLUMNS = [
    "song",
    "what",
    "who",
    "half",
    "sounds, min",
    "clean, min",
    "tracks held",
    "tracks with noise",
    "tracks clean",
    "tracks not known",
    "noise of the tracks together, dB",
    "loudest noise",
    "its dB in the band",
    "steady noise in the whole band, dB",
    "lowest level the whole band falls to, dB",
    "by the picture",
    "verdict",
    "what can be done",
]
TRACK_COLUMNS = [
    "song",
    "track",
    "file",
    "gain, dB",
    "sounds, s",
    "silent, s",
    "steady noise, dB under the track",
    "seconds of it",
    "sort",
    "strongest line, Hz",
    "lowest level it falls to, dB",
    "noise, dB under the band",
    "verdict",
]


def power(level: float) -> float:
    return 10 ** (level / 10)


def level(told: float) -> float:
    return round(float(10 * np.log10(told + 1e-14)), 1)


def sort_of(steady: dict) -> str:
    ranges = steady["ranges_db"]
    low, top = (ranges["under 300 Hz"], ranges[TOP_HZ])
    whole = level(sum(power(value) for value in ranges.values()))
    if whole - top < 1:
        return "coding or dither over 16 kHz"
    if steady["strongest_hz"] < HUM_HZ and steady["strongest_share"] > 0.3:
        return "hum"
    return "rumble" if whole - low < 1.5 else "hiss"


def of_track(
    row: dict | None, doubted: frozenset[str] = frozenset()
) -> tuple[str, dict | None, float | None]:
    if row is None:
        return (UNKNOWN, None, None)
    if not row.get("sounds_s"):
        return ("silent", None, None)
    lowest, steady = (row.get("lowest_db"), row.get("loudest"))
    if (
        steady
        and lowest is not None
        and (steady["db"] > lowest + 3)
        and (row["most_often"]["db"] <= lowest + 3)
    ):
        steady = row["most_often"]
    noise = (
        None
        if steady is None
        else min(steady["db"], lowest if lowest is not None else 0.0)
    )
    if noise is not None and noise > CLEAN_DB:
        return (
            (UNKNOWN, None, None)
            if row.get("file") in doubted
            else (SEEN, steady, noise)
        )
    return (
        CLEAN if lowest is not None and lowest <= CLEAN_DB else UNKNOWN,
        steady,
        noise,
    )


def gain_of(part: dict) -> float:
    return float(np.sqrt(np.mean(np.square(part.get("gain", 1.0)))))


def tracks_of(recipes: list[Path], plan: Path) -> dict[str, list[dict]]:
    found = {}
    for path in recipes:
        recipe = json.loads(path.read_text(encoding="utf-8"))
        folder = recipe["data_folder"].split("from-scratch/")[1]
        for clip in recipe["clips"]:
            parts = [
                {"file": f"{folder}/{source['path']}", "gain": gain_of(source)}
                for track in clip.get("tracks", [])
                if track.get("role") == "instrumental"
                for source in track.get("sources", [])
                if not source["path"].startswith("stems/")
            ]
            if parts:
                found.setdefault(clip["id"], parts)
    for item in json.loads(plan.read_text(encoding="utf-8"))["items"]:
        parts = [
            part
            for part in item.get("sources", {}).get("instrumental", [])
            if "file" in part and "/stems/" not in part["file"]
        ]
        if parts:
            found[item["id"]] = [
                {"file": part["file"], "gain": gain_of(part)} for part in parts
            ]
    return found


def band(
    song: str,
    file: str,
    parts: list[dict],
    known: dict[str, dict],
    doubted: frozenset[str] = frozenset(),
) -> tuple[dict, list[dict]]:
    whole = known[file]
    rows, noises = ([], [])
    held = [dict(part, row=known.get(part["file"])) for part in parts]
    sound = [
        part
        for part in held
        if part["row"] and part["row"].get("mean_dbfs") is not None
    ]
    together = sum(
        part["gain"] ** 2 * power(part["row"]["mean_dbfs"]) * part["row"]["seconds"]
        for part in sound
    )
    scale = power(whole["mean_dbfs"]) * whole["seconds"] / together if together else 1.0
    for part in held:
        verdict, steady, noise = of_track(part["row"], doubted)
        in_band = (
            None
            if noise is None
            else level(
                scale
                * part["gain"] ** 2
                * power(part["row"]["loud_dbfs"] + noise - whole["loud_dbfs"])
            )
        )
        rows.append(
            {
                "song": song,
                "track": Path(part["file"]).stem,
                "file": part["file"],
                "gain, dB": level(part["gain"] ** 2),
                "sounds, s": part["row"] and part["row"].get("sounds_s"),
                "silent, s": part["row"] and part["row"].get("closed_s"),
                "steady noise, dB under the track": noise,
                "seconds of it": steady and steady["s"],
                "sort": sort_of(steady) if steady else None,
                "strongest line, Hz": steady and steady["strongest_hz"],
                "lowest level it falls to, dB": part["row"]
                and part["row"].get("lowest_db"),
                "noise, dB under the band": in_band,
                "verdict": verdict,
            }
        )
        if verdict == SEEN:
            noises.append((in_band, rows[-1]))
    counts = Counter(row["verdict"] for row in rows)
    told = {
        "tracks held": len(rows),
        "tracks with noise": counts[SEEN],
        "tracks clean": counts[CLEAN],
        "tracks not known": counts[UNKNOWN],
        "steady noise in the whole band, dB": of_track(whole, doubted)[2],
        "lowest level the whole band falls to, dB": whole.get("lowest_db"),
    }
    if noises:
        loudest = max(noises, key=lambda noise: noise[0])
        told |= {
            "noise of the tracks together, dB": level(
                sum((power(noise) for noise, _ in noises))
            ),
            "loudest noise": f"{loudest[1]['sort']} in {loudest[1]['track']}",
            "its dB in the band": loudest[0],
        }
    return (told, rows)


def verdict_of(told: dict, picture: str | None) -> tuple[str, str]:
    several, open_ones = (told["tracks held"] > 1, told["tracks not known"])
    together, own = (
        told.get("noise of the tracks together, dB"),
        told["steady noise in the whole band, dB"],
    )
    seen = picture is not None and picture.startswith("noise is seen")
    own = None if several else own
    if (
        (together is not None and together > CLEAN_DB)
        or (own is not None and own > CLEAN_DB)
        or seen
    ):
        if told["tracks with noise"]:
            way = (
                "take it out of the one file"
                if not several
                else (
                    "take it out of each track, then add them up anew"
                    if not open_ones
                    else (
                        "take it out of the tracks that rest in the open; the "
                        "other tracks are not known"
                    )
                )
            )
        else:
            way = "the picture shows it, but no open rest gives its measure"
        return (SEEN, way)
    if picture is not None and picture.startswith("noise is played"):
        return (PLAYED, "ask whether it is music")
    return (UNKNOWN, "ear, or a picture of each track" if several else "ear")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "The noise in all that is learned as music: one row a "
            "band, one row a track."
        )
    )
    parser.add_argument("songs", type=Path)
    parser.add_argument(
        "--floor", type=Path, required=True, help="what band_floor.py measured"
    )
    parser.add_argument("--clean", type=Path, required=True)
    parser.add_argument("--guests", type=Path, required=True)
    parser.add_argument(
        "--out", type=Path, required=True, help="folder for bands.tsv and tracks.tsv"
    )
    args = parser.parse_args()

    def read(path):
        return json.loads(path.read_text(encoding="utf-8"))

    known = {
        row["file"]: row
        for row in map(json.loads, args.floor.read_text(encoding="utf-8").splitlines())
    }
    marked = read(HERE / "clean_marks.json")
    marks = {
        name: why
        for why, names in marked["left out"]["bands"].items()
        for name in names
    }
    beside = marked["lent and laid"]
    marks |= {
        name: why
        for why, names in beside.items()
        if isinstance(names, list)
        for name in names
    }
    doubted = frozenset(
        marked["steady noise looked at"]["not noise"]
        | marked["steady noise looked at"]["not sure"]
    )
    clean = {row["song"]: row for row in read(args.clean) if row["kind"] == "band"}
    parts = tracks_of(
        sorted((ROOT / "rounds").glob("round-*/recipe.json")),
        ROOT / "rounds" / "effects-check" / "plan.json",
    )
    training, checks = (
        {song["song"] for song in read(TRAIN / "songs.json")},
        {song["song"] for song in read(TRAIN / "check_songs.json")},
    )
    songs = [song for song in read(args.songs) if "instrumental" in song["stems"]]
    own = {song["song"] for song in songs}
    lent = [song for song in read(args.guests) if song["song"] not in own]
    solos = read(TRAIN / "laid_solos.json")
    todo = [
        (
            song["song"],
            "band of a song",
            ", ".join(song["heard"]["band"]),
            (
                "check"
                if song["song"] in checks
                else (
                    "learning"
                    if song["song"] in training
                    else "not in the list of the training"
                )
            ),
            song["stems"]["instrumental"]["file"],
            parts.get(song["song"]),
        )
        for song in songs
    ]
    todo += [
        (
            song["song"],
            "lent band",
            ", ".join(song.get("band") or []),
            "learning",
            song["stems"]["instrumental"]["file"],
            None,
        )
        for song in lent
    ]
    todo += [
        (
            solo["name"],
            "single instrument laid in",
            solo["player"],
            "learning",
            solo["file"],
            None,
        )
        for solo in solos
    ]
    bands, tracks = ([], [])
    for song, what, who, half, file, held in todo:
        told, rows = band(
            song, file, held or [{"file": file, "gain": 1.0}], known, doubted
        )
        picture = marks.get(song)
        minutes = known[file]["sounds_s"] / 60
        by_eye = song in beside["clean"]
        if by_eye:
            verdict, way, good = (CLEAN, "nothing", minutes)
        elif song in clean and what == "band of a song":
            verdict, way, good = (
                CLEAN,
                "nothing",
                min(minutes, clean[song]["sounding_s"] / 60),
            )
            if good < 0.98 * minutes:
                way = "only the kept places are clean"
            else:
                good = minutes
        else:
            (verdict, way), good = (verdict_of(told, picture), 0.0)
        bands.append(
            {
                "song": song,
                "what": what,
                "who": who,
                "half": half,
                "sounds, min": round(minutes, 2),
                "clean, min": round(good, 2),
                **told,
                "by the picture": picture
                or (
                    "clean"
                    if by_eye or (song in clean and what == "band of a song")
                    else "not looked at"
                ),
                "verdict": verdict,
                "what can be done": way,
            }
        )
        tracks += rows
    for name, columns, rows in (
        ("bands", COLUMNS, bands),
        ("tracks", TRACK_COLUMNS, tracks),
    ):
        with (args.out / f"{name}.tsv").open("w", encoding="utf-8", newline="") as out:
            writer = csv.DictWriter(
                out, columns, delimiter="\t", restval="", lineterminator="\n"
            )
            writer.writeheader()
            writer.writerows(
                {key: "" if value is None else value for key, value in row.items()}
                for row in rows
            )
    for what in dict.fromkeys(row["what"] for row in bands):
        for half in dict.fromkeys(row["half"] for row in bands if row["what"] == what):
            some = [row for row in bands if row["what"] == what and row["half"] == half]
            emit(
                what,
                "|",
                half,
                "|",
                len(some),
                "recordings",
                round(sum(row["sounds, min"] for row in some), 1),
                "min, of several tracks",
                sum(row["tracks held"] > 1 for row in some),
            )
            for verdict in (CLEAN, SEEN, PLAYED, UNKNOWN):
                these = [row for row in some if row["verdict"] == verdict]
                emit(
                    "   ",
                    verdict,
                    len(these),
                    round(sum(row["sounds, min"] for row in these), 1),
                    "min, clean of them",
                    round(sum(row["clean, min"] for row in these), 1),
                    dict(Counter(row["what can be done"] for row in these)),
                )
    emit("tracks", Counter(row["verdict"] for row in tracks))


if __name__ == "__main__":
    main()
