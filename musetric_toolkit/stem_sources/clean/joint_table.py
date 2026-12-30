# ruff: noqa: PLR2004
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from musetric_toolkit.stem_sources.locations import STEM_PROJECT
from musetric_toolkit.stem_sources.output import emit

ROLES = {
    "dry_lead": "leads",
    "double_harmony": "second voices",
    "backing": "backings",
    "voices": "several voices apart",
}
MARKS = {"strict": (0, 1), "soft by the band": (1,), "by the measured level": (2,)}
COLUMNS = ("strict", "with the soft seconds", "by the measured level")
SETTLED = ("cut", "cut before, passed by ear", "uncut, quiet enough")
NOT_IN_LIST = "not in the list of the cut"
BARS = (72.0, 62.0, 55.0)
TEACHES, FROM_250_HZ, OPEN_ROOM_READS_DB = ("may teach", 1, -4.6)


def table(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file, delimiter="\t"))


def write(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(
            file, list(rows[0]), delimiter="\t", lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)


def by_voice(path: Path) -> dict[str, dict]:
    return {
        row["voice"]: row
        for row in map(json.loads, path.read_text(encoding="utf-8").splitlines())
    }


def covered(spans: list, begins: float, ends: float) -> float:
    length, reached = (0.0, begins)
    for first, last in sorted(spans):
        first, last = (max(first, reached), min(last, ends))  # noqa: PLW2901
        length += max(0.0, last - first)
        reached = max(reached, last)
    return length


def home_of(cuts: Path, voice: str) -> Path:
    return cuts / voice.replace(".", "/", 1)


def held_spans(rows: list[dict], cuts: Path) -> dict[str, list]:
    held = defaultdict(list)
    for row in rows:
        if row.get("forbids") != "noise":
            held[row["voice"]].append(row)
    spans = {}
    for voice, places in held.items():
        file = home_of(cuts, voice) / "cleaned.flac"
        mark = hashlib.sha256(file.read_bytes()).hexdigest() if file.exists() else ""
        spans[voice] = [
            (row["from"], row["to"]) for row in places if row.get("of", mark) == mark
        ]
    return spans


def without_floor(cuts: Path, voice: str) -> list:
    told = home_of(cuts, voice) / "cut.json"
    return (
        [
            tuple(span)
            for span in json.loads(told.read_text(encoding="utf-8"))["told"].get(
                "floor_not_known_s"
            )
            or []
        ]
        if told.exists()
        else []
    )


def stands_under(rests: dict | None, asked: dict | None) -> float | None:
    levels, steps = (
        (rests or {}).get("under_loud_db"),
        (asked or {}).get("under_over_rest_db"),
    )
    if not levels or not steps or rests["even_share"] >= 0.5:
        return None
    return round(min(levels[FROM_250_HZ:]) - max(0.0, steps[0] - OPEN_ROOM_READS_DB), 1)


def minutes_of(seconds: list[dict], held: dict, bare: dict) -> dict[str, dict]:
    told = defaultdict(
        lambda: {
            "free": [0.0] * 3,
            "left": [0.0] * 3,
            "held": [0.0] * 3,
            "without a floor": [0.0] * 3,
        }
    )
    for row in seconds:
        if row["kind"] not in MARKS:
            continue
        voice, begins, ends = (row["voice"], float(row["from"]), float(row["to"]))
        open_ = covered(bare.get(voice, []), begins, ends)
        lost = covered([*bare.get(voice, []), *held.get(voice, [])], begins, ends)
        for column in MARKS[row["kind"]]:
            for name, amount in (
                ("free", ends - begins),
                ("left", ends - begins - lost),
                ("held", lost - open_),
                ("without a floor", open_),
            ):
                told[voice][name][column] += amount / 60
    return told


def total(rows: list[list[float]]) -> list[float]:
    return [sum(row[column] for row in rows) for column in range(3)]


def shown(name: str, minutes: list[float], more: str = "") -> str:
    return (
        f"{name:64}"
        + " ".join(f"{value:7.1f}" for value in minutes)
        + (f"   {more}" if more else "")
    )


def rows_of(
    words: dict, voices: dict, minutes: dict, stands: dict, cuts: Path
) -> list[dict]:
    rows = []
    for voice in sorted({*words, *voices}):
        _song, stem = voice.split(".")
        word, mask, told = (words.get(voice, {}), voices.get(voice, {}), minutes[voice])
        settled, home = (word.get("word", NOT_IN_LIST) in SETTLED, home_of(cuts, voice))
        counts = settled and mask.get("group") == TEACHES and (max(told["left"]) > 0)
        minutes_told = {
            f"{name}, min": f"{(told['left'] if counts else told['free'])[column]:.2f}"
            for column, name in enumerate(COLUMNS)
        }
        rows.append(
            {
                "voice": voice,
                "role": ROLES[stem],
                "word": word.get("word", NOT_IN_LIST),
                "counts": "yes" if counts else "no",
                **minutes_told,
                "reason": word.get("reason", ""),
                "by the headphones": mask.get("group", "not asked"),
                "single notes": mask.get("single_notes", ""),
                "beat": mask.get("beat", ""),
                "noise under the singing rests on": word.get("rests_on", ""),
                "noise under the loud singing, dB": (
                    "" if stands.get(voice) is None else stands[voice]
                ),
                "cut": home.as_posix() if (home / "cleaned.flac").exists() else "",
            }
        )
    return rows


def joint(rows: list[dict], minutes: dict, voices: dict) -> list[str]:
    may = [row for row in rows if row["by the headphones"] == TEACHES]
    kept = [row for row in may if row["counts"] == "yes"]
    settled = [row["voice"] for row in may if row["word"] in SETTLED]

    def left(some):
        return total([minutes[row["voice"]]["left"] for row in some])

    lines = [
        shown("minutes", [0, 0, 0]).replace("0.0", "   ").rstrip()
        + " "
        + ", ".join(COLUMNS)
    ]
    for role in ROLES.values():
        some = [row for row in kept if row["role"] == role]
        lines.append(
            shown(
                role,
                left(some),
                f"{len(some)} voices, {len({row['voice'].split('.')[0] for row in some})} songs",  # noqa: E501
            )
        )
    lines.append(
        shown(
            "together",
            left(kept),
            f"{len(kept)} voices, {len({row['voice'].split('.')[0] for row in kept})} songs",  # noqa: E501
        )
    )
    for word in sorted({row["word"] for row in may} - set(SETTLED)):
        some = [row for row in may if row["word"] == word]
        lines.append(
            shown(
                f"  taken away by: {word}",
                total([minutes[row["voice"]]["free"] for row in some]),
                " ".join(
                    row["voice"]
                    for row in some
                    if max(minutes[row["voice"]]["free"]) > 0
                ),
            )
        )
    for name in ("held", "without a floor"):
        lines.append(
            shown(
                f"  taken away in voices that count: {name}",
                total([minutes[voice][name] for voice in settled]),
            )
        )
    lines.append(
        shown(
            "before the noise, by the headphones alone",
            total([minutes[row["voice"]]["free"] for row in may]),
        )
    )
    for column, name in (("single_notes", "single notes"), ("beat", "a beat")):
        some = [
            row
            for row in kept
            if voices[row["voice"]].get(column) not in ("asked", "found")
        ]
        lines.append(
            shown(
                f"of the voices that count, not asked for {name}",
                left(some),
                f"{len(some)} voices",
            )
        )
    return lines


def with_band(rows: list[dict], minutes: dict, bands: dict) -> list[str]:
    leads, songs = (
        {
            row["voice"].split(".")[0]: row["voice"]
            for row in rows
            if row["counts"] == "yes" and row["role"] == "leads"
        },
        defaultdict(list),
    )
    for song in leads:
        band = bands.get(song, {"may_go": "no", "word": "not in the list of bands"})
        songs[
            {
                "yes": "may teach, heard by the listener",
                "by the rule": "may teach by the rule for synthesised instruments",
            }.get(band["may_go"], band["word"])
        ].append(song)
    return [
        shown(
            f"band {word}",
            total([minutes[leads[song]]["left"] for song in some]),
            f"{len(some)} songs with a lead: {' '.join(sorted(some))}",
        )
        for word, some in sorted(songs.items())
    ]


def at_other_bars(
    rows: list[dict], minutes: dict, stands: dict, levels: dict, bars: tuple = BARS
) -> list[str]:
    may, lines = ([row for row in rows if row["by the headphones"] == TEACHES], [])
    for bar in bars:
        goes = [
            row
            for row in may
            if row["counts"] == "yes"
            or (
                row["word"] not in SETTLED
                and row["looser"]
                and (stands.get(row["voice"]) is not None)
                and (stands[row["voice"]] >= bar)
                and (max(minutes[row["voice"]]["free"]) > 0)
            )
        ]
        some = {
            row["voice"]: minutes[row["voice"]][
                "left" if row["counts"] == "yes" else "free"
            ]
            for row in goes
        }
        leads = {
            voice.split(".")[0]: voice for voice in some if voice.endswith(".dry_lead")
        }
        told = {song: levels.get(song, {}) for song in leads}
        read = [
            song
            for song in leads
            if told[song].get("db") and float(told[song]["db"]) >= bar
        ]
        good = [
            song
            for song in leads
            if told[song].get("answer") == "may go"
            or (song in read and told[song]["answer"] != "a hum")
        ]
        groups = {
            "songs with lead and band": good,
            "the band would go but for a hum": [
                song for song in read if song not in good
            ],
            "the band cannot be read": [
                song
                for song in leads
                if song not in good
                and told[song].get("answer", "not asked")
                in ("no readable rest", "not asked")
            ],
        }
        lines.append(
            shown(
                f"noise {bar:.0f} dB: voices",
                total(list(some.values())),
                f"{len(some)} voices; new: "
                + " ".join(row["voice"] for row in goes if row["counts"] != "yes"),
            )
        )
        for name, songs in groups.items():
            lines.append(
                shown(
                    f"noise {bar:.0f} dB: {name}",
                    total([some[leads[song]] for song in songs]),
                    f"{len(songs)} songs: {' '.join(sorted(songs))}",
                )
            )
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Count the minutes of singing that are free of the "
            "headphones and have their noise settled, voice by "
            "voice, and what each reason takes away."
        )
    )
    parser.add_argument(
        "--words",
        type=Path,
        required=True,
        help=(
            "one row per voice: voice, word, reason, rests_on, "
            "looser; the word is changed here, by hand, when a "
            "voice was looked at anew"
        ),
    )
    parser.add_argument(
        "--seconds",
        type=Path,
        required=True,
        help="the seconds of the headphone question, seconds-N.tsv",
    )
    parser.add_argument(
        "--voices",
        type=Path,
        required=True,
        help="the voices of the same question, voices-N.tsv",
    )
    parser.add_argument(
        "--cuts",
        type=Path,
        required=True,
        help="the folder of the cuts, one folder per song and stem",
    )
    parser.add_argument(
        "--held",
        type=Path,
        default=STEM_PROJECT / "tools" / "train" / "held_seconds.json",
    )
    parser.add_argument(
        "--bands",
        type=Path,
        required=True,
        help="the words on the bands, bands-now.tsv",
    )
    parser.add_argument(
        "--rests",
        type=Path,
        required=True,
        help="rest_levels.py: how far the rests lie under the loud singing",
    )
    parser.add_argument(
        "--under",
        type=Path,
        required=True,
        help="shut_rests.py: what stands under the lowest partial over the rests",
    )
    parser.add_argument(
        "--band-levels",
        type=Path,
        required=True,
        help=(
            "song, db, answer: how far the noise in the rests of a "
            "band lies under its loud playing"
        ),
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="the table of the voices; the counts go beside it as .txt",
    )
    args = parser.parse_args()
    words, voices = (
        {row["voice"]: row for row in table(path)} for path in (args.words, args.voices)
    )
    rests, asked, seconds = (
        by_voice(args.rests),
        by_voice(args.under),
        table(args.seconds),
    )
    settled = {voice for voice, row in words.items() if row["word"] in SETTLED}
    held = {
        voice: spans
        for voice, spans in held_spans(
            json.loads(args.held.read_text(encoding="utf-8")), args.cuts
        ).items()
        if voice in settled
    }
    minutes = minutes_of(
        seconds,
        held,
        {
            voice: without_floor(args.cuts, voice)
            for voice in settled
            if words[voice]["word"] == "cut"
        },
    )
    stands = {
        voice: stands_under(rests.get(voice), asked.get(voice)) for voice in words
    }
    rows = rows_of(words, voices, minutes, stands, args.cuts)
    write(args.out, rows)
    loose = [
        {**row, "looser": words.get(row["voice"], {}).get("looser") != "no"}
        for row in rows
    ]
    lines = [
        f"seconds from {args.seconds.name}, words from {args.words.name}",
        "",
        *joint(rows, minutes, voices),
        "",
        *with_band(rows, minutes, {row["song"]: row for row in table(args.bands)}),
    ]
    lines += [
        "",
        (
            "on paper only, no rule: other bars for the broad noise "
            "under the loud singing or playing"
        ),
        *at_other_bars(
            loose,
            minutes,
            stands,
            {row["song"]: row for row in table(args.band_levels)},
        ),
    ]
    args.out.with_suffix(".txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    emit("\n".join(lines))


if __name__ == "__main__":
    main()
