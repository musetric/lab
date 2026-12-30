from __future__ import annotations

import argparse
import json
from pathlib import Path

from musetric_toolkit.stem_sources.locations import STEM_PROJECT
from musetric_toolkit.stem_sources.output import emit

LISTED = STEM_PROJECT / "tools" / "rounds" / "fixed_tones.json"
LOOKED = LISTED.with_name("fixed_tones_looked.json")
VERDICTS = ("hum", "hum in parts", "tone of a device", "doubtful", "music", "none seen")
CUT_FROM = VERDICTS[:3]
APART_HZ, APART_SHARE, FEWEST, LEAST_SHARE, LEAST_OVER_DB = (0.03, 6e-05, 5, 0.45, 8.0)
HIGH_APART_HZ = 0.7
LOUD_FIRST_DB = -45.0


def on_the_comb(line: dict, base: float) -> int | None:
    order = round(line["hz"] / base)
    return (
        order
        if order >= 1
        and abs(line["hz"] - order * base) <= APART_HZ + APART_SHARE * line["hz"]
        else None
    )


def told(line: dict) -> bool:
    seen = [mark for mark in line["moments"] if mark in "01"]
    return (
        seen.count("1") >= FEWEST
        and seen.count("1") >= LEAST_SHARE * len(seen)
        and (line["over_beside_db"] >= LEAST_OVER_DB)
        and (not line["of_the_beat"])
    )


def comb_of(row: dict, base: float, top_hz: float) -> dict[int, dict]:
    found: dict[int, dict] = {}
    for line in row["lines"]:
        order = on_the_comb(line, base) if line["hz"] <= top_hz and told(line) else None
        if order and (
            order not in found
            or line["over_beside_db"] > found[order]["over_beside_db"]
        ):
            found[order] = line
    return found


def tone_of(line: dict, name: str | None) -> dict:
    return {
        "hz": line["hz"],
        "order": name,
        "read": "through the song",
        "under_loud_db": line["under_loud_db"],
        "over_beside_db": line["over_beside_db"],
        "read_in_share_of_the_song": line["read_in"],
        "there_where_it_could_be_read": line["of_these_there"],
        "gone_in_share_of_the_song": line["gone_in"],
        "level_moves_db": line["swing_db"],
        "level_by_fifths_db": line["by_fifths_db"],
    }


def nearest(lines: list[dict], hertz: float, within: float, whose: str) -> dict:
    line = min(lines, key=lambda one: abs(one["hz"] - hertz), default=None)
    if line is None or abs(line["hz"] - hertz) > within:
        raise SystemExit(
            f"{whose}: no line at {hertz} Hz, the nearest is {line and line['hz']}"
        )
    return line


def drift_of(line: dict, name: str | None) -> dict:
    return {
        "hz": line["hz"],
        "order": name,
        "read": "through the song, in wider places",
        "from_hz": line["from_hz"],
        "to_hz": line["to_hz"],
        "under_loud_db": line["under_loud_db"],
        "over_beside_db": line["over_beside_db"],
        "read_in_share_of_the_song": line["there"],
        "level_moves_db": line["level_moves_db"],
    }


def rest_of(line: dict, name: str | None) -> dict:
    return {
        "hz": line["hz"],
        "order": name,
        "read": "in the rests alone",
        "under_loud_db": line["under_loud_db"],
        "over_beside_db": line["over_neighbours_db"],
        "under_the_playing": line["under_the_playing"],
    }


def tones_of(  # noqa: C901
    row: dict, look: dict, drifting: list[dict], rests: list[dict]
) -> list[dict]:
    taken: dict[float, dict] = {}
    for comb in look.get("combs", []):
        for order, line in comb_of(
            row, comb["base_hz"], comb.get("top_hz", 500.0)
        ).items():
            taken[line["hz"]] = tone_of(line, f"{order} x {comb['base_hz']:g}")
    for hertz in look.get("hz", []):
        line = nearest(row["lines"], hertz, 0.02, row["name"])
        taken.setdefault(line["hz"], tone_of(line, None))
    for hertz in look.get("drifting_hz", []):
        line = nearest(drifting, hertz, 0.7, row["name"])
        taken.setdefault(line["hz"], drift_of(line, None))
    for comb in look.get("drifting_combs", []):
        for line in drifting:
            order = round(line["hz"] / comb["base_hz"])
            if (
                line["hz"] >= comb["from_hz"]
                and abs(line["hz"] - order * comb["base_hz"]) <= HIGH_APART_HZ
                and (not any(abs(line["hz"] - hertz) < 1 for hertz in taken))
            ):
                taken[line["hz"]] = drift_of(line, f"{order} x {comb['base_hz']:g}")
    for base in look.get("rests_base_hz", []):
        for line in rests:
            order = round(line["hz"] / base)
            if (
                line["hz"] == order * base
                and line["hz"] not in look.get("notes_hz", [])
                and (not any(abs(line["hz"] - hertz) < 1 for hertz in taken))
            ):
                taken[line["hz"]] = rest_of(line, f"{order} x {base:g}")
    return [taken[hertz] for hertz in sorted(taken)]


def entry_of(
    row: dict, look: dict | None, drifting: list[dict], rests: list[dict]
) -> dict:
    look = look or {
        "verdict": "none seen",
        "why": "no line passed the measure, or only such as come and go with the notes",
    }
    if look["verdict"] not in VERDICTS:
        raise SystemExit(f"{row['name']}: {look['verdict']}")
    tones = tones_of(row, look, drifting, rests)
    return {
        "name": row["name"],
        "kind": row["kind"],
        "people": row["people"],
        "file": row["file"],
        "seconds": row["seconds"],
        "loud_db": row["loud_db"],
        "verdict": look["verdict"],
        "why": look["why"],
        "looked_at": look.get("looked_at", False),
        "loudest_under_loud_db": max(
            (tone["under_loud_db"] for tone in tones), default=None
        ),
        "level_in_the_rests_db": {
            f"{line['hz']:g}": line["under_loud_db"]
            for line in rests
            if look["verdict"] in CUT_FROM
            and any(abs(line["hz"] - tone["hz"]) < 1 for tone in tones)
        },
        "tones": tones,
    }


def order_of(entry: dict) -> tuple:
    loudest = entry["loudest_under_loud_db"]
    return (
        VERDICTS.index(entry["verdict"]) if entry["verdict"] not in CUT_FROM else 0,
        -(loudest if loudest is not None else -999.0),
        entry["name"],
    )


def read(file: Path) -> list[dict]:
    return [json.loads(line) for line in file.read_text(encoding="utf-8").splitlines()]


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "The table of tones that stand through a song at one "
            "frequency: the rows of fixed_tones.py and what was "
            "seen in the pictures, the loudest first."
        )
    )
    parser.add_argument("rows", type=Path, nargs="+")
    parser.add_argument(
        "--drifting",
        type=Path,
        nargs="+",
        required=True,
        help="the rows of drifting_tones.py",
    )
    parser.add_argument(
        "--rests",
        type=Path,
        required=True,
        help="the hums found in the rests alone, by song and stem",
    )
    parser.add_argument(
        "--looked",
        type=Path,
        default=LOOKED,
        help=(
            "for each band a verdict, why, and the bases or the "
            "frequencies that are meant"
        ),
    )
    parser.add_argument("--out", type=Path, default=LISTED)
    args = parser.parse_args()
    looked = json.loads(args.looked.read_text(encoding="utf-8"))
    rows, drifting = (
        {row["name"]: row for file in files for row in read(file)}
        for files in (args.rows, args.drifting)
    )
    rests = {
        row["song"]: row["lines"]
        for row in read(args.rests)
        if row["stem"] == "instrumental"
    }
    if strangers := (set(looked) - set(rows)):
        raise SystemExit(f"looked at and not measured: {sorted(strangers)}")
    entries = sorted(
        (
            entry_of(
                row, looked.get(name), drifting[name]["lines"], rests.get(name, [])
            )
            for name, row in rows.items()
        ),
        key=order_of,
    )
    head = {
        "what": (
            "Tones that stand through a song at one frequency while "
            "the notes change: hums of the mains and whines of "
            "devices, in the bands of our songs and in the bands "
            "without a singer. Read, nothing cut."
        ),
        "rule": (
            "A line is one in windows of 6 s; under_loud_db is its "
            "level under the loud of the band (the highest "
            "twentieth of stretches of 0.75 s), over_beside_db how "
            "far it stands over what lies within 4 Hz of it. "
            "read_in_share_of_the_song is where nothing else covers "
            "it and it is there; there_where_it_could_be_read is "
            "its share of the moments that are open; "
            "gone_in_share_of_the_song is where the place is open "
            "and lies more than 5 dB under the line. A hum never "
            "goes away between the notes and its multiples lie on "
            "one base. hum in parts comes and goes with an "
            "instrument or a take."
        ),
        "none_seen": (
            "No proof of a clean band: a tone under the notes all "
            "the time is not found, nor one under -110 dBFS."
        ),
        "bands": len(entries),
        "people": len({person for entry in entries for person in entry["people"]}),
    }
    top = ",\n".join(
        (
            f" {json.dumps(name)}: {json.dumps(value, ensure_ascii=False)}"
            for name, value in head.items()
        )
    )
    body = ",\n".join(f"  {json.dumps(entry, ensure_ascii=False)}" for entry in entries)
    args.out.write_text(
        f'{{\n{top},\n "songs": [\n{body}\n ]\n}}\n', encoding="utf-8", newline="\n"
    )
    for verdict in VERDICTS:
        here = [entry for entry in entries if entry["verdict"] == verdict]
        emit(
            f"{verdict}: {len(here)} bands, {len({person for entry in here for person in entry['people']})} people, {sum((entry['loudest_under_loud_db'] or -999) > LOUD_FIRST_DB for entry in here)} louder than {LOUD_FIRST_DB:g} dB"  # noqa: E501
        )


if __name__ == "__main__":
    main()
