from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf

from musetric_toolkit.stem_sources.clean.beside import give_way
from musetric_toolkit.stem_sources.locations import STEM_PROJECT
from musetric_toolkit.stem_sources.output import emit
from musetric_toolkit.stem_sources.rounds import steady_noises
from musetric_toolkit.stem_sources.rounds.noise_bank import decibels, in_bands, spectra
from musetric_toolkit.stem_sources.rounds.outside_noise import described, top_of
from musetric_toolkit.stem_sources.rounds.steady_noises import (
    BOUNDS,
    CODER_FROM,
    SIDES_APART,
    half_of,
)
from musetric_toolkit.stem_sources.rounds.struck_noise import strokes

HERE = STEM_PROJECT / "tools" / "rounds"
LISTED = HERE / "struck_noises.json"
KINDS = ("rain", "drips", "clock", "crackle", "clicks")
FEWEST = 3
BESIDE_AN_END, FOLLOWS, ABOVE_HZ = ((500.0, 3000.0), 0.3, 1000.0)
MOUTH_OVER_DB, HISS_BEHIND_DB, HISS_LONG_S, LIPS_LONG_S = (12.0, 10.0, 0.02, 0.01)


def like_a_mouth(stroke: dict) -> str | None:
    low, *upper = stroke["over"]
    if max(upper) < max(MOUTH_OVER_DB, low):
        return None
    if stroke["behind"] >= HISS_BEHIND_DB or stroke["long"] >= HISS_LONG_S:
        return "consonant"
    return "lips" if stroke["long"] <= LIPS_LONG_S else None


def of_strokes(found: list[dict], begin: float, seconds: float) -> dict:
    marked = [like_a_mouth(stroke) for stroke in found]
    return {
        "strokes": len(found),
        "strokes_per_s": round(len(found) / seconds, 2),
        "over_db": [
            round(float(value), 1)
            for value in np.percentile(
                [max(stroke["over"]) for stroke in found], (50, 95)
            )
        ],
        "like_lips_per_s": round(marked.count("lips") / seconds, 2),
        "like_consonants_per_s": round(marked.count("consonant") / seconds, 2),
        "like_a_mouth_at": [
            round(begin + stroke["at"], 2)
            for stroke, mark in zip(found, marked, strict=False)
            if mark
        ],
    }


def goes_on_above(wave: np.ndarray, rate: int, top: float) -> float:
    size, (near, far) = (round(0.01 * rate) // 2 * 2, BESIDE_AN_END)
    level = decibels(
        in_bands(
            spectra(wave, rate, size, size // 2),
            rate,
            [(top - far, top - near), (top + near, min(top + far, rate / 2))],
        )
    )
    return float(np.corrcoef(level.T)[0, 1])


def end_of(wave: np.ndarray, rate: int, top: int | None) -> int | None:
    while (
        top
        and top + BESIDE_AN_END[0] < rate / 2 - ABOVE_HZ
        and (goes_on_above(wave, rate, top) > FOLLOWS)
    ):
        top = top_of(wave, rate, top + ABOVE_HZ)
    return top


def row_of(job: tuple[dict, str]) -> dict:
    piece, root = job
    with sf.SoundFile(Path(root) / piece["file"].removeprefix("assets/")) as sound:
        rate = sound.samplerate
        sound.seek(round(piece["from"] * rate))
        wave = sound.read(
            round((piece["to"] - piece["from"]) * rate), dtype="float32", always_2d=True
        )[:, :2]
    told, seconds = (described(wave, rate), piece["to"] - piece["from"])
    apart = np.square(wave[:, 0] - wave[:, -1]).mean() / max(
        np.square(wave).mean(), 1e-20
    )
    holes = [value for value in told["holes"] if value is not None]
    return {
        **piece,
        "seconds": round(seconds, 2),
        **of_strokes(strokes(wave, rate), piece["from"], seconds),
        "level_db": told["level_db"],
        "mono": bool(apart < SIDES_APART),
        "rate": rate,
        "top_hz": end_of(wave, rate, told["top_hz"]),
        "coder": "holes" if max(holes) >= CODER_FROM else "not seen",
        "holes": told["holes"],
        "mains_hz": told["mains_hz"],
        "thirds_db": told["thirds_db"],
    }


def pieces_of(
    measured: dict[str, dict],
    looked: dict,
    known: dict[str, dict],
    halves: dict[str, str],
    assets: Path,
) -> tuple[list[dict], list[dict]]:
    taken, left = ([], [])
    for file, row in measured.items():
        name, words = (
            hashlib.sha1(file.encode(), usedforsecurity=False).hexdigest()[:4],
            known[file],
        )
        if name not in looked:
            continue
        seen, person = (looked[name], words["author"])
        shared = {
            "file": f"assets/{file}",
            "sha256": hashlib.sha256((assets / file).read_bytes()).hexdigest(),
            "person": person,
        }
        for begin, end in seen.get("keep", []):
            place = next(
                (
                    place
                    for place in row["places"]
                    if place["from"] - 0.05 <= begin < end <= place["to"] + 0.05
                ),
                None,
            )
            if place is None:
                raise SystemExit(
                    f"{name} {begin} to {end} lies in no stretch that was measured"
                )
            taken.append(
                {
                    "noise": f"{person}: {seen['noise']}",
                    "kind": seen["kind"],
                    **shared,
                    "from": begin,
                    "to": end,
                    "half": halves.get(person) or half_of(person),
                    "thing": words["thing"],
                    "licence": words["licence"],
                    "page": words["page"],
                    "by": "measured, and looked at from near",
                    "passed": place.get("passed", "whole"),
                }
            )
        if "why" in seen:
            left.append({**shared, "all": "keep" not in seen, "why": seen["why"]})
    return (taken, left)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "The second list of noises, beside the steady ones: "
            "rain with its drops, clocks, crackle, clicks and light "
            "knocks, for a network that takes out what no steady "
            "cut can take. Same sides by person as in the steady "
            "list."
        )
    )
    parser.add_argument(
        "folder",
        type=Path,
        help=(
            "holds NAME.json with the recordings, NAME.jsonl as "
            "measured by struck_noise.py, and NAME-looked.json"
        ),
    )
    parser.add_argument("names", nargs="+")
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--out", type=Path, default=LISTED)
    args = parser.parse_args()
    steady_noises.SETTINGS.check()

    def read(path):
        return json.loads(path.read_text(encoding="utf-8"))

    halves = {
        piece["person"]: piece["half"] for piece in read(steady_noises.LISTED)["pieces"]
    }
    pieces, left, asked = ([], [], {})
    for name in args.names:
        known = {row["file"]: row for row in read(args.folder / f"{name}.json")}
        measured = {
            row["file"]: row
            for row in map(
                json.loads,
                (args.folder / f"{name}.jsonl")
                .read_text(encoding="utf-8")
                .splitlines(),
            )
        }
        taken, out = pieces_of(
            measured,
            read(args.folder / f"{name}-looked.json"),
            known,
            halves,
            args.assets,
        )
        pieces, left = (pieces + taken, left + out)
        for row in known.values():
            asked[row["author"]] = asked.get(row["author"], 0) + 1
    with ProcessPoolExecutor(args.jobs, initializer=give_way) as pool:
        rows = list(pool.map(row_of, [(piece, str(args.assets)) for piece in pieces]))
    for noise in {row["noise"] for row in rows}:
        same = [row for row in rows if row["noise"] == noise]
        top, seconds = (
            min((row["top_hz"] for row in same if row["top_hz"]), default=None),
            round(sum(row["seconds"] for row in same), 2),
        )
        for row in same:
            row["top_hz"], row["noise_seconds"] = (top, seconds)
    if few := [
        (row["noise"], row["from"], row["strokes"])
        for row in rows
        if row["strokes"] < FEWEST
    ]:
        raise SystemExit(f"steady, no strokes in it: {few}")
    head = {
        "what": (
            "Noises that are not steady: rain with its drops, "
            "clocks, crackle, clicks and light knocks. Real "
            "recordings, none made. A second list beside "
            "steady_noises.json, for what no steady cut can take."
        ),
        "rule": (
            "A stretch is in if the measure of struck_noise.py "
            "found nothing in it that lasts, no tone, patch or "
            "silence longer than a stroke, and no voice, animal, "
            "music, breath or lips stood in its picture from near. "
            "passed says whole, or that only the ring of its "
            "strokes lasts, as of a drop on a car. strokes_per_s "
            "counts what stands above the bound over the running "
            "middle of 1 s in one of three bands, 200 to 1000 Hz, "
            "to 4 kHz and to 16 kHz; over_db is how far the middle "
            "one and the highest twentieth stand over it. "
            "like_a_mouth_at names the seconds of the strokes that "
            "have the shape of a singer's lips or of a consonant "
            "with hiss behind it: by their sound alone nobody can "
            "tell them from a mouth, so no network may learn from "
            "them that such a stroke always goes. top_hz, coder, "
            "seconds and noise_seconds are as in "
            "steady_noises.json."
        ),
        "bounds": BOUNDS,
        "read": dict(sorted(asked.items())),
    }
    lines = ",\n".join(f"  {json.dumps(row, ensure_ascii=False)}" for row in rows)
    others = ",\n".join(f"  {json.dumps(row, ensure_ascii=False)}" for row in left)
    top = ",\n".join(
        (
            f" {json.dumps(name)}: {json.dumps(value, ensure_ascii=False)}"
            for name, value in head.items()
        )
    )
    args.out.write_text(
        f'{{\n{top},\n "pieces": [\n{lines}\n ],\n "left_out": [\n{others}\n ]\n}}\n',
        encoding="utf-8",
        newline="\n",
    )
    for kind in KINDS:
        for half in ("learning", "testing"):
            of = [row for row in rows if (row["kind"], row["half"]) == (kind, half)]
            emit(
                kind,
                half,
                len(of),
                "pieces,",
                len({row["noise"] for row in of}),
                "noises,",
                len({row["person"] for row in of}),
                "people,",
                round(sum(row["seconds"] for row in of) / 60, 2),
                "min",
            )


if __name__ == "__main__":
    main()
