# ruff: noqa: PLR2004
from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf

from musetric_toolkit.stem_sources.clean.beside import give_way
from musetric_toolkit.stem_sources.locations import STEM_PROJECT, catalog
from musetric_toolkit.stem_sources.output import emit
from musetric_toolkit.stem_sources.rounds.outside_noise import described

HERE = STEM_PROJECT / "tools" / "rounds"
LISTED, OURS = (HERE / "steady_noises.json", HERE / "noise_for_the_denoiser.json")
SHORTEST_S, TOGETHER_S = (1.0, 1.0)
HELD_BACK = 5
LINES_SHARE, CODER_FROM, SIDES_APART = (0.2, 1.8, 0.0001)
BOUNDS = {
    "what": (
        "the most that one person and one noise may give, as a "
        "share of all examples of a lesson"
    ),
    "person": 0.1,
    "noise": 0.02,
}
SETTINGS = catalog(
    "rounds",
    "steady_noises",
    "the half of each person who was placed by hand and who stands for a rest "
    "without a singer",
)


def half_of(person: str) -> str:
    return SETTINGS["halves_by_hand"].get(person) or (
        "testing"
        if int(hashlib.sha256(person.encode()).hexdigest(), 16) % HELD_BACK == 0
        else "learning"
    )


def kind_of(rows: list[dict]) -> str:
    seconds = [row["to"] - row["from"] for row in rows]
    mains, own, low, high = np.average([row["shares"] for row in rows], 0, seconds)
    if mains + own >= LINES_SHARE:
        return "hum" if mains >= own else "machine"
    return "rumble" if low > 0.5 else "hiss" if high > 0.5 else "room"


def row_of(job: tuple[dict, str, list[tuple[float, float]]]) -> dict:
    piece, root, places = job
    parts = []
    with sf.SoundFile(Path(root) / piece["file"]) as sound:
        rate = sound.samplerate
        for begin, end in places:
            sound.seek(round(begin * rate))
            parts.append(
                sound.read(
                    round((end - begin) * rate), dtype="float32", always_2d=True
                )[:, :2]
            )
    wave = np.concatenate(parts)
    told = described(wave, rate)
    holes = [value for value in told["holes"] if value is not None]
    apart = np.square(wave[:, 0] - wave[:, -1]).mean() / max(
        np.square(wave).mean(), 1e-20
    )
    return {
        **piece,
        "kind": None,
        "level_db": told["level_db"],
        "mono": bool(apart < SIDES_APART),
        "rate": rate,
        "top_hz": told["top_hz"],
        "coder": (
            "holes" if max(holes) >= CODER_FROM else piece.get("coder", "not seen")
        ),
        "holes": told["holes"],
        "mains_hz": told["mains_hz"],
        "lines_hz": [
            line["hz"]
            for line in sorted(told["lines"], key=lambda line: -line["share"])[:6]
        ],
        "shares": [
            told["mains_share"],
            told["other_share"],
            told["shares"]["under 150 Hz"],
            told["shares"]["over 2 kHz"],
        ],
        "thirds_db": told["thirds_db"],
    }


def heard_in(row: dict, rows: list[dict]) -> list[tuple[float, float]]:
    together = row["to"] - row["from"] < SHORTEST_S
    return [
        (other["from"], other["to"])
        for other in rows
        if other is row
        or (together and (other["file"], other["noise"]) == (row["file"], row["noise"]))
    ]


def from_outside(
    picked: list[dict], looked: dict, known: dict, people: dict
) -> tuple[list[dict], list[dict]]:
    taken, left = ([], [])
    for file in dict.fromkeys(row["file"] for row in picked):
        name = hashlib.sha1(file.encode(), usedforsecurity=False).hexdigest()[:4]
        stretches, seen, words = (
            [row for row in picked if row["file"] == file],
            looked[name],
            known[file],
        )
        person = people.get(words["author"], words["author"])
        shared = {
            "file": f"assets/{file}",
            "sha256": stretches[0]["sha256"],
            "person": person,
        }
        for begin, end, *other in seen.get("keep", []):
            if not any(
                row["from"] - 0.05 <= begin < end <= row["to"] + 0.05
                for row in stretches
            ):
                raise SystemExit(
                    f"{name} {begin} to {end} lies in no stretch that was measured"
                )
            taken.append(
                {
                    "noise": f"{person}: {(other[0] if other else seen['noise'])}",
                    **shared,
                    "from": begin,
                    "to": end,
                    "half": seen.get("half") or half_of(person),
                    "thing": words["thing"],
                    "licence": words["licence"],
                    "page": words["page"],
                    "by": "measured, and looked at from near",
                    **({"coder": words["coder"]} if "coder" in words else {}),
                }
            )
        if "why" in seen:
            left.append({**shared, "all": "keep" not in seen, "why": seen["why"]})
    return (taken, left)


def from_our_songs(listed: dict, out: dict) -> tuple[list[dict], list[dict]]:
    taken, noises = ([], {})
    left = list(
        {
            row["file"]: {
                "file": row["file"],
                "sha256": row["sha256"],
                "person": row["singer"],
                "all": True,
                "why": row["why"],
            }
            for row in [*listed["left_out"], *listed["left_out_of_the_test"]]
            if "file" in row
        }.values()
    )
    for row in [*listed["pieces"], *listed["tested_with"]]:
        noises.setdefault((row["song"], row["track"]), []).append(row)
    for (song, track), rows in noises.items():
        longest = max(row["to"] - row["from"] for row in rows)
        kept = [row for row in rows if row["to"] - row["from"] >= SHORTEST_S] or rows
        why = out.get(f"{song} {track}") or (
            f"no piece of 1 s and {sum(row['to'] - row['from'] for row in rows):.1f} s together"  # noqa: E501
            if longest < SHORTEST_S
            and sum(row["to"] - row["from"] for row in rows) < TOGETHER_S
            else None
        )
        shared = {
            "file": rows[0]["file"],
            "sha256": rows[0]["sha256"],
            "person": rows[0]["singer"] or SETTINGS["without_a_singer"],
        }
        if why:
            left.append({**shared, "all": True, "why": why})
            continue
        noise = "the mains in three operas" if song == "hum" else f"{song} {track}"
        taken += [
            {
                "noise": f"{shared['person']}: {noise}",
                **shared,
                "from": row["from"],
                "to": row["to"],
                "half": row["half"],
                "thing": f"a rest of {song} {track}",
                "licence": "as the song's",
                "page": None,
                "by": "noise_for_the_denoiser.json",
            }
            for row in kept
        ]
    return (taken, left)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "The one list of steady noises a network learns from "
            "and is tested with: what was measured and looked at in "
            "the recordings from outside, and the rests of our own "
            "songs. The halves are parted by person: a hash of the "
            "name draws every fifth for the test, where looked.json "
            "does not say the half."
        )
    )
    parser.add_argument(
        "batches",
        type=Path,
        nargs="+",
        help="folders, each with picked.json, looked.json and recordings.json",
    )
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument(
        "--ours",
        type=Path,
        required=True,
        help="which of our own noises stay out, and why",
    )
    parser.add_argument(
        "--people",
        type=Path,
        help="two names of one person, as a map from one to the other",
    )
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--out", type=Path, default=LISTED)
    args = parser.parse_args()
    SETTINGS.check()

    def read(path):
        return json.loads(path.read_text(encoding="utf-8"))

    people = read(args.people) if args.people else {}
    ours, left = from_our_songs(read(OURS), read(args.ours))
    outside, asked = ([], {})
    for folder in args.batches:
        known = {row["file"]: row for row in read(folder / "recordings.json")}
        taken, out = from_outside(
            read(folder / "picked.json"), read(folder / "looked.json"), known, people
        )
        outside, left = (outside + taken, left + out)
        for row in known.values():
            person = people.get(row["author"], row["author"])
            asked.setdefault(person, set()).add(row["file"])
    jobs = [(row, str(args.data), heard_in(row, ours)) for row in ours] + [
        (
            {**row, "file": row["file"].removeprefix("assets/")},
            str(args.assets),
            heard_in(row, outside),
        )
        for row in outside
    ]
    with ProcessPoolExecutor(args.jobs, initializer=give_way) as pool:
        rows = list(pool.map(row_of, jobs))
    of_noise = {
        noise: [row for row in rows if row["noise"] == noise]
        for noise in {row["noise"] for row in rows}
    }
    kinds = {noise: kind_of(pieces) for noise, pieces in of_noise.items()}
    tops = {
        noise: min(
            (piece["top_hz"] for piece in pieces if piece["top_hz"]), default=None
        )
        for noise, pieces in of_noise.items()
    }
    seconds = {
        noise: round(sum(piece["to"] - piece["from"] for piece in pieces), 2)
        for noise, pieces in of_noise.items()
    }
    rows = [
        {
            **row,
            "file": source["file"],
            "kind": kinds[row["noise"]],
            "top_hz": tops[row["noise"]],
            "seconds": round(row["to"] - row["from"], 2),
            "noise_seconds": seconds[row["noise"]],
        }
        for row, source in zip(rows, [*ours, *outside], strict=False)
    ]
    halves = {}
    for row in rows:
        if halves.setdefault(row["person"], row["half"]) != row["half"]:
            raise SystemExit(f"{row['person']} stands on both sides")
    if once := {row["noise"] for row in rows if row["noise_seconds"] < TOGETHER_S}:
        raise SystemExit(f"under {TOGETHER_S} s together: {once}")
    head = {
        "what": (
            "Steady noises alone: hiss, rooms, hums, rumble and "
            "machines that run. Real recordings, none made, for a "
            "network to learn from and to be tested with."
        ),
        "rule": (
            "A stretch is in if the measure of outside_noise.py "
            "found no pitch, patch, stroke, silence or drift in it "
            "and nothing stood out in its picture from near, or if "
            "noise_for_the_denoiser.json holds it. noise names one "
            "device or one place; a trainer draws by it. The halves "
            "are parted by person. At top_hz the recording ends, by "
            "a coder or a filter; null where it goes to the top; "
            "above it nothing may be asked of a network, for a "
            "noise does not end where its recording does. seconds "
            "is the length of the piece, noise_seconds that of all "
            "pieces of its noise together: an example longer than "
            "that repeats the noise, and may not do so in a way "
            "that can be learned. shares are those of the mains, of "
            "other lines from 100 Hz on, of all under 150 Hz and of "
            "all over 2 kHz. coder says holes where a lossy coder "
            "emptied cells; not seen is no proof that there was "
            "none."
        ),
        "bounds": BOUNDS,
        "read": {person: len(files) for person, files in sorted(asked.items())},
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
    for half in ("learning", "testing"):
        of = [row for row in rows if row["half"] == half]
        emit(
            half,
            len(of),
            "pieces,",
            len({row["noise"] for row in of}),
            "noises,",
            len({row["person"] for row in of}),
            "people,",
            round(sum(row["to"] - row["from"] for row in of) / 60, 1),
            "min",
        )


if __name__ == "__main__":
    main()
