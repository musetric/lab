from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from musetric_toolkit.stem_sources.clean.beside import give_way
from musetric_toolkit.stem_sources.locations import STEM_PROJECT
from musetric_toolkit.stem_sources.output import emit
from musetric_toolkit.stem_sources.rounds.noise_bank import (
    decibels,
    in_bands,
    spectra,
    told,
)
from musetric_toolkit.stem_sources.rounds.outside_noise import (
    THIRDS,
    TONE_SIZE_S,
    lines_of,
    mains_of,
    third_edges,
)

HERE = STEM_PROJECT / "tools" / "rounds"
FROM_HZ, TO_HZ = (60.0, 13000.0)
LEAST_PIECE_S, LEAST_TRACK_S, LINES_LEAST_S = (0.2, 0.5, 0.75)
NEAR_DB, FAR_DB = (4.0, 6.0)
COMPARED = [index for index, hertz in enumerate(THIRDS) if FROM_HZ < hertz < TO_HZ]


def of_track(rows: list[dict], root: Path) -> dict | None:
    pieces = []
    with sf.SoundFile(root / rows[0]["file"]) as sound:
        rate = sound.samplerate
        for row in rows:
            if row["to"] - row["from"] >= LEAST_PIECE_S:
                sound.seek(round(row["from"] * rate))
                pieces.append(
                    sound.read(
                        round((row["to"] - row["from"]) * rate),
                        dtype="float32",
                        always_2d=True,
                    )
                )
    seconds = sum(len(piece) for piece in pieces) / rate
    if seconds < LEAST_TRACK_S:
        return None
    size = round(TONE_SIZE_S * rate) // 2 * 2
    powers = [
        in_bands(spectra(piece, rate, size, size // 4), rate, third_edges(rate))
        for piece in pieces
    ]
    thirds = decibels(np.median(np.concatenate(powers), 0) / np.log(2))
    longest = max(pieces, key=len)
    lines = lines_of(longest, rate) if len(longest) / rate >= LINES_LEAST_S else []
    base, share = mains_of(lines)
    kind = told(longest, rate, 0.0)
    level = float(decibels(np.median(np.concatenate(powers).sum(1))))
    return {
        "song": rows[0]["song"],
        "track": rows[0]["track"],
        "seconds": round(seconds, 1),
        "under_voice_db": round(level - rows[0]["loud_db"], 1),
        "kind": kind["kind"],
        "shares": kind["shares"],
        "mains_hz": base,
        "mains_share": round(share, 2),
        "lines": [
            line["hz"] for line in sorted(lines, key=lambda line: -line["over_db"])[:6]
        ],
        "thirds_db": [round(float(value), 1) for value in thirds],
    }


def shape_of(thirds: list[float]) -> np.ndarray:
    level = np.array(
        [thirds[index] if index < len(thirds) else -200.0 for index in COMPARED]
    )
    return level - level.mean()


def apart(first: np.ndarray, second: np.ndarray) -> float:
    difference = first - second
    return float(np.sqrt(np.mean((difference - difference.mean()) ** 2)))


def noises_of(listed: list[dict]) -> dict[str, np.ndarray]:
    noises: dict[str, list[dict]] = {}
    for row in listed:
        if row["file"].startswith("assets/"):
            noises.setdefault(row["noise"], []).append(row)
    return {
        name: np.mean([shape_of(row["thirds_db"]) for row in rows], 0)
        for name, rows in noises.items()
    }


def nearest(
    own: list[dict], noises: dict[str, np.ndarray]
) -> tuple[list[dict], list[dict]]:
    names = list(noises)
    away = np.array(
        [
            [apart(shape_of(track["thirds_db"]), noises[name]) for name in names]
            for track in own
        ]
    )
    ours = [
        {
            "song": track["song"],
            "track": track["track"],
            "kind": track["kind"],
            "under_voice_db": track["under_voice_db"],
            "nearest": names[int(row.argmin())],
            "apart_db": round(float(row.min()), 1),
        }
        for track, row in zip(own, away, strict=False)
    ]
    theirs = [
        {
            "noise": name,
            "nearest": f"{own[int(row.argmin())]['song']} {own[int(row.argmin())]['track']}",  # noqa: E501
            "apart_db": round(float(row.min()), 1),
        }
        for name, row in zip(names, away.T, strict=False)
    ]
    return (ours, theirs)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "The noises in the rests of our own songs by their "
            "spectra, one row a track, from the calm pieces of the "
            "map of the pauses, and how far each is from the "
            "nearest noise from outside, and the other way round, "
            "as the difference of their shapes from 60 Hz to 13 kHz "
            "whatever the gain."
        )
    )
    parser.add_argument(
        "own",
        type=Path,
        help="the spectra of our own noises; made from --calm if it is not there",
    )
    parser.add_argument("--calm", type=Path, help="calm.jsonl of the map of the pauses")
    parser.add_argument("--root", type=Path)
    parser.add_argument("--listed", type=Path, default=HERE / "steady_noises.json")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    give_way()
    if not args.own.exists():
        tracks: dict[tuple[str, str], list[dict]] = {}
        for line in args.calm.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            tracks.setdefault((row["song"], row["track"]), []).append(row)
        rows = [
            row for pieces in tracks.values() if (row := of_track(pieces, args.root))
        ]
        args.own.write_text(
            "[\n" + ",\n".join(json.dumps(row) for row in rows) + "\n]\n",
            encoding="utf-8",
            newline="\n",
        )
        emit(len(tracks), "tracks,", len(rows), "with enough calm noise")
    ours, theirs = nearest(
        json.loads(args.own.read_text(encoding="utf-8")),
        noises_of(json.loads(args.listed.read_text(encoding="utf-8"))["pieces"]),
    )
    args.out.write_text(
        json.dumps({"ours": ours, "theirs": theirs}, ensure_ascii=False, indent=1)
        + "\n",
        encoding="utf-8",
        newline="\n",
    )
    for name, rows in (("ours", ours), ("from outside", theirs)):
        away = [row["apart_db"] for row in rows]
        emit(
            name,
            len(away),
            "middle",
            np.median(away),
            "near",
            sum(value <= NEAR_DB for value in away),
            "far",
            sum(value > FAR_DB for value in away),
        )


if __name__ == "__main__":
    main()
