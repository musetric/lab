# ruff: noqa: PLR2004
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from musetric_toolkit.stem_sources.locations import STEM_PROJECT
from musetric_toolkit.stem_sources.output import emit
from musetric_toolkit.stem_sources.rounds.noise_in_voices import runs

HERE = STEM_PROJECT / "tools" / "rounds"
STEP, SIZE, OVER = (0.02, 0.0464, 10)
EDGES = (
    20,
    60,
    110,
    200,
    300,
    450,
    700,
    1000,
    1500,
    2200,
    3200,
    4500,
    6500,
    9000,
    12000,
    16000,
)
BANDS = tuple(itertools.pairwise(EDGES))
AREAS = ((20, 200), (200, 700), (700, 2200), (2200, 6500), (6500, 16000))
DEAD_DB, LEAST_DB = (-90.0, -112.0)
AROUND_S, QUIETEST, SEEN = (30.0, 10, 0.01)
OVER_FLOOR_DB, SOUND_DB, SLOPE_DB, CHANCES = (3.5, 7.0, 1.0, 4.0)
STILL_DB = np.array([5.0, 2.0, 1.8, 1.8, 2.0])
LOW_HZ, LOW_MOVES_DB = (110, 7.0)
AFTER_S, BEFORE_S, BESIDE_S, DEAD_BESIDE_S, SHORTEST_S = (0.35, 0.3, 0.1, 0.3, 0.5)
ALIKE_DB, AT_FLOOR_DB, ALONE_S, ALONE_MOVES_DB, LOUDEST_DB = (4.0, 1.5, 1.0, 2.5, -20.0)
LINE_DB, LINES_TO_HZ = (10.0, 1500.0)
MOST_OF_ONE_S = 40.0
DITHER_HZ, DITHER_SHARE, JOINED_LEAST_S = (16000, 0.5, 3.0)
CREDIT = ("title", "author", "page", "license", "author_says")


def decibels(power) -> np.ndarray:
    return 10 * np.log10(np.maximum(power, 1e-20))


def spectra(wave: np.ndarray, rate: int, size: int, hop: int) -> np.ndarray:
    window = np.hanning(size).astype(np.float32)
    scale = 2 / size / float((window**2).sum())
    count = 1 + (len(wave) - size) // hop
    power = np.zeros((count, size // 2 + 1), np.float32)
    for channel in wave.T:
        pieces = np.lib.stride_tricks.sliding_window_view(channel, size)[::hop]
        for start in range(0, count, 512):
            power[start : start + 512] += (
                np.abs(np.fft.rfft(pieces[start : start + 512] * window)) ** 2
                * scale
                / wave.shape[1]
            )
    return power


def smooth(power: np.ndarray, over: int) -> np.ndarray:
    total = np.cumsum(np.concatenate([np.zeros((1, power.shape[1])), power]), 0)
    first = np.clip(np.arange(len(power)) - over // 2, 0, None)
    last = np.clip(np.arange(len(power)) + over - over // 2, None, len(power))
    return (total[last] - total[first]) / (last - first)[:, None]


def in_bands(power: np.ndarray, rate: int, bands) -> np.ndarray:
    hertz = np.arange(power.shape[1]) * rate / 2 / (power.shape[1] - 1)
    return np.stack(
        [power[:, (hertz >= low) & (hertz < high)].sum(1) for low, high in bands], 1
    ).astype(np.float64)


def chance(bands, seconds: float) -> np.ndarray:
    return 4.34 / np.sqrt(np.array([high - low for low, high in bands]) * seconds)


def widened(mask: np.ndarray, before: int, after: int) -> np.ndarray:
    out = np.zeros(len(mask), bool)
    for start, end in runs(mask):
        out[max(0, start - before) : end + after] = True
    return out


def floor_of(level: np.ndarray, alive: np.ndarray) -> np.ndarray:
    each, wide = (round(1 / STEP), round(AROUND_S / STEP))
    floor = np.full(level.shape, -np.inf)
    for start in range(0, len(level), each):
        here = slice(max(0, start - wide), start + wide)
        known = level[here][alive[here]]
        if len(known) >= each:
            floor[start : start + each] = np.percentile(known, QUIETEST, 0)
    return floor


def still_parts(areas: np.ndarray, start: int, end: int) -> list[tuple[int, int]]:
    bound = STILL_DB + CHANCES * chance(AREAS, OVER * STEP)
    shortest, found, waiting = (round(SHORTEST_S / STEP), [], [(start, end)])
    while waiting:
        first, last = waiting.pop()
        if last - first < shortest:
            continue
        own = areas[first:last]
        moving = (np.abs(own - np.percentile(own, 40, 0)) > bound).any(1)
        if moving.any():
            quiet = ~widened(moving, *[round(BESIDE_S / STEP)] * 2)
            waiting += [(first + a, first + b) for a, b in runs(quiet)]
            continue
        third = max(5, (last - first) // 3)
        slope = own[:third].mean(0) - own[third:].mean(0)
        if (
            slope
            > np.minimum(STILL_DB, SLOPE_DB if third * STEP > 0.5 else 1.5)
            + CHANCES * chance(AREAS, third * STEP)
        ).any():
            waiting.append((first + 5, last))
            continue
        found.append((first, last))
    return sorted(found)


def alike(
    bands: np.ndarray,
    broad: np.ndarray,
    floor: np.ndarray,
    places: list[tuple[int, int]],
) -> list[tuple[int, int]]:
    if not places:
        return []
    own = np.maximum(
        decibels(np.stack([bands[a:b].mean(0) for a, b in places])), LEAST_DB
    )
    typical, kept = (np.median(own, 0), [])
    for index, (start, end) in enumerate(places):
        allowed = ALIKE_DB + CHANCES * chance(BANDS, min((end - start) * STEP, 2.0))
        fellows = sum(
            bool((np.abs(own[other] - own[index]) < allowed).all())
            for other in range(len(places))
            if other != index
        )
        moves = np.ptp(np.percentile(broad[start:end, 1:], (5, 95), 0), 0).max()
        alone = (end - start) * STEP >= ALONE_S and moves <= ALONE_MOVES_DB
        lasting = (
            np.abs(broad[start:end, 1:].mean(0) - floor[start:end, 1:].mean(0))
            < AT_FLOOR_DB
        ).all()
        if (own[index] - typical < allowed + ALIKE_DB / 2).all() and (
            fellows >= 2 or alone or lasting
        ):
            kept.append((start, end))
    return kept


def pauses(wave: np.ndarray, rate: int) -> tuple[list[tuple[float, float]], float]:
    size, hop = (round(SIZE * rate) // 2 * 2, round(STEP * rate))
    power = spectra(wave, rate, size, hop)
    bands, areas = (in_bands(power, rate, BANDS), in_bands(power, rate, AREAS))
    whole = power.sum(1).astype(np.float64)
    middle = np.convolve(whole, np.ones(20) / 20, "same")
    loud = (
        float(decibels(np.percentile(middle[middle > 1e-06], 90)))
        if (middle > 1e-06).any()
        else 0.0
    )
    dead = widened(decibels(whole) < DEAD_DB, *[round(DEAD_BESIDE_S / STEP)] * 2)
    level = np.maximum(decibels(smooth(bands, OVER)), LEAST_DB)
    broad = np.maximum(decibels(smooth(areas, OVER)), LEAST_DB)
    floor, broad_floor = (floor_of(level, ~dead), floor_of(broad, ~dead))
    low = np.array([LOW_MOVES_DB if high <= LOW_HZ else 0.0 for _, high in BANDS])
    over = (level - floor - low - CHANCES * chance(BANDS, OVER * STEP)).max(1)
    over = np.maximum(over, (broad - broad_floor)[:, 1:].max(1))
    voiced = decibels(np.convolve(areas[:, 1:].sum(1), np.ones(20) / 20, "same"))
    known = ~dead & np.isfinite(floor).all(1) & (voiced < loud + LOUDEST_DB)
    quiet, sounding = (known & (over < OVER_FLOOR_DB), ~known | (over > SOUND_DB))
    wide = round(AROUND_S / STEP)
    seen, living = (
        smooth(mask[:, None].astype(np.float64), 2 * wide)[:, 0]
        for mask in (quiet, ~dead)
    )
    quiet &= seen >= SEEN * np.maximum(living, 0.02)
    inside = ~widened(
        sounding, round(BEFORE_S / STEP), round(AFTER_S / STEP)
    ) & ~widened(~quiet, *[round(BESIDE_S / STEP)] * 2)
    places = [
        place for start, end in runs(inside) for place in still_parts(broad, start, end)
    ]
    return (
        [
            (round(a * STEP, 2), round(b * STEP, 2))
            for a, b in alike(bands, broad, broad_floor, places)
        ],
        loud,
    )


def lines_of(wave: np.ndarray, rate: int) -> tuple[float, list[float]]:
    size = min(len(wave) // 2 * 2, round(0.5 * rate) // 2 * 2)
    power = spectra(wave, rate, size, max(1, size // 4)).mean(0)
    hertz = np.arange(len(power)) * rate / size
    level, lines, share = (decibels(power), [], 0.0)
    for index in np.flatnonzero((hertz > 35) & (hertz < LINES_TO_HZ)):
        if power[index] == power[index - 2 : index + 3].max():
            beside = np.concatenate(
                [level[max(1, index - 12) : index - 3], level[index + 4 : index + 13]]
            )
            if level[index] - np.median(beside) > LINE_DB:
                lines.append((float(power[index]), round(float(hertz[index]), 0)))
                share += float(power[index - 2 : index + 3].sum())
    return (share / float(power.sum()), [hertz for _, hertz in sorted(lines)[::-1][:4]])


def told(wave: np.ndarray, rate: int, loud: float) -> dict:
    size, hop = (round(SIZE * rate) // 2 * 2, round(STEP * rate))
    power = spectra(wave, rate, size, hop)
    whole = float(power.sum(1).mean())
    low, high = (
        float(in_bands(power, rate, [band]).mean() / whole)
        for band in ((0, 150), (2000, rate / 2))
    )
    share, lines = lines_of(wave, rate)
    kind = (
        "hum"
        if share > 0.3
        else "rumble" if low > 0.5 else "hiss" if high > 0.5 else "room"
    )
    each = decibels(smooth(power.sum(1)[:, None].astype(np.float64), OVER))
    return {
        "kind": kind,
        "shares": {
            "lines": round(share, 2),
            "under 150 Hz": round(low, 2),
            "over 2 kHz": round(high, 2),
        },
        "lines_hz": lines if share > 0.05 else [],
        "level_db": round(float(decibels(whole)), 1),
        "under_voice_db": round(float(decibels(whole)) - loud, 1),
        "moves_db": round(float(np.percentile(each, 95) - np.percentile(each, 5)), 1),
    }


def of_the_file(wave: np.ndarray, rate: int) -> bool:
    power = spectra(wave, rate, round(SIZE * rate) // 2 * 2, round(STEP * rate))
    return bool(
        in_bands(power, rate, [(DITHER_HZ, rate)]).sum() > DITHER_SHARE * power.sum()
    )


def joined(pieces: list[np.ndarray], rate: int, fade_s: float = 0.05) -> np.ndarray:
    fade = round(fade_s * rate)
    up = np.sin(np.linspace(0, np.pi / 2, fade))[:, None]
    out = pieces[0].copy()
    for piece in pieces[1:]:
        out[-fade:] = out[-fade:] * up[::-1] + piece[:fade] * up
        out = np.concatenate([out, piece[fade:]])
    return out


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def is_sure(source: dict) -> bool:
    return source.get("sure", True) and (not source.get("waits"))


def pieces_of(path: Path) -> list[dict]:
    rows = json.loads(path.read_text(encoding="utf-8"))["pieces"]
    if waiting := [row for row in rows if row.get("waits")]:
        wanted = sorted({what for row in waiting for what in row["waits"]})
        raise SystemExit(
            f"{path.name}: nothing may be taken from it yet, {len(waiting)} of its {len(rows)} pieces wait for {' and '.join(wanted)}"  # noqa: E501
        )
    return rows


def found_in(
    source: dict, wave: np.ndarray, rate: int
) -> tuple[list[tuple[float, float]], float]:
    places, loud = ([], -np.inf)
    for start, end in source.get("parts") or [[0, len(wave) / rate]]:
        here, level = pauses(wave[round(start * rate) : round(end * rate)], rate)
        places += [
            (round(float(a + start), 2), round(float(b + start), 2)) for a, b in here
        ]
        loud = max(loud, level)
    return (
        [
            place
            for place in places
            if not any(
                (
                    place[0] < end and start < place[1]
                    for start, end in source.get("skip", [])
                )
            )
        ],
        loud,
    )


def at_most(
    places: list[tuple[float, float]], most: float
) -> list[tuple[float, float]]:
    kept, left = ([], most)
    for start, end in sorted(places, key=lambda place: place[0] - place[1]):
        end = round(min(end, start + left), 2)  # noqa: PLW2901
        if end - start >= SHORTEST_S:
            kept.append((start, end))
            left -= end - start
    return sorted(kept)


def rows_of(
    source: dict, given: list[dict], wave: np.ndarray, rate: int, digest: str
) -> list[dict]:
    places, loud = found_in(source, wave, rate)
    marked = [
        row
        for row in given
        if (row["song"], row["track"]) == (source["song"], source["track"])
    ]
    free = (
        []
        if source.get("only_given")
        else [
            place
            for place in places
            if not any(
                place[0] < row["to"] and row["from"] < place[1] for row in marked
            )
        ]
    )
    chosen = [
        {
            "from": start,
            "to": end,
            "steady": True,
            "sure": True,
            "by": source.get("by", "measure"),
        }
        for start, end in at_most(free, MOST_OF_ONE_S)
    ] + marked
    rows = []
    for row in sorted(chosen, key=lambda row: row["from"]):
        cut = wave[round(row["from"] * rate) : round(row["to"] * rate)]
        if row["steady"] and of_the_file(cut, rate):
            continue
        rows.append(
            {
                **{
                    key: source[key]
                    for key in ("song", "singer", "track", "half", "file")
                },
                "what": source.get("what", "voice"),
                "sha256": digest,
                "from": row["from"],
                "to": row["to"],
                "steady": row["steady"],
                "by": row["by"],
                **told(cut, rate, loud),
                **({"kind": row["kind"]} if "kind" in row else {}),
                "sure": row["sure"] and is_sure(source),
            }
        )
        rows[-1].update(
            {
                key: source[key]
                for key in (
                    "waits",
                    "leak_beside",
                    "why_unsure",
                    "alone",
                    "clip",
                    *CREDIT,
                )
                if source.get(key)
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "A bank of real noise: the steady noise in the pauses "
            "of our own voices and instruments, with nothing in it "
            "of phrases, reverb, breath or music, and the single "
            "sounds marked by hand."
        )
    )
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--given", type=Path, default=HERE / "noise_by_hand.json")
    parser.add_argument(
        "--root",
        type=Path,
        required=True,
        help="the folder with the data of all rounds",
    )
    parser.add_argument("--bank", type=Path, required=True, help="where the pieces go")
    parser.add_argument("--list", type=Path, required=True)
    args = parser.parse_args()
    given = json.loads(args.given.read_text(encoding="utf-8"))
    pieces, joins, little, left = ([], [], [], [])
    for source in json.loads(args.sources.read_text(encoding="utf-8")):
        path = args.root / source["file"]
        with sf.SoundFile(path) as file:
            wave, rate = (file.read(dtype="float32", always_2d=True), file.samplerate)
        rows = rows_of(source, given, wave, rate, sha256(path))
        name, folder = (
            f"{source['song']}-{source['track']}",
            args.bank / source["half"],
        )
        folder.mkdir(parents=True, exist_ok=True)
        for row in rows:
            cut = folder / f"{name}-{round(row['from'] * 100):06d}.flac"
            sf.write(
                cut,
                wave[round(row["from"] * rate) : round(row["to"] * rate)],
                rate,
                subtype="PCM_24",
            )
            row.update(
                {
                    "piece": cut.relative_to(args.root).as_posix(),
                    "piece_sha256": sha256(cut),
                }
            )
        if source.get("why_out"):
            left += [{**row, "why": source["why_out"]} for row in rows]
            continue
        pieces += rows
        steady = [row for row in rows if row["steady"]]
        seconds = round(sum(row["to"] - row["from"] for row in steady), 1)
        whole = {
            "song": source["song"],
            "track": source["track"],
            "half": source["half"],
            "seconds": seconds,
            "pieces": len(steady),
            "sure": is_sure(source),
            **({"waits": source["waits"]} if source.get("waits") else {}),
        }
        if seconds >= JOINED_LEAST_S:
            out = folder / f"{name}-joined.flac"
            sf.write(
                out,
                joined(
                    [
                        wave[round(row["from"] * rate) : round(row["to"] * rate)]
                        for row in steady
                    ],
                    rate,
                ),
                rate,
                subtype="PCM_24",
            )
            joins.append(
                {
                    **whole,
                    "file": out.relative_to(args.root).as_posix(),
                    "sha256": sha256(out),
                }
            )
        else:
            little.append(whole)
        emit(name, len(rows), seconds, flush=True)
    args.list.write_text(
        "{\n"
        + ",\n".join(
            (
                f' "{key}": [\n  '
                + ",\n  ".join((json.dumps(row, ensure_ascii=False) for row in rows))
                + "\n ]"
                for key, rows in (
                    ("pieces", pieces),
                    ("joined", joins),
                    ("too_little", little),
                    *([("left_out", left)] if left else []),
                )
            )
        )
        + "\n}\n",
        encoding="utf-8",
        newline="\n",
    )


if __name__ == "__main__":
    main()
