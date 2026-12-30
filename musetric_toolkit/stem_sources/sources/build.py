# ruff: noqa: PLC0415, PLR0913
from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import soundfile as sf

import musetric_toolkit.stem_sources.rounds.leak_filter as lf
from musetric_toolkit.stem_sources.eyes import pauses
from musetric_toolkit.stem_sources.locations import STEM_PROJECT
from musetric_toolkit.stem_sources.output import emit
from musetric_toolkit.stem_sources.sources import bars
from musetric_toolkit.stem_sources.sources.low_leak import OF_BAND

HERE = STEM_PROJECT / "tools" / "sources"
RATE, WHOLE, FULL = (44100, 1 << 23, 32767)
BAND = "instrumental"
LEAK, STEADY = ("leak of ", ("calm noise", "steady noise", "as the noise beside it"))
FADE_S, TOUCH_S = (0.01, 0.006)
HIGHEST_LINE_HZ = 200
TRIED = (
    (0, 0),
    (0, 1),
    (0, -1),
    (0, 2),
    (0, -2),
    (0, 3),
    (0, -3),
    *(
        (turns * side, units)
        for turns in (1, 2, 3, 5, 8)
        for side in (1, -1)
        for units in (0, 1, -1)
    ),
)


def whole_numbers(path: Path) -> np.ndarray:
    wave, rate = sf.read(path, dtype="int32", always_2d=True)
    if rate != RATE:
        raise SystemExit(f"{path}: {rate} Hz")
    return (wave.T >> 8).astype(np.int32)


def written(path: Path, wave: np.ndarray) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, (wave.T << 8).astype(np.int32), RATE, subtype="PCM_24")
    return {"sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def as_trained(wave: np.ndarray, gain_db: float) -> np.ndarray:
    heard = (wave / np.float32(WHOLE)).astype(np.float32) * 10 ** (gain_db / 20) * FULL
    return np.clip(heard, -FULL, FULL).round().astype(np.int32)


def movable(
    wanted: np.ndarray, voice: np.ndarray, gain_db: float
) -> tuple[np.ndarray, int]:
    step = WHOLE / FULL / 10 ** (gain_db / 20)
    ask, ours = (wanted.ravel(), voice.ravel())
    turn, whole = (np.round(ask * WHOLE / step), as_trained(ours, gain_db))
    chosen, open_ = (np.zeros(len(ask), np.int32), np.flatnonzero(turn))
    for turns, units in TRIED:
        if not len(open_):
            break
        near = np.round((turn[open_] + turns) * step).astype(np.int32) + units
        left = ours[open_] - near
        fits = (np.abs(left) < WHOLE) & (
            as_trained(left, gain_db) + as_trained(near, gain_db) == whole[open_]
        )
        chosen[open_[fits]] = near[fits]
        open_ = open_[~fits]
    return (chosen.reshape(voice.shape), len(open_))


def joined(places: list[dict]) -> list[dict]:
    out = []
    for place in sorted(places, key=lambda one: one["from"]):
        if out and place["from"] - out[-1]["to"] <= TOUCH_S:
            out[-1] = {**out[-1], "to": max(out[-1]["to"], place["to"])}
        else:
            out.append(dict(place))
    return out


def meeting(places: list[dict], others: list[dict]) -> list[dict]:
    out = []
    for place in joined(places):
        before, after = (
            any(abs(place[edge] - one[other]) <= TOUCH_S for one in others)
            for edge, other in (("from", "to"), ("to", "from"))
        )
        out.append(
            {
                **place,
                "from": place["from"] - FADE_S * before,
                "to": place["to"] + FADE_S * after,
            }
        )
    return out


def shown_at(places: list[dict], length: int) -> np.ndarray:
    shown, fade = (np.zeros(length, np.float32), round(FADE_S * RATE))
    edge = np.sin(np.linspace(0, np.pi / 2, fade)).astype(np.float32) ** 2
    for place in joined(places):
        first, last = (
            max(0, round(place["from"] * RATE)),
            min(length, round(place["to"] * RATE)),
        )
        if last - first > 2 * fade:
            piece = np.ones(last - first, np.float32)
            piece[:fade], piece[-fade:] = (edge, edge[::-1])
            shown[first:last] = np.maximum(shown[first:last], piece)
    return shown


def outside_of(places: list[list[float]], length: int) -> np.ndarray:
    outside = np.ones(length, np.float32)
    for start, end in places:
        first, last = (
            max(0, round((start - FADE_S) * RATE)),
            min(length, round((end + FADE_S) * RATE)),
        )
        times = np.arange(first, last) / RATE
        outside[first:last] = np.minimum(
            outside[first:last],
            np.interp(times, (start - FADE_S, start, end, end + FADE_S), (1, 0, 0, 1)),
        )
    return outside


def hum_of(wave: np.ndarray, lines: list[float]) -> np.ndarray:
    from musetric_toolkit.stem_training.still_lines import without_lines

    return without_lines(wave, lines)[0] if lines else np.zeros_like(wave)


def of_headphones(places: list[dict]) -> tuple[list[dict], list[dict]]:
    return tuple(
        [place for place in places if place["why"].startswith(LEAK) is leak]
        for leak in (True, False)
    )


def looked_at(
    before: np.ndarray, after: np.ndarray, loud: float
) -> tuple[dict, list[str]]:
    if all(np.array_equal(*wave) for wave in (before, after)):
        before, after = (before[:1], after[:1])
    told = {
        "louder_db": bars.most_louder(before, after),
        "new_cells": round(
            max(
                (
                    bars.new_cells(one, two, loud)
                    for one, two in zip(before, after, strict=False)
                )
            ),
            6,
        ),
    }
    return (
        told,
        [
            why
            for why, missed in (
                ("R2: louder", told["louder_db"] > bars.LOUDER_DB),
                ("R3: new tones", told["new_cells"] > bars.NEW_SHARE),
            )
            if missed
        ],
    )


def held_back(
    heard: np.ndarray, parts: dict[str, np.ndarray]
) -> tuple[dict[str, np.ndarray], float]:
    kept, step = (np.ones(heard.shape[1], np.float32), bars.LOUDER_S / 2)
    for _ in range(3 if parts else 0):
        worse = np.flatnonzero(
            bars.louder(heard, heard - sum(parts.values()) * kept) > bars.LOUDER_DB
        )
        if not len(worse):
            break
        kept *= 1 - shown_at(
            [
                {"from": at * step - 2 * FADE_S, "to": (at + 2) * step + 2 * FADE_S}
                for at in worse.tolist()
            ],
            len(kept),
        )
    return (
        (
            {source: part * kept for source, part in parts.items()}
            if kept.min() < 1
            else parts
        ),
        round(float((kept < 1).sum()) / RATE, 2),
    )


def through_headphones(
    heard: np.ndarray,
    parts: dict[str, np.ndarray],
    hum: np.ndarray,
    places: list[dict],
    loud: float,
    sound,
) -> tuple[np.ndarray, dict]:
    wanted = sum(parts.values(), np.zeros_like(heard))
    wanted = wanted + (heard - wanted - hum) * shown_at(places, heard.shape[1])
    if not np.abs(wanted).max():
        return (wanted, {})
    told, why = looked_at(heard, heard - wanted, loud)
    voice = lf.voice_of(heard.mean(0)) if parts else None
    for source, part in parts.items():
        told.setdefault("follows", {})[source] = both = bars.follows(
            part.mean(0), sound(source), voice.wave - part.mean(0), voice.sings
        )
        if both["source"] is not None and both["source"] <= both["voice"]:
            why.append(f"R4: what is taken goes with the voice more than with {source}")
    return (np.zeros_like(heard) if why else wanted, told | {"why_not": why})


def steady_db(wave: np.ndarray, places: list[dict]) -> float | None:
    parts = [
        wave[:, round(place["from"] * RATE) : round(place["to"] * RATE)]
        for place in places
        if place["why"] in STEADY
    ]
    return (
        round(
            float(
                lf.db(
                    np.concatenate([np.square(part).mean(0) for part in parts]).mean()
                )
            ),
            1,
        )
        if parts
        else None
    )


def of_voice(  # noqa: PLR0915
    song: dict, name: str, wave: np.ndarray, task: dict, sound
) -> tuple[dict, dict[str, np.ndarray]]:
    asked, gain = (task["voices"].get(name, {}), song.get("gain_db", 0.0))
    heard, lines = ((wave / WHOLE).astype(np.float32), asked.get("lines", []))
    loud = (
        float(np.square(heard).mean())
        if asked.get("loud_db") is None
        else 10 ** (asked["loud_db"] / 10)
    )
    leaked, noisy = of_headphones(asked.get("places", []))
    kept = Path(task["leaks"]) / f"{song['song']}.{name}.npz"
    parts = {}
    if kept.exists():
        with np.load(kept) as stored:
            parts = {
                BAND if source == OF_BAND else source: stored[source]
                for source in stored.files
            }
    away = song.get("away", {}).get(name, {}).get(BAND, [])
    if away and parts:
        ours = outside_of(away, wave.shape[1])
        parts = {source: part * ours for source, part in parts.items()}
    parts, held_s = held_back(heard, parts)
    row = {
        "held_back_s": held_s,
        "song": song["song"],
        "voice": name,
        "loud_db": asked.get("loud_db"),
        "lines": lines,
        "leak_places_s": seconds_of(leaked),
        "noise_places_s": seconds_of(noisy),
    }
    hum = hum_of(heard - sum(parts.values(), np.zeros_like(heard)), lines)
    wanted, row["headphones"] = through_headphones(
        heard, parts, hum, leaked, loud, lambda source: sound(source, wave.shape[1])
    )
    headphones, stuck = movable(wanted, wave, gain)
    dry = wave - headphones
    rest = (dry / WHOLE).astype(np.float32)
    steady = [place for place in noisy if place["why"] in STEADY]
    if steady:
        inside = bars.frames_inside(shown_at(steady, wave.shape[1]))
        row["pauses"] = {
            source: bars.holds_band(rest.mean(0), sound(source, wave.shape[1]), inside)
            for source in song["stems"]
            if source != name
        }
        if (task["leaky"] or any(one["holds"] for one in row["pauses"].values())) and (
            not row["headphones"].get("why_not")
        ):
            leaked, noisy = (
                [*leaked, *steady],
                [place for place in noisy if place["why"] not in STEADY],
            )
            wanted, row["headphones"] = through_headphones(
                heard,
                parts,
                hum,
                leaked,
                loud,
                lambda source: sound(source, wave.shape[1]),
            )
            headphones, stuck = movable(wanted, wave, gain)
            dry = wave - headphones
            rest = (dry / WHOLE).astype(np.float32)
    shown = shown_at(meeting(noisy, joined(leaked)), wave.shape[1])
    gone = hum + (rest - hum) * shown
    told, why = looked_at(rest, rest - gone, loud) if np.abs(gone).max() else ({}, [])
    if why and lines:
        row["hum_left"], hum = (why, np.zeros_like(hum))
        wanted, row["headphones"] = through_headphones(
            heard, parts, hum, leaked, loud, lambda source: sound(source, wave.shape[1])
        )
        headphones, stuck = movable(wanted, wave, gain)
        dry = wave - headphones
        rest = (dry / WHOLE).astype(np.float32)
        gone = rest * shown
        told, why = (
            looked_at(rest, rest - gone, loud) if np.abs(gone).max() else ({}, [])
        )
    row["headphones"]["samples_left"] = stuck
    row["steady_db"], row["steady_without_hum_db"] = (
        steady_db(rest, noisy),
        steady_db(rest - hum, noisy),
    )
    noise = np.zeros_like(wave) if why else np.round(gone * WHOLE).astype(np.int32)
    row["noise"] = told | {"why_not": why}
    for what, taken in (("headphones", headphones), ("noise", noise)):
        row[what]["rms_dbfs"] = (
            round(float(lf.db(np.square(taken / WHOLE).mean())), 1)
            if taken.any()
            else None
        )
    files = {}
    if headphones.any():
        files |= {name: dry, f"{name}.taken-headphones": headphones}
    if noise.any():
        files[f"{name}.taken-noise"] = noise
    if files:
        files[f"{name}.cleaned"] = dry - noise
    row["exact_24"] = bool(
        np.array_equal(files.get(f"{name}.cleaned", wave) + headphones + noise, wave)
    )
    row["exact_trained"] = bool(
        np.array_equal(
            as_trained(dry, gain) + as_trained(headphones, gain), as_trained(wave, gain)
        )
    )
    return (row, files)


def seconds_of(places: list[dict]) -> float:
    return round(sum(place["to"] - place["from"] for place in places), 2)


def holds_a_leak(song: dict, voices: dict, leaks: Path) -> bool:
    for name in song["stems"]:
        if any(
            place["why"].startswith("leak of")
            for place in voices.get(name, {}).get("places", [])
        ):
            return True
        if (leaks / f"{song['song']}.{name}.npz").exists():
            with np.load(leaks / f"{song['song']}.{name}.npz") as parts:
                if parts.files:
                    return True
    return False


def of_song(task: dict) -> dict:
    pauses.idle()
    task = task | {
        "leaky": holds_a_leak(task["song"], task["voices"], Path(task["leaks"]))
    }
    begun, song, root, out = (
        time.monotonic(),
        task["song"],
        Path(task["root"]),
        Path(task["out"]),
    )
    waves = {
        name: whole_numbers(root / stem["file"]) for name, stem in song["stems"].items()
    }

    def sound(name: str, length: int) -> np.ndarray:
        return lf.moved((waves[name].mean(0) / WHOLE).astype(np.float32), 0, length)

    rows, files = ([], {})
    for name, wave in waves.items():
        if name != BAND:
            row, made = of_voice(song, name, wave, task, sound)
            rows.append(row)
            for what, taken in made.items():
                path = out / song["song"] / f"{what}.flac"
                files[what] = {
                    "file": path.relative_to(root).as_posix(),
                    **written(path, taken),
                }
    return {
        "song": song["song"],
        "files": files,
        "voices": rows,
        "took_s": round(time.monotonic() - begun),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Puts together what leaves each voice, what came "
            "through the headphones apart from the noise of the "
            "recording itself, and writes for each voice what is "
            "left without the headphones, both parts that were "
            "taken, and the voice without either. Goes on where it "
            "stopped. No original is written to."
        )
    )
    parser.add_argument("--songs", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--leaks", type=Path, required=True, help="folder of leaks.py")
    parser.add_argument(
        "--places", type=Path, required=True, help="what places.py wrote"
    )
    parser.add_argument("--lines", type=Path, help="what still_lines_rule.py wrote")
    parser.add_argument(
        "--map",
        type=Path,
        required=True,
        help="map.jsonl of the pauses, for the loud level of each voice",
    )
    parser.add_argument("--only", nargs="*")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    pauses.idle()
    voices = defaultdict(lambda: defaultdict(dict))
    for line in args.map.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        voices[row["song"]][row["track"]]["loud_db"] = row["loud_db"]
    for line in args.places.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        voices[row["song"]][row["voice"]]["places"] = row["places"]
    for row in json.loads(args.lines.read_text(encoding="utf-8")) if args.lines else []:
        if row["passes"] and any(hertz < HIGHEST_LINE_HZ for hertz in row["chosen"]):
            voices[row["song"]][row["stem"]]["lines"] = [
                hertz for hertz in row["chosen"] if hertz < HIGHEST_LINE_HZ
            ]
    tasks = [
        {
            "song": song,
            "root": str(args.root),
            "out": str(args.out),
            "leaks": str(args.leaks),
            "voices": {name: dict(told) for name, told in voices[song["song"]].items()},
        }
        for song in json.loads(args.songs.read_text(encoding="utf-8"))
        if not args.only or song["song"] in args.only
    ]
    done = (
        {
            json.loads(line)["song"]
            for line in args.rows.read_text(encoding="utf-8").splitlines()
        }
        if args.rows.exists()
        else set()
    )
    tasks = [task for task in tasks if task["song"]["song"] not in done]
    with (
        ProcessPoolExecutor(args.jobs, max_tasks_per_child=10) as pool,
        args.rows.open("a", encoding="utf-8", newline="\n") as file,
    ):
        waiting = {pool.submit(of_song, task): task["song"]["song"] for task in tasks}
        for count, future in enumerate(as_completed(waiting), 1):
            try:
                row = future.result()
            except Exception as error:
                emit("FAILED", waiting[future], repr(error), flush=True)
                continue
            emit(json.dumps(row), file=file, flush=True)
            emit(
                time.strftime("%H:%M:%S"),
                f"{count}/{len(tasks)}",
                row["song"],
                {
                    one["voice"]: [
                        one["headphones"]["rms_dbfs"],
                        one["noise"]["rms_dbfs"],
                        one["exact_24"] and one["exact_trained"],
                        *one["headphones"].get("why_not", []),
                        *one["noise"]["why_not"],
                    ]
                    for one in row["voices"]
                },
                row["took_s"],
                flush=True,
            )


if __name__ == "__main__":
    main()
