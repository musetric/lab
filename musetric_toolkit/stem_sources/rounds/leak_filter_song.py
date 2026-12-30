# ruff: noqa: PLR0913, PLR2004
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

import musetric_toolkit.stem_sources.rounds.leak_filter as lf
import musetric_toolkit.stem_sources.rounds.leak_gate as lg
from musetric_toolkit.stem_sources.locations import probe_for
from musetric_toolkit.stem_sources.output import emit
from musetric_toolkit.stem_sources.rounds import rebuild
from musetric_toolkit.stem_sources.rounds.explained_leak import BAND, VOICES
from musetric_toolkit.stem_sources.rounds.leak_filter_trial import (
    app_cancel,
    decoded,
    fewer,
    files_of,
    named,
    that_make,
    ways_of,
    where,
)

SAME_RECORDING = 0.3
CHANCE_S = 7.3
PLACE_S = 20.0
LEAST_SUNG = 0.6
MOST_PLACES = 6
USUAL_LATE_S = 0.01


def same_recording(voice: lf.Voice, other: np.ndarray) -> bool:
    rows = np.flatnonzero(voice.sings)
    if len(rows) < 100:
        return False
    cross, ours, theirs, many = (0, 0, 0, 0)
    for begin, end in lf.stretches(voice.count):
        here = rows[(rows >= begin) & (rows < end)][::4] - begin
        if len(here):
            one, two = (
                lf.spectra(voice.wave, begin, end)[here, 10:750],
                lf.spectra(other, begin, end)[here, 10:750],
            )
            cross, ours, theirs, many = (
                cross + (one * two.conj()).sum(0),
                ours + (np.abs(one) ** 2).sum(0),
                theirs + (np.abs(two) ** 2).sum(0),
                many + len(here),
            )
    alike = float((np.abs(cross) ** 2 / np.maximum(ours * theirs, 1e-20)).mean())
    return (alike - 1 / many) / (1 - 1 / many) > SAME_RECORDING


def ear_course(wave: np.ndarray, count: int) -> np.ndarray:
    return np.concatenate(
        [
            (np.abs(lf.spectra(wave, begin, end)) ** 2 * lf.EAR).sum(1)
            for begin, end in lf.stretches(count)
        ]
    )


def places(voice: lf.Voice, ours: np.ndarray, leak: np.ndarray) -> list[dict]:
    size = round(PLACE_S * lf.RATE / lf.HOP)

    def total(values):
        return np.concatenate([[0.0], np.cumsum(values)])

    def span(values):
        return total(values)[size:] - total(values)[:-size]

    if len(ours) <= size:
        return []
    sung, theirs, mine = (
        span(voice.sings.astype(float)),
        span(leak * voice.sings),
        span(ours * voice.sings),
    )
    level = np.where(sung > LEAST_SUNG * size, lf.db(theirs) - lf.db(mine), -200.0)
    found = []
    while len(found) < MOST_PLACES and level.max() > -100:
        at = int(level.argmax())
        found.append(
            {
                "from": round(at * lf.HOP / lf.RATE, 1),
                "to": round((at + size) * lf.HOP / lf.RATE, 1),
                "db": round(float(level[at]), 1),
                "sings": round(float(sung[at] / size), 2),
            }
        )
        level[max(0, at - size) : at + size] = -200.0
    return found


def under_voice(
    voice: lf.Voice, ours: np.ndarray, taken: np.ndarray
) -> tuple[float, float | None]:
    theirs = ear_course(taken, voice.count)

    def level(rows):
        return (
            round(
                float(lf.db(theirs[rows].mean()) - lf.db(ours[voice.sings].mean())), 1
            )
            if rows.any()
            else None
        )

    return (level(voice.sings), level(voice.quiet))


def one_channel(
    wave: np.ndarray,
    band: np.ndarray,
    files: dict[str, np.ndarray],
    others: dict[str, np.ndarray],
    late: float,
    programs: dict[str, Path],
    pool: ThreadPoolExecutor,
) -> tuple[dict[str, np.ndarray], dict]:
    voice, length = (lf.voice_of(wave), len(wave))
    late, fast, place = where(voice, band, late, pool)
    under = lf.place_of(voice, band.mean(0), late, voice.sings, ())
    ways = ways_of(band, files, others, round((late - 0.002) * lf.RATE), length, fast)
    song = lf.song_filter(voice, ways, pool)
    found, known = (song.filter, song.filter.known)
    away = lf.Known(
        known.names,
        tuple(np.roll(one, round(CHANCE_S * lf.RATE)) for one in known.waves),
        known.taps,
        known.fast,
        known.voices,
    )
    chance = lf.one_filter(voice, away, None, pool)
    taken = {"A": lf.only_lower(voice, lf.taken_by(voice, found))}
    first = lf.split_by(voice, found)
    moving, held = lf.moving_filter(voice, found, first, pool)
    taken["B"] = lf.only_lower(voice, lf.taken_by(voice, moving))
    best = "B" if moving.sung.gain > found.sung.gain else "A"
    by_level = ways.get("files", ways["band"]).only(list(known.sources))
    loudness = lf.loudness_fit(voice, wave, by_level)
    taken["C"] = lf.only_alive(voice, lf.by_loudness(voice, wave, by_level, loudness))
    rest = wave - taken[best]
    after = lf.loudness_fit(voice, rest, by_level)
    taken["D"] = lf.only_lower(
        voice, taken[best] + lf.by_loudness(voice, rest, by_level, after)
    )
    gated = lg.gated_filter(voice, {"song": known}, pool)
    taken["E"] = lf.only_lower(voice, lg.taken_by(voice, gated))
    by_gate = lg.agreed(voice, gated)
    singer = lf.singer_in(voice, known, pool)
    for name, program in programs.items():
        taken[name] = lf.only_alive(voice, app_cancel(program, wave, band))
    ours = ear_course(wave, voice.count)
    row = {
        "sings_s": round(float(voice.sings.sum()) * lf.HOP / lf.RATE, 1),
        "pauses_s": round(float(voice.quiet.sum()) * lf.HOP / lf.RATE, 1),
        "late_ms": round(late * 1000, 1),
        "fast": round(fast, 1),
        "stands": round(place.stands, 1),
        "stands_under_singing": round(under.stands, 1),
        "alike_under_singing": round(found.sung.alike, 2),
        "alike_sure": round(found.sung.alike_sure, 1),
        "alike_by_chance": round(chance.sung.alike, 2),
        "alike_by_chance_sure": round(chance.sung.alike_sure, 1),
        "alike_in_pauses": round(found.paused.alike, 2),
        "agreed": {
            name: [one.under_db, one.left_db]
            for name, one in lf.agreed(voice, found).items()
        },
        "agreed_by_gate": [by_gate.under_db, by_gate.left_db],
        "singer_in_the_source": {
            source: [round(one.alike, 2), round(one.alike_sure, 1)]
            for source, one in singer.items()
        },
        "refused": lf.holds_singer(singer),
        "gate_bands": [int(one) for one in gated.heard],
        "gate_opens": [[round(float(one), 2) for one in row] for row in gated.opens],
        "places_by_gate": places(voice, ours, ear_course(taken["E"], voice.count)),
        "from": next((name for name, one in ways.items() if one.taps == known.taps)),
        "learned": found.learned,
        "sources": {
            name: [round(one, 2) for one in told] for name, told in song.told.items()
        },
        "kept": list(known.sources),
        "falls_between_partials_db": round(found.sung.fall, 2),
        "by_chance_db": round(chance.sung.fall, 2),
        "falls_in_pauses_db": round(found.paused.fall, 1),
        "moving_falls_between_partials_db": round(moving.sung.fall, 2),
        "moving_falls_in_pauses_db": round(moving.paused.fall, 1),
        "held_s": held,
        "slope_sung": [round(float(one), 2) for one in found.sung.slope],
        "slope_paused": [round(float(one), 2) for one in found.paused.slope],
        "sure_sung": [round(float(one), 1) for one in found.sung.sure],
        "loudness_bands": int((loudness.sure > lf.SURE).sum()),
        "loudness_bands_after": int((after.sure > lf.SURE).sum()),
        "taken_sung_paused_db": {
            name: under_voice(voice, ours, one) for name, one in taken.items()
        },
        "places": places(voice, ours, ear_course(taken[best], voice.count)),
        "best": best,
    }
    return (
        (
            {name: np.zeros_like(one) for name, one in taken.items()}
            if row["refused"]
            else taken
        ),
        row,
    )


def of_voice(
    song: dict,
    name: str,
    leaks: list[dict],
    root: Path,
    rounds: Path,
    tools: rebuild.Tools,
    programs: dict[str, Path],
    work: Path,
    pool: ThreadPoolExecutor,
) -> dict:
    begun = time.monotonic()
    stems = {
        title: decoded(tools, root / stem["file"])
        for title, stem in song["stems"].items()
        if title in (*VOICES, BAND)
    }
    voice = stems.pop(name)
    length = voice.shape[1]
    band = np.stack([lf.moved(one, 0, length) for one in stems.pop(BAND)])
    known = lf.voice_of(voice.mean(0))
    others = {title: lf.moved(wave.mean(0), 0, length) for title, wave in stems.items()}
    found = {leak["source"] for leak in leaks if leak["track"] == name}
    others = {
        title: wave
        for title, wave in others.items()
        if title in found and (not same_recording(known, wave))
    }
    delays = [
        leak["delay_ms"] / 1000
        for leak in leaks
        if leak["track"] == name and leak.get("delay_ms") is not None
    ]
    late = (
        delays[0]
        if delays
        else float(
            np.median(
                [
                    leak["delay_ms"] / 1000
                    for leak in leaks
                    if leak.get("delay_ms") is not None
                ]
                or [USUAL_LATE_S]
            )
        )
    )
    files = fewer(that_make(band, files_of(song["song"], root, rounds, tools, length)))
    same = np.abs(voice[0] - voice[1]).max() < 0.0001
    made, rows = ([], [])
    for channel in voice[:1] if same else voice:
        taken, row = one_channel(channel, band, files, others, late, programs, pool)
        made.append(taken)
        rows.append(row)
    work.mkdir(parents=True, exist_ok=True)
    np.savez(
        work / f"{song['song']}-{name}.npz",
        **{way: np.stack([one[way] for one in made]) for way in made[0]},
    )
    return {
        "song": song["song"],
        "voice": name,
        "late_ms": round(late * 1000, 1),
        "files": len(files),
        "others": list(others),
        "channels": rows,
        "took_s": round(time.monotonic() - begun),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Finds the song under the singing of a voice stem and "
            "takes it out in several ways; what each took is kept "
            "beside the data, no stem is changed."
        )
    )
    parser.add_argument("--songs", type=Path, required=True)
    parser.add_argument(
        "--leaks", type=Path, required=True, help="what bleed.py has found"
    )
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--rounds", type=Path, required=True)
    parser.add_argument("--ffmpeg", required=True)
    parser.add_argument(
        "--app",
        nargs="+",
        type=named,
        default=[],
        help="builds of the canceller of Musetric's app, such as app=app-cancel.exe",
    )
    parser.add_argument(
        "--voices",
        nargs="+",
        help="such as f06:dry_lead; all voices with a leak if left out",
    )
    parser.add_argument(
        "--work", type=Path, required=True, help="where what was taken is kept"
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="a line of JSON for each voice, added to what is there",
    )
    args = parser.parse_args()
    tools = rebuild.Tools(args.ffmpeg, probe_for(args.ffmpeg))
    songs = {
        song["song"]: song
        for song in json.loads(args.songs.read_text(encoding="utf-8"))
    }
    leaks = json.loads(args.leaks.read_text(encoding="utf-8"))
    asked = args.voices or list(
        dict.fromkeys(f"{leak['song']}:{leak['track']}" for leak in leaks)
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
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with (
        ThreadPoolExecutor(lf.THREADS) as pool,
        args.out.open("a", encoding="utf-8", newline="\n") as file,
    ):
        for name, voice in (one.split(":") for one in asked):
            if (name, voice) in done:
                continue
            row = of_voice(
                songs[name],
                voice,
                [leak for leak in leaks if leak["song"] == name],
                args.root,
                args.rounds,
                tools,
                dict(args.app),
                args.work,
                pool,
            )
            emit(json.dumps(row), file=file, flush=True)
            emit(name, voice, row["took_s"], flush=True)


if __name__ == "__main__":
    main()
