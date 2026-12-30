# ruff: noqa: PLR0913, PLR2004
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import soundfile as sf

import musetric_toolkit.stem_sources.rounds.leak_filter as lf
import musetric_toolkit.stem_sources.rounds.leak_gate as lg
from musetric_toolkit.stem_sources.eyes.pauses import idle
from musetric_toolkit.stem_sources.locations import STEM_PROJECT, probe_for
from musetric_toolkit.stem_sources.output import emit
from musetric_toolkit.stem_sources.rounds import rebuild
from musetric_toolkit.stem_sources.rounds.explained_leak import BAND
from musetric_toolkit.stem_sources.rounds.leak_filter_song import (
    CHANCE_S,
    USUAL_LATE_S,
    same_recording,
)
from musetric_toolkit.stem_sources.rounds.leak_filter_trial import (
    fewer,
    files_of,
    that_make,
    ways_of,
    where,
)
from musetric_toolkit.stem_sources.rounds.leak_under_singing import halves_agree
from musetric_toolkit.stem_sources.sources.low_leak import OF_BAND, low_leak

if TYPE_CHECKING:
    from collections.abc import Callable

HERE = STEM_PROJECT / "tools" / "sources"
ROUNDS = HERE.parents[1] / "rounds"
TAKE_FADE_S, TAKE_BESIDE_S = (0.02, 1.0)


def read(path: Path) -> np.ndarray:
    wave, rate = sf.read(path, dtype="float32", always_2d=True)
    if rate != lf.RATE:
        raise SystemExit(f"{path}: {rate} Hz")
    return wave.T


def parts_by_filter(voice: lf.Voice, found: lf.Filter) -> dict[str, np.ndarray]:
    names, made = (np.repeat(found.known.names, found.known.taps), {})
    for source, members in found.known.sources.items():
        made[source] = lf.taken_by(
            voice, replace(found, filters=found.filters * np.isin(names, members))
        )
    return made


def parts_by_gate(voice: lf.Voice, found: lg.Gated) -> dict[str, np.ndarray]:
    names = np.repeat(found.known.names, found.known.taps)
    sounds = {source: lf.Sound(len(voice.wave)) for source in found.known.sources}
    for begin, end in lf.stretches(voice.count):
        ours, lines = (
            lf.spectra(voice.wave, begin, end),
            found.known.lines(begin, end),
        )
        guess = lg.guessed(lines, found.filters)
        share = (
            found.through(ours, guess)
            * found.heard[lg.BAND_OF]
            * voice.alive[begin:end, None]
        )
        share = share * lg.no_more_than(ours, guess * share)
        for source, members in found.known.sources.items():
            sounds[source].add(
                lg.guessed(lines, found.filters * np.isin(names, members)) * share,
                begin,
            )
    return {source: sound.whole(len(voice.wave)) for source, sound in sounds.items()}


def held_down(voice: lf.Voice, parts: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    alive = {source: lf.only_alive(voice, part) for source, part in parts.items()}
    share = lf.never_louder(voice, sum(alive.values()))
    return {source: part * share for source, part in alive.items()}


def way_for(
    voice: lf.Voice, song: lf.Song, known_way: str | None, pool: ThreadPoolExecutor
) -> tuple[str, dict, dict]:
    found, known = (song.filter, song.filter.known)
    told = {
        "alike": round(found.sung.alike, 2),
        "sure": round(found.sung.alike_sure, 1),
        "agreed": {
            source: [one.under_db, one.left_db]
            for source, one in lf.agreed(voice, found).items()
        },
    }
    away = lf.Known(
        known.names,
        tuple(np.roll(one, round(CHANCE_S * lf.RATE)) for one in known.waves),
        known.taps,
        known.fast,
        known.voices,
    )
    if known_way is None:
        chance = lf.one_filter(voice, away, None, pool).sung
        told["chance_sure"] = round(chance.alike_sure, 1)
        if found.sung.alike > lf.SOURCE_ALIKE and found.sung.alike_sure > max(
            lf.SOURCE_SURE, 2 * chance.alike_sure
        ):
            known_way = "A"
    if known_way == "A":
        return ("A", parts_by_filter(voice, found), told)
    behind = lg.gated_filter(voice, {"song": known}, pool)
    by_gate = lg.agreed(voice, behind)
    told["agreed_by_gate"] = [by_gate.under_db, by_gate.left_db]
    if not halves_agree(by_gate):
        return ("none", {}, told)
    if known_way is None and halves_agree(
        lg.agreed(voice, lg.gated_filter(voice, {"song": away}, pool))
    ):
        return ("none", {}, told | {"why": "a moved song is found as well"})
    return ("E", parts_by_gate(voice, behind), told)


def of_channel(
    wave: np.ndarray,
    band: np.ndarray,
    files: dict[str, np.ndarray],
    others: dict[str, np.ndarray],
    task: dict,
    pool: ThreadPoolExecutor,
) -> tuple[dict[str, np.ndarray], dict]:
    voice, length = (lf.voice_of(wave), len(wave))
    late, fast = (task.get("late_ms", 1000 * USUAL_LATE_S) / 1000, task.get("fast"))
    if fast is None:
        late, fast, _ = where(voice, band, late, pool)
    ways = ways_of(band, files, others, round((late - 0.002) * lf.RATE), length, fast)
    if task.get("from") in ways:
        ways = {task["from"]: ways[task["from"]]}
    song = lf.song_filter(voice, ways, pool)
    way, parts, told = way_for(voice, song, task.get("way"), pool)
    singer = lf.singer_in(voice, song.filter.known, pool) if parts else {}
    told |= {
        "way": way,
        "late_ms": round(late * 1000, 1),
        "fast": round(fast, 2),
        "singer_in_the_source": {
            source: [round(one.alike, 2), round(one.alike_sure, 1)]
            for source, one in singer.items()
        },
        "refused": lf.holds_singer(singer),
    }
    return (held_down(voice, parts) if parts and (not told["refused"]) else {}, told)


def masks_of(takes: list, length: int) -> list[np.ndarray]:
    def edges(start, end):
        return np.interp(
            np.arange(length) / lf.RATE,
            (
                start - TAKE_FADE_S / 2,
                start + TAKE_FADE_S / 2,
                end - TAKE_FADE_S / 2,
                end + TAKE_FADE_S / 2,
            ),
            (0, 1, 1, 0),
        ).astype(np.float32)

    masks = [sum(edges(*place) for place in take) for take in takes]
    if takes and np.abs(sum(masks) - 1).max() > 0.001:
        raise ValueError("the takes must cover the whole voice once")
    return masks


def by_take(
    channel: np.ndarray, takes: list, of: Callable, without: list | None = None
) -> tuple[dict[str, np.ndarray], dict]:
    if not takes:
        return of(channel, slice(None))
    parts, rows = ({}, [])
    for mask in masks_of([*takes, without] if without else takes, len(channel))[
        : len(takes)
    ]:
        inside = np.flatnonzero(mask)[[0, -1]] + np.array([-1, 1]) * round(
            TAKE_BESIDE_S * lf.RATE
        )
        cut = slice(max(0, int(inside[0])), min(len(channel), int(inside[1])))
        ours, row = of((channel * mask)[cut], cut)
        rows.append(row)
        for source, part in ours.items():
            parts.setdefault(source, np.zeros(len(channel), np.float32))[cut] += (
                part * mask[cut]
            )
    first = next((row for row in rows if row["way"] != "none"), rows[0])
    return (
        parts,
        first | {"refused": all(row["refused"] for row in rows), "takes": rows},
    )


def at(sounds: dict[str, np.ndarray], cut: slice) -> dict[str, np.ndarray]:
    return {name: sound[..., cut] for name, sound in sounds.items()}


def and_low(
    found: tuple[dict[str, np.ndarray], dict], channel: np.ndarray, band: np.ndarray
) -> tuple[dict[str, np.ndarray], dict]:
    parts, row = found
    low, told = low_leak(channel - sum(parts.values(), np.zeros_like(channel)), band)
    return (
        parts
        | {
            OF_BAND: parts.get(OF_BAND, 0)
            + np.where(np.abs(channel) > 0, low, 0).astype(np.float32)
        },
        row | {"low": told},
    )


def of_voice(task: dict, song: dict, root: Path, out: Path, ffmpeg: str) -> dict:
    idle()
    begun = time.monotonic()
    tools = rebuild.Tools(ffmpeg, probe_for(ffmpeg))
    voice = read(root / song["stems"][task["voice"]]["file"])
    length = voice.shape[1]
    band = np.stack(
        [lf.moved(one, 0, length) for one in read(root / song["stems"][BAND]["file"])]
    )
    others = {
        name: lf.moved(read(root / song["stems"][name]["file"]).mean(0), 0, length)
        for name in task.get("others", ())
        if name in song["stems"]
    }
    known = lf.voice_of(voice.mean(0))
    others = {
        name: wave for name, wave in others.items() if not same_recording(known, wave)
    }
    files = (
        fewer(that_make(band, files_of(song["song"], root, ROUNDS, tools, length)))
        if task.get("from") == "files"
        else {}
    )
    same, made, rows = (np.abs(voice[0] - voice[1]).max() < 0.0001, [], [])
    with ThreadPoolExecutor(lf.THREADS) as pool:
        for channel in voice[:1] if same else voice:

            def of(one, cut):
                return of_channel(
                    one, band[:, cut], at(files, cut), at(others, cut), task, pool
                )

            parts, row = by_take(
                channel,
                task.get("takes", []),
                (
                    (lambda one, cut: and_low(of(one, cut), one, band[:, cut].mean(0)))
                    if task.get("low")
                    else of
                ),
                task.get("without"),
            )
            made.append(parts)
            rows.append(row)
    sources = sorted({source for parts in made for source in parts})
    if sources:
        nothing = np.zeros(length, np.float32)
        np.savez(
            out / f"{song['song']}.{task['voice']}.npz",
            **{
                source: np.stack(
                    [
                        parts.get(source, nothing)
                        for parts in (made * 2 if same else made)
                    ]
                )
                for source in sources
            },
        )
    return {
        "song": song["song"],
        "voice": task["voice"],
        "sources": sources,
        "channels": rows,
        "took_s": round(time.monotonic() - begun),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Takes the band and other voices that leaked into a "
            "voice out of it, by one filter for the song or behind "
            "a suppressor, and keeps what was taken apart by its "
            "source. Changes no stem."
        )
    )
    parser.add_argument("--songs", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument(
        "--plan",
        type=Path,
        required=True,
        help=(
            "a list of voices, each with song and voice, and what "
            "is known of its leak: way, from, late_ms, fast, "
            "others; takes, each a list of from and to, if the leak "
            "is another one in every take; without, the places "
            "where nothing leaked; low, if the bass has to be asked "
            "again by itself"
        ),
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ffmpeg", required=True)
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    idle()
    args.out.mkdir(parents=True, exist_ok=True)
    songs, rows = (
        {
            song["song"]: song
            for song in json.loads(args.songs.read_text(encoding="utf-8"))
        },
        args.out / "rows.jsonl",
    )
    done = (
        {
            (row["song"], row["voice"])
            for row in map(json.loads, rows.read_text(encoding="utf-8").splitlines())
        }
        if rows.exists()
        else set()
    )
    tasks = [
        task
        for task in json.loads(args.plan.read_text(encoding="utf-8"))
        if (task["song"], task["voice"]) not in done
    ]
    with (
        ProcessPoolExecutor(args.jobs, max_tasks_per_child=4) as pool,
        rows.open("a", encoding="utf-8", newline="\n") as file,
    ):
        waiting = {
            pool.submit(
                of_voice, task, songs[task["song"]], args.root, args.out, args.ffmpeg
            ): task
            for task in tasks
        }
        for count, future in enumerate(as_completed(waiting), 1):
            task = waiting[future]
            try:
                row = future.result()
            except Exception as error:
                emit("FAILED", task["song"], task["voice"], repr(error), flush=True)
                continue
            emit(json.dumps(row), file=file, flush=True)
            emit(
                time.strftime("%H:%M:%S"),
                f"{count}/{len(tasks)}",
                row["song"],
                row["voice"],
                [one["way"] for one in row["channels"]],
                "refused" if any(one["refused"] for one in row["channels"]) else "",
                row["took_s"],
                flush=True,
            )


if __name__ == "__main__":
    main()
