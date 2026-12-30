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
from musetric_toolkit.stem_sources.rounds.leak_filter_song import (
    CHANCE_S,
    USUAL_LATE_S,
    ear_course,
    places,
    same_recording,
)
from musetric_toolkit.stem_sources.rounds.leak_filter_trial import (
    decoded,
    fewer,
    files_of,
    that_make,
    ways_of,
    where,
)

MOST_PLACES = 3
GATE_AGREES_DB = -3.0


def halves_agree(told: lf.Agreed | None) -> bool:
    return bool(told and told.left_db is not None and (told.left_db < GATE_AGREES_DB))


def of_voice(
    song: dict,
    name: str,
    stems: dict[str, np.ndarray],
    files: dict[str, np.ndarray],
    leaks: list[dict],
    pool: ThreadPoolExecutor,
) -> dict:
    begun = time.monotonic()
    wave = stems[name].mean(0)
    voice, length = (lf.voice_of(wave), len(wave))
    told = {leak["source"] for leak in leaks if leak["track"] == name}
    others = {
        title: lf.moved(stems[title].mean(0), 0, length)
        for title in stems
        if title in told and title != BAND
    }
    others = {
        title: sound
        for title, sound in others.items()
        if not same_recording(voice, sound)
    }
    band = (
        np.stack([lf.moved(one, 0, length) for one in stems[BAND]])
        if BAND in stems
        else np.zeros((2, length), np.float32)
    )
    delays = [
        leak["delay_ms"] / 1000
        for leak in leaks
        if leak["track"] == name and leak.get("delay_ms") is not None
    ]
    late, fast, _ = where(voice, band, delays[0] if delays else USUAL_LATE_S, pool)
    song_of = lf.song_filter(
        voice,
        ways_of(band, files, others, round((late - 0.002) * lf.RATE), length, fast),
        pool,
    )
    found, known = (song_of.filter, song_of.filter.known)
    away = lf.Known(
        known.names,
        tuple(np.roll(one, round(CHANCE_S * lf.RATE)) for one in known.waves),
        known.taps,
        known.fast,
        known.voices,
    )
    chance = lf.one_filter(voice, away, None, pool).sung
    shown = bool(
        found.sung.alike > lf.SOURCE_ALIKE
        and found.sung.alike_sure > max(lf.SOURCE_SURE, 2 * chance.alike_sure)
    )
    behind = None if shown else lg.gated_filter(voice, {"song": known}, pool)
    by_gate = lg.agreed(voice, behind) if behind else None
    agrees = halves_agree(by_gate)
    chance_by_gate = (
        lg.agreed(voice, lg.gated_filter(voice, {"song": away}, pool))
        if agrees
        else None
    )
    gated = agrees and (not halves_agree(chance_by_gate))
    taken = lf.only_lower(
        voice, lg.taken_by(voice, behind) if gated else lf.taken_by(voice, found)
    )
    singer = lf.singer_in(voice, known, pool) if shown or gated else {}
    ours, theirs = (ear_course(wave, voice.count), ear_course(taken, voice.count))
    return {
        "song": song["song"],
        "voice": name,
        "sings_s": round(float(voice.sings.sum()) * lf.HOP / lf.RATE, 1),
        "pauses_s": round(float(voice.quiet.sum()) * lf.HOP / lf.RATE, 1),
        "late_ms": round(late * 1000, 1),
        "fast": round(fast, 1),
        "files": len(files),
        "from": "files" if len(known.names) - len(known.voices) > 2 else "band",
        "likeness": {
            source: [round(one, 2) for one in told]
            for source, told in song_of.told.items()
        },
        "alike": round(found.sung.alike, 2),
        "sure": round(found.sung.alike_sure, 1),
        "chance_sure": round(chance.alike_sure, 1),
        "found": shown,
        "found_behind_a_gate": gated,
        "agreed_by_gate": [by_gate.under_db, by_gate.left_db] if by_gate else None,
        "chance_by_gate": (
            [chance_by_gate.under_db, chance_by_gate.left_db]
            if chance_by_gate
            else None
        ),
        "agreed": {
            source: [one.under_db, one.left_db]
            for source, one in lf.agreed(voice, found).items()
        },
        "singer_in_the_source": {
            source: [round(one.alike, 2), round(one.alike_sure, 1)]
            for source, one in singer.items()
        },
        "refused": lf.holds_singer(singer),
        "places": places(voice, ours, theirs)[:MOST_PLACES],
        "took_s": round(time.monotonic() - begun),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Which other sound of its song is in a voice stem while "
            "the singer sings, how loud, and where most: by one "
            "filter fitted on some parts of the song and laid "
            "against the singing of the others."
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
        "--part",
        type=int,
        nargs=2,
        default=(0, 1),
        metavar=("WHICH", "OF"),
        help="every OF-th song, from WHICH on",
    )
    parser.add_argument(
        "--voices",
        nargs="+",
        help="such as f06:dry_lead; all voices with a leak if left out",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="a line of JSON for each voice, added to what is there",
    )
    args = parser.parse_args()
    tools = rebuild.Tools(args.ffmpeg, probe_for(args.ffmpeg))
    leaks = json.loads(args.leaks.read_text(encoding="utf-8"))
    songs = {
        song["song"]: song
        for song in json.loads(args.songs.read_text(encoding="utf-8"))
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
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
    asked = [
        name
        for name in dict.fromkeys(leak["song"] for leak in leaks)
        if not args.voices or any(voice.startswith(f"{name}:") for voice in args.voices)
    ]
    with (
        ThreadPoolExecutor(2) as pool,
        args.out.open("a", encoding="utf-8", newline="\n") as file,
    ):
        for name in asked[args.part[0] :: args.part[1]]:
            song, mine = (songs[name], [leak for leak in leaks if leak["song"] == name])
            voices = [
                voice
                for voice in dict.fromkeys(leak["track"] for leak in mine)
                if (name, voice) not in done
                and (not args.voices or f"{name}:{voice}" in args.voices)
            ]
            if not voices:
                continue
            stems = {
                title: decoded(tools, args.root / stem["file"])
                for title, stem in song["stems"].items()
                if title in (*VOICES, BAND)
            }
            files = (
                fewer(
                    that_make(
                        stems[BAND],
                        files_of(
                            name, args.root, args.rounds, tools, stems[BAND].shape[1]
                        ),
                    )
                )
                if BAND in stems
                else {}
            )
            for voice in voices:
                size = stems[voice].shape[1]
                row = of_voice(
                    song,
                    voice,
                    stems,
                    {title: lf.moved(wave, 0, size) for title, wave in files.items()},
                    mine,
                    pool,
                )
                emit(json.dumps(row), file=file, flush=True)
                emit(name, voice, row["took_s"], flush=True)


if __name__ == "__main__":
    main()
