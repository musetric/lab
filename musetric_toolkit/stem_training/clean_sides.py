from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from musetric_toolkit.stem_sources.clean.beside import give_way
from musetric_toolkit.stem_sources.clean.guaranteed import (
    ALONE,
    PLAYERS,
    WITHOUT_HUM,
    cut_out,
    heard_in,
    joined,
    levels_of,
    recorded,
)
from musetric_toolkit.stem_sources.clean.noise_laid import BAND, SOLO, VOICE, loud_power
from musetric_toolkit.stem_training.clean_songs import (
    CLEANED,
    FOLDER,
    ROOM,
    WAS,
    sha_of,
)
from musetric_toolkit.stem_training.clean_words import (
    BY_SINGLE_SECONDS,
    CLEAN,
    HEADPHONES,
    headphones_in,
    last_words,
)
from musetric_toolkit.stem_training.held_seconds import held_in, too_much_held
from musetric_toolkit.stem_training.manifest import CATALOG, PROJECT, say
from musetric_toolkit.stem_training.never_clean import never_clean, recording_of
from musetric_toolkit.stem_training.noise_lesson import (
    DATA,
    LEARNING,
    RATE,
    TESTING,
    by_people,
    ends_at,
    heard,
    listed,
    path_of,
    played_along,
    policy,
)
from musetric_toolkit.stem_training.own_noise import (
    BY_MOMENT,
    BY_RESTS,
    BY_THE_CUT,
    BY_THE_RULE,
    CELL,
    OCTAVES,
    UNDER_THE_PLAYING,
    Own,
    OwnNoise,
    cells_of,
    left_by_the_cut,
    noise_in_rests,
    own_noise,
    under_the_playing,
)
from musetric_toolkit.stem_training.real_seconds import real_seconds
from musetric_toolkit.stem_training.review import (
    SYNTHESISED,
    WAITS,
    WORDS,
    fault_of,
    word_of,
)
from musetric_toolkit.stem_training.single_seconds import (
    GOOD_REST,
    MEASURED,
    SOFT,
    STRICT,
    fault_of_voice,
    seconds_of,
    voices_of,
)

if __name__ == "__main__":
    give_way()
HEARD = DATA / "round-36" / "noises" / "heard-clean.json"
HALVES = {"learn": LEARNING, "test": TESTING, "by person": None}
NOISES = PROJECT / "tools" / "rounds" / "steady_noises.json"
SONGS = CATALOG / "songs.json"
EYES, PLAYED_NOISE = (
    PROJECT / "tools" / "eyes" / "clean_marks.json",
    "noise is played as part of the music",
)
SIDES, BANDS, MADE = (
    CATALOG / "noise_sides.json",
    CATALOG / "clean_bands.json",
    DATA / "first-training" / "noise-lesson" / "bands",
)
OWN = MADE.parent / "own"
AT_ITS_ROUNDING = "at the rounding of its file"
NEITHER, NOT_WHOLE = ("neither", "clean in the passage he heard, not as a whole")
HUMS, MADE_BY_A_SYNTHESISER = (
    "instruments whose hum may be meant",
    CATALOG / "synthesised_tracks.json",
)
TOGETHER, PEAK = ("clean tracks together", 0.9)
WITH_HEADPHONES = "headphones under the singing"
STEMS = {"instrumental": "band"}
NOT_ASKED, KEPT_OUT = ("not asked", "recordings that stay out")
TOLD, LEAST_PIECE_S, SEAM_S, LEAST_LEFT_S = ("cut.json", 1, 0.02, 5.0)
ROOMS, LEFT_IN_OCTAVES, LEAST_UNDER_DB = (
    [
        DATA / "first-training" / "critique" / "truth" / name
        for name in ("own-noise.json", "testing/own-noise.json")
    ],
    ("1000", "2000", "4000"),
    30.0,
)
ROOM_OCTAVES = {"500": 4, "1000": 5, "2000": 6, "4000": 7}


def rooms_in(paths: list[Path]) -> dict[tuple[str, str], dict]:
    return {
        tuple(row["voice"].split(".", 1)): row
        for path in paths
        for row in json.loads(path.read_text(encoding="utf-8"))["voices"]
    }


def with_its_room(row: dict, rooms: dict[tuple[str, str], dict]) -> dict:
    read = rooms.get((row["song"], row["track"]), {})
    if "room_db" not in read:
        return row
    room = [-200.0] * OCTAVES
    for name, octave in ROOM_OCTAVES.items():
        room[octave] = read["room_db"][name]
    return {
        **row,
        "room_db": room,
        "left_under_db": min(read["under_db"][name] for name in LEFT_IN_OCTAVES),
    }


def hums(row: dict, songs: dict[str, str]) -> bool:
    return row["kind"] in (SOLO, BAND) and row["song"] in songs


def without_a_room(rows: list[dict]) -> list[str]:
    return [
        f"{row['song']} {row['track']}"
        for row in rows
        if row["half"] == LEARNING
        and row.get("proof") == BY_THE_CUT
        and ("room_db" not in row)
    ]


def too_near(row: dict) -> str:
    if row.get("proof") != BY_THE_CUT or row.get("heard"):
        return ""
    return (
        ""
        if row["left_under_db"] >= LEAST_UNDER_DB
        else f"the noise that the cut left lies {row['left_under_db']} "
        f"dB under the singing in one octave from 1 to 8 kHz, and {LEAST_UNDER_DB:.0f} are asked in each"  # noqa: E501
    )


def little_left(row: dict) -> bool:
    return (
        row["half"] == LEARNING
        and bool(row.get("out"))
        and (row["once_s"] < LEAST_LEFT_S)
    )


def said_of(
    sounds: list[str], answers: dict[str, dict], **cut: str
) -> tuple[list[dict], str]:
    said = [answers[sound] for sound in sounds if sound in answers]
    return (said, fault_of({"heard": said, **cut}, sounds, teaches=False))


def cut_by(cleaned: Path) -> dict[str, str]:
    told = cleaned.with_name(TOLD)
    return (
        {"cut_by": json.loads(told.read_text(encoding="utf-8")).get("commit", "")}
        if told.exists()
        else {}
    )


def not_known_to_the_cut(cleaned: Path) -> list[list[float]]:
    told = json.loads(cleaned.with_name(TOLD).read_text(encoding="utf-8"))["told"]
    known, seconds = (told["floor_known_s"], told["seconds"])
    if "floor_not_known_s" in told:
        return told["floor_not_known_s"]
    return [] if known >= int(seconds) else [[0, seconds + 1]]


def made_silent(cleaned: Path) -> list[list[float]]:
    return json.loads(cleaned.with_name(TOLD).read_text(encoding="utf-8"))["told"].get(
        "made_silent_s", []
    )


def left_between(out: list, seconds: float) -> list[tuple[int, int]]:
    free = np.ones(int(seconds), bool)
    for first, last, *_ in out:
        free[int(first) : int(np.ceil(last))] = False
    edges = np.flatnonzero(np.diff(np.concatenate(([0], free.astype(int), [0]))))
    return [
        (int(first), int(last))
        for first, last in zip(edges[::2], edges[1::2], strict=False)
        if last - first >= LEAST_PIECE_S
    ]


def end_to_end(
    wave: torch.Tensor, parts: list[tuple[int, int]]
) -> tuple[torch.Tensor, np.ndarray]:
    seam = round(SEAM_S * RATE)
    rise = torch.linspace(0, np.pi / 2, seam).sin()
    whole, taken_from = (
        torch.zeros(
            len(wave), sum((last - first - seam for first, last in parts)) + seam
        ),
        [],
    )
    for number, (first, last) in enumerate(parts):
        piece, at = (wave[:, first:last].clone(), sum(len(part) for part in taken_from))
        piece[:, :seam] *= rise
        piece[:, -seam:] *= rise.flip(0)
        whole[:, at : at + last - first] += piece
        taken_from.append(
            np.arange(first, last if number == len(parts) - 1 else last - seam)
        )
    return (whole, np.concatenate(taken_from))


def without_the_near(row: dict, own: Own, folder: Path) -> tuple[dict, Own]:
    wave = heard({"file": row["file"]})
    parts = [
        (first * RATE, last * RATE)
        for first, last in left_between(row["out"], wave.shape[1] / RATE)
    ]
    if not parts:
        raise SystemExit(
            f"{row['song']} {row['track']}: the headphones leave no "
            f"piece of {LEAST_PIECE_S} s"
        )
    (whole, taken_from), path = (
        end_to_end(wave, parts),
        folder / f"{row['song']}-{row['track']}.flac",
    )
    folder.mkdir(parents=True, exist_ok=True)
    sf.write(path, whole.numpy().T, RATE, subtype="PCM_24")
    return (
        {**row, "file": str(path), "made_from": [row["sha256"]], "pieces": len(parts)},
        own.heard_at(taken_from[::CELL]),
    )


def heard_clean(  # noqa: PLR0913
    rows: list[dict],
    answers: dict[str, dict],
    with_headphones: dict[str, str],
    opera: Path = WITHOUT_HUM,
    rounded: dict[str, str] | None = None,
    not_whole: dict[str, str] | None = None,
) -> tuple[list[dict], list[str]]:
    kept, waiting = ([], [])
    for row in rows:
        named, more = (f"{row['kind']} {row['song']} {row['track']}", {})
        if why := (not_whole or {}).get(f"{row['song']} {row['track']}"):
            waiting.append(f"{named}: {NOT_WHOLE}: {why}")
            continue
        if whole := recordings_of(row):
            takes = [recorded(opera, name) for name, _ in whole]
            more |= {
                "made_from": [sha_of(take) for take in takes],
                "recordings": [recording_of(take) for take in takes],
            }
        if row["song"] in with_headphones:
            more["headphones"] = f"{WITH_HEADPHONES}: {with_headphones[row['song']]}"
        if row["song"] in (rounded or {}):
            more[AT_ITS_ROUNDING] = rounded[row["song"]]
        said, fault = said_of(more.get("made_from") or [sha_of(path_of(row))], answers)
        if fault := (never_clean({**row, **more}) or fault):
            waiting.append(f"{named}: {fault}")
        if fault and (row["half"] != TESTING or row["kind"] not in (VOICE, SOLO, BAND)):
            continue
        made = any(word["answer"] == SYNTHESISED for word in said)
        kept.append(
            {
                **{
                    name: row[name]
                    for name in ("kind", "song", "track", "half", "file", "why")
                },
                **more,
                "heard": said,
                "own_from": row["file"],
                "proof": BY_THE_RULE if made else UNDER_THE_PLAYING,
            }
        )
    return (kept, waiting)


def may_be_asked_for(word: dict) -> bool:
    return word["noise"] == CLEAN or (
        word["noise"] == NOT_ASKED and bool(word.get("file"))
    )


def with_new_words(
    rows: list[dict], words: dict[tuple[str, str], dict], left_out: list[str]
) -> list[dict]:
    listed_there = {(row["name"], row["stem"]) for row in rows}
    return [
        *rows,
        *(
            {
                "set": "ours",
                "name": song,
                "stem": stem,
                "half": (
                    NEITHER
                    if song in left_out or f"{song} {stem}" in left_out
                    else "by person"
                ),
            }
            for (song, stem), word in words.items()
            if (song, stem) not in listed_there
            and may_be_asked_for(word)
            and (not stem.startswith(ROOM))
        ),
    ]


def cut_from(cleaned: Path, voice: dict) -> bool:
    file = Path(
        json.loads(cleaned.with_name("cut.json").read_text(encoding="utf-8"))["file"]
    )
    return (
        file.parent.as_posix().endswith(f"/{voice['layer']}")
        if voice["layer"]
        else sha_of(file) == voice["of"]
    )


def with_single_seconds(
    words: dict[tuple[str, str], dict], path: Path, folder: Path
) -> dict[tuple[str, str], dict]:
    seconds, given = (seconds_of(path), {})
    for name, voice in voices_of(path).items():
        key = (voice["song"], voice["stem"])
        word, cleaned = (words.get(key), folder / key[0] / key[1] / CLEANED)
        if (
            (
                word
                and (
                    not headphones_in(word)
                    or f"{key[0]} {key[1]}"
                    in policy()[
                        (
                            "headphones not known, and yet clean sound in the "
                            "noise lesson alone"
                        )
                    ]
                )
            )
            or not cleaned.exists()
            or fault_of_voice(voice, voice["of"], voice)
            or (not cut_from(cleaned, voice))
        ):
            continue
        out = [
            [row["from"], row["to"]]
            for row in seconds.get(name, ())
            if row["kind"] not in (STRICT, SOFT, MEASURED, GOOD_REST)
        ]
        given[key] = {
            "song": key[0],
            "stem": key[1],
            "noise": NOT_ASKED,
            HEADPHONES: BY_SINGLE_SECONDS,
            "of": voice["of"],
            "file": sha_of(cleaned),
            "out": [*(word or {}).get("out", ()), *out],
        }
    return {**words, **given}


def cut_stems(
    rows: list[dict],
    words: dict[tuple[str, str], dict],
    folder: Path,
    answers: dict[str, dict],
) -> tuple[list[dict], list[str]]:
    kept, waiting = ([], [])
    for row in rows:
        named, word, cleaned = (
            f"{STEMS.get(row['stem'], 'voice')} {row['name']} {row['stem']}",
            words.get((row["name"], row["stem"])),
            folder / row["name"] / row["stem"] / CLEANED,
        )
        if row.get("half") not in HALVES:
            waiting.append(f"{named}: on neither side")
        elif word is None or not may_be_asked_for(word):
            waiting.append(f"{named}: {('no word' if word is None else word['noise'])}")
        elif not cleaned.exists() or sha_of(cleaned) != word["file"]:
            waiting.append(
                f"{named}: {('not cut yet' if not cleaned.exists() else 'the word is about another cut than the one')} in {folder}"  # noqa: E501
            )
        elif (
            fault := (
                heard_there := said_of(
                    [word["file"]],
                    answers
                    | (
                        {word["file"]: {**word["heard"][-1], "sound": word["file"]}}
                        if word.get("heard")
                        else {}
                    ),
                    **cut_by(cleaned),
                )
            )[1]
        ) or (
            (held := held_in(row["name"], row["stem"], word["file"]))
            and (
                fault := too_much_held(
                    heard({"file": str(cleaned)}), held, f"{row['name']}.{row['stem']}"
                )
            )
        ):
            waiting.append(f"{named}: {fault}")
        elif not left_between(
            (
                out := [
                    *word.get("out", ()),
                    *held,
                    *(
                        []
                        if heard_there[0]
                        else [*not_known_to_the_cut(cleaned), *made_silent(cleaned)]
                    ),
                ]
            ),
            sf.info(cleaned).duration,
        ):
            waiting.append(
                f"{named}: the version that cut it knew no noise in it "
                f"for {LEAST_PIECE_S} s on end, or the headphones are near, or the rest is held, so nothing says that it is clean"  # noqa: E501
            )
        else:
            kept.append(
                {
                    "kind": STEMS.get(row["stem"], "voice"),
                    "song": row["name"],
                    "track": row["stem"],
                    "half": HALVES[row["half"]],
                    "set": row["set"],
                    "file": str(cleaned),
                    "sha256": word["file"],
                    "why": "the steady cut has been over it",
                    "heard": heard_there[0],
                    **cut_by(cleaned),
                    **({"out": out} if out else {}),
                    "headphones": headphones_in(word),
                    "own_from": str(folder / row["name"] / row["stem"] / WAS),
                    **({} if row["stem"] in STEMS else {"proof": BY_THE_CUT}),
                }
            )
    return (kept, waiting)


def recordings_of(row: dict) -> list[tuple[str, int]]:
    players = [
        (f"{opera}_{name}", lowest)
        for opera, _, what, name, lowest in PLAYERS
        if row["song"] == f"{opera} {what}" and row["track"] == name
    ]
    return players or [
        (name, lowest)
        for name, track, lowest, *_ in ALONE
        if row["song"] == f"{name.split('_')[0]} {track}"
    ]


def people(sides: dict) -> dict[tuple[str, bool], list[str]]:
    same = sides["the same person"]

    def named(names):
        return list(dict.fromkeys(same.get(name, name) for name in names))

    heard_in_songs = {
        (song["song"], sings): named(song["heard"]["voices" if sings else "band"])
        for song in listed(SONGS)
        for sings in (True, False)
    }
    return {
        **heard_in_songs,
        **{
            (song, sings): named([name])
            for song, name in sides["made by"].items()
            for sings in (True, False)
        },
    }


def without_the_kept_out(
    rows: list[dict], kept_out: dict[str, str]
) -> tuple[list[dict], list[str]]:
    def named(row):
        return f"{row['song']} {row['track']}"

    return (
        [row for row in rows if named(row) not in kept_out],
        [
            f"{row['kind']} {named(row)}: {kept_out[named(row)]}"
            for row in rows
            if named(row) in kept_out
        ],
    )


def without_played_noise(
    rows: list[dict], played: list[str]
) -> tuple[list[dict], list[str]]:
    out = [row for row in rows if row["song"] in played and row["kind"] != "voice"]
    return (
        [row for row in rows if row not in out],
        [
            f"{row['kind']} {row['song']} {row.get('track', TOGETHER)}: "
            f"its makers play noise as part of the music"
            for row in out
        ],
    )


def with_person(
    row: dict, of_songs: dict[tuple[str, bool], list[str]], sides: dict[str, str]
) -> dict:
    alone = recordings_of(row)
    person = (
        row.get("person") or alone[0][0]
        if row.get("person") or len(alone) == 1
        else row["song"] if alone or row.get("set", "ours") != "ours" else None
    )
    everybody = (
        [person] if person else of_songs.get((row["song"], row["kind"] == "voice"), [])
    )
    halves = {sides.get(name) for name in everybody} or {None}
    if None in halves and (not row.get("half")):
        raise SystemExit(
            f"{row['song']}: {SIDES.name} tells no side for {', '.join(name for name in everybody if name not in sides) or 'anybody'}"  # noqa: E501
        )
    return {
        **row,
        "person": next(iter(everybody), None),
        "people": everybody,
        "half": NEITHER if len(halves) > 1 else halves.pop() or row["half"],
    }


def together(band: dict, folder: Path = MADE) -> tuple[Path, Own, list[str]]:
    waves, doubts = (
        [
            heard({"file": track["file"], "sha256": track["sha256"]})
            * 10 ** (track["gain_db"] / 20)
            for track in band["tracks"]
        ],
        [],
    )
    longest = max(wave.shape[1] for wave in waves)
    whole = sum(
        torch.nn.functional.pad(wave.expand(2, -1), (0, longest - wave.shape[1]))
        for wave in waves
    )
    gain = PEAK / float(whole.abs().max())
    loud, whole, own = (
        float(loud_power(whole)),
        whole * gain,
        Own.nothing(cells_of(longest)),
    )
    for wave, track in zip(waves, band["tracks"], strict=False):
        its = own_noise(
            wave, BY_RESTS if band.get("rests") == "open" else BY_MOMENT, loud
        )
        own = own.together(Own.nothing(own.cells).beside(its.by_moment), gain**2)
        doubts += doubted(f"band {band['song']} {track['name']}", its.doubts)
    if "only" in band:
        parts = [
            (round(first * RATE), round(last * RATE)) for first, last in band["only"]
        ]
        whole = joined([(piece, 0.0) for piece, _ in cut_out(whole, parts)])
        own = own.heard_at(
            np.concatenate([np.arange(first, last) for first, last in parts])[::CELL]
        )
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{band['song']}.flac"
    sf.write(path, whole.numpy().T, RATE, subtype="PCM_24")
    return (path, own, doubts)


def told_by_moment(own: Own, path: Path) -> dict:
    own.write(path)
    middle = [np.median(row[row > 0]) if (row > 0).any() else 0.0 for row in own.power]
    return {
        "own_by_moment": str(path),
        "own_noise_db": [
            round(10 * float(np.log10(value + 1e-16)), 1) for value in middle
        ],
        "known": [round(float(share), 2) for share in own.known.mean(1)],
    }


def under_the_loud(row: dict) -> list[float]:
    return [round(value - row["loud_db"], 1) for value in row["own_noise_db"]]


def doubted(named: str, apart: list[tuple[int, float, float]]) -> list[str]:
    return [
        f"{named}, octave {octave}: {rests} dB in the rests, {under} "
        f"under the sound; the rests are taken"
        for octave, rests, under in apart
    ]


def bands_from_tracks(
    bands: list[dict], answers: dict[str, dict], by_measure: bool, folder: Path = MADE
) -> tuple[list[dict], list[str]]:
    kept, waiting = ([], [])
    for band in bands:
        tracks = [track["sha256"] for track in band["tracks"]]
        said, fault = said_of(tracks, answers)
        if fault and (not by_measure):
            waiting.append(f"band {band['song']} from {len(tracks)} tracks: {fault}")
            continue
        path, own, doubts = together(band, folder)
        kept.append(
            {
                "kind": "band",
                "song": band["song"],
                "track": TOGETHER,
                "person": band["person"],
                "half": None,
                "file": str(path),
                "sha256": sha_of(path),
                "why": band["why"],
                "made_from": tracks,
                "heard": said,
                "own_from": "its tracks, each by itself",
                **told_by_moment(own, path.with_suffix(".npz")),
                "doubts": doubts,
            }
        )
    return (kept, waiting)


def under_its_loud(name: str, lowest: int, opera: Path = WITHOUT_HUM) -> np.ndarray:
    wave, _, loud, _ = heard_in(recorded(opera, name), lowest)
    return np.minimum(
        noise_in_rests(wave, loud),
        (10 * torch.log10(under_the_playing(wave) / loud + 1e-16)).numpy(),
    )


def own_of(row: dict) -> OwnNoise:
    recording = heard({"file": row["own_from"]})
    if row.get("proof") == BY_THE_CUT:
        return OwnNoise(
            [],
            left_by_the_cut(
                recording, heard({"file": row["file"]}), row.get("room_db")
            ),
            [],
        )
    return own_noise(
        recording, row.get("proof", BY_MOMENT), at_its_rounding=AT_ITS_ROUNDING in row
    )


def told(row: dict, own_folder: Path = OWN, opera: Path = WITHOUT_HUM) -> dict:
    if row.get("out"):
        named = f"{row['song']} {row['track']}"
        before = own_of(row)
        row, own = without_the_near(row, before.by_moment, MADE / own_folder.name)
        row |= {
            **told_by_moment(
                own, own_folder / f"{re.sub('[^A-Za-z0-9]+', '-', named)}.npz"
            ),
            "doubts": doubted(named, before.doubts),
        }
    as_it_teaches = heard({"file": row["file"]})
    real = real_seconds(as_it_teaches)
    row = {
        **row,
        "loud_db": round(float(10 * torch.log10(loud_power(as_it_teaches))), 1),
        "sounds_s": real.sounds_s,
        "once_s": real.once_s,
    }
    if "own_noise_db" in row:
        return {
            **row,
            "seconds": round(sf.info(row["file"]).duration, 1),
            "top_hz": ends_at(as_it_teaches),
        }
    wave = heard({"file": row["own_from"]})
    if whole := recordings_of(row):
        own = np.max([under_its_loud(*one, opera) for one in whole], 0) + 10 * np.log10(
            levels_of(wave)[1]
        )
        row, own = (
            {**row, "own_from": ", ".join((name for name, _ in whole))},
            [round(value, 1) for value in own.tolist()],
        )
    else:
        if (
            AT_ITS_ROUNDING in row
            and (kept := sf.info(path_of({"file": row["own_from"]})).subtype)
            != "PCM_16"
        ):
            raise SystemExit(
                f"{row['song']}: {row['own_from']} is not rounded to 16 "
                f"bits, it is {kept}"
            )
        its, named = (own_of(row), f"{row['song']} {row['track']}")
        return {
            **row,
            "seconds": round(wave.shape[1] / RATE, 1),
            "top_hz": ends_at(wave),
            **told_by_moment(
                its.by_moment, own_folder / f"{re.sub('[^A-Za-z0-9]+', '-', named)}.npz"
            ),
            "doubts": doubted(named, its.doubts),
        }
    return {
        **row,
        "seconds": round(wave.shape[1] / RATE, 1),
        "top_hz": ends_at(wave),
        "own_noise_db": own,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Make the list of clean recordings that a noise "
            "network learns from and is tested with: what the "
            "reviewer called clean, and voices that went through "
            "the cut and have the word clean. Each row tells its "
            "own noise by octaves, read from the recording as it "
            "was before the cut; whatever waits for a word is "
            "printed and left out."
        )
    )
    parser.add_argument("out", type=Path)
    parser.add_argument("--heard", type=Path, default=HEARD)
    parser.add_argument(
        "--opera",
        type=Path,
        default=WITHOUT_HUM,
        help="the takes of the players and singers from which --heard was cut",
    )
    parser.add_argument(
        "--rooms",
        type=Path,
        nargs="+",
        default=ROOMS,
        help=(
            "how loud the room of each voice is and how far what "
            "the cut left of it lies under the singing"
        ),
    )
    parser.add_argument(
        "--voices",
        type=Path,
        help=(
            "voices with their halves, each to be found under its "
            "name in --folder once it is cut"
        ),
    )
    parser.add_argument(
        "--bands",
        type=Path,
        default=BANDS,
        help="songs laid together from their clean tracks",
    )
    parser.add_argument(
        "--answers",
        type=Path,
        default=WORDS,
        help="where the reviewer answered on the noise of which sound",
    )
    parser.add_argument(
        "--by-measure",
        action="store_true",
        help=(
            "take bands that nobody has accepted as well; such a "
            "list serves a dry run and nothing else"
        ),
    )
    parser.add_argument("--sides", type=Path, default=SIDES)
    parser.add_argument(
        "--noises",
        type=Path,
        default=NOISES,
        help="the list of noises, whose people stand on the same sides",
    )
    parser.add_argument(
        "--folder",
        type=Path,
        default=FOLDER,
        help="where the voices lie as they were cut",
    )
    parser.add_argument("--words", type=Path, default=FOLDER / "words.jsonl")
    parser.add_argument(
        "--single-seconds",
        type=Path,
        help=(
            "seconds-N.tsv with voices-N.tsv beside it: a voice "
            "whose headphones forbid it as a whole teaches with "
            "the seconds that count in it, sung or bare, and with "
            "nothing else"
        ),
    )
    args = parser.parse_args(argv)
    answers = {
        word["sound"]: word
        for word in json.loads(args.answers.read_text(encoding="utf-8"))["words"]
    }
    words = last_words(args.words)
    words = (
        with_single_seconds(words, args.single_seconds, args.folder)
        if args.single_seconds
        else words
    )
    sides, noises = (
        json.loads(args.sides.read_text(encoding="utf-8")),
        listed(args.noises),
    )
    kept, waiting = heard_clean(
        [*listed(args.heard), *listed(MADE_BY_A_SYNTHESISER)],
        answers,
        sides[WITH_HEADPHONES],
        args.opera,
        rounded=sides[AT_ITS_ROUNDING],
        not_whole=sides[NOT_WHOLE],
    )
    for more, others in (
        cut_stems(
            with_new_words(
                listed(args.voices) if args.voices else [],
                words,
                [
                    *sides["left out"],
                    *policy()["listened to, never learned from or tested with"],
                    *sides[KEPT_OUT],
                ],
            ),
            words,
            args.folder,
            answers,
        ),
        bands_from_tracks(listed(args.bands), answers, args.by_measure),
    ):
        kept, waiting = (kept + more, waiting + others)
    kept, out = without_played_noise(
        kept,
        json.loads(EYES.read_text(encoding="utf-8"))["left out"]["bands"][PLAYED_NOISE],
    )
    waiting += out
    rooms = rooms_in(args.rooms)
    kept = [
        with_its_room(row, rooms) if row.get("proof") == BY_THE_CUT else row
        for row in kept
    ]
    of_songs, of_people = (
        people(sides),
        {**{row["person"]: row["half"] for row in noises}, **sides["sides"]},
    )
    kept = [with_person(row, of_songs, of_people) for row in kept]
    kept, out = without_the_kept_out(kept, sides[KEPT_OUT])
    waiting += out
    waiting += [
        f"{row['kind']} {row['song']} {row['track']}: {sides[HUMS][row['song']]}"
        for row in kept
        if hums(row, sides[HUMS])
    ]
    kept = [row for row in kept if not hums(row, sides[HUMS])]
    if unread := without_a_room(kept):
        raise SystemExit(
            f"nobody has read how loud the room of "
            f"{', '.join(unread)} "
            f"is; behind a gate or a compressor their own rests tell it too soft, and haze would be taught as voice"  # noqa: E501
        )
    waiting += [
        f"{row['kind']} {row['song']} {row['track']}: {' and '.join(row['people'])} stand on both sides"  # noqa: E501
        for row in kept
        if row["half"] == NEITHER
    ]
    waiting += [
        f"{row['kind']} {row['song']} {row['track']} does not teach: {fault}"
        for row in kept
        if row["half"] == LEARNING and (fault := (played_along(row) or too_near(row)))
    ]
    kept = [
        row
        for row in kept
        if row["half"] == TESTING
        or (row["half"] == LEARNING and (not (played_along(row) or too_near(row))))
    ]
    by_people(kept, LEARNING, noises)
    rows = [
        {**row, "sha256": sha_of(path_of(row)), "word": word_of(row)}
        for row in (told(row, OWN / args.out.stem, args.opera) for row in kept)
    ]
    waiting += [
        f"{row['kind']} {row['song']} {row['track']} does not teach: only {row['once_s']} s of it are left"  # noqa: E501
        for row in rows
        if little_left(row)
    ]
    rows = [row for row in rows if not little_left(row)]
    args.out.write_text(
        json.dumps(rows, indent=1, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    say(dict(Counter(f"{row['half']} {row['kind']}" for row in rows)))
    for row in rows:
        say(
            f"{row['half']} {row['kind']} {row['song']} {row['track']}: {row['seconds']} s, {row['sounds_s']} of them with sound and {row['once_s']} no copy of an earlier one, ends at {row['top_hz'] or 'the top'}, own noise while it sounds, dB under its loud playing, {under_the_loud(row)}, known for {row.get('known', 'all of it')}"  # noqa: E501
        )
    for line in (line for row in rows for line in row.get("doubts", ())):
        say(f"  to look at: {line}")
    for line in waiting:
        say(f"  {WAITS}: {line}")


if __name__ == "__main__":
    main()
