from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from musetric_toolkit.stem_training.clean_words import (
    HEADPHONES,
    NOT_FOUND,
    fault_of,
    last_words,
    seconds_out,
)
from musetric_toolkit.stem_training.examples import (
    LEAST_TAUGHT,
    RATE,
    joined,
    spans_at_rate,
    starts_beside,
    taught_in,
)
from musetric_toolkit.stem_training.held_seconds import held_in, too_much_held
from musetric_toolkit.stem_training.manifest import CATALOG, say
from musetric_toolkit.stem_training.single_seconds import (
    fault_of_voice,
    seconds_of,
    spans_of,
    voices_of,
)
from musetric_toolkit.stem_training.song_unet import SongUNetConfig
from musetric_toolkit.stem_training.train import DATA, GUESTS

FOLDER = DATA / "first-training" / "cleaner" / "songs-1"
WAS, CLEANED, TAKEN = ("as-it-was.flac", "cleaned.flac", "taken.flac")
STEP = 2.0 ** (-23)
MOST_STEPS = 2
LEADS = ("dry_lead", "voices")
BAND, ROOM = ("instrumental", "room-")
TOPS = CATALOG / "tops.json"
DROPPED, SOFT_SECONDS, MEASURED_SECONDS, SILENT = (
    "dropped",
    "soft",
    "measured",
    "silent",
)


def sha_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path: Path) -> np.ndarray:
    audio, rate = sf.read(path, dtype="float64", always_2d=True)
    if rate != RATE:
        raise ValueError(f"{rate} Hz")
    return audio


def pinned_clean(  # noqa: PLR0911, PLR0913
    folder: Path, root: Path, name: str, stem: str, pinned: dict, word: dict | None
) -> dict:
    if fault := fault_of(word):
        return {"why": fault}
    paths = [folder / name / stem / part for part in (WAS, CLEANED, TAKEN)]
    if missing := [path.name for path in paths if not path.exists()]:
        return {"wrong": f"no {', '.join(missing)}"}
    if word["of"] != pinned["sha256"]:
        return {"wrong": "the word is about another original than the list has"}
    if word["file"] != sha_of(paths[1]):
        return {"wrong": f"{CLEANED} has changed since the word"}
    try:
        original, was, cleaned, taken = (
            read(path) for path in (root / pinned["file"], *paths)
        )
    except ValueError as error:
        return {"wrong": str(error)}
    if not original.shape == was.shape == cleaned.shape == taken.shape:
        return {
            "wrong": f"another length or number of channels: "
            f"{', '.join(str(wave.shape) for wave in (original, was, cleaned, taken))}"
        }
    if (
        off := (
            max(np.abs(was - original).max(), np.abs(cleaned + taken - was).max())
            / STEP
        )
    ) > MOST_STEPS:
        return {
            "wrong": f"{CLEANED} and {TAKEN} are not the original together, {off:.0f} steps of 24 bits apart"  # noqa: E501
        }
    untouched = not np.abs(cleaned - was).max() > MOST_STEPS * STEP
    if untouched and word.get("found"):
        return {"wrong": "noise was found in it, and the cut took nothing"}
    held = held_in(name, stem, word["file"])
    if fault := too_much_held(torch.from_numpy(cleaned.T), held, f"{name}.{stem}"):
        return {"why": fault}
    return {
        "pinned": {
            **pinned,
            "file": paths[1].relative_to(root).as_posix(),
            "sha256": word["file"],
        },
        "word": word,
        "untouched": untouched,
        "out": [span[:2] for span in word.get("out", [])],
        "held": held,
        "bits": sf.info(paths[0]).subtype,
    }


def band_was(path: Path) -> dict:
    audio = read(path)
    return {"rms": float(np.sqrt(np.square(audio).mean())), "samples": len(audio)}


def room_for_a_window(root: Path, song: dict, window: int) -> bool:
    long = max(
        [sf.info(root / pinned["file"]).frames for pinned in song["stems"].values()]
        + [song.get("band_was", {}).get("samples", 0)]
    )
    starts = starts_beside(
        spans_at_rate(song.get("skipped", ())), long - window, window
    )
    if song.get(DROPPED):
        starts = [
            start
            for start, taught in zip(
                starts,
                taught_in(
                    spans_at_rate(song[DROPPED]),
                    np.array(starts, dtype=np.int64),
                    window,
                ),
                strict=False,
            )
            if taught >= LEAST_TAUGHT
        ]
    return bool(starts) or (not song.get("skipped") and (not song.get(DROPPED)))


def parts_of(song: dict) -> dict[str, dict]:
    return {
        **song["stems"],
        **{
            f"{ROOM}{number}": room for number, room in enumerate(song.get("rooms", ()))
        },
    }


def single(part: str) -> bool:
    return part != BAND and (not part.startswith(ROOM))


def with_single_seconds(row: dict, clean: dict[str, dict]) -> dict:
    spans = {part: told["seconds"] for part, told in clean.items() if "seconds" in told}
    dropped = [span for told in spans.values() for span in told[DROPPED]] + [
        span for told in clean.values() for span in told["held"]
    ]
    told = {
        DROPPED: joined(dropped),
        **{
            mark: joined(span for one in spans.values() for span in one[mark])
            for mark in (SOFT_SECONDS, MEASURED_SECONDS)
        },
        SILENT: {part: one[SILENT] for part, one in spans.items() if one[SILENT]},
    }
    return {**row, **{name: held for name, held in told.items() if held}}


def clean_song(
    song: dict, found: dict[str, dict], root: Path, window: int
) -> tuple[dict | None, str]:
    clean = {part: told for part, told in found.items() if "pinned" in told}
    if lead := [part for part in song["stems"] if part in LEADS and part not in clean]:
        return (None, f"{lead[0]}: {found[lead[0]]['why']}")
    row = {key: held for key, held in song.items() if key != "rooms"}
    row["stems"] = {
        part: clean[part]["pinned"] for part in song["stems"] if part in clean
    }
    if rooms := [
        clean[part]["pinned"]
        for part in parts_of(song)
        if part.startswith(ROOM) and part in clean
    ]:
        row["rooms"] = rooms
    if low := [part for part, told in clean.items() if told.get("only_own_band")]:
        if BAND not in clean:
            return (
                None,
                f"{low[0]} may sing only over its own band, and that is not clean",
            )
        row["only_own_band"] = True
    if BAND in song["stems"] and BAND not in clean:
        row["band_was"] = band_was(root / song["stems"][BAND]["file"])
    by_seconds = any("seconds" in told for told in clean.values())
    if out := joined(
        [
            *song.get("skipped", []),
            *(
                span
                for told in clean.values()
                if "seconds" not in told
                for span in told["out"] + ([] if by_seconds else told["held"])
            ),
        ]
    ):
        row["skipped"] = out
    if by_seconds:
        row = with_single_seconds(row, clean)
    if tops := {
        part: clean[part]["top_hz"]
        for part in row["stems"]
        if clean[part].get("top_hz")
    }:
        row["tops"] = tops
    return (
        (row, "")
        if room_for_a_window(root, row, window)
        else (
            None,
            (
                "no window is free of the places that are out"
                if not row.get(DROPPED)
                else f"no window has {LEAST_TAUGHT / RATE:g} s that count"
            ),
        )
    )


def clean_guest(told: dict) -> dict:
    guest = {
        **told["pinned"],
        **({"top_hz": told["top_hz"]} if told.get("top_hz") else {}),
    }
    begins = guest.get("from", 0)
    out = [
        [max(0, start - begins), end - begins]
        for start, end in [*told["out"], *told["held"]]
        if end > begins
    ]
    return (
        {**guest, "silent": joined([*guest.get("silent", []), *out])} if out else guest
    )


def add_seconds(found: dict[tuple[str, str], dict], path: Path) -> None:
    seconds, voices = (seconds_of(path), voices_of(path))
    for (name, part), told in found.items():
        if "pinned" not in told or not single(part):
            continue
        voice = f"{name}.{part}"
        if fault := fault_of_voice(voices.get(voice), told["word"]["of"], told["word"]):
            found[name, part] = {"why": fault}
        else:
            told["seconds"] = spans_of(seconds[voice])


def add_tops(found: dict[tuple[str, str], dict], path: Path) -> None:
    tops = (
        {row["of"]: row for row in json.loads(path.read_text(encoding="utf-8"))}
        if path.exists()
        else {}
    )
    for told in found.values():
        if "pinned" in told:
            row = tops.get(told["word"]["of"], {})
            told.update(
                top_hz=row.get("top_hz"), only_own_band=row.get("only_own_band", False)
            )


def main(argv: list[str] | None = None) -> None:  # noqa: C901
    parser = argparse.ArgumentParser(
        description=f"Make the list of songs for a run on clean stems "
        f"from the folders <song>/<stem>/{{{WAS},{CLEANED},{TAKEN}}} and the words beside them. A song stays only with its lead clean, or its file of all voices. A second voice or an effect that is not clean is left out alone; in the place of a band that is not clean the row keeps only how loud and how long it was, and the trainer lays a band without a singer there. Before a file goes in, its fingerprint, length and sum with what was taken are looked at, and one fault of this kind ends the whole. Writes songs.json, guests.json and words.json for --list, --guest-list and --clean-words, and prints what is missing and why."  # noqa: E501
    )
    parser.add_argument(
        "songs", type=Path, help="the list of songs that the folders were made from"
    )
    parser.add_argument("out", type=Path, help="a new folder for the three lists")
    parser.add_argument("--folder", type=Path, default=FOLDER)
    parser.add_argument(
        "--words", type=Path, help="words.jsonl of the folder if left out"
    )
    parser.add_argument(
        "--guests",
        default="",
        help=f"the lists of {GUESTS.name} that the run will name, by commas",
    )
    parser.add_argument(
        "--single-seconds",
        type=Path,
        help=(
            "seconds-N.tsv with voices-N.tsv beside it: which "
            "seconds of each voice count, which rests are "
            "silenced. What is held then leaves the loss second "
            "by second, and no window is thrown away for it"
        ),
    )
    parser.add_argument(
        "--tops", type=Path, default=TOPS, help="where the sound of each file ends"
    )
    parser.add_argument("--root", type=Path, default=DATA)
    parser.add_argument("--window", type=int, default=SongUNetConfig().window)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args(argv)
    songs, words = (
        json.loads(args.songs.read_text(encoding="utf-8")),
        last_words(args.words or args.folder / "words.jsonl"),
    )
    lists = json.loads(GUESTS.read_text(encoding="utf-8"))
    guests = {name: lists[name] for name in filter(None, args.guests.split(","))}
    asked = [
        (song["song"], part, pinned)
        for song in songs
        for part, pinned in parts_of(song).items()
    ] + [(guest["name"], BAND, guest) for listed in guests.values() for guest in listed]
    with ThreadPoolExecutor(args.jobs) as pool:
        found = dict(
            zip(
                [(name, part) for name, part, _ in asked],
                pool.map(
                    lambda one: pinned_clean(
                        args.folder, args.root, *one, words.get(one[:2])
                    ),
                    asked,
                ),
                strict=False,
            )
        )
    if args.single_seconds:
        add_seconds(found, args.single_seconds)
    add_tops(found, args.tops)
    if wrong := [
        f"{name} {part}: {told['wrong']}"
        for (name, part), told in found.items()
        if "wrong" in told
    ]:
        raise SystemExit("\n".join(["not to be used as it is:", *wrong]))
    made = {
        song["song"]: clean_song(
            song,
            {part: found[song["song"], part] for part in parts_of(song)},
            args.root,
            args.window,
        )
        for song in songs
    }
    kept = [row for row, _ in made.values() if row]
    kept_guests = {
        name: [
            clean_guest(found[guest["name"], BAND])
            for guest in listed
            if "pinned" in found[guest["name"], BAND]
        ]
        for name, listed in guests.items()
    }
    args.out.mkdir(parents=True)
    used = {
        told["pinned"]["sha256"]: told["word"]
        for told in found.values()
        if "pinned" in told
    }
    for name, held in (
        ("songs.json", kept),
        ("guests.json", kept_guests),
        ("words.json", used),
    ):
        (args.out / name).write_text(
            json.dumps(held, indent=1, ensure_ascii=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )
    say(
        f"songs: {len(kept)} of {len(songs)}, {len({row['singer'] for row in kept})} of {len({song['singer'] for song in songs})} singers; files looked at: {len(asked)}, clean: {len(used)}"  # noqa: E501
    )
    for part in ("double_harmony", "backing", BAND):
        had, left = (
            [
                (song["song"], song["stems"][part].get("sounds", 0))
                for song in listed
                if part in song["stems"]
            ]
            for listed in (songs, kept)
        )
        say(
            f"{part}: {len(left)} of {len(had)}"
            + (
                f", {sum((s for _, s in left)):.0f} of {sum((s for _, s in had)):.0f} s"
                if part != BAND
                else ""
            )
        )
    say(
        f"bands without a singer: {sum(map(len, kept_guests.values()))} of {sum(map(len, guests.values()))}; songs that will sing over them alone: {sum('band_was' in row for row in kept)}; places left out: {sum(len(row.get('skipped', [])) for row in kept)}"  # noqa: E501
    )
    say(
        "depth of the originals:",
        dict(Counter(told["bits"] for told in found.values() if "pinned" in told)),
    )
    for name, (row, why) in made.items():
        if not row:
            say(f"  without {name}: {why}")
    for (name, part), told in found.items():
        if "why" in told and (name not in made or made[name][0]):
            say(f"  without {name} {part}: {told['why']}")
        elif told.get("untouched"):
            say(f"  as it was, the cut took nothing: {name} {part}")
        if "pinned" in told and NOT_FOUND.fullmatch((word := told["word"])[HEADPHONES]):
            say(
                f"  {name} {part}: {word[HEADPHONES]}, {seconds_out(word):g} s out beside {told['pinned'].get('sounds', 0):g} s of sound, {('not read ' + ', '.join(word['not_read']) if word['not_read'] else 'read everywhere')}"  # noqa: E501
            )


if __name__ == "__main__":
    main()
