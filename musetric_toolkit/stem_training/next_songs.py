from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from musetric_toolkit.stem_training.examples import read_file, seconds
from musetric_toolkit.stem_training.manifest import CATALOG, of_the_rounds, say
from musetric_toolkit.stem_training.pin_songs import DATA, SONGS, sounding_seconds
from musetric_toolkit.stem_training.rests import parted

CHANGES = CATALOG / "next_songs.json"
BAND = "instrumental"


def marked_wet(song: dict) -> dict:
    return {
        **{name: value for name, value in song.items() if name != "dry"},
        "wet": True,
    }


def changed(song: dict | None, change: dict) -> dict:
    if "new" in change:
        if song:
            raise SystemExit(f"{song['song']} is no new song")
        return {"song": change["song"], **change["new"]}
    stems = song["stems"]
    if change.get("wet"):
        return marked_wet(song)
    if "cut" in change:
        return {
            **song,
            "skip": sorted(
                [*song.get("skip", ()), *change["cut"]],
                key=lambda place: seconds(place[0]),
            ),
        }
    if "leave_out" in change:
        return {
            **song,
            "stems": {
                name: pinned
                for name, pinned in stems.items()
                if name != change["leave_out"]
            },
        }
    if "stems" in change:
        return {
            **song,
            "stems": {
                name: {
                    **stems[name],
                    "file": f"{change['stems']}/{name}.flac",
                    "sha256": pin,
                }
                for name, pin in change["sha256"].items()
            },
        }
    return leaving(
        song,
        change["move"],
        change["to"],
        [[seconds(start), seconds(end)] for start, end in change["places"]],
    )


def leaving(song: dict, stem: str, to: str, what: list) -> dict:
    if stem not in song["stems"]:
        raise SystemExit(f"{song['song']} has no {stem}")
    away = json.loads(json.dumps(song.get("away", {})))
    away.setdefault(stem, {}).setdefault(to, []).extend(what)
    return {**song, "away": away}


def with_noise(song: dict, pins: dict[str, dict]) -> dict:
    for stem, pinned in pins.items():
        song = (
            leaving(
                song, stem, BAND, [{"file": pinned["file"], "sha256": pinned["sha256"]}]
            )
            if stem in song["stems"]
            else song
        )
    return song


def with_a_find(pins: dict[str, dict], finds: list[dict]) -> dict[str, dict]:
    steady = {
        (find["song"], find["track"])
        for find in finds
        if find["kind"] in ("line", "floor")
    }
    kept = {
        name: {stem: pinned for stem, pinned in stems.items() if (name, stem) in steady}
        for name, stems in pins.items()
    }
    return {name: stems for name, stems in kept.items() if stems}


def judged_leads(tables: list[dict]) -> set[str]:
    return {
        row["song"]
        for table in tables
        if isinstance(table.get("heard"), list)
        for row in table["heard"]
        if row.get("track") == "dry_lead" and (row.get("heard") or row.get("words"))
    }


def claimed_only_by_ear(song: dict, judged: set[str]) -> dict:
    return (
        song
        if song["song"] in judged
        else {name: value for name, value in song.items() if name != "dry"}
    )


def heard_seconds(song: dict) -> dict:
    waves = {
        name: read_file(DATA, pinned, song.get("gain_db", 0.0)).float() / 32767
        for name, pinned in song["stems"].items()
        if name != BAND
    }
    gone = []
    for name, leaves in song.get("away", {}).items():
        asked = {
            to: ([one for one in listed if isinstance(one, list)], None)
            for to, listed in leaves.items()
        }
        waves[name], *rests = parted(waves[name], asked)
        gone.extend(zip(asked, rests, strict=False))
    for to, rest in gone:
        if to != BAND:
            there = waves.get(to, torch.zeros_like(rest))
            length = min(there.shape[1], rest.shape[1])
            waves[to] = there[:, :length] + rest[:, :length]
    return {
        **song,
        "stems": {
            name: (
                {
                    **pinned,
                    "sounds": sounding_seconds(
                        waves[name].numpy().T.astype(np.float64)
                    ),
                }
                if name in waves
                else pinned
            )
            for name, pinned in song["stems"].items()
        },
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "The list of songs for the next network from zero: "
            "songs.json with the changes and the new songs of "
            "next_songs.json, each with the owner's words for "
            "it. songs.json itself stays as it is until the list "
            "is closed."
        )
    )
    parser.add_argument(
        "--noise",
        type=Path,
        help=(
            "pinned files of the noise that voice_noise.py takes "
            "from the stems; it goes to the band"
        ),
    )
    parser.add_argument(
        "--finds",
        type=Path,
        default=DATA / "queue/noise-in-voices.json",
        help="noise leaves only the tracks in which a steady noise was found",
    )
    parser.add_argument(
        "--judged-only",
        action="store_true",
        help=(
            "a lead that the owner has not judged in "
            "headphones is no longer called dry, by the answers "
            "in rounds/round-*/heard.json"
        ),
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    songs = {
        song["song"]: song for song in json.loads(SONGS.read_text(encoding="utf-8"))
    }
    touched, unsure = (set(), [])
    for change in json.loads(CHANGES.read_text(encoding="utf-8")):
        songs[change["song"]] = changed(songs.get(change["song"]), change)
        touched.add(change["song"])
        unsure += [change["song"]] if change.get("unsure") else []
    for name in touched:
        songs[name] = heard_seconds(songs[name])
    noise = (
        with_a_find(
            json.loads(args.noise.read_text(encoding="utf-8")),
            json.loads(args.finds.read_text(encoding="utf-8")),
        )
        if args.noise
        else {}
    )
    songs = {
        name: with_noise(song, noise.get(name, {})) for name, song in songs.items()
    }
    if args.judged_only:
        judged = judged_leads(
            [
                json.loads(path.read_text(encoding="utf-8"))
                for path in of_the_rounds("heard.json")
            ]
        )
        before = sum("dry" in song for song in songs.values())
        songs = {
            name: claimed_only_by_ear(song, judged) for name, song in songs.items()
        }
        say(
            f"{before - sum('dry' in song for song in songs.values())} of {before} leads marked dry are judged by nobody and lose the mark"  # noqa: E501
        )
    rows = ",\n".join(
        "  " + json.dumps(song, ensure_ascii=False) for song in songs.values()
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(f"[\n{rows}\n]\n", encoding="utf-8", newline="\n")
    if unsure:
        say(
            f"the owner does not know whether they are clean enough: "
            f"{','.join(unsure)}; train.py leaves them out by --without"
        )
    say(
        f"{len(songs)} songs, {len(touched)} changed, noise leaves {sum(('away' in song and name in noise for name, song in songs.items()))}"  # noqa: E501
    )


if __name__ == "__main__":
    main()
