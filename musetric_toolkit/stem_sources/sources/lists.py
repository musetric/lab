# ruff: noqa: PLR2004
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path

import torch

from musetric_toolkit.stem_sources.locations import STEM_PROJECT
from musetric_toolkit.stem_sources.output import emit
from musetric_toolkit.stem_training.examples import FULL, Examples, Recipe, read_file

HERE = STEM_PROJECT / "tools" / "sources"
BAND = "instrumental"


def lists_of(
    songs: list[dict], built: dict[str, dict]
) -> tuple[list[dict], dict[str, dict]]:
    cleaned, noises = (copy.deepcopy(songs), {})
    for song in cleaned:
        files = built.get(song["song"], {}).get("files", {})
        for name, stem in song["stems"].items():
            if name in files:
                stem |= files[name]  # noqa: PLW2901
            if f"{name}.taken-noise" in files:
                noises.setdefault(song["song"], {})[name] = {
                    **files[f"{name}.taken-noise"],
                    "of": stem["sha256"],
                }
    return (cleaned, noises)


def told(before: dict, after: dict, noises: dict, built: dict, root: Path) -> dict:
    gain, files, row = (
        before.get("gain_db", 0.0),
        built["files"],
        {"song": before["song"]},
    )
    headphones, noise = (torch.zeros(1), torch.zeros(1))
    for name in before["stems"]:
        ours, theirs = (
            read_file(root, song["stems"][name], gain).int() for song in (before, after)
        )
        if f"{name}.taken-headphones" in files:
            taken = read_file(root, files[f"{name}.taken-headphones"], gain).int()
            row[f"{name} is cleaned and headphones"] = bool(
                torch.equal(theirs + taken, ours)
            )
            headphones = added(headphones, taken)
        else:
            row[f"{name} is the same"] = bool(torch.equal(ours, theirs))
        if name in noises:
            noise = added(noise, read_file(root, noises[name], gain).int())
    if BAND in before["stems"]:
        old, new = (
            Examples([song], root, Recipe(), torch.device("cpu"), noises=listed)
            .plain(0)
            .stems
            for song, listed in (
                (before, None),
                (after, {before["song"]: noises} if noises else None),
            )
        )
        whole = [(stems.double().sum(0) * FULL).round().int() for stems in (old, new)]
        row["mixture is less the headphones alone"] = bool(
            torch.equal(added(whole[1], headphones), added(whole[0], torch.zeros(1)))
        )
        row["band has the noise"] = bool(
            torch.equal(
                ((new[-1].double() - old[-1].double()) * FULL).round().int(),
                added(torch.zeros(2, old.shape[2]), noise),
            )
        )
    return row


def added(one: torch.Tensor, two: torch.Tensor) -> torch.Tensor:
    if one.ndim < 2 or two.ndim < 2:
        return (
            one if one.ndim > 1 else two if two.ndim > 1 else torch.zeros(2, 1)
        ).int()
    longest = max(one.shape[1], two.shape[1])
    return sum(
        torch.nn.functional.pad(wave, (0, longest - wave.shape[1]))
        for wave in (one, two)
    ).int()


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Writes the list of the songs with their cleaned voices "
            "and the list of the noise that each voice holds, and "
            "reads every song back with the trainer's own code: the "
            "new mixture has to be the old one less what came "
            "through the headphones, to the bit."
        )
    )
    parser.add_argument("--songs", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--built", type=Path, required=True, help="rows of build.py")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--noises", type=Path, required=True)
    parser.add_argument("--checked", type=Path, required=True)
    parser.add_argument("--only", nargs="*")
    args = parser.parse_args()
    torch.set_num_threads(2)
    songs = json.loads(args.songs.read_text(encoding="utf-8"))
    built = {
        row["song"]: row
        for row in map(json.loads, args.built.read_text(encoding="utf-8").splitlines())
    }
    cleaned, noises = lists_of(songs, built)
    for path, listed in ((args.out, cleaned), (args.noises, noises)):
        path.write_text(
            json.dumps(listed, indent=1, ensure_ascii=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        emit(path, hashlib.sha256(path.read_bytes()).hexdigest())
    wrong = 0
    with args.checked.open("w", encoding="utf-8", newline="\n") as file:
        for before, after in zip(songs, cleaned, strict=False):
            if (
                before["song"] in built
                and built[before["song"]]["files"]
                and (not args.only or before["song"] in args.only)
            ):
                row = told(
                    before,
                    after,
                    noises.get(before["song"], {}),
                    built[before["song"]],
                    args.root,
                )
                wrong += not all(value for value in row.values())
                emit(json.dumps(row), file=file, flush=True)
    emit("songs that are not exact:", wrong)


if __name__ == "__main__":
    main()
