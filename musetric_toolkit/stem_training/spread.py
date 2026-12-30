from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from musetric_toolkit.stem_training.manifest import CATALOG, say

HERE = CATALOG
SEVERAL = 3
AXES = ("singer", "player", "style", "instrument")


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def traits_of(
    songs: list[dict], outlook: dict, kinds: dict
) -> dict[str, dict[str, set[str]]]:
    styles = {
        recording["song"]: {recording["style"]}
        for recording in outlook["recordings"]
        if "song" in recording and "style" in recording
    }
    instruments = {song["song"]: set(song["band"]) for song in kinds["songs"]}
    return {
        "singer": {
            song["song"]: set(song["heard"]["voices"]) or {song["singer"]}
            for song in songs
        },
        "player": {song["song"]: set(song["heard"]["band"]) for song in songs},
        "style": styles,
        "instrument": instruments,
    }


def known_traits() -> dict[str, dict[str, set[str]]]:
    return traits_of(
        read(HERE / "songs.json"),
        read(HERE / "outlook.json"),
        read(HERE / "kinds.json"),
    )


def counted(
    parts: dict[str, list[str]], of: dict[str, set[str]]
) -> dict[str, list[int]]:
    held = [
        Counter(name for song in songs for name in of.get(song, ()))
        for songs in parts.values()
    ]
    return {
        name: [count[name] for count in held] for name in sorted(set().union(*held))
    }


def one_sided(
    parts: dict[str, list[str]],
    traits: dict[str, dict[str, set[str]]],
    several: int = SEVERAL,
) -> list[tuple[str, str, list[int]]]:
    return [
        (axis, name, counts)
        for axis in AXES
        for name, counts in sorted(
            counted(parts, traits.get(axis, {})).items(),
            key=lambda row: (-max(row[1]), row[0]),
        )
        if max(counts) >= several and counts.count(0) == len(counts) - 1
    ]


def told(
    parts: dict[str, list[str]],
    traits: dict[str, dict[str, set[str]]],
    several: int = SEVERAL,
) -> str:
    lines = [
        f"songs: {', '.join((f'{part} {len(songs)}' for part, songs in parts.items()))}"
    ]
    for axis in AXES:
        rows = [
            (name, counts)
            for name, counts in counted(parts, traits.get(axis, {})).items()
            if max(counts) >= several
        ]
        lines.append(
            f"{axis}s with {several} songs and more: "
            + (
                "; ".join(
                    (
                        f"{name} {'/'.join(map(str, counts))}"
                        for name, counts in sorted(
                            rows, key=lambda row: (-max(row[1]), row[0])
                        )
                    )
                )
                or "none"
            )
        )
    sided = one_sided(parts, traits, several)
    lines += [
        f"ONE SIDE ONLY, {axis} {name}: "
        + ", ".join(
            (
                f"{count} of {len(songs)} in {part}"
                for count, (part, songs) in zip(counts, parts.items(), strict=False)
            )
        )
        for axis, name, counts in sided
    ]
    unknown = sorted(
        {song for songs in parts.values() for song in songs} - set(traits["singer"])
    )
    lines += [f"not in the list of today: {', '.join(unknown)}"] if unknown else []
    return "\n".join(
        lines
        if sided
        else [
            *lines,
            f"nobody and nothing with {several} songs and more stands on one side only",
        ]
    )


def list_of(plan: Path, asked: dict) -> Path:
    if asked.get("listed"):
        return Path(asked["listed"])
    starts = plan.with_name("starts.jsonl")
    if starts.exists():
        code = json.loads(starts.read_text(encoding="utf-8").splitlines()[0])["code"]
        if (
            then := (
                plan.parent.parent / "code" / code / "tools" / "train" / "songs.json"
            )
        ).exists():
            return then
    return HERE / "songs.json"


def songs_named(path: Path) -> list[str]:
    asked = read(path)
    if isinstance(asked, list):
        return [song["song"] if isinstance(song, dict) else song for song in asked]
    return [
        song
        for song in asked["songs"] or songs_named(list_of(path, asked))
        if song not in asked["without"]
    ]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Say how singers, players, styles and instruments are "
            "spread over the songs of runs or lists, and name "
            "whoever has several songs in one alone: a difference "
            "between the runs may then be theirs. What is not on "
            "one side alone may still weigh more on one."
        )
    )
    parser.add_argument(
        "parts",
        nargs="+",
        help=(
            "name=file: the plan.json of a run, a list like "
            "songs.json, or a list of names"
        ),
    )
    parser.add_argument("--several", type=int, default=SEVERAL)
    args = parser.parse_args(argv)
    say(
        told(
            {
                name: songs_named(Path(path))
                for name, path in (part.split("=", 1) for part in args.parts)
            },
            known_traits(),
            args.several,
        )
    )


if __name__ == "__main__":
    main()
