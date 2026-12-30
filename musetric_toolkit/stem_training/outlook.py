from __future__ import annotations

import argparse
import json
import re
from typing import TYPE_CHECKING

from musetric_toolkit.stem_training.coverage_map import HEIGHTS, percent, step_of, table
from musetric_toolkit.stem_training.examples import (
    HELD_SECONDS,
    OTHER_VOICES,
    Recipe,
    chances,
)
from musetric_toolkit.stem_training.kinds import kinds
from musetric_toolkit.stem_training.manifest import CATALOG, PROJECT

if TYPE_CHECKING:
    from pathlib import Path

HERE = CATALOG
PAGE = PROJECT / "docs" / "outlook.md"
BEGIN, END = (
    "<!-- made by tools/train/outlook.py: begin -->",
    "<!-- made by tools/train/outlook.py: end -->",
)
TO_KEEP_ONE = 6
MUCH = 0.05


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def stays(songs: int, people: int, alone: int = 0) -> str:
    if not people + alone:
        return "**none**"
    if not songs:
        return "**no song**, only alone"
    if people + alone == 1:
        return "**one person**"
    return "under six songs" if songs < TO_KEEP_ONE else ""


def told_of(recording: dict, axis: str) -> str:
    told = recording.get(axis, "not told")
    return step_of(told, HEIGHTS) if axis == "height" and axis in recording else told


def as_drawn(recording: dict) -> dict:
    voices = recording["voices"]
    stems = (
        {"voices": {}}
        if voices == "heap"
        else {
            "dry_lead": {},
            **{name: {"sounds": HELD_SECONDS} for name in OTHER_VOICES[: voices - 1]},
        }
    )
    return {
        "singer": recording["singer"],
        "stems": stems | ({"instrumental": {}} if "band" in recording else {}),
    }


def shares_of(
    recordings: list[dict], drawn: list[dict]
) -> tuple[dict[str, float], dict[str, float]]:
    recipe = Recipe()
    voices, bands = ({}, {})
    lenders = [recording["band"] for recording in recordings if "band" in recording]
    for recording, chance in zip(
        recordings, chances(drawn, recipe.shares), strict=False
    ):
        voices[recording["singer"]] = voices.get(recording["singer"], 0) + chance
        lent = chance * (recipe.other_band if "band" in recording else 1)
        if "band" in recording:
            bands[recording["band"]] = bands.get(recording["band"], 0) + chance - lent
        for lender in lenders:
            bands[lender] = bands.get(lender, 0) + lent / len(lenders)
    return (voices, bands)


class Outlook:

    def __init__(self) -> None:
        told = read(HERE / "outlook.json")
        self.rows, self.out, self.waits, self.recordings = (
            told["rows"],
            told["out"],
            told["waits"],
            told["recordings"],
        )
        self.listed = {song["song"]: song for song in read(HERE / "songs.json")}
        self.kinds = {song["song"]: song["band"] for song in kinds()["songs"]}
        self.now = [
            recording
            for recording in self.recordings
            if recording.get("song") in self.listed
        ]
        self.never_kept = told["never_kept"]
        self.coming = [
            recording
            for recording in self.recordings
            if "title" in recording
            and "song" not in recording
            and ("only" not in recording)
        ]
        self.single = [
            recording
            for recording in self.recordings
            if "single" in recording and "only" not in recording
        ]

    def missing(self) -> list[str]:
        known = {recording.get("song") for recording in self.recordings}
        titles = {recording.get("title") for recording in self.recordings}
        asked = [
            (round, song["title"])
            for round in sorted({recording["round"] for recording in self.coming})
            if (path := (PROJECT / f"rounds/round-{round}/songs.json")).exists()
            for song in read(path)["songs"]
        ]
        return [name for name in self.listed if name not in known] + [
            f"round {round}: {title}"
            for round, title in asked
            if title not in {*titles, *self.out}
        ]

    def named(self, axis: str) -> list[str]:
        held = {
            told_of(recording, axis)
            for recording in self.now
            + self.coming
            + [one for one in self.single if "singer" in one and axis != "style"]
        }
        return [*self.rows[axis], *sorted(held - set(self.rows[axis]))]

    def sung(self, axis: str) -> str:
        rows = []
        for name in self.named(axis):
            now, all_songs = (
                [one for one in several if told_of(one, axis) == name]
                for several in (self.now, self.now + self.coming)
            )
            alone = {
                one["singer"]
                for one in self.single
                if "singer" in one and told_of(one, axis) == name
            }
            guessed = sum(axis in one.get("guess", ()) for one in all_songs)
            singers = {one["singer"] for one in all_songs}
            rows.append(
                [
                    name + (f" ({guessed} by guess)" if guessed else ""),
                    len(now),
                    len({one["singer"] for one in now}),
                    len(all_songs),
                    len(singers),
                    len(alone),
                    (
                        ""
                        if name.startswith("not ")
                        else stays(len(all_songs), len(singers), len(alone))
                    ),
                ]
            )
        return table(
            [
                axis.capitalize(),
                "songs now",
                "singers now",
                "songs with rounds 11 to 15",
                "singers",
                "voices alone, 17 to 20",
                "what stays",
            ],
            rows,
        )

    def styles(self) -> str:
        rows = []
        for name in self.named("style"):
            now, all_songs = (
                [one for one in several if one["style"] == name]
                for several in (self.now, self.now + self.coming)
            )
            guessed = sum("style" in one.get("guess", ()) for one in all_songs)
            people = [
                len({one[who] for one in several if who in one})
                for several in (now, all_songs)
                for who in ("singer", "band")
            ]
            rows.append(
                [
                    name + (f" ({guessed} by guess)" if guessed else ""),
                    len(now),
                    people[0],
                    people[1],
                    len(all_songs),
                    people[2],
                    people[3],
                    stays(len(all_songs), max(people[2:])),
                ]
            )
        return table(
            [
                "Style",
                "songs now",
                "singers now",
                "band makers now",
                "songs with rounds 11 to 15",
                "singers",
                "band makers",
                "what stays",
            ],
            rows,
        )

    def instruments(self) -> str:
        now, later, alone = ({}, {}, {})
        for one in self.now:
            for kind, players in self.kinds.get(one["song"], {}).items():
                now.setdefault(kind, []).append((one["song"], players))
        for one in self.coming:
            for kind in one.get("instruments", ()):
                later.setdefault(kind, []).append((one["title"], [one["band"]]))
        for one in self.single:
            for kind in one.get("instruments", ()):
                alone.setdefault(kind, set()).add(one["player"])
        rows = []
        for name in [
            *self.rows["instrument"],
            *sorted({*now, *later, *alone} - set(self.rows["instrument"])),
        ]:
            players = [
                {player for _, several in held for player in several}
                for held in (now.get(name, []), now.get(name, []) + later.get(name, []))
            ]
            songs = len(now.get(name, [])) + len(later.get(name, []))
            rows.append(
                [
                    name,
                    len(now.get(name, [])),
                    len(players[0]),
                    songs,
                    len(players[1]),
                    len(alone.get(name, ())),
                    stays(songs, len(players[1]), len(alone.get(name, ()))),
                ]
            )
        return table(
            [
                "Instrument",
                "songs now",
                "players now",
                "songs with rounds 11 to 15",
                "players",
                "players alone, 16, 18 to 20",
                "what stays",
            ],
            rows,
        )

    def weights(self) -> str:
        now = shares_of(
            self.now,
            [self.listed[one["song"]] | {"singer": one["singer"]} for one in self.now],
        )
        every = self.now + self.coming
        later = shares_of(
            every,
            [self.listed[one["song"]] | {"singer": one["singer"]} for one in self.now]
            + [as_drawn(one) for one in self.coming],
        )
        blocks = []
        for which, who, title in ((0, "singer", "Singer"), (1, "band", "Band maker")):
            people = sorted(
                set(now[which]) | set(later[which]),
                key=lambda name: -later[which].get(name, 0),
            )
            rows = []
            for name in people:
                songs = [
                    sum(one.get(who) == name for one in several)
                    for several in (self.now, every)
                ]
                parts = [
                    songs[0] / len(self.now),
                    now[which].get(name, 0),
                    songs[1] / len(every),
                    later[which].get(name, 0),
                ]
                if max(parts) > MUCH:
                    rows.append(
                        [
                            name,
                            songs[0],
                            *map(percent, parts[:2]),
                            songs[1],
                            *map(percent, parts[2:]),
                        ]
                    )
            blocks.append(
                table(
                    [
                        title,
                        "songs now",
                        "of the songs",
                        "of the draws",
                        "songs with rounds 11 to 15",
                        "of the songs",
                        "of the draws",
                    ],
                    rows,
                )
            )
        return "\n\n".join(blocks)

    def text(self) -> str:
        singers = [
            len({one["singer"] for one in several})
            for several in (self.now, self.now + self.coming)
        ]
        bands = [
            len({one["band"] for one in several if "band" in one})
            for several in (self.now, self.now + self.coming)
        ]
        alone = [
            len({one[who] for one in self.single if who in one})
            for who in ("singer", "player")
        ]
        return "\n\n".join(
            [
                f"Now {len(self.now)} recordings, {singers[0]} singers and {bands[0]} makers of bands. With all {len(self.coming)} songs of rounds 11 to 15: {len(self.now) + len(self.coming)}, {singers[1]} and {bands[1]}. Alone, without a song: {alone[0]} voices and {alone[1]} players of rounds 16 to 20.",  # noqa: E501
                "### Styles",
                self.styles(),
                "### Languages",
                self.sung("language"),
                "### Manners of singing",
                self.sung("manner"),
                "### Women and men",
                self.sung("voice"),
                "### Height of the voice, its middle",
                self.sung("height"),
                "### Instruments",
                self.instruments(),
                "### Who holds more than 5%",
                self.weights(),
            ]
        )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Make the tables of docs/outlook.md again: what the "
            "list of the training holds by style, language, "
            "manner, height and instrument, and what the rounds "
            "that are not judged yet would add. outlook.json says "
            "what every recording is."
        )
    )
    parser.parse_args(argv)
    outlook = Outlook()
    if missing := outlook.missing():
        raise SystemExit("not in outlook.json: " + "; ".join(missing))
    page = PAGE.read_text(encoding="utf-8")
    PAGE.write_text(
        re.sub(
            f"{re.escape(BEGIN)}.*{re.escape(END)}",
            lambda _: f"{BEGIN}\n\n{outlook.text()}\n\n{END}",
            page,
            flags=re.S,
        ),
        encoding="utf-8",
        newline="\n",
    )


if __name__ == "__main__":
    main()
