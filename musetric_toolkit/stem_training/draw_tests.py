from __future__ import annotations

import argparse
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

from musetric_toolkit.stem_training.examples import OTHER_VOICES
from musetric_toolkit.stem_training.manifest import CATALOG, say
from musetric_toolkit.stem_training.outlook import (
    TO_KEEP_ONE,
    Outlook,
    read,
    table,
    told_of,
)

NOTHING_KEPT = {"siren, noise, effect", "sampled choir", "theremin", "trombone"}
SONG_KINDS, ALONE_KINDS = (
    ("instrument", "company", "manner", "height"),
    ("instrument", "manner", "height"),
)
RARE_BY = (*SONG_KINDS, "style", "language")
ROUND_9 = "h"
GUESTS = CATALOG / "guest_bands.json"


def name_of(recording: dict) -> str:
    return (
        recording.get("title")
        or recording.get("song")
        or f"{recording['round']} {recording['single']}"
    )


def person_of(recording: dict) -> str:
    return recording.get("singer") or recording["player"]


def place(name: str) -> str:
    return sha256(name.lower().encode()).hexdigest()


def is_new(recording: dict) -> bool:
    return (
        "song" not in recording
        or "title" in recording
        or recording["song"].startswith(ROUND_9)
    )


def lent_players() -> dict[str, str]:
    return {
        player: band["name"]
        for bands in read(GUESTS).values()
        for band in bands
        for player in band.get("heard", {}).get("band", ())
    }


def lent_with(recording: dict, players: dict[str, str]) -> list[str]:
    people = " and ".join(
        recording.get(role, "") for role in ("singer", "player", "band")
    ).lower()
    return [
        f"{player} plays in {band}"
        for player, band in players.items()
        if player.lower() in people
    ]


def wanted(clean: int, new: int) -> int:
    return min(clean // TO_KEEP_ONE, max(1, new // TO_KEEP_ONE))


def company_of(recording: dict, stems: dict) -> str:
    voices = recording.get("voices") or (
        "heap" if "voices" in stems else 1 + sum(name in stems for name in OTHER_VOICES)
    )
    if "band" not in recording:
        return "a voice without a band"
    return {"heap": "voices in a heap", 1: "one voice with a band"}.get(
        voices, "a second voice in stems of its own"
    )


def kinds_of(recording: dict, outlook: Outlook) -> set[tuple[str, str]]:
    song = recording.get("song")
    kinds = {
        ("instrument", kind)
        for kind in recording.get("instruments", outlook.kinds.get(song, ()))
    }
    if "single" not in recording:
        kinds.add(
            (
                "company",
                company_of(recording, outlook.listed.get(song, {}).get("stems", {})),
            )
        )
    told = {
        (axis, told_of(recording, axis))
        for axis in ("manner", "height", "style", "language")
        if axis in recording
    }
    return kinds | {(axis, kind) for axis, kind in told if not kind.startswith("not ")}


def draw(  # noqa: PLR0913
    clean: list[dict],
    kinds: list[set],
    kept: list[int],
    new: list[bool],
    order: list[str],
    axes: tuple,
    rare_by: tuple,
) -> tuple[list[int], dict]:
    counts, fresh = (
        Counter(kind for held in kinds for kind in held),
        Counter(
            (
                kind
                for held, one in zip(kinds, new, strict=False)
                if one
                for kind in held
            )
        ),
    )
    to_keep = {
        kind: wanted(count, fresh[kind])
        for kind, count in counts.items()
        if kind[0] in axes and kind[1] not in NOTHING_KEPT
    }
    free = [
        index
        for index, held in enumerate(kinds)
        if new[index]
        and all(
            kind[1] not in NOTHING_KEPT
            and (kind[0] not in rare_by or counts[kind] >= TO_KEEP_ONE)
            for kind in held
        )
    ]
    kept, people = (list(kept), {person_of(clean[index]) for index in kept})
    has = Counter(kind for index in kept for kind in kinds[index])
    for kind in sorted(to_keep, key=lambda kind: (counts[kind], kind)):
        for index in sorted(
            (index for index in free if kind in kinds[index]),
            key=lambda index: place(order[index]),
        ):
            if has[kind] >= to_keep[kind]:
                break
            if index not in kept and person_of(clean[index]) not in people:
                kept.append(index)
                people.add(person_of(clean[index]))
                has.update(kinds[index])
    return (
        kept,
        {
            kind: (counts[kind], fresh[kind], to_keep.get(kind, 0), has[kind])
            for kind in counts
            if kind[0] in axes
        },
    )


class Tests:

    def __init__(self, outlook: Outlook, songs: list[str], alone: list[str]) -> None:
        self.out = [name for name in (*songs, *alone) if name in outlook.out]
        songs, alone = (
            [name for name in names if name not in outlook.out]
            for names in (songs, alone)
        )
        self.before = [
            one for one in outlook.recordings if one.get("only") and "single" not in one
        ]
        self.songs = [
            *self.before,
            *outlook.now,
            *(one for one in outlook.coming if name_of(one) in songs),
        ]
        self.alone_before = [
            one for one in outlook.recordings if one.get("only") and "single" in one
        ]
        self.alone = [
            *self.alone_before,
            *(one for one in outlook.single if name_of(one) in alone),
        ]
        if unknown := (
            {*songs, *alone} - {name_of(one) for one in (*self.songs, *self.alone)}
        ):
            raise SystemExit("not in outlook.json: " + "; ".join(sorted(unknown)))
        self.song_kinds, self.alone_kinds = (
            [kinds_of(one, outlook) for one in several]
            for several in (self.songs, self.alone)
        )
        players = lent_players()
        self.lent = {
            name_of(one): told
            for one in (*self.songs, *self.alone)
            if (told := lent_with(one, players))
        }
        new_songs, new_alone = (
            [
                is_new(one) and name_of(one) not in {*self.lent, *outlook.never_kept}
                for one in self.songs
            ],
            [name_of(one) not in self.lent for one in self.alone],
        )
        self.kept_songs, self.song_counts = draw(
            self.songs,
            self.song_kinds,
            list(range(len(self.before))),
            new_songs,
            list(map(name_of, self.songs)),
            SONG_KINDS,
            RARE_BY,
        )
        self.kept_alone, self.alone_counts = draw(
            self.alone,
            self.alone_kinds,
            list(range(len(self.alone_before))),
            new_alone,
            list(map(person_of, self.alone)),
            ALONE_KINDS,
            ALONE_KINDS,
        )

    def names(self) -> dict[str, list[str]]:
        kept = {
            "songs": [name_of(self.songs[index]) for index in self.kept_songs],
            "alone": [name_of(self.alone[index]) for index in self.kept_alone],
        }
        waiting = [name_of(one) for one in (*self.songs, *self.alone) if "waits" in one]
        return kept | {
            "waiting": waiting,
            "to_learn": [
                name
                for name in map(name_of, (*self.songs, *self.alone))
                if name not in {*kept["songs"], *kept["alone"], *waiting}
            ],
        }

    def singers_not_learned(self) -> int:
        kept = {person_of(self.songs[index]) for index in self.kept_songs}
        return len(
            kept
            - {
                person_of(one)
                for index, one in enumerate(self.songs)
                if index not in self.kept_songs
            }
        )

    def kept(self) -> str:
        rows = [
            [
                name_of(several[index]),
                person_of(several[index]),
                "; ".join(
                    (kind for axis, kind in sorted(kinds[index]) if axis in SONG_KINDS)
                ),
            ]
            for several, kinds, indices in (
                (self.songs, self.song_kinds, self.kept_songs),
                (self.alone, self.alone_kinds, self.kept_alone),
            )
            for index in indices
        ]
        return table(["Kept for testing", "singer or player", "kinds"], rows)

    def kinds(self) -> str:
        every = sorted(
            {*self.song_counts, *self.alone_counts},
            key=lambda kind: (
                SONG_KINDS.index(kind[0]),
                -self.song_counts.get(kind, (0,))[0],
                kind,
            ),
        )
        rows = [
            [
                kind[1],
                *self.song_counts.get(kind, (0, 0, 0, 0)),
                *(self.alone_counts.get(kind, (0, 0, 0, 0))[at] for at in (0, 2, 3)),
            ]
            for kind in every
        ]
        return table(
            [
                "Kind",
                "clean songs",
                "of them new",
                "to keep",
                "kept",
                "alone",
                "to keep",
                "kept",
            ],
            rows,
        )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Draw the recordings the next network never learns "
            "from, out of what the owner called clean. Of a "
            "kind with six songs one in six of its new ones is "
            "kept and at least one, never two of one singer, by "
            "the SHA-256 of the name; a song with a kind of which "
            "there are fewer than six is learned from. Players "
            "and voices alone are drawn in the same way, by the "
            "hash of the person."
        )
    )
    parser.add_argument(
        "accepted",
        type=Path,
        nargs="?",
        help=(
            'JSON: {"songs": [titles of rounds 11 to 15], '
            '"alone": ["16 sample", ...]}'
        ),
    )
    parser.add_argument(
        "--if-all",
        action="store_true",
        help="count as if everything were accepted, and name nothing",
    )
    parser.add_argument(
        "--write",
        type=Path,
        help="write there as JSON who is kept, who waits and who may be learned from",
    )
    asked = parser.parse_args(argv)
    if asked.if_all == bool(asked.accepted):
        parser.error("give the file of what was accepted, or --if-all")
    outlook = Outlook()
    accepted = (
        {
            "songs": [name_of(one) for one in outlook.coming],
            "alone": [name_of(one) for one in outlook.single],
        }
        if asked.if_all
        else read(asked.accepted)
    )
    tests = Tests(outlook, accepted["songs"], accepted["alone"])
    if not asked.if_all:
        say(tests.kept(), end="\n\n")
    say(tests.kinds(), end="\n\n")
    for name in tests.out:
        say(
            f"{name} is neither drawn nor counted nor learned from: "
            f"{outlook.out[name]}."
        )
    for name, told in tests.lent.items():
        say(
            f"{name} can be no test, for the network learns from a band "
            f"it is lent: {', '.join(told)}."
        )
    names = tests.names()
    for word, reason in outlook.waits.items():
        waiting = [
            name
            for name, one in zip(
                map(name_of, (*tests.songs, *tests.alone)),
                (*tests.songs, *tests.alone),
                strict=False,
            )
            if one.get("waits") == word
        ]
        if waiting:
            say(
                f"{len(waiting)} are drawn but wait for {word}, {reason}, and stand on no list to learn from: {', '.join(waiting)}."  # noqa: E501
            )
    say(
        f"{len(tests.kept_songs)} of {len(tests.songs)} songs and {len(tests.kept_alone)} of {len(tests.alone)} alone are kept; {tests.singers_not_learned()} of the songs have a singer of whom nothing is learned."  # noqa: E501
    )
    if asked.write:
        asked.write.write_text(
            json.dumps(names, ensure_ascii=False, indent=1) + "\n",
            encoding="utf-8",
            newline="\n",
        )


if __name__ == "__main__":
    main()
