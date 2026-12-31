from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from datetime import datetime
from functools import cached_property
from pathlib import Path

import numpy as np

from musetric_toolkit.stem_training.coverage_map import HEIGHTS, step_of, table
from musetric_toolkit.stem_training.examples import OTHER_VOICES, Recipe, chances
from musetric_toolkit.stem_training.manifest import CATALOG, ROUNDS, say, setting
from musetric_toolkit.stem_training.outlook import read, told_of
from musetric_toolkit.stem_training.pin_songs import DATA
from musetric_toolkit.stem_training.solo_probe import KEPT, rows_of

QUEUE, QUALITY = DATA / "queue", KEPT / "file-quality.jsonl"
BAND, LEAD, HEAP = "instrumental", "dry_lead", "voices"
PAUSE_S = 900
REVERB = ("reverb or echo", "room")
FAULTS = (
    "steady hum or hiss",
    "clicks, knocks, rustle",
    "noise from outside",
    "breath hits the microphone",
    "distorted",
    "something else",
)
SAME = {"voice with instrumental": "quiet instrumental"}
AT_A_PLACE = "at a place: "
NOISE_ASKED_DB = {
    "line": -55.0,
    "low": -40.0,
    "hiss": -50.0,
    "outside": -40.0,
    "click": -24.0,
    "pop": -3.0,
}
LEAK_ASKED_DB = -75.0
MP3_ENDS, FLAT = 16500, 0.05


def told_about(what: str):
    return setting("data_audit", what, "what no measure and no answer on a page tells")


def plain(title: str) -> str:
    return re.sub(r"[^a-z0-9]", "", title.lower())


def minutes(seconds: float) -> str:
    return f"{seconds / 60:.1f}"


SMALL = 0.0995


def percent(share: float) -> str:
    return f"{100 * share:.1f}%" if share < SMALL else f"{100 * share:.0f}%"


class Audit:
    def __init__(self, songs: Path) -> None:
        self.songs = {song["song"]: song for song in read(songs)}
        self.quality = {(row["name"], row["stem"]): row for row in rows_of(QUALITY)}
        if unread := [
            f"{song} {stem}"
            for song, told in self.songs.items()
            for stem in told["stems"]
            if (song, stem) not in self.quality
        ]:
            raise SystemExit(f"not measured in {QUALITY}: {', '.join(unread)}")
        told = read(CATALOG / "outlook.json")
        self.rows, self.recordings = told["rows"], told["recordings"]
        self.told = {
            recording["song"]: recording
            for recording in self.recordings
            if recording.get("song") in self.songs
        }
        self.bands = {
            song["song"]: song["band"] for song in read(CATALOG / "kinds.json")["songs"]
        }

    def song_of(self, item: str) -> str | None:
        item = item.removeprefix("set")
        for name in (item, re.sub(r"-(2|old|r\d+)$", "", item), item[:3]):
            if name in self.songs:
                return name
        return None

    def sounds(self, song: str, *stems: str) -> float:
        held = self.songs[song]["stems"]
        return sum(
            self.quality[song, stem]["sounds"] if stem == BAND else held[stem]["sounds"]
            for stem in stems
            if stem in held
        )

    def voices(self, song: str) -> list[str]:
        return [stem for stem in self.songs[song]["stems"] if stem != BAND]

    def voice_s(self, song: str) -> float:
        return self.sounds(song, *self.voices(song))

    def length(self, song: str) -> float:
        return max(
            self.quality[song, stem]["seconds"] for stem in self.songs[song]["stems"]
        )

    @cached_property
    def shares(self) -> dict[str, dict[str, float]]:
        recipe, listed = Recipe(), list(self.songs.values())
        drawn = dict(zip(self.songs, chances(listed, recipe.shares), strict=False))
        lenders = [name for name, song in self.songs.items() if BAND in song["stems"]]
        lent = sum(
            chance * (recipe.other_band if name in lenders else 1)
            for name, chance in drawn.items()
        )
        bands = {
            name: (
                (drawn[name] * (1 - recipe.other_band))
                + lent * (1 - recipe.guest_bands) / len(lenders)
            )
            for name in lenders
        }
        return {
            "song": drawn,
            "band": bands,
            "guest": {"all": lent * recipe.guest_bands},
            "lent": {"all": lent * (1 - recipe.guest_bands)},
        }

    @cached_property
    def spent(self) -> dict[str, float]:
        spent = defaultdict(float)
        for page in told_about("pages with a log of answers"):
            last = None
            for line in (
                (DATA / page / "answers.log.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            ):
                row = json.loads(line)
                now = datetime.fromisoformat(row["time"].replace("Z", "+00:00"))
                songs = {
                    self.song_of(
                        key.split(".")[1]
                        if key.startswith("sets0")
                        else key.split(".")[0]
                    )
                    for key in row["set"]
                } - {None}
                if last and songs and (now - last).total_seconds() < PAUSE_S:
                    for song in songs:
                        spent[song] += (now - last).total_seconds() / len(songs)
                last = now
        return spent

    @cached_property
    def answers(self) -> dict[str, str]:
        return read(QUEUE / "answers.json")["answers"]

    @cached_property
    def heard(self) -> dict[str, dict[str, set[str]]]:
        heard = defaultdict(lambda: defaultdict(set))
        for path in sorted(ROUNDS.glob("round-*/heard.json")):
            told = read(path)
            for row in told["heard"]:
                before = AT_A_PLACE if row["where"] == "place" else ""
                heard[row["song"]][row["track"]].update(
                    f"{before}{sound}"
                    for sound in row["heard"] or ["nothing beside it"]
                )
            for row in told["places"]:
                if "answer" in row:
                    heard[row["song"]][row["track"]].update(
                        f"{AT_A_PLACE}{SAME.get(sound, sound)}"
                        for sound in row["answer"].split(" + ")
                    )
        return heard

    @cached_property
    def asked_for_a_reverb(self) -> dict[str, str]:
        return {
            key.split(".")[1]: said
            for key, said in self.answers.items()
            if key.startswith("sets0")
            and key.endswith(".0")
            and key.split(".")[1] in self.songs
        }

    def whole(self, song: str, stem: str) -> bool:
        return any(
            not sound.startswith(AT_A_PLACE)
            for sound in self.heard.get(song, {}).get(stem, ())
        )

    def named(self, song: str) -> dict[str, set[str]]:
        found = defaultdict(set)
        for stem, sounds in self.heard.get(song, {}).items():
            if stem not in self.songs[song]["stems"]:
                continue
            for sound in {sound.removeprefix(AT_A_PLACE) for sound in sounds}:
                if sound.startswith("quiet "):
                    found["another stem, quietly"].add(stem)
                elif sound in FAULTS:
                    found["noise"].add(stem)
                elif (
                    stem == LEAD
                    and "harmony" in sound
                    and song in told_about("a second voice in the lead")
                ):
                    found["a second voice in the lead"].add(stem)
        if (
            song in told_about("voices in the band")
            and BAND in self.songs[song]["stems"]
        ):
            found["voices in the band"].add(BAND)
        return found

    @cached_property
    def finds(self) -> dict[str, dict[str, set[str]]]:
        found = defaultdict(lambda: defaultdict(set))
        for row in read(QUEUE / "bleed.json"):
            if (
                row["song"] in self.songs
                and row["track"] in self.songs[row["song"]]["stems"]
                and row["db"] is not None
                and row["db"] >= LEAK_ASKED_DB
            ):
                found[row["song"]]["another stem, quietly"].add(row["track"])
        for row in read(QUEUE / "noise-in-voices.json"):
            kind = row["value"]["part"] if row["kind"] == "floor" else row["kind"]
            if (
                row["song"] in self.songs
                and row["track"] in self.songs[row["song"]]["stems"]
                and row["value"]["db"] >= NOISE_ASKED_DB[kind]
            ):
                found[row["song"]]["noise"].add(row["track"])
        for song in told_about("a sound in the band that no file explains"):
            found[song]["a sound in the band that no file explains"].add(BAND)
        return found

    def tier(self, song: str) -> str:
        judged = [stem for stem in self.voices(song) if self.whole(song, stem)]
        if self.named(song):
            return "C1"
        if judged:
            return "A" if len(judged) == len(self.voices(song)) else "A, in part"
        if self.finds.get(song):
            return "C2"
        return "B" if self.spent.get(song, 0) >= self.length(song) else "D"


def tiers_told(audit: Audit) -> str:
    what = {
        "A": "every voice heard in headphones, nothing named that is still there",
        "A, in part": "the same, but only some of its voices were heard in headphones",
        "B": (
            "heard before the headphones, longer than the song lasts, and no audit"
            " names anything"
        ),
        "C1": (
            "heard in headphones, whole or at places, and what was named is still in"
            " the stem"
        ),
        "C2": (
            "heard before the headphones, and an audit names something nobody has"
            " judged"
        ),
        "D": (
            "heard before the headphones, no audit names anything, but less time was"
            " spent on it than it lasts"
        ),
    }
    lines = []
    for name, title in what.items():
        songs = [song for song in audit.songs if audit.tier(song) == name]
        lines.append(
            [
                name,
                title,
                str(len(songs)),
                minutes(sum(map(audit.voice_s, songs))),
                minutes(sum(audit.sounds(song, BAND) for song in songs)),
                percent(sum(audit.shares["song"][song] for song in songs)),
            ]
        )
    return table(
        [
            "Tier",
            "What it means",
            "Songs",
            "Voice, min",
            "Band, min",
            "Of the examples",
        ],
        lines,
    )


def amounts_told(audit: Audit) -> str:
    lines = []
    for title, stem in (
        ("lead", LEAD),
        ("harmony and double", "double_harmony"),
        ("backing", "backing"),
        ("all voices in one file", HEAP),
        ("bands of the songs", BAND),
    ):
        songs = [song for song in audit.songs if stem in audit.songs[song]["stems"]]
        sounds = sorted(
            ((audit.sounds(song, stem), song) for song in songs), reverse=True
        )
        lines.append(
            [
                title,
                str(len(songs)),
                minutes(sum(length for length, _ in sounds)),
                str(
                    len(
                        {
                            audit.told[song]["band" if stem == BAND else "singer"]
                            for song in songs
                        }
                    )
                ),
                ", ".join(f"{song} {minutes(length)}" for length, song in sounds[:3]),
            ]
        )
    rooms = [song for song in audit.songs.values() if song.get("rooms")]
    lines.append(
        [
            "recorded effect of the lead",
            str(len(rooms)),
            minutes(sum(song["rooms"][0]["sounds"] for song in rooms)),
            str(len({audit.told[song["song"]]["singer"] for song in rooms})),
            "",
        ]
    )
    lent = [row for (_, stem), row in audit.quality.items() if stem.startswith("lent ")]
    lines.append(
        [
            "lent bands of real players",
            str(len(lent)),
            minutes(sum(row["sounds"] for row in lent)),
            str(len(told_about("lent bands"))),
            ", ".join(row["name"] for row in lent),
        ]
    )
    solos = read(CATALOG / "kinds.json")["solos"]
    lines.append(
        [
            "instruments alone, only to test with",
            str(len(solos)),
            minutes(sum(solo.get("sounds", 0) for solo in solos)),
            str(len({solo["player"] for solo in solos})),
            "",
        ]
    )
    return table(
        ["What", "Songs or files", "Minutes that sound", "People", "The longest"], lines
    )


def page_told(audit: Audit) -> str:
    soon, later = waiting(audit)
    groups = read(ROUNDS / "queue" / "queue.json")["groups"]
    entries = [entry for group in groups for entry in group["items"]]
    lines = [
        [
            "on the page, all items",
            str(len(read(QUEUE / "listen-meta.json")["items"])),
            "places, passages and repeats too",
        ],
        [
            "of the songs we learn from",
            str(
                len(
                    {
                        entry.split("/")[1]
                        for entry in entries
                        if entry.split("/")[1] in audit.songs
                    }
                )
            ),
            "",
        ],
    ]
    for title, holds in (
        (
            "new whole songs with a singer",
            lambda one: "singer" in one and "alone" not in one,
        ),
        (
            "new bands without a singer",
            lambda one: "singer" not in one and "alone" not in one,
        ),
        ("new voices, instruments and choirs alone", lambda one: "alone" in one),
    ):
        found = [one for one in soon + later if holds(one)]
        lines.append(
            [
                title,
                str(len(found)),
                (
                    f"{sum(map(holds, soon))} of them among the first 25; answered:"
                    f" {' '.join(one['item'] for one in found if one['answered']) or 'none'}"  # noqa: E501
                ),
            ]
        )
    return table(["On the page", "Number", ""], lines)


def of_a_kind(audit: Audit, songs: list[str], band: bool = False) -> list[str]:
    drawn = audit.shares["band" if band else "song"]
    return [
        str(len(songs)),
        minutes(
            sum(
                audit.sounds(song, BAND) if band else audit.voice_s(song)
                for song in songs
            )
        ),
        percent(sum(drawn.get(song, 0) for song in songs)),
    ]


def waiting(audit: Audit) -> tuple[list[dict], list[dict]]:
    items = {item["from"]: item for item in read(QUEUE / "listen-meta.json")["items"]}
    songs = {
        plain(recording["title"]): recording
        for recording in audit.recordings
        if "title" in recording and "song" not in recording
    }
    alone = {
        (recording["round"], recording["single"]): {**recording, "alone": True}
        for recording in audit.recordings
        if "single" in recording
    }
    answered = {key.split(".")[0].removeprefix("set") for key in audit.answers}
    order = [
        (group["title"], entry)
        for group in read(ROUNDS / "queue" / "queue.json")["groups"]
        if group["label"] == "new"
        for entry in group["items"]
    ]
    found = []
    for title, entry in order:
        item, (number, name) = items.get(entry), entry.split("/")
        if item is None or number in told_about(
            "rounds that are not counted as waiting"
        ):
            continue
        told = (
            alone.get((int(number), name))
            or told_about("not yet in outlook.json").get(name)
            or songs.get(plain(item["title"]))
        )
        if told is None:
            raise SystemExit(f"{entry}: {item['title']} has no row in outlook.json")
        found.append(
            {**told, "item": name, "group": title, "answered": item["id"] in answered}
        )
    first = next(
        at
        for at, entry in enumerate(found)
        if entry["group"].startswith(told_about("first group that is asked later"))
    )
    return found[:first], found[first:]


def kinds_told(audit: Audit) -> dict[str, str]:
    soon, later = waiting(audit)

    def is_song(one):
        return "alone" not in one and "singer" in one

    tables = {}
    for axis, title in (
        ("style", "Style"),
        ("language", "Language"),
        ("manner", "Manner of the lead"),
        ("voice", "Who sings"),
    ):
        names = [*audit.rows.get(axis, [name for _, name in HEIGHTS])]
        names += sorted(
            {
                told_of(one, axis)
                for one in [*audit.told.values(), *soon, *later]
                if is_song(one)
            }
            - set(names)
        )
        lines = []
        for name in names:
            songs = [
                song for song, told in audit.told.items() if told_of(told, axis) == name
            ]
            counts = [
                sum(is_song(one) and told_of(one, axis) == name for one in listed)
                for listed in (soon, later)
            ]
            alone = (
                sum(
                    "alone" in one and "singer" in one and told_of(one, axis) == name
                    for one in soon + later
                )
                if axis != "style"
                else 0
            )
            if songs or any(counts) or alone or axis in ("style", "language"):
                lines.append(
                    [
                        name,
                        *of_a_kind(audit, songs),
                        str(len({audit.told[song]["singer"] for song in songs})),
                        *map(str, counts),
                        *([str(alone)] if axis != "style" else []),
                    ]
                )
        tables[axis] = table(
            [
                title,
                "Songs",
                "Voice, min",
                "Of the examples",
                "Singers",
                "In the next 25",
                "Later on the page",
                *(["Voices alone there"] if axis != "style" else []),
            ],
            lines,
        )
    lines = []
    for name in audit.rows["instrument"]:
        songs = [song for song in audit.songs if name in audit.bands.get(song, {})]
        with_band = [song for song in songs if BAND in audit.songs[song]["stems"]]
        counts = [
            sum(
                name in one.get("instruments", ()) and "alone" not in one
                for one in listed
            )
            for listed in (soon, later)
        ]
        alone = sum(
            name in one.get("instruments", ()) and "alone" in one
            for one in soon + later
        )
        lent = sum(
            name in instruments for instruments in told_about("lent bands").values()
        )
        share = sum(
            audit.shares["band"][song] for song in with_band
        ) + lent * audit.shares["guest"]["all"] / len(told_about("lent bands"))
        lines.append(
            [
                name,
                *of_a_kind(audit, with_band, band=True)[:2],
                str(
                    len(
                        {
                            player
                            for song in with_band
                            for player in audit.bands[song][name]
                        }
                    )
                ),
                str(lent),
                percent(share),
                *map(str, counts),
                str(alone),
            ]
        )
    tables["instrument"] = table(
        [
            "Instrument, by the names of files and pages",
            "Bands",
            "Those bands, min",
            "Players",
            "Lent bands",
            "Of the examples, with the lent",
            "In the next 25",
            "Later on the page",
            "Alone there",
        ],
        lines,
    )
    lines = []
    for name, holds in {
        "one voice": lambda stems: stems == {LEAD},
        "lead and harmony": lambda stems: stems == {LEAD, "double_harmony"},
        "lead and backing": lambda stems: stems == {LEAD, "backing"},
        "lead, harmony and backing, all apart": (
            lambda stems: stems == {LEAD, *OTHER_VOICES}
        ),
        "all voices in one file": lambda stems: HEAP in stems,
    }.items():
        lines.append(
            [
                name,
                *of_a_kind(
                    audit,
                    [song for song in audit.songs if holds(set(audit.voices(song)))],
                ),
            ]
        )
    tables["parts"] = table(["Voices", "Songs", "Voice, min", "Of the examples"], lines)
    return tables


def leads_told(audit: Audit) -> str:
    leads = [song for song in audit.songs if LEAD in audit.songs[song]["stems"]]
    groups = defaultdict(list)
    for song in leads:
        heard, asked = audit.heard.get(song, {}).get(
            LEAD, set()
        ), audit.asked_for_a_reverb.get(song)
        if {sound.removeprefix(AT_A_PLACE) for sound in heard} & set(REVERB):
            groups["a reverb, an echo or a room, by ear in headphones"].append(song)
        elif song in told_about("an effect told before the headphones") or audit.songs[
            song
        ].get("wet"):
            groups["an effect on the voice, told before the headphones"].append(song)
        elif asked:
            groups['asked for a reverb in headphones, "don\'t know"'].append(song)
        elif audit.whole(song, LEAD):
            groups["heard whole in headphones, and no reverb was ticked"].append(song)
        else:
            groups["never asked in headphones"].append(song)
    return table(
        ["The lead", "Songs", "Lead, min", "Of the examples", "Which"],
        [
            [
                name,
                str(len(songs)),
                minutes(sum(audit.sounds(song, LEAD) for song in songs)),
                percent(sum(audit.shares["song"][song] for song in songs)),
                " ".join(songs),
            ]
            for name, songs in sorted(groups.items(), key=lambda item: -len(item[1]))
        ],
    )


def measures_against_the_ear(audit: Audit) -> tuple[str, float, float]:
    counted = Counter()
    for song in audit.songs:
        for stem in audit.voices(song):
            if audit.whole(song, stem):
                found = any(
                    stem in stems for stems in audit.finds.get(song, {}).values()
                )
                counted[
                    found, any(stem in stems for stems in audit.named(song).values())
                ] += 1
    lines = [
        [
            "a leak or a noise over the level at which we ask" if found else "nothing",
            str(counted[found, True] + counted[found, False]),
            str(counted[found, True]),
            percent(
                counted[found, True]
                / max(1, counted[found, True] + counted[found, False])
            ),
        ]
        for found in (True, False)
    ]
    shares = [
        counted[found, True] / max(1, counted[found, True] + counted[found, False])
        for found in (True, False)
    ]
    return (
        table(
            [
                "What our measures find in a voice",
                "Voices heard whole in headphones",
                "In how many a leak or a noise is named",
                "Share",
            ],
            lines,
        ),
        *shares,
    )


def expected_clean(audit: Audit, with_a_find: float, without: float) -> str:
    def clean(faulty: dict[bool, float]) -> float:
        total = 0.0
        for song in audit.songs:
            if audit.tier(song) not in ("A", "C1"):
                chance = 1.0
                for stem in audit.voices(song):
                    if not audit.whole(song, stem):
                        chance *= (
                            1
                            - faulty[
                                any(
                                    stem in stems
                                    for stems in audit.finds.get(song, {}).values()
                                )
                            ]
                        )
                total += chance
        return total

    heard = sum(audit.tier(song) == "A" for song in audit.songs)
    as_heard, half = (
        clean({True: with_a_find, False: share}) for share in (without, without / 2)
    )
    return (
        f"By ear {heard} songs have voices without a leak or a noise. Of the"
        f" {sum(audit.tier(song) not in ('A', 'C1') for song in audit.songs)} that are"
        f" not finished, {as_heard:.0f} more are to be expected if the voices without a"
        f" find are as often faulty as those that were heard, and {half:.0f} if half as"
        f" often: {heard + as_heard:.0f} to {heard + half:.0f} of {len(audit.songs)}."
    )


def open_told(audit: Audit) -> str:
    lines = []
    for fault in (
        "another stem, quietly",
        "noise",
        "a second voice in the lead",
        "voices in the band",
        "a sound in the band that no file explains",
    ):
        by_ear = [song for song in audit.songs if fault in audit.named(song)]
        by_find = [
            song
            for song in audit.songs
            if audit.tier(song) == "C2" and fault in audit.finds[song]
        ]
        lines.append(
            [
                fault,
                str(len(by_ear)),
                str(len(by_find)),
                percent(sum(audit.shares["song"][song] for song in by_ear + by_find)),
            ]
        )
    loud = sorted(told_about("a leak less than 50 dB under the singing"))
    return (
        table(
            [
                "What is open",
                "Songs, named by ear",
                "Songs, by an audit alone",
                "Of the examples",
            ],
            lines,
        )
        + f"\n\nA leak less than 50 dB under the singing: {' '.join(loud)},"
        f" {percent(sum(audit.shares['song'][song] for song in loud))} of the"
        " examples."
    )


def empty_told(audit: Audit) -> str:
    soon, later = waiting(audit)
    lines = []
    for axis in ("style", "language", "manner", "instrument"):
        holds = (
            (lambda one, name: name in one.get("instruments", ()))
            if axis == "instrument"
            else (
                lambda one, name, axis=axis: "singer" in one
                and told_of(one, axis) == name
            )
        )
        now = (
            {
                name
                for name in audit.rows[axis]
                if any(name in audit.bands[song] for song in audit.songs)
                or any(name in lent for lent in told_about("lent bands").values())
            }
            if axis == "instrument"
            else {told_of(told, axis) for told in audit.told.values()}
        )
        empty = [name for name in audit.rows[axis] if name not in now]
        first = [
            name
            for name in empty
            if any(holds(one, name) and "alone" not in one for one in soon)
        ]
        then = [
            name
            for name in empty
            if name not in first
            and any(holds(one, name) and "alone" not in one for one in later)
        ]
        alone = [
            name
            for name in empty
            if name not in first + then
            and any(holds(one, name) for one in soon + later)
        ]
        lines.append(
            [
                axis,
                f"{len(empty)} of {len(audit.rows[axis])}",
                *(
                    "; ".join(names) or "-"
                    for names in (
                        first,
                        then,
                        alone,
                        [name for name in empty if name not in first + then + alone],
                    )
                ),
            ]
        )
    return table(
        [
            "",
            "Empty now",
            "Filled by the first 25",
            "By a song later on the page",
            "Only by voices or instruments alone",
            "Empty with the whole page",
        ],
        lines,
    )


def heard_told(audit: Audit) -> str:
    voices = [(song, stem) for song in audit.songs for stem in audit.voices(song)]
    bands = [song for song in audit.songs if BAND in audit.songs[song]["stems"]]
    whole = [(song, stem) for song, stem in voices if audit.whole(song, stem)]
    places = [
        (song, stem)
        for song, stem in voices
        if not audit.whole(song, stem) and stem in audit.heard.get(song, {})
    ]
    lines = [
        [
            title,
            str(len({song for song, _ in found})),
            str(len(found)),
            minutes(sum(audit.sounds(song, stem) for song, stem in found)),
            minutes(sum(audit.sounds(song, stem) for song, stem in every)),
        ]
        for title, found, every in (
            ("voices, the whole track", whole, voices),
            ("voices, only at places", places, voices),
            (
                "bands, the whole track",
                [(song, BAND) for song in bands if audit.whole(song, BAND)],
                [(song, BAND) for song in bands],
            ),
            (
                "bands, only at places",
                [
                    (song, BAND)
                    for song in bands
                    if BAND in audit.heard.get(song, {}) and not audit.whole(song, BAND)
                ],
                [(song, BAND) for song in bands],
            ),
        )
    ]
    short = [
        song for song in audit.songs if audit.spent.get(song, 0) < audit.length(song)
    ]
    return (
        table(
            [
                "Heard in headphones",
                "Songs",
                "Tracks",
                "Their minutes",
                "Of all minutes",
            ],
            lines,
        )
        + f"\n\nBy the logs less time was spent on {len(short)} songs than they last,"
        " all pages together;"
        f" {len([song for song in short if not any(audit.whole(song, stem) for stem in audit.voices(song))])}"  # noqa: E501
        " of them were never heard whole in headphones. They hold"
        f" {minutes(sum(audit.length(song) for song in short))} minutes, and"
        f" {minutes(sum(audit.spent.get(song, 0) for song in short))} were spent."
    )


def files_told(audit: Audit) -> str:
    lines = []
    for title, stems in (
        ("leads and voices in one file", (LEAD, HEAP)),
        ("harmony and backing", OTHER_VOICES),
        ("bands", (BAND,)),
        (
            "lent bands",
            tuple({stem for _, stem in audit.quality if stem.startswith("lent ")}),
        ),
    ):
        rows = [
            row
            for (name, stem), row in audit.quality.items()
            if stem in stems and (name in audit.songs or stem.startswith("lent"))
        ]
        low = [row for row in rows if row["ends_at"] and row["ends_at"] <= MP3_ENDS]
        lines.append(
            [
                title,
                str(len(rows)),
                str(len(low)),
                " ".join(sorted({row["name"] for row in low})),
                str(
                    sum(row["held_at_the_peak"] >= 10 for row in rows)  # noqa: PLR2004
                ),  # noqa: PLR2004, RUF100
            ]
        )
    return table(
        [
            "Files",
            "Number",
            "Nothing over 16.5 kHz",
            "Which",
            "Peaks held at the file's highest value, ten times or more",
        ],
        lines,
    )


def flat_told(audit: Audit) -> str:
    rows = sorted(
        (
            row
            for (name, stem), row in audit.quality.items()
            if stem in (LEAD, HEAP) and name in audit.songs
        ),
        key=lambda row: -row["flat_peaks"],
    )
    return (
        ", ".join(
            f"{row['name']} {percent(row['flat_peaks'])}"
            for row in rows
            if row["flat_peaks"] >= FLAT
        )
        + f"; the middle one of {len(rows)}:"
        f" {percent(rows[len(rows) // 2]['flat_peaks'])}"
    )


def pitch_told(audit: Audit) -> str:
    rows = [
        row
        for (name, stem), row in audit.quality.items()
        if stem in (LEAD, HEAP)
        and name in audit.songs
        and row["held_s"] >= 10  # noqa: PLR2004
    ]
    low, high = sorted(rows, key=lambda row: row["lowest"]), sorted(
        rows, key=lambda row: -row["highest"]
    )
    lines = []
    for (bottom, name), top in zip(
        HEIGHTS, [*(bottom for bottom, _ in HEIGHTS[1:]), 1e9], strict=False
    ):
        songs = [row["name"] for row in rows if step_of(row["middle"], HEIGHTS) == name]
        lines.append(
            [
                name,
                *of_a_kind(audit, songs),
                *(
                    str(
                        sum(
                            told_of(audit.told[song], "voice") == voice
                            for song in songs
                        )
                    )
                    for voice in ("woman", "man")
                ),
                str(
                    sum(
                        row["lowest"] < top and row["highest"] >= bottom for row in rows
                    )
                ),
            ]
        )
    return (
        table(
            [
                "The middle of the front voice",
                "Songs",
                "Voice, min",
                "Of the examples",
                "Women",
                "Men",
                "Songs that reach it, from their 5th to their 95th hundredth",
            ],
            lines,
        )
        + "\n\nThe lowest:"
        f" {', '.join(f'{row['name']} {row['lowest']} Hz' for row in low[:4])}. The"
        " highest:"
        f" {', '.join(f'{row['name']} {row['highest']} Hz' for row in high[:4])}."
        f" {len(rows)} songs with ten seconds of held notes or more."
    )


def use_told(audit: Audit) -> str:
    drawn, singers = audit.shares["song"], defaultdict(float)
    for song, share in drawn.items():
        singers[audit.told[song]["singer"]] += share
    most = sorted(drawn, key=lambda song: -drawn[song])
    people = sorted(singers, key=lambda name: -singers[name])
    grown = np.cumsum([drawn[song] for song in most])
    half = min(int((grown < 0.5).sum()) + 1, len(most))  # noqa: PLR2004
    return (
        f"{half} of {len(most)} songs make half of the examples. Most:"
        f" {', '.join(f'{song} {percent(drawn[song])}' for song in most[:10])}. Least:"
        f" {', '.join(f'{song} {percent(drawn[song])}' for song in most[-10:])}.\nSingers,"  # noqa: E501
        f" {len(people)}:"
        f" {', '.join(f'{name} {percent(singers[name])}' for name in people[:8])}; the"
        f" six first {percent(sum(singers[name] for name in people[:6]))}.\nA lent band"
        f" of the {len(told_about('lent bands'))} plays in"
        f" {percent(audit.shares['guest']['all'])} of the examples, each in"
        f" {percent(audit.shares['guest']['all'] / len(told_about('lent bands')))};"
        f" another song's band in {percent(audit.shares['lent']['all'])}."
    )


def songs_told(audit: Audit) -> str:
    lines = []
    for song in sorted(
        audit.songs,
        key=lambda song: (
            ["A", "A, in part", "B", "C1", "C2", "D"].index(audit.tier(song)),
            song,
        ),
    ):
        told, tier = audit.told[song], audit.tier(song)
        named = (
            audit.named(song)
            if tier == "C1"
            else audit.finds[song] if tier == "C2" else {}
        )
        lines.append(
            [
                song,
                tier,
                told["singer"],
                told.get("style", ""),
                minutes(audit.voice_s(song)),
                minutes(audit.length(song)),
                minutes(audit.spent.get(song, 0)),
                percent(audit.shares["song"][song]),
                "; ".join(
                    f"{what}"
                    f" ({', '.join(sorted(stem.replace('dry_lead', 'lead').replace('double_harmony', 'harmony') for stem in stems))})"  # noqa: E501
                    for what, stems in sorted(named.items())
                ),
            ]
        )
    return table(
        [
            "Song",
            "Tier",
            "Singer",
            "Style",
            "Voice, min",
            "Lasts, min",
            "Spent at most, min",
            "Of the examples",
            "Still open",
        ],
        lines,
    )


def measured_draws(listed_for_the_runs: Path, runs: list[Path]) -> str:
    counted = Counter(
        json.loads(line)["song"]
        for run in runs
        for line in (run / "examples.jsonl").read_text(encoding="utf-8").splitlines()
    )
    listed = [song for song in read(listed_for_the_runs) if song["song"] in counted]
    asked = dict(
        zip(
            (song["song"] for song in listed),
            chances(listed, Recipe().shares),
            strict=False,
        )
    )
    whole = sum(counted.values())
    worst = max(asked, key=lambda song: abs(asked[song] - counted[song] / whole))
    return (
        f"{len(listed)} songs, {whole} examples written down in {len(runs)} runs; the"
        " reckoned share and the counted one differ by at most"
        f" {100 * abs(asked[worst] - counted[worst] / whole):.2f} points ({worst}:"
        f" {percent(asked[worst])} and {percent(counted[worst] / whole)})"
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "What the songs of a list are, how sure we are of them and how often each"
            " kind is drawn, reckoned from the lists, the answers, their logs and the"
            " measured files. Prints tables in markdown."
        )
    )
    parser.add_argument("songs", type=Path)
    parser.add_argument(
        "--runs",
        type=Path,
        nargs="*",
        default=[],
        help="folders of runs whose examples.jsonl checks the reckoned shares",
    )
    args = parser.parse_args(argv)
    audit = Audit(args.songs)
    told, found, missed = measures_against_the_ear(audit)
    parts = {
        "amounts": amounts_told(audit),
        "tiers": tiers_told(audit),
        "leads": leads_told(audit),
        "measures": told,
        "open": open_told(audit),
        "heard": heard_told(audit),
        "expected": expected_clean(audit, found, missed),
        "files": files_told(audit),
        "flat": flat_told(audit),
        "pitch": pitch_told(audit),
        "page": page_told(audit),
        "use": use_told(audit),
        "empty": empty_told(audit),
        **kinds_told(audit),
        "draws": measured_draws(args.songs, args.runs) if args.runs else "",
        "songs": songs_told(audit),
    }
    for name, text in parts.items():
        say(f"## {name}\n\n{text}\n")


if __name__ == "__main__":
    main()
