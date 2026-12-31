from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import shutil
import time
import zipfile
from collections import deque
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch

from musetric_toolkit.stem_sources.fetch import authors
from musetric_toolkit.stem_training.clean_words import without_a_word
from musetric_toolkit.stem_training.examples import (
    LEAST_TAUGHT,
    MOMENT,
    Example,
    Examples,
    Recipe,
    decibels,
    files_of,
    level_of,
    powers_of,
    silence,
)
from musetric_toolkit.stem_training.held import held_moments
from musetric_toolkit.stem_training.kept_back import kept_back
from musetric_toolkit.stem_training.kept_voices import kept_voices
from musetric_toolkit.stem_training.known_noise import known_noise_error
from musetric_toolkit.stem_training.laid import (
    ANY_DB,
    AWAY_S,
    SUNG_DB,
    as_loud,
    drawn_piece,
    edges_of,
    pauses_of,
    piece_of,
    stretches,
    sung_level,
)
from musetric_toolkit.stem_training.manifest import (
    AUTHORS_FILE,
    CATALOG,
    DATA,
    names,
    revision,
    say,
)
from musetric_toolkit.stem_training.moved_places import EVERY_S, MOST_LOUDER_DB
from musetric_toolkit.stem_training.muon import Muon
from musetric_toolkit.stem_training.never_noise import refuse_never
from musetric_toolkit.stem_training.reading import ahead_of, read_ahead, shaken
from musetric_toolkit.stem_training.recorded_noises import pure_noises
from musetric_toolkit.stem_training.recorded_rooms import by_place, recorded_rooms
from musetric_toolkit.stem_training.shapes import SHAPES, built, kind_of
from musetric_toolkit.stem_training.song_unet import (
    BINS,
    HALVINGS,
    LEVEL_FFT,
    LEVEL_HOP,
    RATE,
    STEMS,
    SongNetwork,
)
from musetric_toolkit.stem_training.stem_loss import (
    DEMANDS,
    FLOOR,
    SOUNDING_WEIGHT,
    backward,
    demand_parts,
    freely_ordered,
    hold_back,
    noise_error,
    pulls_of,
    shares_of,
    sounding_error,
    sung_pieces,
    together_error,
    whose_error,
)
from musetric_toolkit.stem_training.verify import (
    credited,
    indexed,
    refresh_reservations,
    studied,
)

if TYPE_CHECKING:
    from collections.abc import Iterator

SONGS = CATALOG / "songs.json"
commit = revision
AUTHORS = AUTHORS_FILE
UNSUNG = CATALOG / "unsung.json"
INTERVALS = CATALOG / "intervals.json"
SOLOS = CATALOG / "laid_solos.json"
MOVED = CATALOG / "moved_copies.json"
GUESTS = CATALOG / "guest_bands.json"
NOISY = CATALOG / "noisy_voices.json"
TUNED = CATALOG / "tuned_voices.json"
PASSAGES = CATALOG / "other_notes.json"
DECODED = DATA / "decoded"
LOG_EVERY = 50
SAVE_SECONDS = 300
ROWS_OF_STEPS = (
    "log.jsonl",
    "examples.jsonl",
    "moved.jsonl",
    "shaken.jsonl",
    "laid.jsonl",
    "seconds.jsonl",
)
FFT_PLANS = 32
TOGETHER = 16
NOISE_ERRORS = {"whole": noise_error, "known": known_noise_error}
BAND = STEMS.index("instrumental")
TRACK_LEAST_S = 3.0
SECOND_UNDER_DB, SECOND_ASKS = (((0.0, 0.8, 1.0), (0.0, 6.0, 12.0)), 2.0)
NOT_WITH_ONLY_AT = (
    "placed",
    "narrow_band",
    "held_windows",
    "strange_bands",
    "heavy_bands",
    "windows",
    "noise",
    "different",
    "effects",
    "moved_bands",
    "softer_voices",
    "second_leads",
    "shaken_bands",
    "shaken_tracks",
    "still_voices",
    "laid_tracks",
)
FOUND = 0.5


NEVER, IN_SHORT_RUNS, SHORT_STEPS = ("never", "in short runs", 10_000)


@dataclass(frozen=True)
class Plan:
    steps: int
    songs: list[str]
    plain: bool
    width: int
    heads: int
    batch: int
    pool: int
    rate: float
    warmup: int
    seed: int
    kept_every: int
    without: list[str] = field(default_factory=list)
    shape: dict = field(default_factory=dict)
    recipe: dict = field(default_factory=dict)
    demands: dict = field(default_factory=dict)
    waveform: float = 0.0
    optimiser: str = "adamw"
    whose: float = 0.0
    begin: str = ""
    together: float = 0.0
    heard_floor: float = FLOOR
    listed: str = ""
    begin_seed: int = 0
    kept_at: list[int] = field(default_factory=list)
    noise: float = 0.0
    means: list[int] = field(default_factory=list)
    noise_most: float = 0.0
    noise_by: str = "whole"
    highs: float = 0.0
    noises: dict[str, str] = field(default_factory=dict)
    windows: dict[str, str] = field(default_factory=dict)
    placed: float = 0.0
    narrow_band: float = 0.0
    held_windows: float = 0.0
    cells: float = 0.0
    strange_bands: float = 0.0
    strange_softer: float = 0.0
    strange_from: int = 0
    heavy_list: str = ""
    heavy_bands: float = 0.0
    heavy_softer: float = 0.0
    heavy_from: int = 0
    different: bool = False
    only_at: dict[str, str] = field(default_factory=dict)
    effects: float = 0.0
    effects_over: dict[str, str] = field(default_factory=dict)
    moved_bands: float = 0.0
    moved_places: dict[str, str] = field(default_factory=dict)
    softer_voices: float = 0.0
    softer_by: float = 0.0
    second_leads: float = 0.0
    second_places: dict[str, str] = field(default_factory=dict)
    second_alone: float = 0.0
    shaken_bands: float = 0.0
    shaken_tracks: float = 0.0
    shaken_alone: float = 0.0
    single_tracks: dict[str, str] = field(default_factory=dict)
    still_voices: float = 0.0
    still_copies: dict[str, str] = field(default_factory=dict)
    laid_tracks: float = 0.0
    laid_moved: float = 0.0
    laid_places: dict[str, str] = field(default_factory=dict)
    clean_words: dict[str, str] = field(default_factory=dict)
    guest_list: dict[str, str] = field(default_factory=dict)
    noise_bank: dict[str, str] = field(default_factory=dict)
    held_authors: str = NEVER


def plan_from(told: dict) -> Plan:
    plan = Plan(**{"held_authors": IN_SHORT_RUNS, **told})
    if plan.held_authors not in (NEVER, IN_SHORT_RUNS):
        raise SystemExit(f"no such rule for held authors: {plan.held_authors}")
    return plan


def pinned_list(path: Path | None) -> dict[str, str]:
    return (
        {
            "file": str(path.resolve()),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
        if path
        else {}
    )


def read_pinned_list(pinned: dict[str, str]) -> list | dict | None:
    if not pinned:
        return None
    if pinned_list(Path(pinned["file"])) != pinned:
        raise SystemExit(f"{pinned['file']} is not the list this run began with")
    return json.loads(Path(pinned["file"]).read_text(encoding="utf-8"))


def windows_of(plan: Plan, songs: list[dict], device: torch.device) -> Examples | None:
    if not plan.windows:
        return None
    if not plan.plain:
        raise SystemExit("the windows of another list are for songs as they are")
    others = {song["song"]: song for song in read_pinned_list(plan.windows)}
    return Examples(
        [
            {
                **others[song["song"]],
                "stems": {
                    name: others[song["song"]]["stems"][name] for name in song["stems"]
                },
            }
            for song in songs
        ],
        DATA,
        Recipe(),
        device,
        decoded=DECODED,
    )


def refuse_single_seconds(plan: Plan, songs: list[dict]) -> None:
    if not any(
        song.get(name)
        for song in songs
        for name in ("dropped", "soft", "measured", "silent", "tops")
    ):
        return
    deaf = (
        "waveform",
        "highs",
        "cells",
        "noise",
        "held_windows",
        "only_at",
        "laid_tracks",
        "second_leads",
        "moved_bands",
        "shaken_bands",
        "shaken_tracks",
        "windows",
    )
    if wrong := [name for name in deaf if getattr(plan, name)]:
        raise SystemExit(
            f"{', '.join(wrong)} knows nothing of single seconds that do "
            f"not count, nor of rests and tops that are changed while an example is drawn"  # noqa: E501
        )


def under_effects(plan: Plan, songs: list[dict]) -> set[str]:
    names = {row["song"] for row in read_pinned_list(plan.effects_over) or []}
    if wrong := [
        song["song"]
        for song in songs
        if song["song"] in names
        and (
            song.get("wet")
            or song.get("rooms")
            or "dry_lead" not in song["stems"]
            or ("fx" in song["stems"])
        )
    ]:
        raise SystemExit(
            f"--effects-over: an effect of their own, or no lead apart, "
            f"in {', '.join(wrong)}"
        )
    return names


def rows_of(  # noqa: PLR0913
    songs: list[dict],
    pinned: dict[str, str],
    option: str,
    stems: tuple[str, ...],
    pin: str,
    needs: str = "tracks",
) -> list[tuple[dict, dict]]:
    rows = {
        row["song"]: row for row in read_pinned_list(pinned) or [] if row.get(needs)
    }
    theirs = [song for song in songs if song["song"] in rows]
    if wrong := [
        song["song"]
        for song in theirs
        if rows[song["song"]][pin]
        not in [song["stems"].get(stem, {}).get("sha256") for stem in stems]
    ]:
        raise SystemExit(
            f"{option}: found in another {pin} than this list has in {', '.join(wrong)}"
        )
    if pinned and (not theirs):
        raise SystemExit(f"{option} names no song of the run")
    return [(song, rows[song["song"]]) for song in theirs]


def places_of(
    songs: list[dict],
    pinned: dict[str, str],
    option: str,
    stems: tuple[str, ...],
    pin: str,
) -> dict[str, list]:
    return {
        song["song"]: row["places"]
        for song, row in rows_of(songs, pinned, option, stems, pin, "places")
    }


def bands_elsewhere(plan: Plan, songs: list[dict]) -> dict[str, list]:
    return places_of(
        songs, plan.moved_places, "--moved-places", ("instrumental",), "band"
    )


def leads_elsewhere(plan: Plan, songs: list[dict]) -> dict[str, list]:
    return places_of(
        songs, plan.second_places, "--second-places", ("dry_lead", "voices"), "lead"
    )


def free_places(rows: list, start: int, example: Example, window: int) -> list[int]:
    near = min(rows, key=lambda row: abs(row[0] * RATE - start), default=None)
    if near is None or abs(near[0] * RATE - start) > EVERY_S * RATE / 2 + 1:
        return []
    places = [start + round(lag * RATE) for lag in near[1]]
    return [
        at
        for at in places
        if 0 <= at <= example.stems.shape[2] - window
        and all((at + window <= first or at >= end for first, end in example.skipped))
    ]


def refuse_only_at(plan: Plan) -> None:
    listed = read_pinned_list(plan.only_at)
    if not plan.plain:
        raise SystemExit("--only-at is for songs as they are")
    if theirs := [name for name in NOT_WITH_ONLY_AT if getattr(plan, name)]:
        raise SystemExit(
            f"--only-at: every example is always the same, so "
            f"{', '.join(theirs)} has no place there"
        )
    if sorted(plan.songs) != sorted(listed) or set(plan.songs) & set(plan.without):
        raise SystemExit("--only-at names the songs of the run itself")
    if wrong := [
        name
        for name, seconds in listed.items()
        if not seconds or len(set(seconds)) < len(seconds)
    ]:
        raise SystemExit(
            f"--only-at: no window or the same one twice in {', '.join(wrong)}"
        )
    count, most = (sum(map(len, listed.values())), max(map(len, listed.values())))
    if count % plan.batch or most > count // plan.batch:
        raise SystemExit(
            f"--only-at: {count} windows, {most} of one song, cannot "
            f"come equally often in steps of {plan.batch} different songs"
        )


def planned(args: argparse.Namespace) -> Plan:  # noqa: C901, PLR0912, PLR0915
    listed = [
        song["song"]
        for song in json.loads((args.list or SONGS).read_text(encoding="utf-8"))
    ]
    wanted = (
        args.songs.split(",")
        if args.songs
        else (
            list(json.loads(args.only_at.read_text(encoding="utf-8")))
            if args.only_at
            else []
        )
    )
    without = args.without.split(",") if args.without else []
    if unknown := ({*wanted, *without} - set(listed)):
        raise SystemExit(
            f"not in {args.list or SONGS.name}: {', '.join(sorted(unknown))}"
        )
    plan = Plan(
        args.steps,
        wanted,
        args.plain,
        args.width,
        args.heads,
        args.batch,
        args.pool,
        args.rate,
        args.warmup,
        args.seed,
        args.kept_every,
        without,
        json.loads(args.shape),
        json.loads(args.recipe),
        json.loads(args.demands),
        args.waveform,
        args.optimiser,
        args.whose,
        str(args.begin.resolve()) if args.begin else "",
        args.together,
        args.heard_floor,
        str(args.list.resolve()) if args.list else "",
        args.begin_seed,
        args.kept_at,
        args.noise,
        args.means,
        args.noise_most,
        args.noise_by,
        args.highs,
        pinned_list(args.noises),
        pinned_list(args.windows),
        args.placed,
        args.narrow_band,
        args.held_windows,
        args.cells,
        args.strange_bands,
        args.strange_softer,
        args.strange_from,
        args.heavy_list if args.heavy_bands else "",
        args.heavy_bands,
        args.heavy_softer,
        args.heavy_from,
        args.different,
        pinned_list(args.only_at),
        args.effects,
        pinned_list(args.effects_over),
        args.moved_bands,
        pinned_list(args.moved_places),
        args.softer_voices,
        args.softer_by,
        args.second_leads,
        pinned_list(args.second_places),
        args.second_alone,
        args.shaken_bands,
        args.shaken_tracks,
        args.shaken_alone,
        pinned_list(args.single_tracks),
        args.still_voices,
        pinned_list(args.still_copies),
        args.laid_tracks,
        args.laid_moved,
        pinned_list(args.laid_places),
        pinned_list(args.clean_words),
        pinned_list(args.guest_list),
        pinned_list(args.noise_bank),
    )
    if plan.recipe.get("pairs") and "pairs_without" not in plan.recipe:
        raise SystemExit(
            "--recipe: pairs need pairs_without beside them, the songs that stay "
            "out of every pair, [] for none"
        )
    if plan.only_at:
        refuse_only_at(plan)
    if (plan.placed or plan.narrow_band) and (not plan.plain):
        raise SystemExit(
            "--placed and --narrow-band are for songs as they "
            "are; changed songs have both in their recipe"
        )
    if plan.strange_bands and (not (plan.plain and plan.recipe.get("guests"))):
        raise SystemExit(
            "--strange-bands is for songs as they are and takes "
            "the bands that the recipe names in guests; changed "
            "songs have guest_bands in their recipe"
        )
    if (plan.strange_softer or plan.strange_from) and (not plan.strange_bands):
        raise SystemExit("--strange-softer and --strange-from go with --strange-bands")
    if plan.heavy_bands and (not (plan.plain and guests_of(plan.heavy_list))):
        raise SystemExit(
            "--heavy-bands is for songs as they are and takes the bands of --heavy-list"
        )
    if (plan.heavy_softer or plan.heavy_from) and (not plan.heavy_bands):
        raise SystemExit("--heavy-softer and --heavy-from go with --heavy-bands")
    if plan.strange_bands + plan.heavy_bands > 1:
        raise SystemExit(
            "--strange-bands and --heavy-bands are shares of the "
            "same songs and come to more than all of them"
        )
    if plan.held_windows and (not plan.plain):
        raise SystemExit(
            "--held-windows is for songs as they are; where a "
            "changed song holds a tone is not looked for"
        )
    if not 0 <= plan.held_windows <= 1 - sum(Recipe(**plan.recipe).near.values()):
        raise SystemExit(
            "--held-windows takes its part of the windows that "
            "lie on nothing in particular, and there are not so "
            "many"
        )
    if (plan.effects or plan.effects_over) and (
        not (plan.plain and plan.effects and plan.effects_over)
    ):
        raise SystemExit(
            "--effects and --effects-over go together and with "
            "--plain; changed songs have effect in their recipe"
        )
    if not 0 <= plan.effects <= 1:
        raise SystemExit("--effects is a chance from 0 to 1")
    if (plan.moved_bands or plan.moved_places) and (
        not (plan.plain and plan.moved_bands and plan.moved_places)
    ):
        raise SystemExit(
            "--moved-bands and --moved-places go together and "
            "with --plain; the places are those of songs as they "
            "are"
        )
    if not 0 <= plan.moved_bands <= 1:
        raise SystemExit("--moved-bands is a chance from 0 to 1")
    if (plan.softer_voices or plan.softer_by) and (
        not (plan.plain and plan.softer_voices and plan.softer_by)
    ):
        raise SystemExit(
            "--softer-voices and --softer-by go together and with "
            "--plain; changed songs have voices_db in their recipe"
        )
    if not 0 <= plan.softer_voices <= 1 or plan.softer_by < 0:
        raise SystemExit(
            "--softer-voices is a chance from 0 to 1, and --softer-by so many dB"
        )
    if (plan.second_leads or plan.second_places) and (
        not (plan.plain and plan.second_leads and plan.second_places)
    ):
        raise SystemExit(
            "--second-leads and --second-places go together and "
            "with --plain; the places are those of songs as they "
            "are"
        )
    if not 0 <= plan.second_leads <= 1:
        raise SystemExit("--second-leads is a chance from 0 to 1")
    if not 0 <= plan.second_alone <= 1 or (
        plan.second_alone and (not plan.second_leads)
    ):
        raise SystemExit(
            "--second-alone is a chance from 0 to 1 and goes with --second-leads"
        )
    if (plan.shaken_bands or plan.shaken_tracks or plan.still_voices) and (
        not plan.plain
    ):
        raise SystemExit(
            "--shaken-bands, --shaken-tracks and --still-voices "
            "are for songs as they are"
        )
    if not all(
        0 <= share <= 1
        for share in (
            plan.shaken_bands,
            plan.shaken_tracks,
            plan.shaken_alone,
            plan.still_voices,
        )
    ):
        raise SystemExit(
            "--shaken-bands, --shaken-tracks, --shaken-alone and "
            "--still-voices are chances from 0 to 1"
        )
    if (plan.shaken_alone and (not (plan.shaken_bands or plan.shaken_tracks))) or bool(
        plan.shaken_tracks or plan.laid_tracks
    ) != bool(plan.single_tracks):
        raise SystemExit(
            "--shaken-alone goes with --shaken-bands or "
            "--shaken-tracks, and --shaken-tracks or "
            "--laid-tracks with --single-tracks"
        )
    if not all(0 <= share <= 1 for share in (plan.laid_tracks, plan.laid_moved)) or (
        (plan.laid_moved or plan.laid_places) and (not plan.laid_tracks)
    ):
        raise SystemExit(
            "--laid-tracks and --laid-moved are chances from 0 to "
            "1, and --laid-moved and --laid-places go with "
            "--laid-tracks"
        )
    if plan.laid_tracks and (not plan.plain or plan.noise or plan.moved_bands):
        raise SystemExit(
            "--laid-tracks is for songs as they are, without a "
            "noise that is asked for and without moved bands"
        )
    if plan.clean_words and (not (plan.plain and plan.listed)):
        raise SystemExit(
            "--clean-words is for songs as they are and goes with "
            "--list, the list that clean_songs.py made with it"
        )
    if theirs := [
        option
        for option, given in (
            ("--noises", plan.noises),
            ("--still-copies", plan.still_copies),
            ("--heavy-bands", plan.heavy_list),
        )
        if given and plan.clean_words
    ]:
        raise SystemExit(
            f"--clean-words: {', '.join(theirs)} brings files that "
            f"nobody has called clean, or noise that was cut out of a stem"
        )
    if plan.noise_bank and (
        not (plan.clean_words and plan.noise and plan.recipe.get("noise"))
    ):
        raise SystemExit(
            "--noise-bank: noise is laid over clean songs alone, "
            "so it goes with --clean-words, with --noise and with "
            "noise in the recipe"
        )
    if bool(plan.still_voices) != bool(plan.still_copies):
        raise SystemExit("--still-voices and --still-copies go together")
    if plan.different and (not plan.plain):
        raise SystemExit(
            "--different: only songs as they are have an order "
            "that can be mixed, so it goes with --plain"
        )
    if plan.different and plan.batch > plan.pool:
        raise SystemExit(
            f"--different: {plan.batch} windows cannot come from "
            f"different songs of a pool of {plan.pool}"
        )
    (built(fields_of(plan)), replace(Recipe(), **plan.recipe))
    if unknown := (set(plan.demands) - set(DEMANDS)):
        raise SystemExit(f"no such demand: {', '.join(sorted(unknown))}")
    return plan


def read_plan(args: argparse.Namespace) -> Plan:
    path = args.run / "plan.json"
    if path.exists():
        return plan_from(json.loads(path.read_text(encoding="utf-8")))
    plan = planned(args)
    args.run.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(asdict(plan), indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    return plan


class People:

    def __init__(self, plan: Plan) -> None:
        self.entries = studied(authors.load(AUTHORS))
        self.originals = indexed(authors.load(SONGS))
        self.shut = (
            ("forbids",)
            if plan.held_authors == IN_SHORT_RUNS and plan.steps <= SHORT_STEPS
            else authors.SHUT
        )

    def against(self, names: list[str]) -> list[str]:
        if unknown := [
            name for name in names if authors.plain(name) not in self.entries
        ]:
            raise SystemExit(f"no entry in {AUTHORS.name}: {', '.join(unknown)}")
        told = {name: self.entries[authors.plain(name)]["state"] for name in names}
        return [
            f"{name} ({state})" for name, state in told.items() if state in self.shut
        ]

    def against_part(self, name: str, row: dict, part: str) -> list[str]:
        heard = credited(row, self.originals.get(name)).get("heard")
        if not heard:
            raise SystemExit(
                f"{name}: neither {SONGS.name} nor its own row names who is heard"
            )
        assigned = names(heard, part, name)
        required = (
            "instrumental" in row.get("stems", {})
            if part == "band"
            else bool(set(row.get("stems", {})) - {"instrumental"})
        )
        if required and (not assigned):
            raise ValueError(f"{name}: no contributors for {part}")
        return self.against(assigned)


def told(against: dict[str, list[str]]) -> str:
    return "; ".join(
        (f"{name}: {', '.join(who)}" for name, who in sorted(against.items()) if who)
    )


def refuse(against: dict[str, list[str]]) -> None:
    if any(against.values()):
        raise SystemExit(f"not to be learned from by {AUTHORS.name}: {told(against)}")


def refuse_kept_back(*learned) -> None:
    refresh_reservations()
    if theirs := kept_back(learned):
        raise SystemExit(f"kept back for the second guard: {', '.join(theirs)}")
    if theirs := kept_voices(learned):
        raise SystemExit(f"for testing only by outlook.json: {', '.join(theirs)}")


def songs_of(plan: Plan) -> list[dict]:
    people = People(plan)
    if "held" not in people.shut:
        say("this plan is of the rule that let short runs learn from held authors")
    listed = (
        indexed(authors.load(Path(plan.listed))) if plan.listed else people.originals
    )
    kept = [
        song
        for song in listed.values()
        if song["song"] not in plan.without
        and (not plan.songs or song["song"] in plan.songs)
    ]
    originals = (
        [people.originals.get(row["song"], {}) for row in kept] if plan.listed else []
    )
    refuse_kept_back(kept, originals)
    refuse(
        {
            song["song"]: people.against_part(song["song"], song, "voices")
            for song in kept
        }
    )
    bands = {
        song["song"]: people.against_part(song["song"], song, "band") for song in kept
    }
    if any(bands.values()):
        say(f"learned from without the band: {told(bands)}", flush=True)
    return [
        (
            {
                **song,
                "stems": {
                    name: pinned
                    for name, pinned in song["stems"].items()
                    if name != "instrumental"
                },
            }
            if bands[song["song"]]
            else song
        )
        for song in kept
    ]


def refuse_lent(plan: Plan, solos: list[dict], guests: list[dict], *others) -> None:
    people = People(plan)
    refuse_kept_back(solos, guests, *others)
    refuse(
        {
            **{solo["name"]: people.against([solo["player"]]) for solo in solos},
            **{
                band["name"]: people.against_part(band["name"], band, "band")
                for band in guests
            },
        }
    )


def noise_rows(plan: Plan) -> list[dict]:
    bank, people = (read_pinned_list(plan.noise_bank), People(plan))
    rows = [
        *bank["pieces"],
        *(bank["single"] if plan.recipe.get("noise_events") else []),
    ]
    refuse_never(rows)
    refuse_kept_back(rows)
    refuse(
        {
            f"{row['song']} {row['track']}": people.against([row["singer"]])
            for row in rows
            if row["singer"]
        }
    )
    return rows


def rooms_of(plan: Plan, recipe: Recipe) -> list[dict]:
    effects = plan.effects if plan.plain else recipe.effect
    washed = 0 if plan.plain else recipe.washed
    return recorded_rooms("learning") if (effects and recipe.reverbs) or washed else []


def refuse_recorded(plan: Plan, rows: list[dict]) -> None:
    people = People(plan)
    refuse({row["place"]: people.against(row["author"].split("; ")) for row in rows})


def guests_of(named: str, pinned: dict[str, str] | None = None) -> list[dict]:
    lists = (
        (
            read_pinned_list(pinned)
            if pinned
            else json.loads(GUESTS.read_text(encoding="utf-8"))
        )
        if named
        else {}
    )
    return [band for name in filter(None, named.split(",")) for band in lists[name]]


def refuse_unclean(
    plan: Plan, songs: list[dict], guests: list[dict], tracks: dict[str, list[dict]]
) -> None:
    words = read_pinned_list(plan.clean_words)
    files = [
        (f"{song['song']} {name}", pinned)
        for song in songs
        for name, pinned in files_of(song).items()
    ]
    files += [(guest["name"], guest) for guest in guests] + [
        (f"{song} {row.get('track', row['file'])}", row)
        for song, rows in tracks.items()
        for row in rows
    ]
    if wrong := without_a_word(files, words):
        raise SystemExit(
            f"--clean-words: {len(wrong)} of {len(files)} files are not called clean: {', '.join(wrong)}"  # noqa: E501
        )
    say(f"clean by its word: every one of {len(files)} files", flush=True)


def only_of(
    songs: list[dict], tuned: dict | None, moved: dict | None, passages: dict | None
) -> tuple[dict | None, dict | None, dict | None, list[str]]:
    pins, left = (
        {
            (song["song"], stem): pinned["sha256"]
            for song in songs
            for stem, pinned in song["stems"].items()
        },
        set(),
    )
    names = {song["song"] for song in songs}

    def fits(name: str, stem: str, pin: str) -> bool:
        if name in names and pins.get((name, stem)) != pin:
            left.add(f"{name} {stem}")
        return pins.get((name, stem)) == pin

    def by_stem(listed: dict[str, dict]) -> dict[str, dict]:
        return {
            name: {
                stem: told
                for stem, told in stems.items()
                if fits(name, stem, told["of"])
            }
            for name, stems in listed.items()
        }

    if moved:
        moved = {
            **moved,
            "voices": by_stem(moved["voices"]),
            "bands": {
                name: told
                for name, told in moved["bands"].items()
                if fits(name, "instrumental", told["of"])
            },
        }
    if passages:
        fitting = {
            name: {stem for stem, pin in told["of"].items() if fits(name, stem, pin)}
            for name, told in passages.items()
        }
        passages = {
            name: {
                part: {
                    stem: held
                    for stem, held in told[part].items()
                    if stem in fitting[name]
                }
                for part in ("of", "passages")
            }
            for name, told in passages.items()
            if "dry_lead" in fitting[name]
        }
    return (tuned and by_stem(tuned), moved, passages, sorted(left))


def fields_of(plan: Plan) -> dict:
    own = (
        {
            "width": plan.width,
            "heads": plan.heads,
            "whose": plan.whose > 0,
            "together": TOGETHER if plan.together > 0 else 0,
            "noise": plan.noise > 0,
        }
        if plan.shape.get("kind", "unet") == "unet"
        else {}
    )
    return {**own, **plan.shape}


def new_model(plan: Plan, device: torch.device) -> SongNetwork:
    torch.manual_seed(plan.begin_seed or plan.seed)
    model = built(fields_of(plan)).to(device)
    if plan.begin:
        took = begun_from(model, Path(plan.begin), device)
        say(f"began from {plan.begin}, new: {', '.join(took) or 'nothing'}", flush=True)
    return model


def begun_from(model: SongNetwork, path: Path, device: torch.device) -> list[str]:
    weights = torch.load(path, map_location=device, weights_only=True)["weights"]
    missing, unknown = model.load_state_dict(weights, strict=False)
    if unknown:
        raise SystemExit(
            f"{path} has what this shape has not: {', '.join(unknown[:4])}"
        )
    return sorted({name.split(".")[0] for name in missing})


def optimiser(model: SongNetwork, name: str, rate: float) -> torch.optim.Optimizer:
    matrices = [
        p for p in model.parameters() if p.ndim > 1 and p.shape != (1, p.shape[1], 1, 1)
    ]
    chosen = {id(p) for p in matrices}
    others = [p for p in model.parameters() if id(p) not in chosen]
    if name == "muon":
        return Muon(matrices, others, rate)
    groups = [
        {"params": matrices, "weight_decay": 0.01},
        {"params": others, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=rate, betas=(0.9, 0.99), fused=True)


def rate_at(step: int, plan: Plan) -> float:
    fall = 0.5 * (1 + math.cos(math.pi * min(1.0, step / plan.steps)))
    return plan.rate * min(1.0, (step + 1) / plan.warmup) * (0.05 + 0.95 * fall)


def share_of(step: int, length: int, reach: int = 10) -> float:
    return max(1 / length, 1 / (step / reach + 1))


def rounds(
    singers: list[set[str]], apart: int, draw: np.random.Generator
) -> Iterator[int]:
    before = deque(maxlen=apart - 1)
    while True:
        left = draw.permutation(len(singers)).tolist()
        while left:
            near = set().union(*(singers[index] for index in before))
            chosen = next(
                (index for index in left if not singers[index] & near), left[0]
            )
            left.remove(chosen)
            before.append(chosen)
            yield chosen


class Pool:

    def __init__(self, examples: Examples, model: SongNetwork, plan: Plan) -> None:
        self.examples, self.model, self.plan = (examples, model, plan)
        self.windows = windows_of(plan, examples.songs, examples.device) or (
            examples
            if plan.placed
            or plan.strange_softer
            or plan.heavy_softer
            or plan.softer_voices
            or plan.still_voices
            else None
        )
        self.slots, self.held, self.under_effects = (
            [None] * plan.pool,
            {},
            under_effects(plan, examples.songs),
        )
        self.elsewhere, self.moved = (bands_elsewhere(plan, examples.songs), [])
        self.leads, self.seconds = (leads_elsewhere(plan, examples.songs), [])
        self.shaken, self.laid, self.laid_at, self.taught = ([], [], {}, None)
        for row in read_pinned_list(plan.laid_places) or []:
            self.laid_at.setdefault(row["song"], []).append(row)
        refuse_single_seconds(plan, examples.songs)
        if any(
            song.get("dropped") or song.get("soft") or song.get("measured")
            for song in examples.songs
        ) and (poor := examples.without_a_window(model.config.window)):
            raise SystemExit(
                f"no window with {LEAST_TAUGHT / RATE:g} s that count in {', '.join(poor)}"  # noqa: E501
            )
        self.order, self.others = (
            [],
            (
                rounds(
                    [set(song["heard"]["voices"]) for song in examples.songs],
                    plan.pool,
                    np.random.default_rng([plan.seed, 4]),
                )
                if plan.different
                else None
            ),
        )

    def song_at(self, step: int) -> int:
        if not self.plan.different:
            return step % len(self.examples.songs)
        while len(self.order) <= step:
            self.order.append(next(self.others))
        return self.order[step]

    @torch.no_grad()
    def fill(self, step: int) -> dict:
        plan = self.plan
        draw = np.random.default_rng([plan.seed, 0, step])
        if plan.plain:
            strange, heavy = (
                plan.strange_bands if step >= plan.strange_from else 0.0,
                plan.heavy_bands if step >= plan.heavy_from else 0.0,
            )
            example = self.examples.plain(
                self.song_at(step),
                np.random.default_rng([plan.seed, 2, step]),
                plan.placed,
                plan.narrow_band,
                np.random.default_rng([plan.seed, 3, step]),
                strange,
                plan.strange_softer,
                heavy,
                plan.heavy_softer,
                np.random.default_rng([plan.seed, 6, step]),
                (
                    plan.effects
                    if self.examples.songs[self.song_at(step)]["song"]
                    in self.under_effects
                    else 0.0
                ),
                np.random.default_rng([plan.seed, 8, step]),
                plan.softer_voices,
                plan.softer_by,
                np.random.default_rng([plan.seed, 11, step]),
                plan.still_voices,
                np.random.default_rng([plan.seed, 13, step]),
            )
        else:
            example = self.examples.draw(draw)
        level = example.loud = level_of(example)
        levels = self.model.song_levels(example.stems.sum(0) / level)
        example.stems = (example.stems / level).half()
        if self.windows:
            other = self.windows.plain(self.song_at(step))
            example.powers = powers_of((other.stems / level_of(other)).half(), STEMS)
        if plan.held_windows:
            example.held, example.held_share = (
                self.held_by_a_voice(self.song_at(step)),
                plan.held_windows,
            )
        if example.noise is not None:
            example.noise = (example.noise / level).half()
        self.slots[step % plan.pool] = (example, levels)
        return {"step": step, "song": example.song, **example.notes}

    def held_by_a_voice(self, index: int) -> tuple[list[int], list[int]]:
        if index not in self.held:
            examples = self.windows or self.examples
            self.held[index] = held_moments(
                [
                    examples.stem(index, name)
                    for name in examples.songs[index]["stems"]
                    if name not in ("instrumental", "fx")
                ],
                MOMENT,
            )
        return self.held[index]

    def resume(self, step: int) -> None:
        for earlier in range(step - self.plan.pool + 1, step):
            self.fill(earlier if earlier >= 0 else earlier + self.plan.pool)

    def batch(self, step: int) -> tuple[torch.Tensor, ...]:
        draw = np.random.default_rng([self.plan.seed, 1, step])
        window = self.model.config.window
        drawn = (
            draw.choice(len(self.slots), size=self.plan.batch, replace=False)
            if self.plan.different
            else draw.integers(len(self.slots), size=self.plan.batch)
        )
        chosen = [self.slots[int(i)] for i in drawn]
        starts = [
            self.examples.window_start(example, window, draw) for example, _ in chosen
        ]
        self.taught = self.taught_of([example for example, _ in chosen], starts, window)
        if self.plan.laid_tracks:
            self.laid, starts = self.draw_tracks(
                step, [example for example, _ in chosen], starts
            )
        stems = torch.stack(
            [
                e.stems[:, :, s : s + window].float()
                for (e, _), s in zip(chosen, starts, strict=False)
            ]
        )
        levels = torch.stack([levels for _, levels in chosen])
        weights = torch.stack([example.weights for example, _ in chosen])
        free = torch.tensor(
            [example.free for example, _ in chosen], device=stems.device
        )
        noise = (
            torch.stack(
                [
                    e.noise[:, s : s + window].float()
                    for (e, _), s in zip(chosen, starts, strict=False)
                ]
            )
            if self.plan.noise
            else None
        )
        if self.plan.moved_bands:
            self.moved = self.move_bands(
                step, [example for example, _ in chosen], starts, stems, levels, noise
            )
        if self.plan.shaken_bands or self.plan.shaken_tracks:
            self.shaken = self.shake_bands(
                step, [example for example, _ in chosen], starts, stems, levels, noise
            )
        if self.plan.second_leads:
            self.seconds = self.lay_leads(
                step,
                [example for example, _ in chosen],
                starts,
                stems,
                levels,
                weights,
                noise,
            )
        if self.plan.laid_tracks:
            self.lay_tracks([example for example, _ in chosen], starts, stems, levels)
        noise = (
            (
                noise,
                torch.tensor(
                    [float(example.asks_noise) for example, _ in chosen],
                    device=stems.device,
                ),
            )
            if self.plan.noise
            else None
        )
        return (
            stems,
            levels,
            torch.tensor(starts, device=stems.device, dtype=torch.float32),
            weights,
            free,
            noise,
        )

    def taught_of(
        self, chosen: list[Example], starts: list[int], window: int
    ) -> torch.Tensor | None:
        if not any(example.dropped for example in chosen):
            return None
        taught = torch.ones(
            len(chosen), window, dtype=torch.bool, device=self.examples.device
        )
        for row, example, start in zip(taught, chosen, starts, strict=False):
            silence(
                [row],
                [
                    (max(0, first - start), max(0, end - start))
                    for first, end in example.dropped
                ],
            )
        return taught

    def hear_anew(
        self, levels: torch.Tensor, example: Example, start: int, change: torch.Tensor
    ) -> None:
        song, window = (example.stems.sum(0, dtype=torch.float32), change.shape[-1])
        song[:, start : start + window] += change
        under = slice(
            max(0, math.ceil((start - LEVEL_FFT / 2) / LEVEL_HOP)),
            (start + window + LEVEL_FFT // 2) // LEVEL_HOP + 1,
        )
        levels[..., under] = self.model.song_levels(song)[..., under]

    def draw_tracks(
        self, step: int, chosen: list[Example], starts: list[int]
    ) -> tuple[list[dict], list[int]]:
        window, told, starts = (self.model.config.window, [], list(starts))
        dice = np.random.default_rng([self.plan.seed, 9, step]).random((len(chosen), 4))
        for index, (example, start) in enumerate(zip(chosen, starts, strict=False)):
            draw = np.random.default_rng([self.plan.seed, 12, step, index])
            wanted, found, which = draw.random(3)
            told.append(
                {
                    "song": example.song,
                    "start_s": round(start / RATE, 2),
                    **(
                        {"band": example.notes["band"]}
                        if "band" in example.notes
                        else {}
                    ),
                }
            )
            tracks = [
                row
                for row, _ in self.examples.tracks.get(example.song, [])
                if row.get("sounds")
            ]
            second = dice[index, 0] < self.plan.second_leads and free_places(
                self.leads.get(example.song, []), start, example, window
            )
            if wanted >= self.plan.laid_tracks or not tracks or second:
                continue
            if example.sung is None:
                example.sung = sung_level(example.stems[:BAND].float().sum(0))
            if not (example.sung > 0 and math.isfinite(example.sung)):
                continue
            if found < FOUND and example.song in self.laid_at:
                row = self.laid_at[example.song][
                    int(which * len(self.laid_at[example.song]))
                ]
                starts[index] = round(row["start_s"] * RATE)
                told[-1] |= {
                    "found": True,
                    **{name: value for name, value in row.items() if name != "comes_s"},
                }
                continue
            told[-1] |= self.blind_piece(example, start, window, tracks, draw)
        return (told, starts)

    def blind_piece(
        self,
        example: Example,
        start: int,
        window: int,
        tracks: list[dict],
        draw: np.random.Generator,
    ) -> dict:
        away, length = (round(AWAY_S * RATE), window / RATE)
        before, after = (
            min(away, start),
            min(away, example.stems.shape[2] - start - window),
        )
        voices = example.stems[:BAND, :, start - before : start + window + after]
        any_voice = [
            (begin - before / RATE, end - before / RATE)
            for begin, end in stretches(voices, example.sung, ANY_DB)
        ]
        sung = stretches(voices[..., before : before + window], example.sung, SUNG_DB)
        return drawn_piece(
            draw,
            tracks,
            edges_of(sung, length),
            pauses_of(any_voice, before / RATE, length, after / RATE),
            length,
            self.plan.laid_moved,
        )

    def lay_tracks(
        self,
        chosen: list[Example],
        starts: list[int],
        stems: torch.Tensor,
        levels: torch.Tensor,
    ) -> None:
        window = stems.shape[-1]
        for index, (example, start, row) in enumerate(
            zip(chosen, starts, self.laid, strict=False)
        ):
            if "kind" not in row:
                continue
            wave = next(
                (
                    wave
                    for track, wave in self.examples.tracks[example.song]
                    if track["name"] == row["track"]
                )
            )
            piece = self.examples.as_in_band(
                example, piece_of(wave, row, window, stems.device)
            )
            gain = as_loud(piece, example.sung, row["over_db"])
            row["gain_db"] = round(20 * math.log10(gain), 1) if gain else None
            stems[index, BAND] += gain * piece
            self.hear_anew(
                levels[index],
                example,
                start,
                stems[index].sum(0)
                - example.stems[:, :, start : start + window].sum(
                    0, dtype=torch.float32
                ),
            )

    def lay_leads(  # noqa: PLR0913
        self,
        step: int,
        chosen: list[Example],
        starts: list[int],
        stems: torch.Tensor,
        levels: torch.Tensor,
        weights: torch.Tensor,
        noise: torch.Tensor | None,
    ) -> list[dict]:
        draw, window, told = (
            np.random.default_rng([self.plan.seed, 9, step]),
            stems.shape[-1],
            [],
        )
        for index, (example, start) in enumerate(zip(chosen, starts, strict=False)):
            wanted, which, under, alone = draw.random(4)
            told.append({"song": example.song, "start_s": round(start / RATE, 2)})
            places = free_places(
                self.leads.get(example.song, []), start, example, window
            )
            if (
                wanted >= self.plan.second_leads
                or not places
                or (self.moved and "lag_s" in self.moved[index])
                or (self.laid and "kind" in self.laid[index])
            ):
                continue
            at = places[int(which * len(places))]
            here, there = (
                stems[index, :2].sum(0),
                example.stems[:2, :, at : at + window].float().sum(0),
            )
            loud, theirs = (sung_level(here), sung_level(there))
            if not (loud > 0 and theirs > 0):
                continue
            gain = min(loud / theirs, decibels(MOST_LOUDER_DB)) * decibels(
                -float(np.interp(under, *SECOND_UNDER_DB))
            )
            alone = alone < self.plan.second_alone
            moved = (
                stems[index].sum(0)
                - example.stems[:, :, start : start + window].sum(
                    0, dtype=torch.float32
                )
                if self.shaken and "cents" in self.shaken[index]
                else 0
            )
            self.hear_anew(
                levels[index],
                example,
                start,
                gain * there - alone * stems[index, BAND] + moved,
            )
            stems[index, 0] += gain * there
            if alone:
                stems[index, BAND] = 0
                if noise is not None:
                    noise[index] = 0
            weights[index] = torch.tensor(
                [SECOND_ASKS * (name == "instrumental") for name in DEMANDS],
                device=weights.device,
            )
            told[-1] |= {
                "lag_s": round((at - start) / RATE, 2),
                "gain_db": round(20 * math.log10(gain), 1),
                "under_db": round(20 * math.log10(loud / (gain * theirs)), 1),
                **({"alone": True} if alone else {}),
            }
        return told

    def shake_bands(  # noqa: PLR0913
        self,
        step: int,
        chosen: list[Example],
        starts: list[int],
        stems: torch.Tensor,
        levels: torch.Tensor,
        noise: torch.Tensor | None,
    ) -> list[dict]:
        window, told = (stems.shape[-1], [])
        for index, (example, start) in enumerate(zip(chosen, starts, strict=False)):
            draw = np.random.default_rng([self.plan.seed, 10, step, index])
            wanted, one, which, alone = draw.random(4)
            if self.laid and "kind" in self.laid[index]:
                wanted = one = 1.0
            told.append(
                {
                    "song": example.song,
                    "start_s": round(start / RATE, 2),
                    **(
                        {"band": example.notes["band"]}
                        if "band" in example.notes
                        else {}
                    ),
                }
            )
            own = (
                noise is None
                and "band" not in example.notes
                and (not (self.moved and "lag_s" in self.moved[index]))
            )
            tracks = (
                self.examples.tracks_near(example, start, window, TRACK_LEAST_S)
                if one < self.plan.shaken_tracks and own
                else []
            )
            if not tracks and wanted >= self.plan.shaken_bands:
                continue
            moves = stems[index, BAND]
            if tracks:
                row, wave = tracks[int(which * len(tracks))]
                moves = self.examples.track_in(example, wave, start, window)
                told[-1]["track"] = row["name"]
            read, cents = shaken(moves, draw)
            stems[index, BAND] += read - moves
            if noise is not None:
                noise[index] = read_ahead(noise[index], ahead_of(cents))
            if alone < self.plan.shaken_alone:
                stems[index, :BAND] = 0
                told[-1]["alone"] = True
            self.hear_anew(
                levels[index],
                example,
                start,
                stems[index].sum(0)
                - example.stems[:, :, start : start + window].sum(
                    0, dtype=torch.float32
                ),
            )
            told[-1] |= {
                "cents": round(float(np.sqrt(np.square(cents).mean())), 1),
                "most_cents": round(float(np.abs(cents).max()), 1),
            }
        return told

    def move_bands(  # noqa: PLR0913
        self,
        step: int,
        chosen: list[Example],
        starts: list[int],
        stems: torch.Tensor,
        levels: torch.Tensor,
        noise: torch.Tensor | None,
    ) -> list[dict]:
        draw, window, told = (
            np.random.default_rng([self.plan.seed, 7, step]),
            stems.shape[-1],
            [],
        )
        for index, (example, start) in enumerate(zip(chosen, starts, strict=False)):
            wanted, which = draw.random(2)
            told.append({"song": example.song, "start_s": round(start / RATE, 2)})
            if "band" in example.notes:
                told[-1]["band"] = example.notes["band"]
                continue
            places = free_places(
                self.elsewhere.get(example.song, []), start, example, window
            )
            if wanted >= self.plan.moved_bands or not places:
                continue
            at = places[int(which * len(places))]
            band, there = (
                stems[index, BAND],
                example.stems[BAND, :, at : at + window].float(),
            )
            gain = float(
                band.square().sum().sqrt()
                / there.square().sum().sqrt().clamp(min=1e-09)
            )
            if not 0 < gain <= decibels(MOST_LOUDER_DB):
                continue
            self.hear_anew(levels[index], example, start, gain * there - band)
            stems[index, BAND] = gain * there
            if noise is not None:
                noise[index] = gain * example.noise[:, at : at + window].float()
            told[-1] |= {
                "lag_s": round((at - start) / RATE, 2),
                "gain_db": round(20 * math.log10(gain), 1),
            }
        return told


class SameWindows:
    taught = None

    def __init__(self, examples: Examples, model: SongNetwork, plan: Plan) -> None:
        self.plan, self.window, listed = (
            plan,
            model.config.window,
            read_pinned_list(plan.only_at),
        )
        self.rows, self.of_song, cut = ([], [], [])
        for index, song in enumerate(examples.songs):
            with torch.no_grad():
                example = examples.plain(index)
                level = level_of(example)
                levels = model.song_levels(example.stems.sum(0) / level)
            starts = [round(second * RATE) for second in listed[song["song"]]]
            if wrong := [
                start / RATE
                for start in starts
                if start < 0
                or start + self.window > example.stems.shape[2]
                or any(
                    (
                        start < end and start + self.window > first
                        for first, end in example.skipped
                    )
                )
            ]:
                raise SystemExit(
                    f"{song['song']}: the windows at {wrong} s leave the "
                    f"song or touch a place that is passed over"
                )
            self.of_song.append(range(len(self.rows), len(self.rows) + len(starts)))
            self.rows += [(song["song"], start) for start in starts]
            cut += [
                (
                    example.stems[:, :, start : start + self.window].clone(),
                    level,
                    levels,
                    example.weights,
                    example.free,
                )
                for start in starts
            ]
        self.stems, self.loudness, self.levels, self.weights = (
            torch.stack(parts) for parts in list(zip(*cut, strict=False))[:4]
        )
        self.free = torch.tensor([row[4] for row in cut], device=self.stems.device)
        self.starts = torch.tensor(
            [start for _, start in self.rows],
            device=self.stems.device,
            dtype=torch.float32,
        )
        self.a_round = len(self.rows) // plan.batch

    def at(self, step: int) -> list[int]:
        turn, place = divmod(step, self.a_round)
        draw = np.random.default_rng([self.plan.seed, 5, turn])
        dealt = [
            self.of_song[song][int(one)]
            for song in draw.permutation(len(self.of_song))
            for one in draw.permutation(len(self.of_song[song]))
        ]
        return dealt[int(draw.permutation(self.a_round)[place]) :: self.a_round]

    def resume(self, step: int) -> None:
        return None

    def fill(self, step: int) -> dict:
        return {"step": step, "windows": [self.rows[one] for one in self.at(step)]}

    def batch(self, step: int) -> tuple[torch.Tensor, ...]:
        chosen = self.at(step)
        stems = (
            (self.stems[chosen] / self.loudness[chosen, None, None, None])
            .half()
            .float()
        )
        return (
            stems,
            self.levels[chosen],
            self.starts[chosen],
            self.weights[chosen],
            self.free[chosen],
            None,
        )

    def told(self) -> dict:
        return {
            "rows": self.rows,
            "stems": self.stems,
            "mixture": self.stems.sum(1),
            "loudness": self.loudness,
            "levels": self.levels,
            "starts": self.starts,
        }


def drafted(path: Path, state: dict) -> Path:
    draft = path.with_suffix(".draft")
    with draft.open("wb") as file:
        torch.save(state, file)
        file.flush()
        os.fsync(file.fileno())
    return draft


def save(path: Path, state: dict) -> None:
    os.replace(drafted(path, state), path)


def cut_rows(path: Path, step: int) -> None:
    if not path.exists():
        return
    written, kept = (path.read_bytes(), [])
    for line in written.split(b"\n"):
        try:
            if json.loads(line)["step"] < step:
                kept.append(line + b"\n")
        except ValueError:
            continue
    if (left := b"".join(kept)) != written:
        os.replace(path, path.with_suffix(f".before-{step}"))
        with path.open("wb") as file:
            file.write(left)
            file.flush()
            os.fsync(file.fileno())


class Run:

    def __init__(
        self,
        folder: Path,
        plan: Plan,
        device: torch.device,
        spared: int = HALVINGS + 1,
        at_once: int | None = None,
    ) -> None:
        self.at_once = at_once or plan.batch
        if self.at_once < plan.batch and (plan.noise or plan.recipe.get("pairs")):
            raise SystemExit(
                "a step in parts knows neither the question about the "
                "noise, whose pull is held back over the whole batch, "
                "nor pairs of voices in either order"
            )
        self.folder, self.plan, self.device = (folder, plan, device)
        self.model = new_model(plan, device)
        self.optimiser = optimiser(self.model, plan.optimiser, plan.rate)
        self.average, *others = (
            {
                name: value.detach().clone()
                for name, value in self.model.state_dict().items()
            }
            for _ in range(1 + len(plan.means))
        )
        self.means = dict(zip(plan.means, others, strict=False))
        self.demands = torch.tensor(
            [float(plan.demands.get(name, 1.0)) for name in DEMANDS], device=device
        )
        self.step, self.minutes = (0, 0.0)
        for name in ("last.pt", "previous.pt"):
            if (folder / name).exists() and self.whole(folder / name):
                self.load(folder / name)
                break
        for name in ROWS_OF_STEPS:
            cut_rows(folder / name, self.step)
        self.spared = spared
        self.model.spare_memory(spared)

    def whole(self, path: Path) -> bool:
        if zipfile.is_zipfile(path):
            with zipfile.ZipFile(path) as parts:
                if parts.testzip() is None:
                    return True
        os.replace(path, path.with_suffix(".broken"))
        say(f"{path.name} cannot be read and is {path.stem}.broken now", flush=True)
        return False

    def load(self, path: Path) -> None:
        state = torch.load(path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(state["model"])
        self.optimiser.load_state_dict(state["optimiser"])
        self.average, self.means = (state["average"], state.get("means", {}))
        self.step, self.minutes = (state["step"], state["minutes"])

    def checkpoint(self) -> None:
        last = self.folder / "last.pt"
        draft = drafted(
            last,
            {
                "model": self.model.state_dict(),
                "optimiser": self.optimiser.state_dict(),
                "average": self.average,
                "means": self.means,
                "step": self.step,
                "minutes": self.minutes,
            },
        )
        if last.exists():
            os.replace(last, self.folder / "previous.pt")
        os.replace(draft, last)

    def keep(self) -> None:
        config = {"kind": kind_of(self.model), **asdict(self.model.config)}
        save(
            self.folder / f"weights-{self.step:07d}.pt",
            {"config": config, "weights": self.average, "step": self.step},
        )
        for length, mean in self.means.items():
            beside = self.folder / f"{self.folder.name}-mean-{length}"
            beside.mkdir(exist_ok=True)
            shutil.copyfile(self.folder / "starts.jsonl", beside / "starts.jsonl")
            save(
                beside / f"weights-{self.step:07d}.pt",
                {"config": config, "weights": mean, "step": self.step},
            )

    def write(self, name: str, row: dict) -> None:
        with (self.folder / name).open("a", encoding="utf-8", newline="\n") as file:
            file.write(json.dumps(row) + "\n")

    def update(  # noqa: PLR0913
        self,
        stems,
        levels,
        starts,
        weights,
        free,
        noise,
        parts,
        taught: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor], torch.Tensor]:
        for group in self.optimiser.param_groups:
            group["lr"] = rate_at(self.step, self.plan) * group.get("times", 1.0)
        stems = self.model.true_stems(stems)
        if self.at_once < len(stems):
            errors, asides = self.pull_in_parts(
                stems, levels, starts, weights, free, parts, taught
            )
        else:
            errors, asides = self.pull(
                stems, levels, starts, weights, free, noise, parts, taught=taught
            )
        size = torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        if torch.isfinite(size):
            self.optimiser.step()
        self.optimiser.zero_grad(set_to_none=True)
        self.step += 1
        now = list(self.model.state_dict().values())
        torch._foreach_lerp_(
            list(self.average.values()), now, share_of(self.step, 1000)
        )
        for length, mean in self.means.items():
            torch._foreach_lerp_(
                list(mean.values()), now, share_of(self.step, length, 4)
            )
        return (errors, asides, size)

    def pull_in_parts(  # noqa: PLR0913
        self,
        stems,
        levels,
        starts,
        weights,
        free,
        parts,
        taught: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        config = self.model.config
        counts = {
            "sounding": (weights[:, : self.model.masks] > 0).sum(1).float(),
            "whose": torch.ones(len(weights), device=weights.device),
        }
        if self.plan.together:
            cells = (
                BINS >> HALVINGS,
                -(-(stems.shape[-1] // config.hop + 1) // 2**HALVINGS),
            )
            counts["together"] = sung_pieces(
                stems, weights, *cells, config.fft, config.hop, taught
            )[-1].sum(1)
        whole, told, summed = ((weights * self.demands).sum(), [], {})
        for at in range(0, len(stems), self.at_once):
            some = slice(at, at + self.at_once)
            errors, asides = self.pull(
                stems[some],
                levels[some],
                starts[some],
                weights[some],
                free[some],
                None,
                parts,
                shares_of(some, counts),
                whole,
                None if taught is None else taught[some],
            )
            told.append(errors)
            summed = {
                name: summed.get(name, 0) + aside for name, aside in asides.items()
            }
        return (torch.cat(told), summed)

    def pull(  # noqa: PLR0913
        self,
        stems,
        levels,
        starts,
        weights,
        free,
        noise,
        parts,
        shares: dict[str, torch.Tensor] | None = None,
        whole: torch.Tensor | None = None,
        taught: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        shares = shares or {}
        found, said = self.model.stems_and_sounding(stems.sum(1), levels, starts)
        stems = freely_ordered(found, stems, free, taught)
        heard = sounding_error(said, stems, weights, taught) * shares.get("sounding", 1)
        asides, beside = ({"sounding": heard.detach()}, SOUNDING_WEIGHT * heard)
        for name, weight, error_of in (
            ("whose", self.plan.whose, whose_error),
            ("together", self.plan.together, together_error),
        ):
            if weight:
                error = error_of(
                    getattr(self.model, f"said_{name}"),
                    stems,
                    weights,
                    self.model.config.fft,
                    self.model.config.hop,
                    taught,
                ) * shares.get(name, 1)
                asides[name], beside = (error.detach(), beside + weight * error)
        held = None
        if self.plan.noise:
            noise_by = NOISE_ERRORS[self.plan.noise_by]
            with torch.no_grad():
                asides["noise_silent"] = noise_by(
                    torch.zeros_like(noise[0]), found[:, -1], noise[0], stems, noise[1]
                )
            if self.plan.noise_most:
                asides["noise"], pulls = pulls_of(
                    self.model.said_noise,
                    found[:, -1],
                    lambda said, band: noise_by(said, band, noise[0], stems, noise[1]),
                )
                held = (
                    self.model.said_noise,
                    [self.plan.noise * pull for pull in pulls],
                    self.model.before_masks,
                    self.plan.noise_most,
                )
            else:
                error = noise_by(
                    self.model.said_noise, found[:, -1], noise[0], stems, noise[1]
                )
                asides["noise"], beside = (
                    error.detach(),
                    beside + self.plan.noise * error,
                )
        errors = backward(
            found,
            stems,
            weights * self.demands,
            parts,
            beside,
            waveform=self.plan.waveform,
            heard_floor=self.plan.heard_floor,
            highs=self.plan.highs,
            cells=self.plan.cells,
            held=held,
            whole=whole,
            taught=taught,
        )
        if held:
            asides["noise_kept"] = hold_back(
                [
                    self.model.noise_rows(parameter.grad)
                    for parameter in self.model.head[-1].parameters()
                ],
                [
                    parameter.grad
                    for parameter in self.model.parameters()
                    if parameter.grad is not None
                ],
                self.plan.noise_most,
            )
        return (errors, asides)

    def go(
        self,
        examples: Examples,
        until: float,
        last_step: int | None = None,
        left: list[str] | None = None,
    ) -> None:
        plan, stop = (self.plan, self.folder / "STOP")
        stop.unlink(missing_ok=True)
        self.write(
            "starts.jsonl",
            {
                "step": self.step,
                "code": commit(),
                "python": platform.python_version(),
                "torch": torch.__version__,
                "spared": self.spared,
                "at_once": self.at_once,
                "recipe": asdict(examples.recipe),
                "songs": examples.songs,
                "not_of_this_list": left,
            },
        )
        pool = (
            SameWindows(examples, self.model, plan)
            if plan.only_at
            else Pool(examples, self.model, plan)
        )
        if plan.only_at:
            save(self.folder / "windows.pt", pool.told())
        pool.resume(self.step)
        parts = demand_parts(STEMS)
        asked, summed = torch.zeros(2, len(DEMANDS), device=self.device)
        sizes, heards, shares = ([], [], [])
        clock = saved = time.monotonic()
        while (
            self.step < min(plan.steps, last_step or plan.steps)
            and (not stop.exists())
            and (self.minutes < until)
        ):
            self.write("examples.jsonl", pool.fill(self.step))
            stems, levels, starts, weights, free, noise = pool.batch(self.step)
            if plan.moved_bands:
                self.write("moved.jsonl", {"step": self.step, "windows": pool.moved})
            if plan.shaken_bands or plan.shaken_tracks:
                self.write("shaken.jsonl", {"step": self.step, "windows": pool.shaken})
            if plan.laid_tracks:
                self.write("laid.jsonl", {"step": self.step, "windows": pool.laid})
            if plan.second_leads:
                self.write(
                    "seconds.jsonl", {"step": self.step, "windows": pool.seconds}
                )
            errors, heard, size = self.update(
                stems, levels, starts, weights, free, noise, parts, pool.taught
            )
            asked += (weights > 0).sum(0)
            summed += (errors * (weights > 0)).sum(0)
            sizes.append(size)
            shares.append(1.0 if pool.taught is None else pool.taught.float().mean())
            heards.append(heard)
            if self.step % LOG_EVERY == 0:
                now = time.monotonic()
                self.minutes += (now - clock) / 60
                means = (summed / asked.clamp(min=1)).tolist()
                free, total = torch.cuda.mem_get_info()
                self.write(
                    "log.jsonl",
                    {
                        "step": self.step,
                        "minutes": round(self.minutes, 2),
                        **{
                            name: round(value, 4)
                            for name, value in zip(DEMANDS, means, strict=False)
                        },
                        **{
                            name: round(
                                float(
                                    torch.stack(
                                        [heard[name] for heard in heards]
                                    ).mean()
                                ),
                                4,
                            )
                            for name in heards[0]
                        },
                        **(
                            {"taught": round(float(sum(shares)) / len(shares), 3)}
                            if pool.taught is not None
                            else {}
                        ),
                        "gradient": round(float(torch.stack(sizes).median()), 3),
                        "step_seconds": round((now - clock) / LOG_EVERY, 3),
                        "card_gib": round((total - free) / 2**30, 2),
                    },
                )
                clock, sizes, heards, shares = (now, [], [], [])
                (asked.zero_(), summed.zero_())
            if self.step % plan.kept_every == 0 or self.step in plan.kept_at:
                self.keep()
            if time.monotonic() - saved > SAVE_SECONDS:
                self.checkpoint()
                saved = time.monotonic()
        self.checkpoint()
        self.keep()


def examples_of(plan: Plan, device: torch.device) -> tuple[Examples, list[str]]:
    recipe = replace(Recipe(), **plan.recipe)
    intervals = (
        json.loads(INTERVALS.read_text(encoding="utf-8")) if recipe.intervals else None
    )
    unsung = json.loads(UNSUNG.read_text(encoding="utf-8")) if recipe.unsung else None
    moved = json.loads(MOVED.read_text(encoding="utf-8")) if recipe.moved_band else None
    solos = (
        json.loads(SOLOS.read_text(encoding="utf-8"))
        if recipe.laid and (not moved)
        else None
    )
    if (recipe.noise > 0) != (plan.noise > 0):
        raise SystemExit(
            "the noise of the recipe and the question about it go together"
        )
    noisy = (
        json.loads(NOISY.read_text(encoding="utf-8"))
        if recipe.noise and (not plan.clean_words)
        else None
    )
    if recipe.tuned and (recipe.noise or recipe.intervals):
        raise SystemExit(
            "the tuned voices were made with the noise in them "
            "and know nothing of made harmonies"
        )
    tuned = json.loads(TUNED.read_text(encoding="utf-8")) if recipe.tuned else None
    passages = (
        json.loads(PASSAGES.read_text(encoding="utf-8"))
        if recipe.raised or recipe.louder
        else None
    )
    guests, heavy = (
        guests_of(recipe.guests, plan.guest_list),
        guests_of(plan.heavy_list),
    )
    DECODED.mkdir(parents=True, exist_ok=True)
    songs, left = (songs_of(plan), [])
    if not plan.plain and any(
        name in song
        for song in songs
        for name in ("skipped", "dropped", "soft", "measured", "silent", "tops")
    ):
        raise SystemExit(
            "places that no window touches are known for songs as they are alone"
        )
    refuse_lent(
        plan,
        moved["solos"] if moved else solos or [],
        [*guests, *heavy],
        *filter(None, (unsung, moved, tuned, intervals, passages)),
    )
    if recipe.noise and (not plan.noise_bank):
        raise SystemExit(
            "noise is learned from the pauses of our own songs "
            "alone: name them with --noise-bank"
        )
    recorded = pure_noises(noise_rows(plan), DATA, DECODED) if recipe.noise else None
    rooms = rooms_of(plan, recipe)
    refuse_recorded(plan, rooms)
    if plan.listed:
        tuned, moved, passages, left = only_of(songs, tuned, moved, passages)
    tracks = {
        song["song"]: row["tracks"]
        for song, row in rows_of(
            songs, plan.single_tracks, "--single-tracks", ("instrumental",), "band"
        )
    }
    if plan.clean_words:
        refuse_unclean(plan, songs, guests, tracks)
    return (
        Examples(
            songs,
            DATA,
            recipe,
            device,
            recorded=recorded,
            intervals=intervals,
            unsung=unsung,
            solos=solos,
            noises=read_pinned_list(plan.noises),
            noisy=noisy,
            tuned=tuned,
            moved=moved,
            passages=passages,
            decoded=DECODED,
            guests=guests,
            heavy=heavy,
            rooms=by_place(rooms),
            still=read_pinned_list(plan.still_copies),
            tracks=tracks,
        ),
        left,
    )


def options() -> argparse.ArgumentParser:  # noqa: PLR0915
    parser = argparse.ArgumentParser(
        description=(
            "Train the song U-Net. A run whose folder exists goes "
            "on from its last checkpoint by its own plan.json; a "
            "file named STOP in the folder ends it after the next "
            "step."
        )
    )
    parser.add_argument("run", type=Path, help="folder of the run, outside git")
    parser.add_argument(
        "--steps",
        type=int,
        default=180000,
        help="steps of the whole run; the learning rate falls to its end",
    )
    parser.add_argument(
        "--songs", help="names of songs.json, by commas; all of them if left out"
    )
    parser.add_argument(
        "--without", help="names of songs.json that are left out, by commas"
    )
    parser.add_argument(
        "--shape",
        default="{}",
        help=f"fields of the shape's config as JSON, and its kind, "
        f"{' or '.join(SHAPES)}; --width and --heads are those of the unet",
    )
    parser.add_argument(
        "--recipe", default="{}", help="fields of the examples' Recipe as JSON"
    )
    parser.add_argument(
        "--demands",
        default="{}",
        help="a weight for some of the demands of the loss as JSON, 1 for the others",
    )
    parser.add_argument(
        "--waveform",
        type=float,
        default=0.0,
        help="weight of the waveform's own error beside the spectrograms'",
    )
    parser.add_argument(
        "--begin",
        type=Path,
        help=(
            "weights kept by an earlier run of ours, to begin "
            "from instead of random numbers; parts of the network "
            "that they do not have begin at random"
        ),
    )
    parser.add_argument(
        "--whose",
        type=float,
        default=0.0,
        help=(
            "weight of the question at the bottom of the unet, "
            "whose stem every cell of the spectrum is"
        ),
    )
    parser.add_argument(
        "--together",
        type=float,
        default=0.0,
        help=(
            "weight of the other question at the bottom of the "
            "unet, which cells of a piece of 1.3 seconds are of "
            "one voice, whichever that is"
        ),
    )
    parser.add_argument(
        "--noise",
        type=float,
        default=0.0,
        help=(
            "weight of the question what of the instrumental is "
            "steady noise, which a fifth mask answers; the "
            "recipe's noise lays it"
        ),
    )
    parser.add_argument(
        "--noise-most",
        type=float,
        default=0.0,
        help=(
            "how hard the question about the noise may pull at "
            "most, as a part of what all other demands pull "
            "together, both on the last inner picture before the "
            "masks and on the weights of its own mask; 0 leaves "
            "it as it comes, and a faint noise then pulls several "
            "times harder than everything else"
        ),
    )
    parser.add_argument(
        "--noise-by",
        choices=tuple(NOISE_ERRORS),
        default="whole",
        help=(
            "the error of the noise: whole sums up the whole "
            "window, so that loud cells of the song decide; known "
            "counts every cell against what sounds there, asks "
            "for no noise that lies under what the song itself "
            "holds through the window, and forgives the song's "
            "own faint hiss. log.jsonl tells the cost of saying "
            "nothing beside it as noise_silent"
        ),
    )
    parser.add_argument(
        "--heard-floor",
        type=float,
        default=FLOOR,
        help=(
            "the part of the mixture that the error of a harmony "
            "or backing which sounds in the window is divided by, "
            "beside the stem's own size; the lower, the dearer it "
            "is to leave a quiet one out. A silent stem and every "
            "other stem keep the usual one"
        ),
    )
    parser.add_argument(
        "--highs",
        type=float,
        default=0.0,
        help=(
            "weight of one more error over all voices together "
            "and the band, from 1 to 12 kHz in three ranges of "
            "pitch, each against its own part of the stem and of "
            "the mixture; beside it the usual error stays as it is"
        ),
    )
    parser.add_argument(
        "--cells",
        type=float,
        default=0.0,
        help=(
            "weight of one more error over all voices together, "
            "each cell of the spectrum against its own loudness "
            "in the mixture and a floor 40 dB under the loudest, "
            "from 200 Hz up and by octaves; beside it the usual "
            "error stays as it is"
        ),
    )
    parser.add_argument("--optimiser", choices=("adamw", "muon"), default="adamw")
    parser.add_argument(
        "--plain", action="store_true", help="the songs as they are, with no change"
    )
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--batch", type=int, default=4, help="windows of a step")
    parser.add_argument(
        "--pool",
        type=int,
        default=6,
        help="whole songs held at once; one of them is made anew every step",
    )
    parser.add_argument("--rate", type=float, default=0.0003)
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument(
        "--kept-every",
        type=int,
        default=10000,
        help="steps between the weights that stay for listening",
    )
    parser.add_argument(
        "--kept-at",
        type=int,
        nargs="+",
        default=[],
        help="more steps whose weights stay",
    )
    parser.add_argument(
        "--means",
        type=int,
        nargs="+",
        default=[],
        help=(
            "lengths in steps of more running means of the "
            "weights, kept in folders of their own beside the one "
            "over 1,000 steps that is always kept"
        ),
    )
    parser.add_argument(
        "--list",
        type=Path,
        help=f"another list of songs instead of {SONGS.name}; copies and "
        f"passages that were made from other stems than those of this list are left out then, and starts.jsonl names them",  # noqa: E501
    )
    parser.add_argument(
        "--noises",
        type=Path,
        help=(
            "a list of the noise that single voices hold, by song "
            "and stem, each pinned with the stem it was taken "
            "from. It leaves the voice and sounds in the "
            "instrumental, or as the noise where the recipe lays "
            "one"
        ),
    )
    parser.add_argument(
        "--windows",
        type=Path,
        help=(
            "another list of the same songs that decides alone "
            "where a window is drawn towards a harmony or a "
            "backing, so that two runs on differently cleaned "
            "voices learn from the same windows; for a comparison "
            "only, with --plain"
        ),
    )
    parser.add_argument(
        "--placed",
        type=float,
        default=0.0,
        help=(
            "with --plain: the chance for each voice of a song to "
            "stand elsewhere between the channels, as placed of "
            "the recipe moves it in changed songs. Its own noise "
            "of --noises goes with it, and a recorded reverb with "
            "its lead; all else stays as the song is. The windows "
            "are those of the unmoved song"
        ),
    )
    parser.add_argument(
        "--narrow-band",
        type=float,
        default=0.0,
        help=(
            "with --plain: the chance for the band of a song to "
            "be made narrower, as narrow_band of the recipe does "
            "it in changed songs"
        ),
    )
    parser.add_argument(
        "--held-windows",
        type=float,
        default=0.0,
        help=(
            "with --plain: the part of all windows laid where one "
            "of the voices stands on one pitch for a second or "
            "longer, half of them where the loudest such tone "
            "lies 20 to 40 dB under the loudest of the song and "
            "half where one is louder, or all on the one kind "
            "that the song has. They are taken from the windows "
            "that lie on nothing in particular, those on a "
            "harmony or a backing stay; in a song without such a "
            "place nothing changes"
        ),
    )
    parser.add_argument(
        "--strange-bands",
        type=float,
        default=0.0,
        help=(
            "songs as they are: the share of them whose band is "
            "replaced by one without a singer, of those that the "
            "recipe names in guests, as loud as their own"
        ),
    )
    parser.add_argument(
        "--strange-softer",
        type=float,
        default=0.0,
        metavar="DB",
        help=(
            "with --strange-bands: in the examples with a strange "
            "band all voices of the song stand softer, by one "
            "gain drawn evenly from 0 to so many dB, so that they "
            "keep their balance. What belongs to a voice goes "
            "with it: a reverb, its own noise and what leaves it "
            "for the band. The windows are those of the unchanged "
            "song"
        ),
    )
    parser.add_argument(
        "--strange-from",
        type=int,
        default=0,
        metavar="STEP",
        help="with --strange-bands: the first step whose song may get such a band",
    )
    parser.add_argument(
        "--heavy-bands",
        type=float,
        default=0.0,
        help=(
            "songs as they are: one more share of them, beside "
            "that of --strange-bands and never in the same "
            "example, whose band is replaced by one of "
            "--heavy-list, as loud as their own. Alone it gives "
            "the very examples that --strange-bands gives with "
            "the same list, share and gain; with it, "
            "--strange-bands takes other examples than alone"
        ),
    )
    parser.add_argument(
        "--heavy-list",
        default="heavy",
        help=f"with --heavy-bands: the lists of {GUESTS.name} that they come from, by commas",  # noqa: E501
    )
    parser.add_argument(
        "--heavy-softer",
        type=float,
        default=0.0,
        metavar="DB",
        help="with --heavy-bands: as --strange-softer does it beside a strange band",
    )
    parser.add_argument(
        "--heavy-from",
        type=int,
        default=0,
        metavar="STEP",
        help="with --heavy-bands: the first step whose song may get such a band",
    )
    parser.add_argument(
        "--effects",
        type=float,
        default=0.0,
        help=(
            "with --plain: the chance for a lead of "
            "--effects-over to get an effect of the recipe, a "
            "recorded room, a delay or both. The effect is asked "
            "of its own stem and the lead as the song has it; the "
            "other voices sound in the same room as often as the "
            "recipe says and keep their echo"
        ),
    )
    parser.add_argument(
        "--effects-over",
        type=Path,
        help=(
            "with --effects: a list of rows with a song each, "
            "whose leads may get an effect. A song whose lead is "
            "marked wet or has a return of its own is refused"
        ),
    )
    parser.add_argument(
        "--moved-bands",
        type=float,
        default=0.0,
        help=(
            "with --plain: the chance for a window with the "
            "song's own band to get that band from another place "
            "of the same song, whole bars away, as loud as it "
            "was. The voices, their effects and all that is asked "
            "of them stay; the overview of the song hears the "
            "band where it is now. A window that --moved-places "
            "knows no place for keeps its band, and moved.jsonl "
            "tells every window"
        ),
    )
    parser.add_argument(
        "--moved-places",
        type=Path,
        help=(
            "with --moved-bands: the table that "
            "tools/train/moved_places.py makes, by song the "
            "places where the band plays the same chords and "
            "strokes again and is not the same recording"
        ),
    )
    parser.add_argument(
        "--softer-voices",
        type=float,
        default=0.0,
        help=(
            "with --plain: the chance for a song that all its "
            "voices stand softer over the band it has, by one "
            "gain, so that they keep their balance. What belongs "
            "to a voice goes with it: a reverb, its own noise and "
            "what leaves it for the band. The windows are those "
            "of the unchanged song. Over a strange or a heavy "
            "band this gain comes in place of theirs"
        ),
    )
    parser.add_argument(
        "--softer-by",
        type=float,
        default=0.0,
        metavar="DB",
        help="with --softer-voices: the gain is drawn evenly from 0 to so many dB",
    )
    parser.add_argument(
        "--second-leads",
        type=float,
        default=0.0,
        help=f"with --plain: the chance for a window to get the song's "
        f"own lead from another place of the same song, whole bars away, as a second voice that sings something else, with its effect, 0 to 6 dB softer than the lead that is there and in a fifth of the cases 6 to 12. Nobody says who leads then, so of such a window only the band is asked, which is all but the voices together, and it counts {SECOND_ASKS:g} times. The overview of the song hears the second voice. A window that --second-places knows no place for stays as it is, one whose band was moved as well, and seconds.jsonl tells what every window got",  # noqa: E501
    )
    parser.add_argument(
        "--second-alone",
        type=float,
        default=0.0,
        help=(
            "with --second-leads: the chance for a window with a "
            "second voice to lose its band, so that the two "
            "voices sound alone and the band asked for is silence"
        ),
    )
    parser.add_argument(
        "--second-places",
        type=Path,
        help=(
            "with --second-leads: the table that "
            "tools/train/second_leads.py makes, by song the "
            "places where the band plays the same again and the "
            "lead sings another take"
        ),
    )
    parser.add_argument(
        "--shaken-bands",
        type=float,
        default=0.0,
        help=(
            "with --plain: the chance for a window that its band "
            "moves like a singer and stays the band: it is read "
            "faster and slower, with a vibrato, a drift and "
            "slides into notes that are drawn anew for every "
            "phrase, by 2 half tones at most. The voices and all "
            "that is asked stay, the overview of the song hears "
            "the band as it moves, and shaken.jsonl tells what "
            "every window got"
        ),
    )
    parser.add_argument(
        "--shaken-tracks",
        type=float,
        default=0.0,
        help=f"with --plain: the chance for a window with the song's own "
        f"band, in which one of --single-tracks sounds for {TRACK_LEAST_S:g} s or more, that one such instrument moves like a singer alone and the rest of the band stands. --shaken-bands is drawn for the windows that are left. With --noise no window gets it, for what noise lies in a single instrument is not known",  # noqa: E501
    )
    parser.add_argument(
        "--single-tracks",
        type=Path,
        help=(
            "with --shaken-tracks: the table that "
            "tools/train/single_tracks.py makes, by song the "
            "single instruments as they stand in its band"
        ),
    )
    parser.add_argument(
        "--shaken-alone",
        type=float,
        default=0.0,
        help=(
            "with --shaken-bands or --shaken-tracks: the chance "
            "that no voice sounds in a window where something "
            "moves"
        ),
    )
    parser.add_argument(
        "--still-voices",
        type=float,
        default=0.0,
        help=(
            "with --plain: the chance for each voice of a song "
            "that has a copy in --still-copies to be that copy, "
            "in which every note stands on one height. It keeps "
            "its role, and the recorded room of a lead goes with "
            "it. The windows are those of the unchanged song. It "
            "does not go with --noises, for the copies were made "
            "with that noise in them"
        ),
    )
    parser.add_argument(
        "--still-copies",
        type=Path,
        help="with --still-voices: the table that tools/train/standing_voices.py makes",
    )
    parser.add_argument(
        "--different",
        action="store_true",
        help=(
            "the windows of a step come from different songs, and "
            "the songs come in another order every round, each "
            "once a round and no singer twice in the pool while "
            "others are left. Without it the songs come in the "
            "order of the list, and a step draws its windows from "
            "the pool with repeats"
        ),
    )
    parser.add_argument(
        "--laid-tracks",
        type=float,
        default=0.0,
        help=(
            "with --plain: the chance for a window of a song with "
            "tracks in --single-tracks that may lend, to get one "
            "recorded instrument of its band from another place "
            "of the song laid in, asked for as band: half through "
            "the whole window, a quarter as a held note over the "
            "edge of a phrase, a quarter alone in a pause 2 s or "
            "more from any voice. A window that gets a second "
            "voice gets none. Nothing else of the window changes"
        ),
    )
    parser.add_argument(
        "--laid-moved",
        type=float,
        default=0.0,
        help=(
            "with --laid-tracks: the chance for such a piece to "
            "be read faster or slower as a whole, by 2 to 5 half "
            "tones, so that it is no sound the network has learned"
        ),
    )
    parser.add_argument(
        "--laid-places",
        type=Path,
        help=(
            "with --laid-tracks: the places that "
            "tools/train/laid_tracks.py found, where a network "
            "took the laid instrument for a voice. A share of the "
            "windows of a song that has such places is drawn from "
            "them"
        ),
    )
    parser.add_argument(
        "--clean-words",
        type=Path,
        help=(
            "with --plain and --list: the words that "
            "clean_songs.py wrote beside the list. A file of a "
            "song, an effect, a band without a singer or a single "
            "instrument that nobody has called clean, or that has "
            "changed since, ends the run before its first step"
        ),
    )
    parser.add_argument(
        "--guest-list",
        type=Path,
        help=f"another list of bands without a singer in the form of "
        f"{GUESTS.name}, such as clean_songs.py writes it; the recipe's guests name its parts",  # noqa: E501
    )
    parser.add_argument(
        "--noise-bank",
        type=Path,
        help=(
            "with --clean-words, --noise and noise in the recipe: "
            "the pieces of pure noise that are laid over songs as "
            "they are, in the form of "
            "tools/rounds/noise_for_the_denoiser.json"
        ),
    )
    parser.add_argument(
        "--only-at",
        type=Path,
        help=(
            "with --plain: a list of songs with the starts of "
            "their windows in seconds. Every example is one of "
            "these windows, unchanged and always equally loud, "
            "each comes once a round, and those of a step are of "
            "different songs. It measures what the network can "
            "hold of a few examples and is no training: "
            "windows.pt in the folder keeps them as they are, "
            "before the song is brought to one loudness, with the "
            "loudness that divides them"
        ),
    )
    parser.add_argument(
        "--begin-seed",
        type=int,
        default=0,
        help=(
            "a seed of its own for the random weights at the "
            "beginning, so that runs learn from the same examples "
            "and begin elsewhere"
        ),
    )
    parser.add_argument(
        "--spared",
        type=int,
        choices=range(HALVINGS + 2),
        default=HALVINGS + 1,
        help=(
            "levels of the unet that are computed twice to spare "
            "memory, from the finest down; it changes the time "
            "and the memory and not what is learned"
        ),
    )
    parser.add_argument(
        "--at-once",
        type=int,
        help=(
            "windows of a step that go through the network "
            "together, all of them if left out; fewer spare "
            "memory, their pulls are summed, and what is learned "
            "stays the same"
        ),
    )
    parser.add_argument(
        "--memory", type=float, default=11.5, help="GiB of the graphics card at most"
    )
    parser.add_argument(
        "--until",
        type=float,
        default=math.inf,
        help="minutes of the run after which it stops",
    )
    parser.add_argument(
        "--last-step",
        type=int,
        help=(
            "step at which it stops while the rate stays on the "
            "schedule of all steps; the same command with a later "
            "one, or without, goes on"
        ),
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    args = options().parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("The training loop requires CUDA")
    plan = read_plan(args)
    device = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(
        min(1.0, args.memory * 2**30 / torch.cuda.mem_get_info()[1])
    )
    torch.backends.cuda.cufft_plan_cache.max_size = FFT_PLANS
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")
    run = Run(args.run, plan, device, args.spared, args.at_once)
    examples, left = examples_of(plan, device)
    run.go(examples, args.until, args.last_step, left)


if __name__ == "__main__":
    main()
