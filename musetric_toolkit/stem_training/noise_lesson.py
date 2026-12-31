# ruff: noqa: PLR2004
from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from dataclasses import dataclass, field, replace
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import soundfile as sf
import torch
from torch.nn import functional

from musetric_toolkit.denoise_audio.noise_floor import runs_of
from musetric_toolkit.stem_sources.clean.noise_laid import (
    BAND,
    BREATH,
    COUNTED_FROM_HZ,
    LOW_END,
    MIX,
    MOST_WHOLE_DB,
    SOLO,
    VOICE,
    NoiseLaid,
    NoiseRecipe,
    from_hertz,
)
from musetric_toolkit.stem_sources.clean.stems_apart import chosen, loud_power, one_of
from musetric_toolkit.stem_training.asked import SOFT_DB
from musetric_toolkit.stem_training.clean_words import (
    BY_SINGLE_SECONDS,
    HEADPHONES,
    NOT_KNOWN,
)
from musetric_toolkit.stem_training.examples import decibels, smooth_size, tone, turned
from musetric_toolkit.stem_training.hearings import (
    MOST_OF_ONE_NOISE,
    MOST_OF_ONE_NOISE_PERSON,
    MOST_OF_ONE_SINGER,
    Card,
    Source,
    TooFewSeconds,
    examples_of_each,
    heard_most,
    in_places,
    parted,
    shuffled,
)
from musetric_toolkit.stem_training.held_seconds import still_there
from musetric_toolkit.stem_training.manifest import (
    CATALOG,
    DATA,
    from_workspace,
    told_by,
)
from musetric_toolkit.stem_training.never_clean import never_clean
from musetric_toolkit.stem_training.never_noise import refuse_never
from musetric_toolkit.stem_training.noises import MOMENT, met
from musetric_toolkit.stem_training.own_noise import (
    BY_THE_CUT,
    CELL,
    OCTAVE_HZ,
    OCTAVES,
    OVER_LEFT_DB,
    OVER_OWN_DB,
    RULED,
    Own,
    cells_of,
    counted_octaves,
)
from musetric_toolkit.stem_training.real_seconds import STEP, sounds_in
from musetric_toolkit.stem_training.recorded_noises import at_rate
from musetric_toolkit.stem_training.review import WAITS, fault_of
from musetric_toolkit.stem_training.song_unet import RATE
from musetric_toolkit.stem_training.two_loudnesses import octave_of

if TYPE_CHECKING:
    from collections.abc import Callable

LEARNING, TESTING = ("learning", "testing")


@cache
def policy() -> dict:
    return told_by(
        CATALOG / "noise_sides.json",
        "it says which recordings of the noise lesson are left out and which stand low",
    )


HEADPHONES_NOT_KNOWN, HEADPHONES_BY_SECONDS = (
    f"{HEADPHONES}: {NOT_KNOWN}",
    f"{HEADPHONES}: {BY_SINGLE_SECONDS}",
)
KINDS = (VOICE, SOLO, BAND, BREATH, LOW_END)
RINGING = ("hum", "machine")
FFT, OWN_THROUGH_A_ROOM, LEAST_LIMIT = (4096, 1.65, 1e-12)
EDGE_S, BLOCK = (0.01, CELL // 2)
LEAST_NOISE_S, LONGEST_NOISE_S, OURS, OURS_COUNT = (1.0, 60.0, "ours", 3.0)
LEAST_CUTS, MOST_OF_A_PIECE, EVENED_DB = (10, 0.8, 6.0)
WALL_BAND_HZ, WALL_FROM_HZ, WALL_BELOW_HZ, WALL_DB, WALL_WITHIN = (
    250.0,
    7000.0,
    1000.0,
    15.0,
    2,
)
HOLES_FROM_HZ, MOST_HOLES = ((1000, 4000, 8000, 12000, 16000), 5.0)
LONG_ENOUGH_S, LAID = (60.0, "laid together")
LOW_CORNER_HZ, LOWS_RISE_DB = ((60.0, 140.0), (0.0, 22.0))
ALONE_OVER_DB, ALONE_STEP, ALONE_STEPS = (10.0, RATE // 100, 5)
START_POWER, LENGTHS = (1e-06, 5)
LOUDEST_WITHIN_DB, SOUNDS_WITHIN_DB, ASKED_OCTAVES, SOFT_SHARE = (
    5.0,
    25.0,
    slice(3, 8),
    0.95,
)


@dataclass(frozen=True)
class LessonRecipe(NoiseRecipe):
    seconds: tuple[float, float] = (12.0, 45.0)
    under: dict[str, float] = field(
        default_factory=lambda: {VOICE: 0.6, SOLO: 0.2, BAND: 0.05, MIX: 0.15}
    )
    laid_bands: float = 0.0
    laid_together: tuple[int, int] = (2, 4)
    laid_db: tuple[float, float] = (-15.0, 0.0)
    rest_s: tuple[float, float] = (0.0, 3.0)
    without_rests: float = 0.25
    without_under_db: tuple[float, float] = (-35.0, -20.0)
    noise_db: tuple[float, float] = (-60.0, -25.0)
    breathed: float = 0.5
    breath_db: tuple[float, float] = (-55.0, -15.0)
    long_breaths: float = 0.2
    long_breath_db: tuple[float, float] = (-55.0, -28.0)
    long_breath_s: tuple[float, float] = (0.8, 3.0)
    roomed: float = 0.5
    echo_db: tuple[float, float] = (-20.0, -2.0)
    low_end: float = 0.3
    low_end_db: tuple[float, float] = (-50.0, -10.0)
    compressed: float = 0.5
    gated: float = 0.2
    gated_alone_s: float = 0.0
    silence_hisses: float = 0.0
    silence_db: tuple[float, float] = (40.0, 85.0)
    some_rests_open: float = 0.0
    lows: float = 0.4
    pressed: float = 0.0
    dealt: bool = False


@dataclass
class Taught:
    clean: torch.Tensor
    noise: torch.Tensor
    counted: torch.Tensor
    limit: torch.Tensor
    top_hz: float
    notes: dict
    alone: torch.Tensor | None = None


def quickly_at_rate(wave: np.ndarray, rate: int) -> np.ndarray:
    if rate == RATE:
        return wave
    unit, length = (rate // math.gcd(rate, RATE), wave.shape[1])
    whole = smooth_size(-(-length // unit)) * unit
    return at_rate(np.pad(wave, ((0, 0), (0, whole - length))), rate)[
        :, : round(length * RATE / rate)
    ]


def path_of(row: dict) -> Path:
    path = Path(row["file"])
    if path.is_absolute():
        return path
    return (
        from_workspace(row["file"])
        if row["file"].startswith("assets/")
        else DATA / path
    )


def heard(row: dict, first: float = 0.0, last: float | None = None) -> torch.Tensor:
    path = path_of(row)
    if (
        row.get("sha256")
        and hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]
    ):
        raise SystemExit(f"{row['file']} is not the file that was pinned")
    if path.suffix == ".npy":
        whole = np.load(path)
        wave, rate = (whole / (32767.0 if whole.dtype == np.int16 else 1.0), RATE)
        wave = wave[:, int(first * rate) : None if last is None else int(last * rate)]
    else:
        with sf.SoundFile(path) as file:
            rate = file.samplerate
            file.seek(int(first * rate))
            wave = file.read(
                -1 if last is None else int((last - first) * rate),
                dtype="float64",
                always_2d=True,
            ).T
    wave = quickly_at_rate(wave, rate)
    wave = wave[:1] if len(wave) == 1 or np.array_equal(wave[0], wave[1]) else wave[:2]
    return torch.from_numpy(wave.astype(np.float32).copy())


def ends_at(wave: torch.Tensor) -> float | None:
    window = torch.hann_window(FFT, device=wave.device)
    power = (
        torch.stft(
            wave, FFT, FFT // 2, window=window, center=False, return_complex=True
        )
        .abs()
        .square()
        .mean((0, 2))
        .double()
    )
    width = round(WALL_BAND_HZ * FFT / RATE)
    level = (
        10
        * torch.log10(
            power[: len(power) // width * width].view(-1, width).sum(1) + 1e-20
        )
        .cpu()
        .numpy()
    )
    hertz, before = (
        np.arange(len(level)) * width * RATE / FFT,
        round(WALL_BELOW_HZ * FFT / RATE / width),
    )
    walls = {
        at: float(np.median(level[at - before : at]) - level[at + WALL_WITHIN :].max())
        for at in range(before, len(level) - WALL_WITHIN)
        if hertz[at] >= WALL_FROM_HZ
    }
    ends = [at for at, fall in walls.items() if fall >= WALL_DB]
    return round(float(hertz[ends[0]])) if ends else None


def everybody_in(row: dict) -> list[str]:
    return row.get("people") or [row["person"]]


def song_of(row: dict) -> str:
    return row.get("song") or row.get("noise", "").rpartition(": ")[2].partition(" ")[0]


def by_people(rows: list[dict], half: str, beside: list[dict] = ()) -> list[dict]:
    if unnamed := [row for row in rows if not row.get("person")]:
        raise SystemExit(
            f"nobody says who made {unnamed[0].get('song') or unnamed[0].get('noise')}"
        )
    both = set.intersection(
        *(
            {
                person
                for row in (*rows, *beside)
                if row["half"] == side
                for person in everybody_in(row)
            }
            for side in (LEARNING, TESTING)
        )
    )
    if both:
        raise SystemExit(f"stand on both sides: {', '.join(sorted(both))}")
    return [
        row
        for row in rows
        if row["half"] == half
        and song_of(row)
        not in policy()["listened to, never learned from or tested with"]
    ]


def played_along(row: dict) -> str:
    if row["kind"] != VOICE:
        return ""
    told = row.get(
        "headphones", "nobody has said whether something played along in the headphones"
    )
    return (
        ""
        if (told == HEADPHONES_BY_SECONDS and row.get("out"))
        or (
            told == HEADPHONES_NOT_KNOWN
            and f"{row['song']} {row['track']}"
            in policy()[
                "headphones not known, and yet clean sound in the noise lesson alone"
            ]
        )
        else told
    )


def not_heard(row: dict) -> str:
    if why := never_clean(row):
        return why
    if row.get("made_from") and (not row.get("sha256")):
        return "made from other files, and its own is not pinned"
    if held := [
        place
        for cut in row.get("made_from") or [row.get("sha256") or ""]
        for place in still_there(row, cut)
    ]:
        return f"held seconds still stand in it: {', '.join((f'{first:g} to {last:g}' for first, last in held))}"  # noqa: E501
    return fault_of(
        row,
        row.get("made_from") or [hashlib.sha256(path_of(row).read_bytes()).hexdigest()],
        row.get("half") != TESTING,
    )


class Recordings:

    def __init__(
        self,
        rows: list[dict],
        trying: bool = False,
        not_heard: Callable[[dict], str] = not_heard,
    ) -> None:
        self.waves, self.by_kind, self.own, self.top_hz = (
            {},
            {kind: {} for kind in (*KINDS, MIX)},
            {},
            {},
        )
        for row in rows:
            named = f"{row['song']} {row['track']}"
            if row["kind"] not in KINDS:
                raise SystemExit(f"{named}: nothing learns from {row['kind']}")
            if not row.get("why"):
                raise SystemExit(
                    f"{named} may not be learned from: nobody says why it is clean"
                )
            if not trying and (fault := not_heard(row)):
                raise SystemExit(f"{named} {WAITS}: {fault}")
            if (
                not trying
                and row.get("half") != TESTING
                and (fault := played_along(row))
            ):
                raise SystemExit(f"{named} does not teach: {fault}")
            if (
                row["kind"] in (VOICE, SOLO, BAND)
                and len(row.get("own_noise_db") or ()) != OCTAVES
            ):
                raise SystemExit(
                    f"{named} may not be learned from: its own noise is not told"
                )
            self.waves[row["file"]], self.top_hz[row["file"]] = (
                heard(row),
                float(row.get("top_hz") or RATE),
            )
            self.by_kind[row["kind"]].setdefault(row["song"], []).append(row)
            if row["kind"] in (VOICE, SOLO, BAND):
                self.own[row["file"]] = self.own_of(row)

    def own_of(self, row: dict) -> Own:
        cells = cells_of(self.length(row))
        if "own_by_moment" not in row:
            return Own.even(
                10 ** (np.array(row["own_noise_db"]) / 10),
                np.ones(OCTAVES, bool),
                cells,
            )
        own = Own.read(Path(row["own_by_moment"]))
        if own.cells != cells:
            raise SystemExit(f"{row['own_by_moment']} is not of {row['file']}")
        return (
            own.louder(10 ** ((OVER_LEFT_DB - OVER_OWN_DB) / 10))
            if row.get("proof") == BY_THE_CUT
            else own
        )

    def cut(
        self, row: dict, start: int, length: int, device: torch.device
    ) -> torch.Tensor:
        wave = self.waves[row["file"]][:, max(0, start) : start + length].to(device)
        return functional.pad(
            wave, (max(0, -start), length - wave.shape[1] - max(0, -start))
        ).expand(2, -1)

    def length(self, row: dict) -> int:
        return self.waves[row["file"]].shape[1]

    def sounding(self, row: dict, length: int) -> float:
        wave = self.waves[row["file"]].mean(0)
        power = wave[: len(wave) // STEP * STEP].view(-1, STEP).square().mean(1)
        size = min(len(power), max(1, length // STEP))
        there, loud = (
            functional.pad(each.double().cumsum(0), (1, 0))
            .unfold(0, size + 1, 1)[:, [0, -1]]
            .diff(dim=1)[:, 0]
            / size
            for each in (sounds_in(wave).double(), power)
        )
        return (
            float(there[loud > START_POWER].mean())
            if bool((loud > START_POWER).any())
            else float(there.max())
        )


class SteadyNoises:

    def __init__(self, rows: list[dict], half: str = LEARNING) -> None:
        self.tracks, self.kinds, self.top_hz, people = ({}, {}, {}, {})
        refuse_never(rows)
        for row in by_people(rows, half):
            wave = heard(
                row, row["from"], min(row["to"], row["from"] + LONGEST_NOISE_S)
            )
            self.tracks.setdefault(row["noise"], []).append(wave.expand(2, -1))
            self.kinds[row["noise"]], people[row["noise"]] = (
                row["kind"],
                row["person"],
            )
            self.top_hz[row["noise"]] = min(
                self.top_hz.get(row["noise"], RATE), true_up_to(row)
            )
        self.seconds = {
            name: sum(piece.shape[1] for piece in pieces) / RATE
            for name, pieces in self.tracks.items()
        }
        self.tracks = {
            name: pieces
            for name, pieces in self.tracks.items()
            if self.seconds[name] >= LEAST_NOISE_S
        }
        self.share, self.people = (
            shares({name: people[name] for name in self.tracks}),
            people,
        )

    def long(self, name: str, length: int, draw: np.random.Generator) -> torch.Tensor:
        return laid_anew(
            self.tracks[name], length, draw, self.kinds[name] not in RINGING
        )


def laid_anew(
    pieces: list[torch.Tensor], length: int, draw: np.random.Generator, turning: bool
) -> torch.Tensor:
    sizes = np.array([piece.shape[1] for piece in pieces])

    def drawn():
        return int(draw.choice(len(pieces), p=sizes / sizes.sum()))

    if sizes[(at := drawn())] >= length:
        start = int(draw.integers(sizes[at] - length + 1))
        return pieces[at][:, start : start + length]
    levels = torch.stack(
        [piece.square().mean().sqrt().clamp(min=1e-09) for piece in pieces]
    )
    gains, laid, made = (
        (levels.median() / levels).clamp(
            10 ** (-EVENED_DB / 20), 10 ** (EVENED_DB / 20)
        ),
        [],
        0,
    )
    while made < length + MOMENT:
        size = int(
            draw.uniform(0.5, 1.0)
            * min(length / LEAST_CUTS, MOST_OF_A_PIECE * sizes[at])
        )
        start = int(draw.integers(sizes[at] - size + 1))
        cut = pieces[at][:, start : start + size] * gains[at]
        cut = cut.flip(1) if turning and draw.random() < 0.5 else cut
        edge = min(MOMENT, size // 4)
        if laid:
            edge = min(edge, laid[-1].shape[1] // 2)
            kept, over = met(laid[-1], cut, edge)
            made += kept - laid[-1].shape[1] + size
            laid[-1] = laid[-1][:, :kept]
            cut = torch.cat((over, cut[:, edge:]), 1)
        else:
            made = size
        laid.append(cut)
        at = drawn()
    return torch.cat(laid, 1)[:, :length]


def shares(person_of: dict[str, str]) -> dict[str, float]:
    many = Counter(person_of.values())
    most = {
        person: min(MOST_OF_ONE_NOISE_PERSON, count * MOST_OF_ONE_NOISE)
        for person, count in many.items()
    }
    return {
        name: most[person] / many[person] / sum(most.values())
        for name, person in person_of.items()
    }


def noise_alone(
    clean: torch.Tensor, noise: torch.Tensor, gain: torch.Tensor
) -> torch.Tensor:
    def power(wave):
        return functional.avg_pool1d(
            from_hertz(wave, COUNTED_FROM_HZ).square().mean(0)[None, None],
            ALONE_STEPS * ALONE_STEP,
            ALONE_STEP,
            ALONE_STEPS // 2 * ALONE_STEP,
            count_include_pad=False,
        )[0, 0]

    heard, beside = (power(noise), power(clean))
    return (heard > beside * 10 ** (ALONE_OVER_DB / 10)) & (
        gain[::ALONE_STEP][: len(heard)] > 0.5
    )


def longest_s(there: torch.Tensor) -> float:
    edges = np.flatnonzero(
        np.diff(np.concatenate(([0], there.cpu().numpy().astype(int), [0])))
    )
    return float((edges[1::2] - edges[::2]).max(initial=0)) * ALONE_STEP / RATE


def true_up_to(row: dict) -> float:
    holes = (
        hertz
        for hertz, times in zip(HOLES_FROM_HZ, row.get("holes") or (), strict=False)
        if times > MOST_HOLES
    )
    return float(min(row.get("top_hz") or RATE, next(holes, RATE)))


class NoiseLesson(NoiseLaid):

    def __init__(
        self,
        clean: Recordings,
        noises: SteadyNoises,
        recipe: LessonRecipe,
        device: torch.device,
        rooms: list[torch.Tensor] | None = None,
    ) -> None:
        super().__init__(clean, noises, recipe, device, rooms)
        there = {
            kind: share
            for kind, share in recipe.under.items()
            if clean.by_kind[VOICE if kind == MIX else kind]
        }
        self.under = {
            kind: share
            for kind, share in there.items()
            if kind != MIX or clean.by_kind[SOLO] or clean.by_kind[BAND]
        }
        self.cards, self.card, self.heard = ([], None, [])

    def deal(self, steps: int, windows_s: float, seed: int) -> None:
        recipe, songs, draw = (
            self.recipe,
            self.clean.by_kind,
            np.random.default_rng([seed, 14]),
        )
        if uncounted := [kind for kind in (BREATH, LOW_END) if songs[kind]]:
            raise SystemExit(
                f"how often a second of {' and '.join(uncounted)} is heard is not counted yet"  # noqa: E501
            )
        laid = recipe.laid_bands if len(songs[SOLO]) > 1 else 0.0
        bands = {BAND: 1 - laid, LAID: laid}
        beside = {
            kind: share
            for kind, share in {SOLO: 1.0, **bands}.items()
            if songs[SOLO if kind == LAID else kind]
        }
        kinds = shuffled(parted(self.under, steps), draw)
        band, played = (
            iter(shuffled(parted(shares, kinds.count(kind)), draw))
            for kind, shares in ((BAND, bands), (MIX, beside))
        )
        parts = [
            (
                [VOICE, next(played)]
                if kind == MIX
                else [next(band)] if kind == BAND else [kind]
            )
            for kind in kinds
        ]
        fewest, most = recipe.laid_together
        sizes = [
            (
                int(draw.integers(fewest, min(most, len(songs[SOLO])) + 1))
                if part == LAID
                else 1
            )
            for some in parts
            for part in some
            if part in (SOLO, LAID)
        ]
        noisy = shuffled(
            parted(
                {
                    0: 1 - recipe.noise,
                    1: recipe.noise * (1 - recipe.two),
                    2: recipe.noise * recipe.two,
                },
                steps,
            ),
            draw,
        )
        noises = [
            Source(name, self.noises.people[name], self.noises.seconds[name])
            for name in self.noises.tracks
        ]
        sources = {kind: self.sources(kind) for kind in (VOICE, SOLO, BAND)}
        places = {
            VOICE: sum(VOICE in some for some in parts),
            SOLO: sum(sizes),
            BAND: sum(BAND in some for some in parts),
        }
        try:
            names = {
                kind: shuffled(
                    examples_of_each(
                        kind,
                        sources[kind],
                        many,
                        windows_s,
                        most_of_person=(
                            min(1.0, MOST_OF_ONE_SINGER * steps / max(1, many))
                            if kind == VOICE
                            else 1.0
                        ),
                    ),
                    draw,
                )
                for kind, many in places.items()
            }
            alone, laid_noises = (
                iter(in_places(names[SOLO], sizes, draw)),
                iter(
                    in_places(
                        shuffled(
                            examples_of_each(
                                "noises",
                                noises,
                                sum(noisy),
                                windows_s,
                                MOST_OF_ONE_NOISE,
                                MOST_OF_ONE_NOISE_PERSON,
                            ),
                            draw,
                        ),
                        noisy,
                        draw,
                    )
                ),
            )
        except TooFewSeconds as fault:
            raise SystemExit(
                f"this list cannot teach {steps} steps: {fault}"
            ) from fault
        whole = {kind: iter(names[kind]) for kind in (VOICE, BAND)}

        def sounds(part):
            return (
                (SOLO, tuple(next(alone)))
                if part in (SOLO, LAID)
                else (part, (next(whole[part]),))
            )

        self.cards = self.with_levels(
            [
                Card(
                    kind, tuple(sounds(part) for part in some), tuple(next(laid_noises))
                )
                for kind, some in zip(kinds, parts, strict=False)
            ],
            draw,
        )
        self.heard = heard_most(
            self.cards,
            [*noises, *(source for some in sources.values() for source in some)],
            windows_s,
        )

    def with_levels(self, cards: list[Card], draw: np.random.Generator) -> list[Card]:
        haze = {
            (kind, song): max(self.haze_db(row) for row in rows)
            for kind in (VOICE, SOLO, BAND)
            for song, rows in self.clean.by_kind[kind].items()
        }
        beside = {
            VOICE: 0.0,
            **dict.fromkeys((SOLO, BAND), sum(self.recipe.band_db) / 2),
        }
        lowest, highest = self.recipe.noise_db
        given = []
        for card in cards:
            if card.kind in (VOICE, MIX) and card.noises:
                own = max(
                    (
                        haze[part, name] + beside[part]
                        for part, names in card.sounds
                        for name in names
                    )
                )
                least = min(max(lowest, own + OVER_OWN_DB), highest - LOUDEST_WITHIN_DB)
                soft = card.kind == VOICE and least < SOFT_DB
                softest, loudest = (
                    (least, SOFT_DB)
                    if soft and draw.random() < SOFT_SHARE
                    else (SOFT_DB if soft else least, highest)
                )
                card = replace(  # noqa: PLW2901
                    card, level_db=float(draw.uniform(softest, loudest))
                )
            given.append(card)
        return given

    def haze_db(self, row: dict) -> float:
        wave, own = (self.clean.waves[row["file"]], self.clean.own[row["file"]])
        loud = float(loud_power(wave))
        sounds = sounding_cells(wave, loud)[: own.cells]
        return float(
            10
            * np.log10(
                np.median(own.power[RULED, : len(sounds)][:, sounds].sum(0)) / loud
                + 1e-20
            )
        )

    def sources(self, kind: str) -> list[Source]:
        found = []
        for song, rows in self.clean.by_kind[kind].items():
            if missing := [row["track"] for row in rows if "once_s" not in row]:
                raise SystemExit(
                    f"{song} {', '.join(missing)}: nobody counted its real seconds"
                )
            sounding = float(
                np.mean(
                    [
                        self.clean.sounding(row, round(seconds * RATE))
                        for row in rows
                        for seconds in np.linspace(*self.recipe.seconds, LENGTHS)
                    ]
                )
            )
            once = sum(row["once_s"] for row in rows)
            found.append(
                Source(
                    song,
                    rows[0].get("person") or song,
                    once,
                    sounding + self.recipe.without_rests * (1 - sounding),
                    OURS_COUNT if rows[0].get("set") == OURS else 1.0,
                    min(
                        {
                            name: told["most"]
                            for name, told in policy()[
                                "fills at most this share of the examples with a voice"
                            ].items()
                        }.get(f"{song} {row['track']}", 1.0)
                        for row in rows
                    ),
                )
            )
        return found

    def draw(self, draw: np.random.Generator, step: int | None = None) -> Taught:
        if self.recipe.dealt and (step is None or not self.cards):
            raise SystemExit("the cards of this lesson are not dealt yet")
        self.card = self.cards[step] if self.recipe.dealt else None
        return super().draw(draw)

    def picked(self, kind: str, draw: np.random.Generator) -> tuple[str, list[str]]:
        recipe, songs = (self.recipe, self.clean.by_kind[kind])
        if (
            kind != BAND
            or len(alone := self.clean.by_kind[SOLO]) < 2
            or draw.random() >= recipe.laid_bands
        ):
            return (
                kind,
                [
                    chosen(
                        draw,
                        {
                            song: min(
                                LONG_ENOUGH_S,
                                sum(map(self.clean.length, songs[song])) / RATE,
                            )
                            ** 0.5
                            for song in sorted(songs)
                        },
                    )
                ],
            )
        least, most = recipe.laid_together
        return (
            SOLO,
            draw.permutation(sorted(alone))[
                : int(draw.integers(least, most + 1))
            ].tolist(),
        )

    def sounding(
        self,
        kind: str,
        length: int,
        draw: np.random.Generator,
        dealt: tuple[str, tuple[str, ...]] | None = None,
    ) -> tuple[torch.Tensor, Own, float, list[str]]:
        recipe, (whose, (first, *others)) = (
            self.recipe,
            dealt or self.picked(kind, draw),
        )
        whole, own, top, names = self.filled(whose, first, length, draw)
        loud = loud_power(whole)
        for song in others:
            wave, its, ends, _ = self.filled(SOLO, song, length, draw)
            level = float(loud / loud_power(wave).clamp(min=1e-09)) * 10 ** (
                draw.uniform(*recipe.laid_db) / 10
            )
            whole, own, top, names = (
                whole + wave * level**0.5,
                own.together(its, level),
                min(top, ends),
                [*names, song],
            )
        return (whole, own, top, names)

    def filled(
        self, kind: str, song: str, length: int, draw: np.random.Generator
    ) -> tuple[torch.Tensor, Own, float, list[str]]:
        songs = self.clean.by_kind[kind]
        semitones = (
            float(draw.uniform(-self.recipe.varispeed, self.recipe.varispeed))
            if draw.random() < 0.5
            else 0.0
        )
        faster = 2 ** (semitones / 12)
        before, at, top = (math.ceil(length * faster) + 2, 0, 2.0 * RATE)
        own = Own.nothing(cells_of(before))
        wave, edge = (torch.zeros(2, before, device=self.device), int(EDGE_S * RATE))
        rise = torch.linspace(0, 1, edge, device=self.device)
        while at < before - 2 * edge:
            row = one_of(draw, songs[song])
            size = min(before - at, self.clean.length(row))
            start = self.start(row, size, draw)
            piece = self.clean.cut(row, start, size, self.device).clone()
            piece[:, :edge] *= rise
            piece[:, -edge:] *= rise.flip(0)
            wave[:, at : at + size] = piece
            own = own.beside(
                self.clean.own[row["file"]].heard_at(
                    start - at + np.arange(at // CELL, cells_of(at + size)) * CELL
                ),
                at // CELL,
            )
            top = min(top, self.clean.top_hz[row["file"]])
            at += size + int(draw.uniform(*self.recipe.rest_s) * RATE)
        wave = functional.pad(turned(wave, semitones) if semitones else wave, (0, 2))[
            :, :length
        ]
        return (
            functional.pad(wave, (0, length - wave.shape[1])),
            own.heard_at(np.arange(cells_of(length)) * CELL * faster, faster).higher(
                semitones
            ),
            top * faster,
            [song],
        )

    def closed_up(
        self, wave: torch.Tensor, own: Own, draw: np.random.Generator
    ) -> tuple[torch.Tensor, Own]:
        level = (
            wave[:, : wave.shape[1] // BLOCK * BLOCK]
            .square()
            .mean(0)
            .view(-1, BLOCK)
            .mean(1)
        )
        sounds = level > loud_power(wave) * 10 ** (
            draw.uniform(*self.recipe.without_under_db) / 10
        )
        kept = functional.max_pool1d(sounds.float()[None, None], 5, 1, 2)[0, 0] > 0
        if not kept.any():
            return (wave, own)
        begins = (kept & ~functional.pad(kept, (1, 0))[:-1]).nonzero()[:, 0].tolist()
        ends = (kept & ~functional.pad(kept, (0, 1))[1:]).nonzero()[:, 0].tolist()
        pieces, rise = ([], torch.linspace(0, 1, BLOCK // 2, device=self.device))
        for first, last in zip(begins, ends, strict=False):
            piece = wave[:, first * BLOCK : (last + 1) * BLOCK].clone()
            piece[:, : len(rise)] *= rise
            piece[:, -len(rise) :] *= rise.flip(0)
            pieces.append(piece)
        joined = torch.cat(pieces, 1)
        came_from = (
            np.resize(kept.nonzero()[:, 0].cpu().numpy(), 2 * own.cells).reshape(-1, 2)
            * BLOCK
        )
        one, other = (own.heard_at(came_from[:, half], BLOCK / CELL) for half in (0, 1))
        return (
            joined.repeat(1, -(-wave.shape[1] // joined.shape[1]))[:, : wave.shape[1]],
            one.beside(other),
        )

    def one_steady(
        self, length: int, draw: np.random.Generator, name: str
    ) -> tuple[torch.Tensor, float, str]:
        recipe = self.recipe
        semitones = (
            float(draw.uniform(-recipe.noise_varispeed, recipe.noise_varispeed))
            if draw.random() < 0.7
            else 0.0
        )
        before = math.ceil(length * 2 ** (semitones / 12)) + 2
        wave = self.noises.long(name, before, draw)
        if draw.random() < recipe.apart:
            other, turn = (self.noises.long(name, before, draw), draw.uniform(0.2, 1.0))
            wave = torch.stack(
                (wave[0], math.sqrt(1 - turn**2) * wave[0] + turn * other[-1])
            )
        wave = turned(wave.to(self.device), semitones)[:, :length]
        wave = functional.pad(wave, (0, length - wave.shape[1]))
        size = smooth_size(length)
        hertz, curve = (torch.fft.rfftfreq(size, 1 / RATE, device=self.device), 1.0)
        if draw.random() < 0.7:
            curve = tone(hertz, draw, recipe.noise_tone_db)
        if draw.random() < recipe.lows:
            curve = curve * (
                1
                + (decibels(draw.uniform(*LOWS_RISE_DB)) - 1)
                / (1 + (hertz / draw.uniform(*LOW_CORNER_HZ)) ** 6)
            )
        wave = torch.fft.irfft(torch.fft.rfft(wave, n=size) * curve, n=size)[:, :length]
        wave = wave / from_hertz(wave, COUNTED_FROM_HZ).square().mean().sqrt().clamp(
            min=1e-09
        )
        return (wave, self.noises.top_hz[name] * 2 ** (semitones / 12), name)

    def steady_noise(
        self, length: int, draw: np.random.Generator
    ) -> tuple[torch.Tensor, float, list]:
        recipe, total, top, told = (
            self.recipe,
            torch.zeros(2, length, device=self.device),
            2.0 * RATE,
            [],
        )
        if not self.card.noises if self.card else draw.random() >= recipe.noise:
            return (total, top, told)
        level = float(draw.uniform(*recipe.noise_db))
        level = (
            level
            if self.card is None or self.card.level_db is None
            else self.card.level_db
        )
        for index in range(
            len(self.card.noises) if self.card else 1 + int(draw.random() < recipe.two)
        ):
            wave, highest, name = self.one_steady(
                length,
                draw,
                (
                    self.card.noises[index]
                    if self.card
                    else chosen(draw, self.noises.share)
                ),
            )
            at = level - (float(draw.uniform(0, 15)) if index else 0.0)
            whole = at + 10 * math.log10(float(wave.square().mean()) + 1e-20)
            total += wave * decibels(at + min(0.0, MOST_WHOLE_DB - whole))
            top = min(top, highest)
            told.append([name, round(at, 1)])
        if draw.random() < recipe.moving:
            marks = torch.from_numpy(
                draw.uniform(-5, 5, max(4, length // (3 * RATE)))
            ).to(self.device, torch.float32)
            total = total * 10 ** (
                functional.interpolate(
                    marks[None, None], size=length, mode="linear", align_corners=True
                )[0]
                / 20
            )
        return (total, top, told)

    def gate(
        self, clean: torch.Tensor, loud: torch.Tensor, draw: np.random.Generator
    ) -> torch.Tensor:
        gain, recipe = (super().gate(clean, loud, draw), self.recipe)
        if recipe.silence_hisses and draw.random() < recipe.silence_hisses:
            gain = gain.clamp(min=float(decibels(-draw.uniform(*recipe.silence_db))))
        if recipe.some_rests_open and draw.random() < recipe.some_rests_open:
            for first, last in runs_of((gain < 1).cpu().numpy()):
                if draw.random() < 0.5:
                    gain[first:last] = 1
        return gain

    def tried(self, draw: np.random.Generator) -> Taught | None:  # noqa: C901, PLR0915
        recipe, kind = (
            self.recipe,
            self.card.kind if self.card else chosen(draw, self.under),
        )
        dealt = self.card.sounds if self.card else (None, None)
        length = int(draw.uniform(*recipe.seconds) * RATE)
        first = VOICE if kind == MIX else kind
        clean, own, ends, names = self.sounding(first, length, draw, dealt[0])
        told, sings = ({"kind": kind, "of": names}, first == VOICE)
        if not float(clean.abs().max()) > 0.0001:
            return None
        clean = self.as_a_singer(clean, draw) if sings else self.in_a_room(clean, draw)
        own = (
            own.echoed().louder(OWN_THROUGH_A_ROOM)
            if recipe.roomed and self.rooms
            else own
        )
        if sings and self.breaths and (draw.random() < recipe.long_breaths):
            clean, at = self.long_breaths(clean, loud_power(clean), draw)
            told["long breaths"] = at if at is None else round(at, 1)
        if draw.random() < recipe.without_rests:
            (clean, own), told["without rests"] = (
                self.closed_up(clean, own, draw),
                True,
            )
        loud = loud_power(clean)
        if sings and draw.random() < recipe.compressed:
            gain, before = (self.compressor(clean, draw), loud)
            clean = clean * gain
            loud = loud_power(clean)
            told["compressed"], through = (
                round(float(10 * torch.log10(before / loud)), 1),
                draw.random() < recipe.together,
            )
        else:
            gain, through = (None, False)
        if kind == MIX:
            played, theirs, lower, more = self.sounding(
                (
                    ""
                    if self.card
                    else one_of(
                        draw,
                        [kind for kind in (SOLO, BAND) if self.clean.by_kind[kind]],
                    )
                ),
                length,
                draw,
                dealt[1],
            )
            level = float(loud / loud_power(played).clamp(min=1e-09)) * 10 ** (
                draw.uniform(*recipe.band_db) / 10
            )
            clean, own, gain, through = (
                clean + played * level**0.5,
                own.together(theirs, level),
                None,
                False,
            )
            loud, ends, told["of"] = (
                loud_power(clean),
                min(ends, lower),
                [*names, *more],
            )
        (noise, top, told["noise"]), alone = (self.steady_noise(length, draw), None)
        top = min(top, ends)
        noise = noise * loud.sqrt()
        counted = counted_octaves(noise, own.power)
        told["asked"] = asked_while_it_sounds(counted, clean)
        if through:
            noise, told["noise too"] = (noise * gain, True)
        if told["noise"] and draw.random() < recipe.gated:
            gain = self.gate(clean, loud, draw)
            alone = (
                noise_alone(clean, noise, gain)
                if recipe.gated_alone_s and bool((gain < 0.5).any())
                else None
            )
            clean, noise, told["gated"] = (
                clean * gain,
                noise * gain,
                round(float((gain < 0.5).float().mean()), 2),
            )
        parts, size = (torch.stack((clean, noise)), smooth_size(length))
        hertz = torch.fft.rfftfreq(size, 1 / RATE, device=self.device)
        toned, dull = (draw.random() < recipe.toned, draw.random() < recipe.dull)
        if toned or dull:
            curve = tone(hertz, draw, 6.0) if toned else torch.ones_like(hertz)
            curve = (
                curve / (1 + (hertz / draw.uniform(9000, 19500)) ** 40).sqrt()
                if dull
                else curve
            )
            parts = torch.fft.irfft(torch.fft.rfft(parts, n=size) * curve, n=size)[
                ..., :length
            ]
            octave = octave_of(hertz)
            own = own.louder(
                (
                    torch.zeros(OCTAVES, device=self.device).index_add_(
                        0, octave, curve.square()
                    )
                    / octave.bincount(minlength=OCTAVES)
                )
                .cpu()
                .numpy()
            )
        if draw.random() < recipe.mono:
            parts = parts.mean(1, keepdim=True).expand(-1, 2, -1)
        level = parts.sum(0).square().mean().sqrt()
        if not float(level) > 1e-06:
            return None
        gain = float(decibels(draw.uniform(-recipe.level_db, recipe.level_db)) / level)
        clean, noise = parts * gain
        limit = np.where(
            own.known | counted,
            np.maximum(
                own.power
                * gain**2
                * 10 ** (OVER_OWN_DB / 10)
                * (RATE / 2)
                / OCTAVE_HZ[:, None],
                LEAST_LIMIT,
            ),
            np.inf,
        )
        counted, limit = (
            torch.from_numpy(values).to(self.device, torch.float32)
            for values in (counted, limit)
        )
        return Taught(
            clean,
            noise,
            counted,
            limit,
            top,
            {
                **told,
                "counted": [round(value, 2) for value in counted.mean(1).tolist()],
                "not known": [
                    round(value, 2) for value in limit.isinf().float().mean(1).tolist()
                ],
                "up to": round(min(top, RATE / 2)),
                "seconds": round(length / RATE),
            },
            alone,
        )


def sounding_cells(wave: torch.Tensor, loud: torch.Tensor | float) -> np.ndarray:
    level = functional.avg_pool1d(
        wave.square().mean(0)[None, None], CELL, ceil_mode=True
    )[0, 0]
    return (level > loud * 10 ** (-SOUNDS_WITHIN_DB / 10)).cpu().numpy()


def asked_while_it_sounds(counted: np.ndarray, clean: torch.Tensor) -> float | None:
    sounds = sounding_cells(clean, loud_power(clean))[: counted.shape[1]]
    return (
        round(float(counted[ASKED_OCTAVES, : len(sounds)][:, sounds].mean()), 3)
        if sounds.any()
        else None
    )


def listed(path: Path) -> list[dict]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    return (
        rows
        if isinstance(rows, list)
        else next(value for value in rows.values() if isinstance(value, list))
    )
