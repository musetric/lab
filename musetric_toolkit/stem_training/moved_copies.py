# ruff: noqa: PLR2004
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import re
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from musetric_toolkit.stem_sources.locations import FFPROBE
from musetric_toolkit.stem_sources.rounds.held_notes import notes_of as held_in
from musetric_toolkit.stem_sources.rounds.held_notes import summed
from musetric_toolkit.stem_sources.rounds.rebuild import Recipe as Steps
from musetric_toolkit.stem_sources.rounds.rebuild import Tools, decode, placed_source
from musetric_toolkit.stem_sources.rounds.split_roles import rest_from, rest_track
from musetric_toolkit.stem_training.coverage_probe import densest, leveled
from musetric_toolkit.stem_training.examples import as_stored, read_pinned
from musetric_toolkit.stem_training.kinds import kinds
from musetric_toolkit.stem_training.manifest import (
    CATALOG,
    WORKSPACE,
    from_workspace,
    of_the_rounds,
    say,
    setting,
)
from musetric_toolkit.stem_training.markers import wait_for_memory
from musetric_toolkit.stem_training.separate import DATA, SONGS
from musetric_toolkit.stem_training.song_unet import RATE
from musetric_toolkit.stem_training.tuning import (
    DECIDING_S,
    FINE,
    FINER,
    SOFT,
    STEP_S,
    Line,
    Run,
    cents_of,
    cut_up,
    line_of,
    movement,
    notes_of,
    periods_of,
    read_along,
    resampled,
    scale_of,
    shifts,
    smooth,
)
from musetric_toolkit.stem_training.voice_levels import FFMPEG, read, run_idle
from musetric_toolkit.stem_training.wandering import held_notes, laid_on, wanderings_of

STILL, MOVING, WANDERING = ("still", "moving", "wandering")
PINNED = CATALOG / "moved_copies.json"
SOLOS, HEARD = (
    CATALOG / "laid_solos.json",
    DATA / "first-training" / "markers" / "solo-moves.jsonl",
)
VOICES = ("dry_lead", "voices", "double_harmony", "backing")
(
    MOVING_COPIES,
    LENDERS_TRIED,
    VOICES_A_SINGER,
    TRACKS_A_BAND,
    TRACKS_THAT_WANDER,
    TRACKS_LOOKED_AT,
) = (3, 6, 2, 2, 4, 12)
(
    LENT_CENTS,
    LENT_S,
    LINES_A_LENDER,
    LEAST_LINES,
    WANDERS_CENTS,
    AIMED_CENTS,
    LENDING_MOVES,
) = ((5.5, 9.0), 0.5, 24, 4, (5.0, 10.0), 6.5, (3.0, 16.0))
SPREAD_CENTS, NEAR_CENTS, KEPT_CENTS, LENT_FROM, GOLDEN = (
    (3.0, 10.0),
    0.7,
    1.5,
    (0.7, 1.6),
    (5**0.5 - 1) / 2,
)
REACTS, LEAST_HELD_S = (
    re.compile(
        "horn|brass|sax|trumpet|trombone|tuba|clarinet|flute|oboe|bassoon|wind|organ|synth|pad|prophet|saw|operator|string|viol|cello",
        re.IGNORECASE,
    ),
    3.0,
)
LOOKED_S, LEAST_SOUNDS_S, IN_VOICE_RANGE = (14, 15.0, (100, 1100))
SAME_BAND_DB = -40.0
BESIDE_S, MOST_ALIKE = (0.05, 0.1)
SAME_NOTE_CENTS, MOST_SAME_NOTES, LEAST_TOGETHER_S = (50, 0.3, 2.0)
MOST_APART = 1.0
WINDOWS, HARMONICS, ITS_FIRST = (
    ((8192, 0, 200), (4096, 200, 400), (2048, 400, 9999)),
    24,
    0.03,
)
LEAST_ONE_NOTE, LEAST_MOVING = (0.7, 0.25)
HELD_PIECE_S, HEARD_UNDER_DB, LEAST_HEARD_S = (14, -15, 10)
NOT_A_LINE = re.compile(
    "drum|perc|tom|kick|snare|clap|chime|bass|sub|tanpura|instrumental", re.IGNORECASE
)
TAKE = re.compile("[ _-]*(l|r|c|hi|lo|\\d+)$", re.IGNORECASE)
LEAST_LINE, LEAST_WHOLE_LINE = (0.6, 0.4)
PIECE_S, SEAM_S, QUIET_S = (30.0, 0.02, 0.05)
PHRASE_S, PHRASE_PAUSE_S = ((3.0, 8.0), 0.3)
NO_VIBRATO, FROM_THE_FIRST = (1 / 6, 0.5)
PEAK_CENTS, VIBRATO_HERTZ, WANDERS = ((8, 220), (3.5, 9.0), 0.12)
STARTS_S, GROWS_S = ((0.0, 0.6), (0.05, 0.5))
DRIFT_CENTS, DRIFT_HERTZ = ((3, 40), (0.3, 3.0))
TREMBLE_CENTS, TREMBLE_HERTZ = ((1, 15), (9.0, 20.0))
GLIDE_S, WIDEST_GLIDE = ((0.015, 0.2), 800)
RISES, FALLS, BEND_CENTS, BEND_S = (0.35, 0.2, (50, 400), (0.05, 0.3))
MOST_CENTS = 900


def evenly_in_ratio(draw: np.random.Generator, low: float, high: float) -> float:
    return float(np.exp(draw.uniform(np.log(low), np.log(high))))


def wander(
    at: np.ndarray,
    hertz: tuple[float, float],
    draw: np.random.Generator,
    waves: int = 6,
) -> np.ndarray:
    rates, begins = (draw.uniform(*hertz, waves), draw.uniform(0, 2 * np.pi, waves))
    return np.sin(2 * np.pi * at[:, None] * rates + begins).sum(1) / np.sqrt(waves / 2)


Lender = tuple[str, list[np.ndarray]]


def accounts_of_others() -> re.Pattern:
    names = setting(
        "moved_copies",
        "accounts of others",
        "the accounts whose name in a file says that a guest played it",
    )
    return re.compile("|".join(map(re.escape, names)) or "(?!)", re.IGNORECASE)


class Phrase:

    def __init__(self, draw: np.random.Generator) -> None:
        self.peak = (
            0.0 if draw.random() < NO_VIBRATO else evenly_in_ratio(draw, *PEAK_CENTS)
        )
        self.hertz, self.second, self.turn = (
            draw.uniform(*VIBRATO_HERTZ),
            draw.uniform(0, 0.3),
            draw.uniform(0, 2 * np.pi),
        )
        self.from_the_first = draw.random() < FROM_THE_FIRST
        self.drift, self.tremble, self.glide = (
            evenly_in_ratio(draw, *DRIFT_CENTS),
            evenly_in_ratio(draw, *TREMBLE_CENTS),
            evenly_in_ratio(draw, *GLIDE_S),
        )
        self.rises, self.falls = (draw.random() < RISES, draw.random() < FALLS)
        self.long = draw.uniform(*PHRASE_S)


def glided(
    line: np.ndarray,
    at: np.ndarray,
    edges: list[int],
    glide: float,
    draw: np.random.Generator,
) -> np.ndarray:
    out = line.copy()
    for before, edge, after in zip(edges, edges[1:], edges[2:], strict=False):
        width = glide * draw.uniform(0.6, 1.6)
        middle = at[edge] + draw.uniform(-0.5, 0.5) * width
        first = max(before, int(np.searchsorted(at, middle - width / 2)))
        last = min(after - 1, int(np.searchsorted(at, middle + width / 2)))
        if last - first < 2 or abs(line[last] - line[first]) > WIDEST_GLIDE:
            continue
        gone = (at[first:last] - at[first]) / (at[last] - at[first])
        out[first:last] = (
            line[first] + (line[last] - line[first]) * (1 - np.cos(np.pi * gone)) / 2
        )
    return out


def moving(  # noqa: PLR0913
    run: Run,
    scale: np.ndarray,
    phrase: Phrase,
    begins: bool,
    ends: bool,
    draw: np.random.Generator,
) -> np.ndarray:
    at, cents = (run.marks / FINE, cents_of(run))
    base = cents + shifts(run, scale, SOFT)
    edges = [
        0,
        *(np.flatnonzero(np.diff(notes_of(run, cents, scale))) + 1).tolist(),
        len(cents),
    ]
    wanted = glided(base, at, edges, phrase.glide, draw)
    turned = 2 * np.pi * np.cumsum(
        phrase.hertz
        * (1 + WANDERS * wander(at, DRIFT_HERTZ, draw))
        * np.diff(at, prepend=at[0])
    ) + draw.uniform(0, 2 * np.pi)
    grown = np.empty(len(at))
    for begin, end in itertools.pairwise(edges):
        since = at[begin:end] - at[begin]
        grown[begin:end] = draw.uniform(0.5, 1.3) * (
            1
            if phrase.from_the_first
            else np.clip(
                (since - draw.uniform(*STARTS_S)) / draw.uniform(*GROWS_S), 0, 1
            )
        )
    trembling = (
        phrase.peak
        * smooth(grown, run.marks, 0.05)
        * (np.sin(turned) + phrase.second * np.sin(2 * turned + phrase.turn))
    )
    wanted = (
        wanted
        + trembling
        + phrase.drift * wander(at, DRIFT_HERTZ, draw)
        + phrase.tremble * wander(at, TREMBLE_HERTZ, draw)
    )
    if begins and phrase.rises:
        wanted -= (
            evenly_in_ratio(draw, *BEND_CENTS)
            * (1 + np.cos(np.pi * np.clip((at - at[0]) / draw.uniform(*BEND_S), 0, 1)))
            / 2
        )
    if ends and phrase.falls:
        wanted -= (
            evenly_in_ratio(draw, *BEND_CENTS)
            * (1 + np.cos(np.pi * np.clip((at[-1] - at) / draw.uniform(*BEND_S), 0, 1)))
            / 2
        )
    return np.clip(wanted - cents, -MOST_CENTS, MOST_CENTS)


def lender_of(draw: np.random.Generator, lenders: list[Lender]) -> int:
    return int(draw.integers(len(lenders)))


def moves_of(
    cut: list[Run],
    scale: np.ndarray,
    way: str,
    draw: np.random.Generator,
    lenders: list[Lender] | None = None,
) -> list[np.ndarray]:
    if way != MOVING:
        settled = [
            shifts(run, scale, SOFT) if run.voiced else np.zeros(1) for run in cut
        ]
        if way == STILL:
            return settled
        return [
            own + lent
            for own, lent in zip(
                settled,
                laid_on(cut, scale, lenders[lender_of(draw, lenders)][1], draw),
                strict=False,
            )
        ]
    sung = [at for at, run in enumerate(cut) if run.voiced]
    first = [True] * len(sung)
    phrases, begun, last = ([], 0.0, None)
    for order, at in enumerate(sung):
        start, end = (cut[at].marks[0] / FINE, cut[at].marks[-1] / FINE)
        first[order] = (
            last is None
            or start - last > PHRASE_PAUSE_S
            or start - begun > phrases[-1].long
        )
        phrases.append(Phrase(draw) if first[order] else phrases[-1])
        begun, last = (start if first[order] else begun, end)
    moves = [np.zeros(1) for _ in cut]
    for order, at in enumerate(sung):
        moves[at] = moving(
            cut[at],
            scale,
            phrases[order],
            first[order],
            order + 1 == len(sung) or first[order + 1],
            draw,
        )
    return moves


def pieces_of(wave: np.ndarray) -> list[tuple[int, int]]:
    moment = int(QUIET_S * RATE)
    power = (
        np.square(wave[:, : wave.shape[1] // moment * moment])
        .mean(0)
        .reshape(-1, moment)
        .mean(1)
    )
    long, cuts = (int(PIECE_S * RATE), [0])
    while wave.shape[1] - cuts[-1] > 1.5 * long:
        low, high = ((cuts[-1] + int(share * long)) // moment for share in (0.67, 1.33))
        cuts.append((low + int(power[low:high].argmin())) * moment + moment // 2)
    return list(zip(cuts, [*cuts[1:], wave.shape[1]], strict=False))


class Take:

    def __init__(self, wave: np.ndarray) -> None:
        margin, loudest = (int(QUIET_S * RATE), np.square(wave).max())
        self.wave, self.places, self.found = (wave, pieces_of(wave), [])
        for begin, end in self.places:
            part = wave[:, max(0, begin - margin) : min(wave.shape[1], end + margin)]
            if np.square(part).max() < 1e-07 * loudest:
                self.found.append(None)
                continue
            line = line_of(part.mean(0))
            fine = resampled(part, part.shape[1] * FINER).astype(np.float32)
            self.found.append(
                (fine, cut_up(fine.mean(0), line), line.voiced.sum(), line.sounds.sum())
            )
        kept = [one for one in self.found if one]
        sings = float(sum(one[2] for one in kept) / max(sum(one[3] for one in kept), 1))
        sung = [run for one in kept for run in one[1] if run.voiced]
        self.told, self.sings = (
            {"line": round(sings, 3)},
            sings >= LEAST_WHOLE_LINE and bool(sung),
        )
        if self.sings:
            self.scale = scale_of(
                np.concatenate(
                    [smooth(cents_of(run), run.marks, DECIDING_S) for run in sung]
                ),
                np.concatenate([periods_of(run) for run in sung]),
            )
            self.told["held_whole_s"] = round(
                sum(
                    float(run.marks[kept[-1]] - run.marks[kept[0]]) / FINE
                    for run in sung
                    for kept in held_notes(run, self.scale)
                ),
                1,
            )
            self.told["sung_seconds"] = round(
                float(sum(run.marks[-1] - run.marks[0] for run in sung)) / FINE, 1
            )

    def copy(
        self, way: str, seed: int, lenders: list[Lender] | None = None
    ) -> np.ndarray:
        wave, seam, margin = (self.wave, int(SEAM_S * RATE), int(QUIET_S * RATE))
        out = np.zeros_like(wave)
        for number, ((begin, end), one) in enumerate(
            zip(self.places, self.found, strict=False)
        ):
            start, stop = (max(0, begin - margin), min(wave.shape[1], end + margin))
            part = wave[:, start:stop]
            if one:
                fine, cut = one[:2]
                part = resampled(
                    read_along(
                        fine,
                        cut,
                        moves_of(
                            cut,
                            self.scale,
                            way,
                            np.random.default_rng([seed, number]),
                            lenders,
                        ),
                    ),
                    stop - start,
                )
            shown = np.ones(stop - start)
            if begin:
                shown[: begin - start - seam // 2] = 0
                shown[begin - start - seam // 2 : begin - start + seam - seam // 2] = (
                    np.arange(seam) + 0.5
                ) / seam
            if end < wave.shape[1]:
                shown[end - start - seam // 2 : end - start + seam - seam // 2] = (
                    1 - (np.arange(seam) + 0.5) / seam
                )
                shown[end - start + seam - seam // 2 :] = 0
            out[:, start:stop] += part * shown
        return out * np.sqrt(np.square(wave).mean() / np.square(out).mean())

    def lent_by(self, seed: int, lenders: list[Lender]) -> list[str]:
        return sorted(
            {
                lenders[lender_of(np.random.default_rng([seed, number]), lenders)][0]
                for number, one in enumerate(self.found)
                if one
            }
        )

    def lent(
        self, seeds: list[int], lenders: list[Lender], wanted: int
    ) -> list[tuple[np.ndarray, dict[str, float]]]:
        strong, weak = ([], [])
        for seed in seeds:
            one = self.copy(WANDERING, seed, lenders)
            told = {**moves_told(one), "lent_by": self.lent_by(seed, lenders)}
            if WANDERS_CENTS[0] <= told.get("moves", 0.0) <= WANDERS_CENTS[1]:
                (strong if told["moves"] >= AIMED_CENTS else weak).append((one, told))
            if len(strong) == wanted:
                break
        return (strong + weak)[:wanted]

    def lent_near(
        self, seeds: list[int], lenders: list[Lender], wanted: float
    ) -> tuple[np.ndarray, dict[str, float]] | None:
        best, aim = (None, wanted)
        for seed in seeds:
            fitted = fitted_to(aim, lenders)
            if not fitted:
                break
            one = self.copy(WANDERING, seed, fitted)
            told = {
                **moves_told(one),
                "wanted": round(wanted, 2),
                "lent_by": self.lent_by(seed, fitted),
            }
            if not told.get("held_s"):
                return None
            off = abs(told["moves"] - wanted)
            if best is None or off < abs(best[1]["moves"] - wanted):
                best = (one, told)
            if off <= NEAR_CENTS:
                break
            aim = float(np.clip(aim * wanted / told["moves"], *SPREAD_CENTS))
        return best if best and abs(best[1]["moves"] - wanted) <= KEPT_CENTS else None


def copies(
    wave: np.ndarray, wanted: list[tuple[str, int]], lenders: list[Lender] | None = None
) -> tuple[list[np.ndarray], dict]:
    take = Take(wave)
    return (
        [take.copy(way, seed, lenders) for way, seed in wanted] if take.sings else [],
        take.told,
    )


def one_note(mono: np.ndarray, line: Line) -> float:
    whole = one = 0.0
    for size, low, high in WINDOWS:
        middles = line.at * RATE
        at = middles[
            line.voiced
            & (line.hertz >= low)
            & (line.hertz < high)
            & (middles >= size)
            & (middles < len(mono) - size)
        ][::2]
        hertz = line.hertz[
            line.voiced
            & (line.hertz >= low)
            & (line.hertz < high)
            & (middles >= size)
            & (middles < len(mono) - size)
        ][::2]
        bins, window = (np.fft.rfftfreq(size, 1 / RATE), np.hanning(size))
        for begins, followed in zip(
            np.array_split(at.astype(int) - size // 2, len(at) // 256 + 1),
            np.array_split(hertz, len(at) // 256 + 1),
            strict=False,
        ):
            power = np.square(
                np.abs(np.fft.rfft(mono[begins[:, None] + np.arange(size)] * window))
            )
            power[:, bins < 50] = 0
            number = np.rint(bins / followed[:, None])
            near = (
                (
                    np.abs(bins - number * followed[:, None])
                    < np.maximum(2 * RATE / size, 0.03 * number * followed[:, None])
                )
                & (number >= 1)
                & (number <= HARMONICS)
            )
            harmonics = np.stack(
                [
                    (power * (near & (number == which))).sum(1)
                    for which in range(1, HARMONICS + 1)
                ],
                1,
            )
            notes = np.stack(
                [harmonics[:, which - 1 :: which].sum(1) for which in range(1, 7)], 1
            )
            one += np.where(harmonics[:, :6] < ITS_FIRST * notes, 0, notes).max(1).sum()
            whole += power.sum()
    return float(one / whole) if whole else 0.0


def held_told(mono: np.ndarray) -> dict[str, float]:
    size = HELD_PIECE_S * RATE
    told = summed(
        [
            note
            for begin in range(0, len(mono), size)
            for note in held_in(
                mono[begin : begin + size].astype(np.float64), begin / RATE
            )
        ]
    )
    return {
        "held_whole_s": round(told["held_s"], 1),
        "moving_share": (
            round(told["moving_s"] / told["held_s"], 3) if told["held_s"] else 0.0
        ),
    }


def heard_in(own: np.ndarray, mix: np.ndarray) -> str:
    seconds = min(own.shape[1], mix.shape[1]) // RATE
    one, whole = (
        np.square(wave[:, : seconds * RATE]).mean(0).reshape(seconds, RATE).mean(1)
        for wave in (own, mix)
    )
    return "".join(
        (
            (
                "1"
                if part > 1e-09 and part > together * 10 ** (HEARD_UNDER_DB / 10)
                else "0"
            )
            for part, together in zip(one, whole, strict=False)
        )
    )


def seed_of(*about: str) -> int:
    return int(hashlib.sha256(" ".join(about).encode()).hexdigest()[:8], 16)


def moves_told(wave: np.ndarray) -> dict[str, float]:
    told = movement(
        densest(torch.from_numpy(wave.astype(np.float32)), LOOKED_S).double().numpy()
    )
    return (
        {
            key: round(told[key], 3)
            for key in ("moves", "vibrato", "rate", "change", "held_s")
        }
        if told
        else {}
    )


def kept(folder: Path, name: str, wave: np.ndarray) -> dict[str, str]:
    path = folder / f"{name}.flac"
    if len(wave) > 1:
        sf.write(path, wave.T, RATE, subtype="PCM_24")
    else:
        sf.write(path, as_stored(wave.T).numpy()[0], RATE, subtype="PCM_16")
    return {
        "file": path.relative_to(DATA).as_posix(),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def lender_told(job: dict) -> dict:
    run_idle()
    wave, lines = (read(DATA / job["file"]).double().numpy(), [])
    for begin, end in pieces_of(wave):
        piece = wave[:, begin:end]
        if np.square(piece).max() > 1e-07:
            lines += [
                line
                for line in wanderings_of(piece)
                if len(line) * STEP_S >= LENT_S
                and LENT_CENTS[0] <= np.median(np.abs(line)) <= LENT_CENTS[1]
            ]
    chosen = np.random.default_rng(seed_of(job["file"])).permutation(len(lines))[
        :LINES_A_LENDER
    ]
    return {
        **job,
        "found": len(lines),
        "lines": [np.round(lines[at], 1).tolist() for at in sorted(chosen)],
    }


def lenders_in(folder: Path, between: tuple[float, float] = LENT_CENTS) -> list[Lender]:
    by_kind = {}
    for row in rows_of(folder / "lenders.jsonl"):
        lines = [
            np.array(line)
            for line in row["lines"]
            if between[0] <= np.median(np.abs(line)) <= between[1]
        ]
        if len(lines) >= LEAST_LINES:
            by_kind.setdefault(row["kind"], []).append(
                (f"{row['kind']} {row['who']}", lines)
            )
    many = max(map(len, by_kind.values()))
    return [own[at % len(own)] for own in by_kind.values() for at in range(many)]


def fitted_to(cents: float, lenders: list[Lender]) -> list[Lender]:
    fitted = []
    for who, lines in lenders:
        strays = [float(np.median(np.abs(line))) for line in lines]
        near = [
            at
            for at, strayed in enumerate(strays)
            if LENT_FROM[0] * cents <= strayed <= LENT_FROM[1] * cents
        ]
        if len(near) >= LEAST_LINES:
            fitted.append(
                (
                    who,
                    [
                        lines[at] * cents / np.median([strays[at] for at in near])
                        for at in near
                    ],
                )
            )
    return fitted


def wanted_of(number: int) -> float:
    return SPREAD_CENTS[0] + (SPREAD_CENTS[1] - SPREAD_CENTS[0]) * (
        (number + 0.5) * GOLDEN % 1
    )


def test_players() -> set[str]:
    rows = [json.loads(line) for line in HEARD.read_text(encoding="utf-8").splitlines()]
    return {row["player"] for row in rows if row["kind"] != "voice"}


def recipes(names: set[str]) -> dict[str, tuple[dict, dict, dict]]:
    found = {}
    for path in of_the_rounds("recipe.json"):
        recipe, roles = (
            json.loads(path.read_text(encoding="utf-8")),
            path.with_name("roles.json"),
        )
        rest = (
            {
                song["id"]: rest_from(song)
                for song in json.loads(roles.read_text(encoding="utf-8")).get(
                    "songs", ()
                )
                if rest_from(song)
            }
            if roles.exists()
            else {}
        )
        for clip in recipe["clips"]:
            if clip["id"] in rest:
                clip = {  # noqa: PLW2901
                    **clip,
                    "tracks": [
                        rest_track(one, rest[clip["id"]]) for one in clip["tracks"]
                    ],
                }
            for track in clip.get("tracks", ()):
                if (
                    clip["id"] in names
                    and track["name"] == "instrumental"
                    and (len(track["sources"]) > 1)
                ):
                    found[clip["id"]] = (recipe, clip, track)
    return found


def files_of_band(recipe: dict, clip: dict, track: dict) -> list[str]:
    sung = {
        source["path"]
        for other in clip["tracks"]
        if other["name"] != track["name"]
        for source in other["sources"]
    }
    base = (WORKSPACE / recipe["data_folder"]).relative_to(DATA).as_posix()
    own = [source["path"] for source in track["sources"]]
    taken_away = any(np.min(source.get("gain", 1.0)) < 0 for source in track["sources"])
    return [] if taken_away or sung & set(own) else [f"{base}/{path}" for path in own]


def alike(one: np.ndarray, other: np.ndarray) -> float:
    one, other = (wave.mean(0) - wave.mean() for wave in (one, other))
    size = 2 ** int(np.ceil(np.log2(2 * len(one))))
    told = np.fft.irfft(np.fft.rfft(one, size) * np.fft.rfft(other, size).conj(), size)
    near = int(BESIDE_S * RATE)
    return float(
        np.abs(np.concatenate((told[:near], told[-near:]))).max()
        / np.sqrt(np.square(one).sum() * np.square(other).sum() + 1e-12)
    )


def same_notes(one: Line, other: Line) -> tuple[float, float, float]:
    count = min(len(one.at), len(other.at))
    notes = [
        np.where(
            line.voiced[:count],
            1200 * np.log2(np.maximum(line.hertz[:count], 1)),
            np.nan,
        )
        for line in (one, other)
    ]

    def share(shift: int) -> tuple[float, int]:
        apart = notes[0] - np.roll(notes[1], shift)
        both = ~np.isnan(apart)
        return (
            (
                float((np.abs(apart[both]) < SAME_NOTE_CENTS).mean())
                if both.any()
                else 0.0
            ),
            int(both.sum()),
        )

    here, together = share(0)
    return (
        here,
        float(
            np.mean(
                [share(int(seconds / STEP_S))[0] for seconds in (7, 11, 17, 23, 31)]
            )
        ),
        together * STEP_S,
    )


def beside_voices(
    own: np.ndarray, line: Line, voices: dict[str, tuple[np.ndarray, Line]]
) -> dict[str, dict[str, float]]:
    told = {}
    for stem, (wave, sung) in voices.items():
        here, by_chance, together = same_notes(line, sung)
        told[stem] = {
            "correlation": round(alike(own, wave), 4),
            "same_notes": round(here, 3),
            "by_chance": round(by_chance, 3),
            "together_s": round(together, 1),
        }
    return told


def is_no_voice(told: dict[str, dict[str, float]]) -> bool:
    return all(
        one["correlation"] < MOST_ALIKE
        and (
            one["together_s"] < LEAST_TOGETHER_S
            or one["same_notes"] - one["by_chance"] < MOST_SAME_NOTES
        )
        for one in told.values()
    )


def track_told(job: dict) -> dict:
    run_idle()
    wave = read(DATA / job["file"])
    power = wave.square().mean(0).unfold(0, RATE // 50, RATE // 50).mean(1)
    if float(power.max()) < 1e-07:
        return {**job, "sounds": 0.0, "line": 0.0}
    part = leveled(densest(wave, LOOKED_S)).double().numpy()
    line = line_of(part.mean(0))
    told = {
        **job,
        "sounds": round(float((power > power.max() * 0.001).sum()) / 50, 1),
        "line": round(float(line.voiced.sum() / max(line.sounds.sum(), 1)), 3),
        "hertz": (
            round(float(np.median(line.hertz[line.voiced]))) if line.voiced.any() else 0
        ),
    }
    return told | (moves_told(part) if told["line"] >= LEAST_LINE else {})


def solo_made(job: dict) -> dict:
    run_idle()
    wave = read(DATA / job["file"]).mean(0, keepdim=True).numpy()
    alone = round(one_note(wave[0], line_of(wave[0])), 3)
    if alone < LEAST_ONE_NOTE:
        return {**job, "of": job["sha256"], "one_note": alone, "copies": []}
    take, ways, folder = (Take(wave), [], Path(job["into"]))
    if take.sings:
        moving = [
            take.copy(MOVING, seed_of(job["name"], str(number)))
            for number in range(MOVING_COPIES)
        ]
        made = [
            (STILL, "", take.copy(STILL, 0), {}),
            *(
                (MOVING, f"-{number + 1}", one, held_told(one[0]))
                for number, one in enumerate(moving)
            ),
        ]
        made += [
            (WANDERING, f"-{number + 1}", one, {"lent_by": told["lent_by"]})
            for number, (one, told) in enumerate(
                take.lent(
                    [
                        seed_of(job["name"], str(number), WANDERING)
                        for number in range(LENDERS_TRIED)
                    ],
                    lenders_in(folder.parent),
                    MOVING_COPIES,
                )
            )
        ]
        ways = [
            {
                "way": way,
                **kept(folder, f"{job['name']}-{way}{number}", one),
                **moves_told(one),
                **held,
            }
            for way, number, one, held in made
        ]
    good = [
        way
        for way in ways
        if way["way"] != MOVING or way["moving_share"] >= LEAST_MOVING
    ]
    return {
        **job,
        "of": job["sha256"],
        "one_note": alone,
        "before": moves_told(wave),
        **take.told,
        "copies": good if len(good) > 1 else [],
        "made": ways,
    }


def voice_made(job: dict) -> dict:
    run_idle()
    wave = (
        as_stored(read_pinned(DATA, job["pinned"])[0])
        .numpy()
        .astype(np.float32)
        .mean(0, keepdims=True)
        / 32767
    )
    made, told = copies(wave, [(STILL, 0)])
    return {
        **job,
        "of": job["pinned"]["sha256"],
        **told,
        "copies": [
            {
                "way": STILL,
                **kept(Path(job["into"]), f"{job['song']}-{job['stem']}-{STILL}", one),
                **moves_told(one),
            }
            for one in made
        ],
    }


def band_made(job: dict) -> dict:  # noqa: C901, PLR0912, PLR0915
    run_idle()
    recipe, clip, track = recipes({job["song"]})[job["song"]]
    steps, tools, base = (
        Steps(recipe),
        Tools(FFMPEG, FFPROBE),
        from_workspace(recipe["data_folder"]),
    )
    band = (
        as_stored(read_pinned(DATA, job["pinned"])[0]).numpy().astype(np.float32)
        / 32767
    )
    whole, chosen = (np.zeros_like(band), {})
    for source in track["sources"]:
        samples = decode(
            tools,
            steps,
            base / source["path"],
            source.get("read_as_rate"),
            source.get("side"),
        )
        placed = placed_source(
            np.repeat(samples, 2, axis=1) if samples.shape[1] == 1 else samples,
            source,
            clip["samples"],
        ).T.astype(np.float32)[:, : band.shape[1]]
        whole[:, : placed.shape[1]] += placed
        if any(file.endswith(source["path"]) for file in job["tracks"]):
            chosen[source["path"]] = np.pad(
                placed, ((0, 0), (0, band.shape[1] - placed.shape[1]))
            )
    scale = float((whole * band).sum() / np.square(whole).sum())
    apart = float(
        10
        * np.log10(
            np.square(band - scale * whole).sum() / np.square(band).sum() + 1e-12
        )
    )
    told = {
        **job,
        "of": job["pinned"]["sha256"],
        "scale": round(scale, 6),
        "apart_db": round(apart, 1),
    }
    if apart > SAME_BAND_DB:
        return {**told, "copies": []}
    del whole
    voices = {
        stem: as_stored(read_pinned(DATA, pinned)[0]).numpy().astype(np.float32) / 32767
        for stem, pinned in job["voices"].items()
    }
    mix = band.copy()
    for wave in voices.values():
        mix[:, : wave.shape[1]] += wave[:, : mix.shape[1]]
    heard = {path: heard_in(scale * own, mix) for path, own in chosen.items()}
    voices = {stem: (wave, line_of(wave.mean(0))) for stem, wave in voices.items()}
    lenders = lenders_in(Path(job["into"]).parent, (0.0, LENT_CENTS[1]))
    ways, tracks, wanted = (
        {STILL: 0, MOVING: 0, WANDERING: 0},
        {},
        sorted(
            (path for file in job["tracks"] for path in chosen if file.endswith(path)),
            key=lambda path: (
                not REACTS.search(Path(path).stem),
                -heard[path].count("1"),
            ),
        ),
    )
    for path in wanted:
        moved = sum("moving" in track for track in tracks.values())
        if sum(STILL in track for track in tracks.values()) == TRACKS_THAT_WANDER:
            break
        own, tracks[path] = (chosen[path], {"heard": heard[path]})
        if heard[path].count("1") < LEAST_HEARD_S:
            continue
        followed = line_of(own.mean(0))
        tracks[path]["one_note"] = round(one_note(own.mean(0), followed), 3)
        if tracks[path]["one_note"] < LEAST_ONE_NOTE:
            continue
        tracks[path]["beside"] = beside_voices(own, followed, voices)
        if not is_no_voice(tracks[path]["beside"]):
            continue
        take = Take(own)
        if not take.sings:
            tracks[path] |= take.told
            continue
        still, looks = (take.copy(STILL, 0), {})
        given, tracks[path]["before"] = (
            {STILL: (still, moves_told(still))},
            moves_told(own),
        )
        if moved < TRACKS_A_BAND:
            one = take.copy(MOVING, seed_of(job["song"], path))
            looks = {**moves_told(one), **held_told(one.mean(0))}
            if looks["moving_share"] >= LEAST_MOVING:
                given[MOVING] = (one, looks)
        if (
            REACTS.search(Path(path).stem)
            or job["held_s"].get(Path(path).name, 0) >= LEAST_HELD_S
        ):
            wanted_here = wanted_of(
                TRACKS_THAT_WANDER * job["number"]
                + sum(WANDERING in track for track in tracks.values())
            )
            if lent := take.lent_near(
                [
                    seed_of(job["song"], path, str(number))
                    for number in range(LENDERS_TRIED)
                ],
                lenders,
                wanted_here,
            ):
                given[WANDERING] = lent
        tracks[path] |= take.told
        if len(given) < 2:
            tracks[path]["too_still"] = {STILL: given[STILL][1], MOVING: looks}
            continue
        tracks[path] |= {way: told for way, (_, told) in given.items()}
        for way, previous in ways.items():
            ways[way] = previous + scale * (
                given.get(way, given[STILL])[0] - own
            ).astype(np.float32)
    told["tracks"] = tracks
    if not any(STILL in track for track in tracks.values()):
        return {**told, "copies": []}
    made = []
    for way, added in ways.items():
        if not any(way in track for track in tracks.values()):
            continue
        file = kept(Path(job["into"]), f"{job['song']}-{way}", band + added)
        stored = as_stored(read_pinned(DATA, file)[0]).numpy().astype(np.float32)
        full = np.abs(band + added) >= 1
        off = np.abs(stored - 32767 * (band + added))[~full]
        made.append(
            {
                "way": way,
                **file,
                "off_steps": round(float(off.max()), 2),
                "full_samples": int(full.sum()),
            }
        )
    return {
        **told,
        "copies": made if all(one["off_steps"] <= MOST_APART for one in made) else [],
        "made": made,
    }


def worked(  # noqa: PLR0913
    jobs: list[dict], work, name, out: Path, workers: int, until: float
) -> list[dict]:
    done = (
        {
            name(row): row
            for row in map(json.loads, out.read_text(encoding="utf-8").splitlines())
        }
        if out.exists()
        else {}
    )
    with (
        ProcessPoolExecutor(workers) if workers > 1 else ThreadPoolExecutor(1) as pool,
        out.open("a", encoding="utf-8", newline="\n") as file,
    ):
        waiting, left = ({}, [job for job in jobs if name(job) not in done])
        while left or waiting:
            while left and len(waiting) < workers and (time.monotonic() < until):
                wait_for_memory(until)
                job = left.pop(0)
                waiting[pool.submit(work, job)] = job
            if not waiting:
                break
            ended = next(as_completed(waiting))
            waiting.pop(ended)
            row = ended.result()
            done[name(row)] = row
            file.write(json.dumps(row) + "\n")
            file.flush()
            say(time.strftime("%H:%M:%S"), json.dumps(row)[:400], flush=True)
    return [done[name(job)] for job in jobs if name(job) in done]


def rows_of(path: Path) -> list[dict]:
    return (
        [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        if path.exists()
        else []
    )


def pinned_list(folder: Path) -> dict:
    solos, voices, bands = (
        sorted(
            (row for row in rows_of(folder / f"{what}.jsonl") if row["copies"]),
            key=lambda row: row.get("name", row["song"]),
        )
        for what in ("solos", "voices", "bands")
    )

    def of_way(row, way):
        return [
            {key: copy[key] for key in ("file", "sha256")}
            for copy in row["copies"]
            if copy["way"] == way
        ]

    by_song = {}
    for row in voices:
        by_song.setdefault(row["song"], {})[row["stem"]] = {
            "of": row["of"],
            "ways": {STILL: of_way(row, STILL)[0]},
        }
    return {
        "solos": [
            {
                **{key: row[key] for key in ("name", "kind", "player", "song", "of")},
                "ways": {
                    way: files
                    for way in (STILL, MOVING, WANDERING)
                    if (files := of_way(row, way))
                },
            }
            for row in solos
        ],
        "voices": by_song,
        "bands": {
            row["song"]: {
                "of": row["of"],
                "tracks": [
                    path for path, told in row["tracks"].items() if STILL in told
                ],
                "ways": {
                    way: files[0]
                    for way in (STILL, MOVING, WANDERING)
                    if (files := of_way(row, way))
                },
            }
            for row in bands
        },
    }


def main(argv: list[str] | None = None) -> None:  # noqa: C901, PLR0912
    parser = argparse.ArgumentParser(
        description=(
            "Make, ahead of a training, copies of instruments "
            "that move like a voice, and copies that have been "
            "through the same code and stay still. What moves "
            "gets a vibrato, a drift, a tremble and glides from "
            "note to note, drawn anew for every phrase; a still "
            "copy is only set onto the notes of its scale, as a "
            "moving one is. The truth of both is what they were "
            "before: an instrument."
        )
    )
    parser.add_argument(
        "what",
        choices=("tracks", "lenders", "solos", "voices", "bands", "pin"),
        help=(
            "tracks: follow the line of every single file behind "
            "the bands. lenders: the wandering of held notes, "
            "from played files and from singers of the training. "
            "solos: the solos to be laid, still, moving and with "
            "a lent wandering. voices: the voices that are laid "
            "beside them, still. bands: the bands made again with "
            "their own files still, with two of them moving, and "
            "with a lent wandering in all. pin: the list of all "
            "that was made, for the training"
        ),
    )
    parser.add_argument(
        "songs",
        type=lambda told: set(told.split(",")),
        help="the songs of the training",
    )
    parser.add_argument(
        "--write",
        type=Path,
        required=True,
        help="folder under the data for the files and the lists",
    )
    parser.add_argument(
        "--first",
        type=lambda told: set(told.split(",")),
        default=set(),
        help="songs whose bands are made before the others",
    )
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--minutes", type=float, default=240)
    args = parser.parse_args(argv)
    run_idle()
    listed = {
        song["song"]: song
        for song in json.loads(SONGS.read_text(encoding="utf-8"))
        if song["song"] in args.songs
    }
    until, folder, out = (
        time.monotonic() + 60 * args.minutes,
        args.write / args.what,
        args.write / f"{args.what}.jsonl",
    )
    if args.what == "pin":
        PINNED.write_text(
            json.dumps(pinned_list(args.write), indent=1) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        return
    folder.mkdir(parents=True, exist_ok=True)
    tested = test_players()
    bands = recipes(set(listed))
    if args.what == "tracks":
        jobs = [
            {"song": song, "file": file}
            for song in bands
            for file in files_of_band(*bands[song])
        ]
        worked(jobs, track_told, lambda row: row["file"], out, args.workers, until)
    elif args.what == "lenders":
        players = {
            row["song"]: {player for own in row["band"].values() for player in own}
            for row in kinds()["songs"]
        }
        allowed = {
            file
            for song in bands
            if not players.get(song, set()) & tested
            for file in files_of_band(*bands[song])
        }
        jobs = [
            {"who": row["song"], "file": row["file"], "kind": "played"}
            for row in rows_of(args.write / "tracks.jsonl")
            if row["file"] in allowed
            and row["line"] >= LEAST_LINE
            and (row["hertz"] >= IN_VOICE_RANGE[0])
            and (LENDING_MOVES[0] <= row.get("moves", 0) <= LENDING_MOVES[1])
            and (not NOT_A_LINE.search(Path(row["file"]).stem))
        ]
        jobs += [
            {"who": solo["player"], "file": solo["file"], "kind": "played"}
            for solo in json.loads(SOLOS.read_text(encoding="utf-8"))
            if solo["player"] not in tested
        ]
        by_singer = {}
        for song in sorted(listed.values(), key=lambda song: seed_of(song["song"])):
            if "dry_lead" in song["stems"]:
                by_singer.setdefault(song["singer"], song)
        jobs += [
            {"who": singer, "file": song["stems"]["dry_lead"]["file"], "kind": "sung"}
            for singer, song in sorted(by_singer.items())
        ]
        worked(jobs, lender_told, lambda row: row["file"], out, args.workers, until)
    elif args.what == "solos":
        jobs = [
            {**solo, "into": str(folder)}
            for solo in json.loads(SOLOS.read_text(encoding="utf-8"))
            if solo["player"] not in tested
        ]
        worked(jobs, solo_made, lambda row: row["name"], out, args.workers, until)
    elif args.what == "voices":
        jobs, by_singer = ([], {})
        for song in listed.values():
            for stem in VOICES:
                if song["stems"].get(stem, {}).get("sounds", 0) >= LEAST_SOUNDS_S:
                    by_singer.setdefault(song["singer"], []).append(
                        {
                            "song": song["song"],
                            "stem": stem,
                            "singer": song["singer"],
                            "pinned": song["stems"][stem],
                            "into": str(folder),
                        }
                    )
        for _singer, own in sorted(by_singer.items()):
            jobs += sorted(own, key=lambda job: seed_of(job["song"], job["stem"]))[
                :VOICES_A_SINGER
            ]
        worked(
            jobs,
            voice_made,
            lambda row: f"{row['song']} {row['stem']}",
            out,
            args.workers,
            until,
        )
    else:
        players = {
            row["song"]: {player for own in row["band"].values() for player in own}
            for row in kinds()["songs"]
        }
        theirs, jobs = accounts_of_others(), []
        for song in sorted(bands, key=lambda song: (song not in args.first, song)):
            own = files_of_band(*bands[song])
            tracks = [
                row
                for row in map(
                    json.loads,
                    (args.write / "tracks.jsonl")
                    .read_text(encoding="utf-8")
                    .splitlines(),
                )
                if row["song"] == song and row["file"] in own
            ]
            fit = [
                row["file"]
                for row in tracks
                if row["line"] >= LEAST_LINE
                and row["sounds"] >= LEAST_SOUNDS_S
                and (IN_VOICE_RANGE[0] <= row["hertz"] <= IN_VOICE_RANGE[1])
                and (not NOT_A_LINE.search(Path(row["file"]).stem))
                and (not theirs.search(row["file"]))
            ]
            chosen = {}
            for file in sorted(fit, key=lambda file: seed_of(song, file)):
                chosen.setdefault(TAKE.sub("", Path(file).stem), file)
            if chosen and (not players.get(song, set()) & tested):
                jobs.append(
                    {
                        "song": song,
                        "number": len(jobs),
                        "tracks": sorted(
                            chosen.values(),
                            key=lambda file: not REACTS.search(Path(file).stem),
                        )[:TRACKS_LOOKED_AT],
                        "held_s": {
                            Path(row["file"]).name: row.get("held_s", 0)
                            for row in tracks
                        },
                        "of_tracks": len(fit),
                        "pinned": listed[song]["stems"]["instrumental"],
                        "voices": {
                            stem: listed[song]["stems"][stem]
                            for stem in VOICES
                            if stem in listed[song]["stems"]
                        },
                        "into": str(folder),
                    }
                )
        worked(jobs, band_made, lambda row: row["song"], out, args.workers, until)


if __name__ == "__main__":
    main()
