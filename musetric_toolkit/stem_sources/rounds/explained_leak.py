# ruff: noqa: PLR0913, PLR2004
from __future__ import annotations

import argparse
import itertools
import json
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly
from scipy.stats import chi2

from musetric_toolkit.stem_sources.locations import probe_for
from musetric_toolkit.stem_sources.output import emit
from musetric_toolkit.stem_sources.rounds import rebuild

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(name, "1")
RATE, SOURCE_RATE = (16000, 44100)
STEP = 512
WINDOWS = (4096, 8192)
UNDER_VOICE_DB = 25.0
SILENCE, SOUNDS = (1e-05, 0.001)
EDGES_HZ = (
    60,
    80,
    100,
    125,
    160,
    200,
    250,
    300,
    400,
    500,
    630,
    800,
    1000,
    1250,
    1600,
    2000,
    2500,
    3000,
    4000,
    5000,
    6300,
    7500,
)
WIDE_HZ = (60, 300, 1000, 3000, 7500)
CELL_S = 0.75
FLOOR = 0.1
BEST = 0.75
LEAST_S = 3.0
LEAST_DB = -80.0
MOST_REFERENCES, FRAMES_FOR_ONE = (24, 6)
STRETCH = 24
FAINT_DB = -50.0
SAME_RECORDING = 0.3
SHIFTS_S = (7.3, -11.9, 17.1)
CHUNK = 128
VOICES = ("dry_lead", "double_harmony", "backing", "voices")
BAND = "instrumental"


def told(ratio: np.ndarray | float) -> np.ndarray | float:
    return 10 * np.log10(np.maximum(ratio, 1e-20))


def by_ear(hertz: np.ndarray) -> np.ndarray:
    square = hertz**2
    curve = (
        12194**2
        * square**2
        / (
            (square + 20.6**2)
            * np.sqrt((square + 107.7**2) * (square + 737.9**2))
            * (square + 12194**2)
        )
    )
    return (curve * 10**0.1) ** 2


@dataclass(frozen=True)
class Grid:
    size: int

    @property
    def hop(self) -> int:
        return self.size // 2

    @property
    def hertz(self) -> np.ndarray:
        whole = np.fft.rfftfreq(self.size, 1 / RATE)
        return whole[self.used]

    @property
    def used(self) -> slice:
        whole = np.fft.rfftfreq(self.size, 1 / RATE)
        return slice(
            int(np.searchsorted(whole, EDGES_HZ[0])),
            int(np.searchsorted(whole, EDGES_HZ[-1])),
        )

    @property
    def starts(self) -> np.ndarray:
        return np.searchsorted(self.hertz, EDGES_HZ[:-1])

    @property
    def widths(self) -> np.ndarray:
        return np.diff(np.append(self.starts, len(self.hertz)))

    def spectra(
        self, wave: np.ndarray, frames: np.ndarray, late: int = 0
    ) -> np.ndarray:
        window = np.hanning(self.size + 1)[:-1].astype(np.float32)
        side = self.size + abs(late)
        padded = np.pad(wave, (side, side))
        begin = frames * self.hop - late + side
        return np.stack(
            [
                np.fft.rfft(padded[at : at + self.size] * window)[self.used]
                for at in begin
            ]
        ).astype(np.complex64)

    def by_band(self, power: np.ndarray) -> np.ndarray:
        return np.add.reduceat(power * by_ear(self.hertz), self.starts, 1)


def quiet_steps(wave: np.ndarray) -> tuple[np.ndarray, float]:
    count = len(wave) // STEP
    level = np.sqrt((wave[: count * STEP].reshape(count, STEP) ** 2).mean(1))
    long = np.sqrt(np.convolve(level**2, np.ones(8) / 8, "same"))
    loud = (
        float(np.percentile(long[long > SOUNDS], 90))
        if (long > SOUNDS).any()
        else float(long.max(initial=0))
    )
    return ((level > SILENCE) & (level < loud * 10 ** (-UNDER_VOICE_DB / 20)), loud)


def whole_frames(steps: np.ndarray, grid: Grid) -> np.ndarray:
    size, hop = (grid.size // STEP, grid.hop // STEP)
    if len(steps) < size:
        return np.zeros(0, int)
    return np.flatnonzero(
        np.lib.stride_tricks.sliding_window_view(steps, size)[::hop].all(1)
    )


@dataclass(frozen=True)
class Parts:
    explained: np.ndarray
    left: np.ndarray
    made: np.ndarray


def best_prediction(
    ours: np.ndarray, theirs: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    size = np.sqrt((np.abs(theirs) ** 2).sum(0))
    even = theirs / np.maximum(size, 1e-20)
    table = np.einsum("nfk,nfl->fkl", even.conj(), even)
    strength, turned = np.linalg.eigh(table)
    kept = np.where(strength > 1e-06, 1 / np.sqrt(np.maximum(strength, 1e-06)), 0)
    apart = np.einsum("nfk,fkl->nfl", even, turned * kept[:, None, :])
    made = np.einsum("nfk,fk->nf", apart, np.einsum("nfk,nf->fk", apart.conj(), ours))
    return (made, np.clip((np.abs(apart) ** 2).sum(2), 0, 0.9))


def predicted(
    ours: np.ndarray, theirs: list[np.ndarray], grid: Grid, stretches: list[slice]
) -> Parts:
    whole, left, made = (
        np.zeros((len(ours), len(grid.hertz)), np.float32) for _ in range(3)
    )
    for stretch in stretches:
        for at in range(0, len(grid.hertz), CHUNK):
            piece = slice(at, at + CHUNK)
            mine = ours[stretch, piece].astype(np.complex128)
            guess, leverage = best_prediction(
                mine,
                np.stack([other[stretch, piece] for other in theirs], 2).astype(
                    np.complex128
                ),
            )
            left[stretch, piece] = np.abs(mine - guess) ** 2 / (1 - leverage)
            made[stretch, piece] = np.abs(guess) ** 2
            whole[stretch, piece] = np.abs(mine) ** 2
    rest = grid.by_band(left)
    return Parts(grid.by_band(whole) - rest, rest, grid.by_band(made))


def stretches_of(count: int, references: int) -> list[slice]:
    size = max(STRETCH, FRAMES_FOR_ONE * references)
    parts = max(1, count // size)
    edges = np.linspace(0, count, parts + 1).round().astype(int)
    return [slice(begin, end) for begin, end in itertools.pairwise(edges)]


def steady_floor(left: np.ndarray, grid: Grid) -> np.ndarray:
    free = np.maximum(grid.widths * 0.6, 1)
    return np.minimum(
        np.quantile(left, FLOOR, 0) * 2 * free / chi2.ppf(FLOOR, 2 * free), left.mean(0)
    )


@dataclass(frozen=True)
class Share:
    best: float
    whole: float
    wide: list[float]
    db: float


def share_of(parts: Parts, frames: np.ndarray, grid: Grid, loud: float) -> Share:
    over = parts.left - steady_floor(parts.left, grid)
    cells = np.unique(
        ((frames * grid.hop + grid.size / 2) / RATE / CELL_S).astype(int),
        return_inverse=True,
    )[1]

    def summed(values: np.ndarray) -> np.ndarray:
        return np.stack([np.bincount(cells, band) for band in values.T], 1)

    explained, rest, made = (summed(parts.explained), summed(over), summed(parts.made))

    def best_of(bands: np.ndarray) -> float:
        known, unknown, guess = (
            np.maximum(explained[:, bands].sum(1), 0),
            np.maximum(rest[:, bands].sum(1), 0),
            made[:, bands].sum(1),
        )
        louder = guess >= np.median(guess)
        return round(
            float(
                np.quantile((known / np.maximum(known + unknown, 1e-20))[louder], BEST)
            ),
            3,
        )

    low = np.array(EDGES_HZ[:-1])
    known, unknown = (max(explained.sum(), 0.0), max(rest.sum(), 0.0))
    window = np.hanning(grid.size + 1)[:-1]
    plain = parts.explained / by_ear(np.sqrt(low * np.array(EDGES_HZ[1:])))
    size = plain.sum(1).mean() * 2 / grid.size / (window**2).sum()
    return Share(
        best_of(np.ones(len(low), bool)),
        round(float(known / max(known + unknown, 1e-20)), 3),
        [
            best_of((low >= bottom) & (low < top))
            for bottom, top in itertools.pairwise(WIDE_HZ)
        ],
        round(float(told(size / max(loud, 1e-09) ** 2)), 1),
    )


def ways_of(band: np.ndarray, files: list[np.ndarray]) -> dict[str, list[np.ndarray]]:
    ways = {"band": [band.mean(0)], "left and right": [band[0], band[1]]}
    if len(files) > 1:
        ways["files"] = [*files]
    return ways


def same_recording(ours: np.ndarray, other: np.ndarray, late: int) -> bool:
    grid = Grid(WINDOWS[0])
    quiet, loud = quiet_steps(ours)
    count = len(quiet)
    level = np.sqrt((ours[: count * STEP].reshape(count, STEP) ** 2).mean(1))
    frames = whole_frames(level > loud * 10 ** (-20 / 20), grid)[:400]
    if len(frames) < 20:
        return False
    alike = []
    for shift in (0, late):
        mine, theirs = (grid.spectra(ours, frames), grid.spectra(other, frames, shift))
        cross = np.abs((mine * theirs.conj()).sum(0)) ** 2 / np.maximum(
            (np.abs(mine) ** 2).sum(0) * (np.abs(theirs) ** 2).sum(0), 1e-20
        )
        alike.append((cross.mean() - 1 / len(frames)) / (1 - 1 / len(frames)))
    return max(alike) > SAME_RECORDING


def heard_in(spectra: np.ndarray, grid: Grid) -> float:
    return float(grid.by_band(np.abs(spectra) ** 2).sum())


def references(
    waves: list[np.ndarray],
    others: list[np.ndarray],
    frames: np.ndarray,
    grid: Grid,
    late: int,
) -> list[np.ndarray]:
    found = [grid.spectra(wave, frames, late) for wave in waves]
    strength = np.array([heard_in(spectra, grid) for spectra in found])
    room = max(1, min(MOST_REFERENCES, len(frames) // FRAMES_FOR_ONE) - len(others))
    order = [
        at
        for at in np.argsort(-strength)
        if strength[at] > strength.max(initial=0) * 10 ** (FAINT_DB / 10)
    ]
    kept = [found[at] for at in order[:room]]
    if len(order) > room:
        kept[-1] = np.sum([found[at] for at in order[room - 1 :]], 0)
    voices = [grid.spectra(wave, frames, late) for wave in others]
    return kept + [
        spectra
        for spectra in voices
        if heard_in(spectra, grid) > strength.max(initial=0) * 10 ** (FAINT_DB / 10)
    ]


def measured(
    ours: np.ndarray,
    band: np.ndarray,
    files: list[np.ndarray],
    others: list[np.ndarray],
    late: float,
    shifts: tuple[float, ...] = SHIFTS_S,
) -> dict:
    steps, loud = quiet_steps(ours)
    count = len(ours) // STEP
    playing = (
        np.sum(
            [
                np.convolve(
                    (
                        np.pad(wave, (0, max(0, count * STEP - len(wave))))[
                            : count * STEP
                        ].reshape(count, STEP)
                        ** 2
                    ).mean(1),
                    np.ones(8) / 8,
                    "same",
                )
                for wave in (band.mean(0), *others)
            ],
            0,
        )
        > SOUNDS**2
    )
    delay = round(late * RATE)
    others = [other for other in others if not same_recording(ours, other, delay)]
    tried, seconds = ([], 0.0)
    for size in WINDOWS:
        grid = Grid(size)
        frames = whole_frames(steps[:count] & playing, grid)
        if len(frames) < 2 * FRAMES_FOR_ONE:
            continue
        seconds = max(
            seconds,
            len(
                np.unique(
                    frames[:, None] * (grid.hop // STEP) + np.arange(size // STEP)
                )
            )
            * STEP
            / RATE,
        )
        mine = grid.spectra(ours, frames)
        for way, waves in ways_of(band, files).items():
            theirs = references(waves, others, frames, grid, delay)
            if not theirs:
                continue
            for moving in (False, True):
                stretches = (
                    stretches_of(len(frames), len(theirs))
                    if moving
                    else [slice(0, len(frames))]
                )
                if moving and len(stretches) == 1:
                    continue
                tried.append(
                    (
                        (way, size, moving, len(theirs)),
                        share_of(
                            predicted(mine, theirs, grid, stretches), frames, grid, loud
                        ),
                    )
                )
    if not tried or seconds < LEAST_S:
        return {"seconds": round(seconds, 1), "share": None}
    (way, size, moving, used), share = max(tried, key=lambda one: one[1].best)
    grid = Grid(size)
    frames = whole_frames(steps[:count] & playing, grid)
    mine, chance = (grid.spectra(ours, frames), [])
    for shift in shifts:
        moved = [
            np.roll(wave, round(shift * RATE)) for wave in ways_of(band, files)[way]
        ]
        theirs = references(
            moved,
            [np.roll(other, round(shift * RATE)) for other in others],
            frames,
            grid,
            delay,
        )
        stretches = (
            stretches_of(len(frames), len(theirs))
            if moving
            else [slice(0, len(frames))]
        )
        chance.append(
            share_of(predicted(mine, theirs, grid, stretches), frames, grid, loud).best
        )
    by_way = {}
    for (name, _, turns, _), one in tried:
        key = name + (", moving" if turns else "")
        by_way[key] = max(by_way.get(key, 0.0), one.best)
    return {
        "seconds": round(seconds, 1),
        "share": share.best,
        "whole": share.whole,
        "wide": share.wide,
        "db": share.db,
        "way": way,
        "window": size,
        "moving": moving,
        "references": used,
        "voices": len(others),
        "chance": round(float(np.median(chance)), 3) if chance else None,
        "ways": by_way,
    }


def true_share(
    leak: np.ndarray, rest: np.ndarray, voice: np.ndarray, band: np.ndarray
) -> float:
    steps, loud = quiet_steps(voice + leak + rest)
    count = len(voice) // STEP
    playing = (
        np.convolve(
            (band.mean(0)[: count * STEP].reshape(count, STEP) ** 2).mean(1),
            np.ones(8) / 8,
            "same",
        )
        > SOUNDS**2
    )
    grid = Grid(WINDOWS[0])
    frames = whole_frames(steps & playing, grid)
    known, unknown = (
        grid.by_band(np.abs(grid.spectra(wave, frames)) ** 2)
        for wave in (leak, rest + voice)
    )
    return share_of(Parts(known, unknown, known), frames, grid, loud).best


@dataclass(frozen=True)
class Song:
    voices: dict[str, np.ndarray]
    takes: dict[str, np.ndarray]
    band: np.ndarray
    files: list[np.ndarray]


def slowed(wave: np.ndarray) -> np.ndarray:
    return resample_poly(wave, 160, 441, axis=0).T.astype(np.float32)


def song_sounds(song: dict, root: Path, rounds: Path, tools: rebuild.Tools) -> Song:
    plain = rebuild.Recipe({"output": {"rate": SOURCE_RATE}, "resample": "anull"})
    stems = {
        name: slowed(rebuild.decode(tools, plain, root / stem["file"]))
        for name, stem in song["stems"].items()
    }
    length = max(wave.shape[1] for wave in stems.values())
    takes, files = ({}, [])
    for path in sorted(rounds.glob("round-*/recipe.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        for clip in data["clips"]:
            if clip["id"] != song["song"]:
                continue
            recipe, folder = (
                rebuild.Recipe(data),
                root / Path(data["data_folder"]).name,
            )
            level = 10 ** (clip["gain"]["db"] / 20)
            for track in clip["tracks"]:
                placed = [
                    slowed(
                        rebuild.placed_source(
                            rebuild.song_source(tools, recipe, clip, source, folder),
                            source,
                            clip["samples"],
                        )
                        * level
                    )[:, :length]
                    for source in track["sources"]
                ]
                if track["role"] == "vocal":
                    takes[track["name"]] = np.sum(placed, 0).mean(0)
                else:
                    files += [one.mean(0) for one in placed]
    return Song(
        {name: wave.mean(0) for name, wave in stems.items() if name in VOICES},
        takes,
        stems.get(BAND, np.zeros((2, length), np.float32)),
        files,
    )


def kept_song(
    song: dict, root: Path, rounds: Path, tools: rebuild.Tools, work: Path
) -> Song:
    path = work / f"{song['song']}.npz"
    if not path.exists():
        made = song_sounds(song, root, rounds, tools)
        work.mkdir(parents=True, exist_ok=True)
        np.savez(
            path,
            band=made.band,
            **{f"voice/{name}": wave for name, wave in made.voices.items()},
            **{f"take/{name}": wave for name, wave in made.takes.items()},
            **{f"file/{at:02d}": wave for at, wave in enumerate(made.files)},
        )
    with np.load(path) as held:
        named = {
            kind: {
                name.split("/", 1)[1]: held[name]
                for name in held.files
                if name.startswith(kind + "/")
            }
            for kind in ("voice", "take", "file")
        }
        return Song(
            named["voice"], named["take"], held["band"], list(named["file"].values())
        )


def of_song(
    task: tuple[dict, list[dict], Path, Path, rebuild.Tools, Path],
) -> list[dict]:
    song, leaks, root, rounds, tools, work = task
    sounds = kept_song(song, root, rounds, tools, work)
    delays = {
        (leak["track"], leak["source"]): leak["delay_ms"] / 1000
        for leak in leaks
        if leak.get("delay_ms") is not None
    }
    usual = float(
        np.median(
            [late for (_, source), late in delays.items() if source == BAND]
            or list(delays.values())
            or [0.01]
        )
    )
    rows = []
    for name in sorted({leak["track"] for leak in leaks}):
        late = delays.get(
            (name, BAND),
            next((late for (track, _), late in delays.items() if track == name), usual),
        )
        others = [wave for other, wave in sounds.voices.items() if other != name]
        rows.append(
            {
                "song": song["song"],
                "voice": name,
                "kind": "stem",
                "files": len(sounds.files),
                **measured(
                    sounds.voices[name], sounds.band, sounds.files, others, late
                ),
            }
        )
    for name, wave in sounds.takes.items():
        others = [other for title, other in sounds.takes.items() if title != name]
        rows.append(
            {
                "song": song["song"],
                "voice": name,
                "kind": "take",
                "files": len(sounds.files),
                **measured(wave, sounds.band, sounds.files, others, usual),
            }
        )
    return rows


def room(draw: np.random.Generator, wave: np.ndarray, late: float) -> np.ndarray:
    size = len(wave) + RATE
    hertz = np.fft.rfftfreq(size, 1 / RATE)
    low, bright = (draw.uniform(200, 800), draw.uniform(-6, 10))
    curve = (
        (hertz / low) ** 2
        / (1 + (hertz / low) ** 2)
        * 10 ** (bright / 20 * (hertz / 1000) ** 2 / (1 + (hertz / 1000) ** 2))
    )
    falls = draw.uniform(0.2, 0.4)
    time = np.arange(int(falls * RATE)) / RATE
    tail = draw.standard_normal(len(time)) * 10 ** (-3 * time / falls)
    tail *= 10 ** (draw.uniform(-20, -6) / 20) / np.sqrt((tail**2).sum())
    tail[0] += 1
    return np.fft.irfft(
        np.fft.rfft(wave, size)
        * curve
        * np.exp(-2j * np.pi * hertz * late)
        * np.fft.rfft(tail, size),
        size,
    )[: len(wave)]


def looped(wave: np.ndarray, length: int) -> np.ndarray:
    return (
        np.tile(wave, -(-length // wave.shape[-1]))[..., :length]
        if wave.ndim == 1
        else np.stack([looped(one, length) for one in wave])
    )


KINDS = {
    "same": 1.0,
    "levels": 1.0,
    "drift": 1.0,
    "part, 20% is not ours": 0.8,
    "part, 50% is not ours": 0.5,
}
FAST = 2e-05


def planted(
    voice: np.ndarray,
    band: np.ndarray,
    files: list[np.ndarray],
    foreign: np.ndarray,
    kind: str,
    seed: int,
    under: float = 45.0,
) -> tuple[np.ndarray, np.ndarray, float]:
    draw = np.random.default_rng(seed)
    late, tilt, length = (draw.uniform(0.005, 0.04), draw.uniform(0.3, 1.0), len(voice))
    leaks = draw.bit_generator.random_raw()

    def through(left: np.ndarray, right: np.ndarray) -> np.ndarray:
        same = np.random.default_rng(leaks)
        return room(same, left, late) + tilt * room(same, right, late + 0.0002)

    played = band
    if kind == "levels":
        gains = 10 ** (draw.uniform(-9, 9, len(files)) / 20)
        played = np.repeat(
            np.sum([wave * gain for wave, gain in zip(files, gains, strict=False)], 0)[
                None
            ],
            2,
            0,
        )
    leak = through(played[0], played[1])
    if kind == "drift":
        leak = np.interp(np.arange(length) * (1 + FAST), np.arange(length), leak)
    steps, loud = quiet_steps(voice + draw.normal(0, 2 * SILENCE, length))

    def leveled(wave: np.ndarray, level: float) -> np.ndarray:
        grid = Grid(WINDOWS[0])
        frames = whole_frames(steps, grid)
        ear = (
            grid.by_band(np.abs(grid.spectra(wave.astype(np.float32), frames)) ** 2)
            .sum(1)
            .mean()
            * 2
            / grid.size
            / (np.hanning(grid.size) ** 2).sum()
        )
        return wave * level / np.sqrt(ear)

    size = loud * 10 ** (-under / 20)
    share = KINDS[kind]
    leak = leveled(leak, size * np.sqrt(share))
    noise = leveled(
        np.fft.irfft(
            np.fft.rfft(draw.standard_normal(length))
            / np.sqrt(np.maximum(np.arange(length // 2 + 1), 1)),
            length,
        ),
        size * 10 ** (-10 / 20),
    )
    rest = noise + (
        leveled(through(foreign[0], foreign[1]), size * np.sqrt(1 - share))
        if share < 1
        else 0
    )
    return (leak.astype(np.float32), rest.astype(np.float32), late)


def trial(task: tuple[str, str, str, str, int, Path]) -> dict:
    voice_of, band_of, foreign_of, kind, seed, work = task
    clean, held, foreign = (
        load_kept(work, name) for name in (voice_of, band_of, foreign_of)
    )
    voice = clean.voices["dry_lead"]
    band, other = (looped(held.band, len(voice)), looped(foreign.band, len(voice)))
    files = [
        looped(wave, held.band.shape[1])[: held.band.shape[1]] for wave in held.files
    ]
    files = [looped(wave, len(voice)) for wave in files]
    leak, rest, late = planted(voice, band, files, other, kind, seed)
    truth = true_share(leak, rest, voice, band)
    return {
        "voice": voice_of,
        "band": band_of,
        "kind": kind,
        "true": truth,
        **measured(voice + leak + rest, band, files, [], late, ()),
    }


def load_kept(work: Path, name: str) -> Song:
    with np.load(work / f"{name}.npz") as held:
        named = {
            kind: {
                one.split("/", 1)[1]: held[one]
                for one in held.files
                if one.startswith(kind + "/")
            }
            for kind in ("voice", "take", "file")
        }
        return Song(
            named["voice"], named["take"], held["band"], list(named["file"].values())
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "How much of the leak in the pauses of a voice the "
            "known stems of its song explain, by any linear filter."
        )
    )
    parser.add_argument("--songs", type=Path, required=True)
    parser.add_argument(
        "--leaks", type=Path, required=True, help="what bleed.py has found"
    )
    parser.add_argument(
        "--root",
        type=Path,
        required=True,
        help="the folder with the data of all rounds",
    )
    parser.add_argument(
        "--rounds",
        type=Path,
        required=True,
        help="the rounds of the repository, with their recipes",
    )
    parser.add_argument(
        "--work", type=Path, required=True, help="where the sounds are kept at 16 kHz"
    )
    parser.add_argument("--ffmpeg", required=True)
    parser.add_argument(
        "--planted",
        nargs="+",
        help="lay known leaks into the leads of these songs instead",
    )
    parser.add_argument(
        "--bands",
        nargs="+",
        default=[],
        help="songs whose bands are laid, the next one is what we do not hold",
    )
    parser.add_argument("--only", nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    tools = rebuild.Tools(
        args.ffmpeg,
        probe_for(args.ffmpeg),
    )
    songs = {
        song["song"]: song
        for song in json.loads(args.songs.read_text(encoding="utf-8"))
    }
    leaks = json.loads(args.leaks.read_text(encoding="utf-8"))
    rows = []
    with ProcessPoolExecutor(args.workers) as pool:
        if args.planted:
            for name in {*args.planted, *args.bands}:
                kept_song(songs[name], args.root, args.rounds, tools, args.work)
            tasks = [
                (
                    voice,
                    band,
                    args.bands[(at + 1) % len(args.bands)],
                    kind,
                    100 * turn + 10 * at + number,
                    args.work,
                )
                for turn, voice in enumerate(args.planted)
                for at, band in enumerate(args.bands)
                for number, kind in enumerate(KINDS)
            ]
            for row in pool.map(trial, tasks):
                rows.append(row)
                emit(json.dumps(row), flush=True)
        else:
            asked = [
                name
                for name in songs
                if any(leak["song"] == name for leak in leaks)
                and (not args.only or name in args.only)
            ]
            tasks = [
                (
                    songs[name],
                    [leak for leak in leaks if leak["song"] == name],
                    args.root,
                    args.rounds,
                    tools,
                    args.work,
                )
                for name in asked
            ]
            for found in pool.map(of_song, tasks):
                rows += found
                for row in found:
                    emit(json.dumps(row), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(rows, indent=1) + "\n", encoding="utf-8", newline="\n"
    )


if __name__ == "__main__":
    main()
