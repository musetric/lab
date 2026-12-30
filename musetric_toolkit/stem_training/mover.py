# ruff: noqa: PLR2004
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from musetric_toolkit.stem_training.examples import as_stored, read_pinned
from musetric_toolkit.stem_training.manifest import say
from musetric_toolkit.stem_training.separate import DATA, SONGS
from musetric_toolkit.stem_training.song_unet import RATE
from musetric_toolkit.stem_training.voice_levels import run_idle
from musetric_toolkit.stem_training.voice_noise import (
    EDGES,
    GAP,
    MOMENT,
    SHORT,
    TINY,
    UNDER_VOICE_DB,
    by_bands,
    by_moments,
    longer,
    loudness,
    notes,
    pauses,
    slowed,
    spans,
    told,
)

BAND = "instrumental"
VOICES = ("dry_lead", "voices", "double_harmony", "backing")
NARROW_HZ = (
    60,
    90,
    125,
    160,
    200,
    250,
    315,
    400,
    500,
    630,
    800,
    1000,
    1250,
    1600,
    2000,
    2500,
    3150,
    4000,
    5000,
    6300,
    8000,
    10000,
    12500,
    16000,
    RATE / 2,
)
WINDOW = 4096
PIECE = 1024
SMOOTH = 5
FALL = 0.5
LEARNED_RUN, LEAST_LEARNED = (75, 150)
FLOOR_SHARE, LEAK_SHARE = (0.25, 0.3)
RISES_DB = 3.0
ONE_BAND = (10.0, 4.5)
BURSTS, ONE_BURST, LEAST_BURSTS = ((10.0, 3.0), (16.0, 5.5), 3)
SMEARED, QUICK, QUICK_SPAN = (6, 3, 5)
WIDTHS_HZ = ((160, 1250), (1250, 5000), (2500, 16000))
MANY_BANDS, QUICK_BANDS = ((3.5, 3.5), (5.0, 3.5))
SOUND_SPAN = 10
CLIPPED_DB = (-3.0, 12.0)
SPREAD_DB = (1.0, 3.0)
SILENT_DB = -120.0
NEAR, NOTES_NEAR = (75, 10)
SUNG_EDGE, UNSUNG_EDGE, UNSUNG_SHORT = (1, 5, 30)


def by_narrow(wave: np.ndarray) -> np.ndarray:
    count = wave.shape[1] // MOMENT
    side = (WINDOW - MOMENT) // 2
    frames = np.lib.stride_tricks.sliding_window_view(
        np.pad(wave, ((0, 0), (side, WINDOW))), WINDOW, 1
    )[:, ::MOMENT][:, :count]
    window = np.hanning(WINDOW).astype(np.float32)
    starts = np.searchsorted(np.fft.rfftfreq(WINDOW, 1 / RATE), NARROW_HZ[:-1])
    power = [
        np.add.reduceat(
            (np.abs(np.fft.rfft(frames[:, at : at + PIECE] * window)) ** 2).mean(0),
            starts,
            1,
        )
        for at in range(0, count, PIECE)
    ]
    return np.concatenate(power) * 2 / WINDOW / float((window**2).sum())


def over_time(power: np.ndarray, width: int) -> np.ndarray:
    return np.stack(
        [np.convolve(band, np.ones(width) / width, "same") for band in power.T], 1
    )


def heard_late(power: np.ndarray, late: float) -> np.ndarray:
    shift = max(0, round(late * RATE / MOMENT))
    moved = np.concatenate([np.zeros((shift, power.shape[1])), power])[: len(power)]
    for at in range(1, len(moved)):
        moved[at] = np.maximum(moved[at], FALL * moved[at - 1])
    return moved


def around(power: np.ndarray) -> np.ndarray:
    return np.lib.stride_tricks.sliding_window_view(
        np.pad(power, ((1, 1), (0, 0)), mode="edge"), 3, 0
    ).max(2)


@dataclass(frozen=True)
class Explained:
    floor: np.ndarray
    leaks: dict[str, np.ndarray]
    middle: np.ndarray = 0.0
    spread: np.ndarray = 1.0

    def by_source(self, sources: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        return {name: leak * sources[name] for name, leak in self.leaks.items()}

    def over(self, power: np.ndarray, sources: dict[str, np.ndarray]) -> np.ndarray:
        return (
            told(power)
            - told(self.floor + sum(self.by_source(sources).values(), np.zeros(1)))
            - self.middle
        )


def middle_and_spread(over: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    low, lower = (np.quantile(over, 0.3, 0), np.quantile(over, 0.1, 0))
    spread = np.clip((low - lower) / 0.76, *SPREAD_DB)
    return (low + 0.52 * spread, spread)


def learned(
    power: np.ndarray, sources: dict[str, np.ndarray], among: np.ndarray
) -> Explained:
    own = power[among]
    floor = np.quantile(own, FLOOR_SHARE, 0)
    rest, leaks = (own.copy(), {})
    for name, source in sorted(sources.items(), key=lambda one: one[0] != BAND):
        theirs = source[among]
        middle = np.median(theirs, 0)
        ratio = np.where(
            (theirs >= middle) & (theirs > TINY),
            np.maximum(rest - floor, 0) / np.maximum(theirs, TINY),
            np.nan,
        )
        with np.errstate(all="ignore"):
            loud, quiet = (
                np.nanmedian(np.where(chosen, rest, np.nan), 0)
                for chosen in (
                    theirs >= np.quantile(theirs, 0.75, 0),
                    theirs <= np.quantile(theirs, 0.25, 0),
                )
            )
            leak = np.nanquantile(ratio, LEAK_SHARE, 0)
        leaks[name] = np.where(
            (loud > quiet * 10 ** (RISES_DB / 10)) & np.isfinite(leak), leak, 0.0
        )
        rest = np.maximum(rest - leaks[name] * theirs, 0)
    first = Explained(floor, leaks)
    return Explained(
        floor,
        leaks,
        *middle_and_spread(
            first.over(own, {name: source[among] for name, source in sources.items()})
        ),
    )


def too_loud(
    over: np.ndarray, spread: np.ndarray, limit: tuple[float, float]
) -> np.ndarray:
    return over > np.maximum(limit[0], limit[1] * spread)


def many_at_once(
    over: np.ndarray,
    hertz: tuple[float, ...],
    among: np.ndarray,
    span: int,
    limit: tuple[float, float],
) -> np.ndarray:
    low, clipped, found = (
        np.array(hertz[:-1]),
        np.clip(over, *CLIPPED_DB),
        np.zeros(len(over), bool),
    )
    for bottom, top in WIDTHS_HZ:
        together = np.convolve(
            clipped[:, (low >= bottom) & (low < top)].mean(1),
            np.ones(span) / span,
            "same",
        )
        middle, spread = middle_and_spread(together[among])
        found |= together > max(middle, 0) + max(limit[0], limit[1] * min(spread, 1.5))
    return found


def beside(marks: np.ndarray) -> np.ndarray:
    return np.convolve(marks, np.ones(3), "same") >= 2


def without_edges(marks: np.ndarray, width: int) -> np.ndarray:
    return np.lib.stride_tricks.sliding_window_view(
        np.pad(marks, width, constant_values=True), 2 * width + 1
    ).all(1)


def paused(wide: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    whole = told(wide.sum(1))
    alive = whole > SILENT_DB
    if not alive.any():
        return (alive, alive)
    quiet = (
        told(over_time(wide, SMOOTH).sum(1)) < loudness(whole) + UNDER_VOICE_DB
    ) & (whole < loudness(whole) + UNDER_VOICE_DB)
    return (quiet, alive)


def steady(wide: np.ndarray) -> np.ndarray:
    marks = np.zeros(len(wide), bool)
    for start, end in pauses(wide)[1]:
        marks[start:end] = end - start >= LEARNED_RUN
    return marks


@dataclass(frozen=True)
class Moved:
    open: np.ndarray
    to: np.ndarray
    names: tuple[str, ...]
    told: dict


def moved(
    voice: np.ndarray,
    sources: dict[str, tuple[np.ndarray, float]],
    whole_places: list[tuple[float, float]] = (),
) -> Moved:
    length, count = (voice.shape[1], voice.shape[1] // MOMENT)
    names = tuple(sorted({BAND, *sources}, key=lambda name: name != BAND))
    wide, narrow = (by_bands(voice), by_narrow(voice))
    quiet, alive = paused(wide)
    among = longer(quiet & alive, LEARNED_RUN) if sources else steady(wide)
    held, to, about = (
        np.zeros(count, bool),
        np.zeros(count, np.int64),
        {"learned_s": round(float(among.sum()) * MOMENT / RATE, 1)},
    )
    if among.sum() >= LEAST_LEARNED:
        cut = {
            name: np.pad(
                wave[:, :length], ((0, 0), (0, max(0, length - wave.shape[1])))
            )
            for name, (wave, _) in sources.items()
        }
        late = {name: seconds for name, (_, seconds) in sources.items()}
        slow = over_time(narrow, SMOOTH)
        by_name = {
            name: heard_late(over_time(by_narrow(wave), SMOOTH), late[name])
            for name, wave in cut.items()
        }
        known = learned(slow, by_name, among)
        over = known.over(slow, by_name)
        fine = {
            name: around(heard_late(by_bands(wave), late[name]))
            for name, wave in cut.items()
        }
        single, near = (learned(wide, fine, among), over_time(wide, QUICK))
        at_once = single.over(wide, fine)
        signs = {
            "burst": (too_loud(at_once, single.spread, BURSTS).sum(1) >= LEAST_BURSTS)
            | too_loud(at_once, single.spread, ONE_BURST).any(1),
            "one band": without_edges(
                too_loud(over, known.spread, ONE_BAND).any(1), SMEARED
            ),
            "many": without_edges(
                many_at_once(over, NARROW_HZ, among, SOUND_SPAN, MANY_BANDS), SMEARED
            ),
            "many, quickly": many_at_once(
                learned(near, fine, among).over(near, fine),
                EDGES,
                among,
                QUICK_SPAN,
                QUICK_BANDS,
            )
            & beside(many_at_once(at_once, EDGES, among, 1, (0.0, 0.0))),
            "loud": ~quiet,
        }
        held = (
            ~longer(
                np.any([found for name, found in signs.items() if name != "burst"], 0),
                GAP + 1,
            )
            & ~signs["burst"]
            & alive
            & quiet
        )
        about["stays_for_s"] = {
            name: round(float((found & quiet & alive).sum()) * MOMENT / RATE, 1)
            for name, found in signs.items()
        }
        held = longer(held | ~alive, SHORT) & alive
        leaking = {name: part.sum(1) for name, part in known.by_source(by_name).items()}
        parts = [
            known.floor.sum() + leaking.get(BAND, np.zeros(count)),
            *(leaking[name] for name in names[1:]),
        ]
        to = np.stack(parts).argmax(0)
        about["leaks_db"] = {
            name: [round(float(db)) for db in told(leak)]
            for name, leak in known.leaks.items()
        }
    sung = ~np.isnan(by_moments(notes(slowed(voice)), count))
    shown = opened(held, length, sung)
    for start, end in whole_places:
        shown = np.maximum(shown, ramp(length, round(start * RATE), round(end * RATE)))
        to[round(start * RATE / MOMENT) : round(end * RATE / MOMENT)] = 0
    return Moved(
        shown,
        to,
        names,
        {**about, "moved_s": round(float(shown.mean()) * length / RATE, 1)},
    )


def opened(held: np.ndarray, length: int, sung: np.ndarray) -> np.ndarray:
    shown = np.zeros(length, np.float32)
    for start, end in spans(held):
        with_notes = sung[max(0, start - NEAR) : end + NEAR].sum() >= NOTES_NEAR
        edge = SUNG_EDGE if with_notes else UNSUNG_EDGE
        if not with_notes and end - start < UNSUNG_SHORT:
            continue
        first, last = (
            0 if start == 0 else start + edge,
            end if end == len(held) else end - edge,
        )
        if last > first:
            shown = np.maximum(
                shown,
                ramp(
                    length,
                    first * MOMENT - (MOMENT if start == 0 else 0),
                    length + MOMENT if last == end else last * MOMENT,
                ),
            )
    return shown


def ramp(length: int, start: int, end: int) -> np.ndarray:
    at = np.arange(length)
    return np.clip(np.minimum(at - start, end - at) / MOMENT, 0, 1).astype(np.float32)


def shares(result: Moved) -> dict[str, np.ndarray]:
    if len(result.names) == 1:
        return {BAND: result.open}
    chosen = np.repeat(result.to, MOMENT)
    chosen = np.pad(chosen, (0, len(result.open) - len(chosen)), mode="edge")
    parts = {}
    for place, name in enumerate(result.names):
        mine = np.convolve(
            (chosen == place).astype(np.float32),
            np.ones(MOMENT, np.float32) / MOMENT,
            "same",
        )
        parts[name] = result.open * mine
    return parts


def split(
    stored: np.ndarray, parts: dict[str, np.ndarray]
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    away = {
        name: np.rint(stored * share).astype(np.int16) for name, share in parts.items()
    }
    return (
        (
            stored.astype(np.int32)
            - sum((piece.astype(np.int32) for piece in away.values()))
        ).astype(np.int16),
        away,
    )


def leaks_of(rows: list[dict], song: str, stem: str) -> dict[str, float]:
    return {
        row["source"]: max(0.0, row["delay_ms"]) / 1000
        for row in rows
        if row["song"] == song
        and row["track"] == stem
        and row["found"]
        and (row.get("delay_ms") is not None)
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "What of the pauses of a voice stem is the room's "
            "floor or another stem that leaks in, and so goes to "
            "the band or to the stem it came from. Writes the "
            "parts that leave as files of their own and changes "
            "no stem."
        )
    )
    parser.add_argument("--bleed", type=Path, default=DATA / "queue/bleed.json")
    parser.add_argument("--only", type=lambda told: told.split(","))
    parser.add_argument(
        "--places",
        type=Path,
        help="places that move whole by the reviewer's word: song, track, from, to",
    )
    parser.add_argument(
        "--out", type=Path, required=True, help="folder for the parts and for rows.json"
    )
    args = parser.parse_args(argv)
    run_idle()
    rows, whole = (
        json.loads(args.bleed.read_text(encoding="utf-8")),
        json.loads(args.places.read_text(encoding="utf-8")) if args.places else [],
    )
    args.out.mkdir(parents=True, exist_ok=True)
    found = []
    for song in json.loads(SONGS.read_text(encoding="utf-8")):
        if args.only and song["song"] not in args.only:
            continue
        stems = {
            name: as_stored(
                read_pinned(DATA, pinned)[0], song.get("gain_db", 0.0)
            ).numpy()
            for name, pinned in song["stems"].items()
        }
        for stem in VOICES:
            if stem not in stems:
                continue
            sources = {
                name: (stems[name].astype(np.float32) / 32767, late)
                for name, late in leaks_of(rows, song["song"], stem).items()
            }
            places = [
                (row["from"], row["to"])
                for row in whole
                if row["song"] == song["song"] and row["track"] == stem
            ]
            result = moved(stems[stem].astype(np.float32) / 32767, sources, places)
            _left, away = split(stems[stem], shares(result))
            for name, piece in away.items():
                if piece.any():
                    np.save(args.out / f"{song['song']}-{stem}-to-{name}.npy", piece)
            found.append(
                {
                    "song": song["song"],
                    "stem": stem,
                    "sources": sorted(sources),
                    **result.told,
                }
            )
            say(found[-1], flush=True)
    (args.out / "rows.json").write_text(
        json.dumps(found, indent=1) + "\n", encoding="utf-8", newline="\n"
    )


if __name__ == "__main__":
    main()
