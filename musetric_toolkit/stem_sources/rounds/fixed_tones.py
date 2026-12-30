# ruff: noqa: PLR2004
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.ndimage import maximum_filter1d

from musetric_toolkit.stem_sources.clean.beside import give_way
from musetric_toolkit.stem_sources.locations import STEM_AUDIO, STEM_PROJECT
from musetric_toolkit.stem_sources.output import emit

if __name__ == "__main__":
    give_way()
DATA = STEM_AUDIO
SONGS = DATA / "first-training" / "compare" / "songs-from-zero.json"
GUESTS = STEM_PROJECT / "tools" / "train" / "guest_bands.json"
GUEST_GROUPS = ("round-22", "after-round-29", "round-28", "round-24", "dont-know")
WINDOW_S, HOPS, FROM_HZ, TO_HZ = (6.0, 2, 30.0, 20000.0)
BESIDE_HZ, NEXT_HZ, LIVE_DB, LOUD_S, LOUD_SHARE = (4.0, 0.5, -110.0, 0.75, 0.95)
SEEN_DB, SEEN_SHARE, FEWEST_FRAMES = (8.0, 0.2, 8)
MAINS, PRETEND, MAINS_WITHIN, MAINS_SHARE, MAINS_TOP_HZ = (
    (50.0, 60.0),
    (47.6, 53.4, 56.6, 63.5),
    0.0025,
    0.12,
    2000.0,
)
DIGITAL_HZ, DIGITAL_WITHIN, OTHERS_UNDER_DB = (1000.0, 0.0002, 45.0)
OPEN_DB, AT_LEVEL_DB = (8.0, 6.0)
SHORT_S, LOWEST_SHARE, GONE_DB, FAINTEST_UNDER_DB = (0.75, 0.05, 5.0, 90.0)
BEAT_HZ, BEAT_WITHIN_HZ, BEAT_FEWEST, BEAT_OVER_CHANCE, BEAT_LINES_TO_HZ = (
    (0.4, 9.0),
    0.03,
    8,
    6.0,
    1200.0,
)


def decibels(power: np.ndarray) -> np.ndarray:
    return 10 * np.log10(np.maximum(power, 1e-20))


class Seen:

    def __init__(self, wave: np.ndarray, rate: int) -> None:
        self.rate, self.size = (rate, round(WINDOW_S * rate / 1024) * 1024)
        self.hop, self.step = (self.size // HOPS, rate / self.size)
        count, window = (
            1 + (len(wave) - self.size) // self.hop,
            np.hanning(self.size + 1)[:-1].astype(np.float32),
        )
        bins = int(min(TO_HZ, rate / 2 - 50) / self.step)
        self.turns = np.empty((count, wave.shape[1], bins), np.complex64)
        for at in range(count):
            frame = wave[at * self.hop : at * self.hop + self.size]
            self.turns[at] = np.fft.rfft(frame * window[:, None], axis=0)[:bins].T * (
                2 / window.sum()
            )
        self.level = decibels((np.abs(self.turns) ** 2).mean(1) / 2).astype(np.float32)
        self.beside = beside_of(self.level, self.step)
        whole = decibels(
            (
                wave[
                    : len(wave) // round(LOUD_S * rate) * round(LOUD_S * rate)
                ].reshape(-1, round(LOUD_S * rate), wave.shape[1])
                ** 2
            ).mean((1, 2))
        )
        self.loud = float(np.quantile(whole[whole > LIVE_DB], LOUD_SHARE))
        self.short_size = round(SHORT_S * rate / 1024) * 1024
        starts = range(0, len(wave) - self.short_size + 1, self.short_size // 3)
        shape, top = (
            np.hanning(self.short_size + 1)[:-1].astype(np.float32),
            int(min(TO_HZ, rate / 2 - 50) * self.short_size / rate) + 2,
        )
        self.short = np.empty((len(starts), top), np.float32)
        sounds = np.empty(len(starts), bool)
        for row, at in enumerate(starts):
            frame = wave[at : at + self.short_size]
            self.short[row] = decibels(
                (np.abs(np.fft.rfft(frame * shape[:, None], axis=0)[:top]) ** 2).mean(1)
                * 2
                / shape.sum() ** 2
            )
            sounds[row] = decibels((frame.reshape(4, -1) ** 2).mean(1)).min() > LIVE_DB
        self.short_live = sounds
        self.live = np.array(
            [
                decibels((wave[at * self.hop : at * self.hop + self.size] ** 2).mean())
                > LIVE_DB
                for at in range(count)
            ]
        )

    def lowest_at(self, hertz: float, usual: float) -> tuple[float, float]:
        place = hertz * self.short_size / self.rate
        level = self.short[self.short_live, round(place)] + between_bins(
            place - round(place)
        )
        return (
            float(np.quantile(level, LOWEST_SHARE)),
            float((level < usual - GONE_DB).mean()),
        )


def between_bins(off: float) -> float:
    return float(-20 * np.log10(np.sinc(off) / (1 - off**2)))


def beside_of(level: np.ndarray, step: float) -> np.ndarray:
    reach, every = (round(BESIDE_HZ / step), 6)
    padded = np.pad(level, ((0, 0), (reach, reach)), mode="reflect")
    middles = np.arange(0, level.shape[1], every)
    rows = np.empty((len(level), len(middles)), np.float32)
    for at in range(0, len(level), 8):
        wide = np.lib.stride_tricks.sliding_window_view(
            padded[at : at + 8], 2 * reach + 1, axis=1
        )[:, ::every, ::2]
        rows[at : at + 8] = np.median(wide, axis=2)
    return np.stack(
        [np.interp(np.arange(level.shape[1]), middles, row) for row in rows]
    ).astype(np.float32)


def stood_out(seen: Seen) -> np.ndarray:
    level = seen.level
    tops = level >= maximum_filter1d(level, 2 * round(NEXT_HZ / seen.step) + 1, axis=1)
    out = tops & (level - seen.beside >= SEEN_DB) & seen.live[:, None]
    return maximum_filter1d(out.astype(np.uint8), 3, axis=1).sum(0) / max(
        1, seen.live.sum()
    )


def told_of(seen: Seen, middle: int) -> dict | None:
    near = np.arange(middle - 1, middle + 2)
    over = seen.level[:, near].max(1) - seen.beside[:, middle]
    there = np.flatnonzero(seen.live & (over >= SEEN_DB))
    if len(there) < FEWEST_FRAMES:
        return None
    best = near[seen.level[there][:, near].argmax(1)]
    left, top, right = (seen.level[there, best + side] for side in (-1, 0, 1))
    hertz = (
        best
        + np.clip(
            0.5 * (left - right) / np.minimum(left - 2 * top + right, -0.001), -0.5, 0.5
        )
    ) * seen.step
    fixed = float(np.median(hertz))
    level = seen.level[:, near].max(1)
    ordered = np.sort(level[there])
    many = np.searchsorted(ordered, ordered + AT_LEVEL_DB, side="right") - np.arange(
        len(ordered)
    )
    first = int(many.argmax())
    usual = float(np.median(ordered[first : first + many[first]]))
    if usual < seen.loud - FAINTEST_UNDER_DB:
        return None
    lowest, gone = seen.lowest_at(fixed, usual)
    could = seen.live & (seen.beside[:, middle] < usual - OPEN_DB)
    stands = could & (level >= usual - AT_LEVEL_DB)
    turns = seen.turns[:, :, round(fixed / seen.step)]
    turns = turns[:, int((np.abs(turns[there]) ** 2).mean(0).argmax())]
    pairs = [
        at for at in there if at + HOPS < len(turns) and over[at + HOPS] >= SEEN_DB
    ]
    on = (
        np.exp(
            1j * (np.angle(turns[[at + HOPS for at in pairs]]) - np.angle(turns[pairs]))
        )
        if pairs
        else np.zeros(0)
    )
    parts = np.array_split(np.arange(len(level)), 5)
    moments = np.where(stands, "1", np.where(could, "0", np.where(seen.live, ".", " ")))
    return {
        "hz": round(fixed, 3),
        "wanders_hz": round(float(np.median(np.abs(hertz - fixed)) * 1.4826), 3),
        "db": round(usual, 1),
        "under_loud_db": round(usual - seen.loud, 1),
        "over_beside_db": round(float(np.median(over[there])), 1),
        "over_beside_most_db": round(float(np.quantile(over[there], 0.9)), 1),
        "read_in": round(len(there) / int(seen.live.sum()), 2),
        "could_be_read_in": round(float(could.sum() / seen.live.sum()), 2),
        "of_these_there": round(float(stands.sum() / max(1, could.sum())), 2),
        "goes_on": (
            round(float(np.abs(on.mean())), 2) if len(on) >= FEWEST_FRAMES else None
        ),
        "pairs": len(pairs),
        "lowest_db": round(lowest - usual, 1),
        "gone_in": round(gone, 2),
        "swing_db": round(
            float(np.quantile(level[there], 0.9) - np.quantile(level[there], 0.1)), 1
        ),
        "by_fifths_db": [
            (
                round(float(np.median(level[part][over[part] >= SEEN_DB])), 1)
                if (over[part] >= SEEN_DB).sum() >= 2
                else None
            )
            for part in parts
        ],
        "moments": "".join(moments),
    }


def of_mains(
    hertz: float, bases: tuple[float, ...] = MAINS
) -> tuple[float, int] | None:
    fits = [
        (abs(hertz / (base * round(hertz / base)) - 1), base, round(hertz / base))
        for base in bases
        if round(hertz / base) >= 1
    ]
    off, base, order = min(fits)
    return (base, order) if off <= MAINS_WITHIN and hertz <= MAINS_TOP_HZ else None


def family_of(hertz: float, more: float = 0.0) -> str | None:
    if mains := of_mains(hertz):
        return f"{mains[1]} x {mains[0]:g}"
    order = round(hertz / DIGITAL_HZ)
    return (
        f"{order} x {DIGITAL_HZ:g}"
        if order and abs(hertz - order * DIGITAL_HZ) <= DIGITAL_WITHIN * hertz + more
        else None
    )


def lines_of(seen: Seen) -> tuple[list[dict], float | None]:
    share = stood_out(seen)
    hertz = np.arange(len(share)) * seen.step
    top = share >= maximum_filter1d(share, 2 * round(NEXT_HZ / seen.step) + 1)
    found = []
    for at in np.flatnonzero(
        top[:-2] & (share[:-2] >= MAINS_SHARE) & (hertz[:-2] >= FROM_HZ)
    ):
        asked = (
            of_mains(hertz[at])
            or of_mains(hertz[at], PRETEND)
            or family_of(hertz[at], 2 * seen.step)
        )
        if not asked and share[at] < SEEN_SHARE:
            continue
        told = told_of(seen, int(at))
        if told and (not (found and told["hz"] - found[-1]["hz"] < NEXT_HZ)):
            found.append({**told, "family": family_of(told["hz"])})
    beat = with_the_beat(found)
    return (
        [
            line
            for line in found
            if line["family"]
            or of_mains(line["hz"], PRETEND)
            or line["under_loud_db"] > -OTHERS_UNDER_DB
        ],
        beat,
    )


def beat_of(found: list[dict]) -> float | None:
    hertz = np.array([line["hz"] for line in found if line["hz"] < BEAT_LINES_TO_HZ])
    if len(hertz) < BEAT_FEWEST:
        return None
    apart = np.abs(hertz[:, None] - hertz[None])
    apart = apart[(apart > BEAT_HZ[0]) & (apart < BEAT_HZ[1])]
    best = (BEAT_OVER_CHANCE, None)
    for step in np.arange(BEAT_HZ[0], BEAT_HZ[1], 0.002):
        close = np.abs(apart - step) < BEAT_WITHIN_HZ
        if close.sum() < BEAT_FEWEST:
            continue
        exact = float(np.median(apart[close]))
        for _ in range(3):
            order = np.round(hertz / exact)
            fits = np.abs(hertz - exact * order) < BEAT_WITHIN_HZ
            if fits.sum() < BEAT_FEWEST:
                break
            exact = float((hertz[fits] * order[fits]).sum() / (order[fits] ** 2).sum())
        fits = np.abs(hertz - exact * np.round(hertz / exact)) < BEAT_WITHIN_HZ
        chance = min(1.0, 2 * BEAT_WITHIN_HZ / exact)
        over = (fits.sum() - chance * len(hertz)) / np.sqrt(
            len(hertz) * chance * (1 - chance) + 1e-09
        )
        if fits.sum() >= BEAT_FEWEST and over > best[0]:
            best = (float(over), exact)
    return best[1]


def with_the_beat(found: list[dict]) -> float | None:
    beat, hertz = (beat_of(found), np.array([line["hz"] for line in found]))
    for line in found:
        fits = beat is not None and abs(
            line["hz"] - beat * round(line["hz"] / beat)
        ) < max(BEAT_WITHIN_HZ, 0.0001 * line["hz"])
        beside = (
            np.abs(
                np.abs(hertz - line["hz"])[:, None] - (beat or 1) * np.array([1, 2, 4])
            )
            < 2 * BEAT_WITHIN_HZ
        )
        line["of_the_beat"] = bool(fits and beside.any())
    return beat


def bands() -> list[dict]:
    songs = [
        {
            "name": song["song"],
            "kind": "ours",
            "file": song["stems"]["instrumental"]["file"],
            "people": song["heard"]["band"]
            or song["heard"]["voices"]
            or [song["singer"]],
        }
        for song in json.loads(SONGS.read_text(encoding="utf-8"))
    ]
    guests = json.loads(GUESTS.read_text(encoding="utf-8"))
    return songs + [
        {
            "name": band["name"],
            "kind": "without a singer",
            "file": band["file"],
            "people": band["heard"]["band"],
        }
        for group in GUEST_GROUPS
        for band in guests[group]
    ]


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Tones in the bands that hold one frequency through the "
            "whole song. Only reads the recordings."
        )
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--only", nargs="+")
    args = parser.parse_args()
    done = (
        {
            json.loads(line)["name"]
            for line in args.out.read_text(encoding="utf-8").splitlines()
        }
        if args.out.exists()
        else set()
    )
    for band in bands():
        if band["name"] in done or (args.only and band["name"] not in args.only):
            continue
        wave, rate = sf.read(DATA / band["file"], dtype="float32", always_2d=True)
        seen = Seen(wave, rate)
        found, beat = lines_of(seen)
        row = {
            **band,
            "seconds": round(len(wave) / rate, 1),
            "rate": rate,
            "frames": int(seen.live.sum()),
            "loud_db": round(seen.loud, 1),
            "beat_hz": beat and round(beat, 4),
            "lines": found,
        }
        with args.out.open("a", encoding="utf-8") as out:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
        emit(band["name"], len(row["lines"]), flush=True)


if __name__ == "__main__":
    main()
