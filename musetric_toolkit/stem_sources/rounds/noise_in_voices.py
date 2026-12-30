# ruff: noqa: PLR2004
from __future__ import annotations

import argparse
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from musetric_toolkit.stem_sources.locations import FFMPEG
from musetric_toolkit.stem_sources.output import emit

RATE = 44100
VOICES = ("dry_lead", "double_harmony", "backing", "voices")
SILENCE = 1e-10
LEAST = 1e-20
UNDER_VOICE_DB = -25.0
MOST_PLACES = 20
SHORT, MIDDLE, POP, LONG, WIDE = (512, 2048, 4096, 8192, 32768)
LINE_HZ = (30.0, 9000.0)
LINE_OVER_DB = 10.0
LINE_LEAST_DB = -72.0
LINE_IN_BAND_DB = 12.0
LINE_PAUSE_FRAMES = 40
LINE_FRAMES = 110
MAINS_HZ = (50.0, 60.0)
LOW_HZ = (20.0, 200.0)
LOW_UNDER_SINGING_HZ = (20.0, 80.0)
LOW_LEAST_DB = -41.0
LOW_LEAST_SECONDS = 3.0
HISS_HZ = (200.0, 16000.0)
HISS_LEAST_DB = -51.0
HISS_LEAST_SECONDS = 2.0
STEADY_SECONDS = 0.6
STEADY_DB = 2.0
PLACE_SECONDS = 4.0
PLACE_LIVE = 0.7
PLACE_UNDER_DB = 6.0
RISE_LOW_HZ = ((20.0, 45.0), (45.0, 60.0), (60.0, 90.0), (90.0, 150.0), (150.0, 300.0))
RISE_HIGH_HZ = ((300.0, 1000.0), (1000.0, 5000.0), (5000.0, 16000.0))
RISE_WINDOW_SECONDS = 0.5
RISE_DB = 8.0
RISE_LEAST_DB = -48.0
RISE_LOW_SECONDS = 1.0
RISE_HIGH_SECONDS = 3.0
VOICE_HZ = (150.0, 8000.0)
NO_VOICE_DB = -30.0
DENSE_HZ = (200.0, 4000.0)
NOISE_SHARE = 0.6
DENSE_LEAST_DB = -20.0
DENSE_SECONDS = 8.0
DENSE_SPREAD_DB = 8.0
CLICK_HZ = ((80.0, 1000.0), (1000.0, 5000.0), (5000.0, 16000.0))
CLICK_SECONDS = 0.07
CLICK_OVER_DB = 12.0
CLICK_LEAST_DB = -45.0
CLICK_TRACK_DB = -27.5
VOICE_DB = -32.0
VOICE_SECONDS = 0.15
AFTER_VOICE_SECONDS = 0.7
BEFORE_VOICE_SECONDS = 0.35
BREATH_WITHIN_SECONDS = 0.6
BREATH_OVER_DB = 6.0
POP_HZ = (12.0, 65.0)
POP_DB = -12.0
POP_SECONDS = 0.6
LEAST_POPS = 5
LEAK_OVER_DB = 6.0


@dataclass(frozen=True)
class Spectra:
    power: np.ndarray
    hertz: np.ndarray
    size: int
    hop: int

    @property
    def rate(self) -> float:
        return RATE / self.hop

    def band(self, low: float, high: float) -> np.ndarray:
        return self.power[:, (self.hertz >= low) & (self.hertz < high)].sum(1)


@dataclass(frozen=True)
class Track:
    voice: np.ndarray
    others: np.ndarray
    loud: float


def read(ffmpeg: str, path: Path) -> np.ndarray:
    command = [
        ffmpeg,
        "-v",
        "error",
        "-i",
        str(path),
        "-ac",
        "1",
        "-ar",
        str(RATE),
        "-f",
        "f32le",
        "-",
    ]
    return np.frombuffer(
        subprocess.run(command, capture_output=True, check=True).stdout,  # noqa: S603
        np.float32,
    )


def decibels(power) -> np.ndarray:
    return 10 * np.log10(np.maximum(power, LEAST))


def frames(wave: np.ndarray, size: int, hop: int) -> np.ndarray:
    return np.lib.stride_tricks.sliding_window_view(wave, size)[::hop]


def spectra(wave: np.ndarray, size: int, hop: int) -> Spectra:
    window = np.hanning(size).astype(np.float32)
    scale = 2 / size / float((window**2).sum())
    pieces = frames(wave, size, hop)
    step = max(1, 2**22 // size)
    power = [
        np.abs(np.fft.rfft(pieces[start : start + step] * window)) ** 2 * scale
        for start in range(0, len(pieces), step)
    ]
    return Spectra(
        np.concatenate(power).astype(np.float32),
        np.fft.rfftfreq(size, 1 / RATE),
        size,
        hop,
    )


def levels(wave: np.ndarray, size: int, hop: int, parts: int) -> np.ndarray:
    pieces = frames(wave, size, hop)
    return (pieces.reshape(len(pieces), parts, -1).astype(np.float64) ** 2).mean(2)


def loudness(wave: np.ndarray) -> float | None:
    power = levels(wave, MIDDLE, MIDDLE // 2, 1)[:, 0]
    heard = power[power > 1e-06]
    return float(np.percentile(heard, 90)) if len(heard) else None


def runs(mask: np.ndarray) -> np.ndarray:
    return np.flatnonzero(
        np.diff(np.concatenate([[0], mask.astype(int), [0]]))
    ).reshape(-1, 2)


def joined(found: np.ndarray, gap: int) -> list[list[int]]:
    whole: list[list[int]] = []
    for start, stop in found.tolist():
        if whole and start - whole[-1][1] <= gap:
            whole[-1][1] = stop
        else:
            whole.append([start, stop])
    return whole


def running(values: np.ndarray, reach: int, share: float) -> np.ndarray:
    padded = np.pad(values, reach, mode="edge")
    return np.percentile(
        np.lib.stride_tricks.sliding_window_view(padded, 2 * reach + 1), share, axis=1
    )


def surety(margin: float, span: float) -> float:
    return round(float(0.5 + 0.5 * np.clip(margin / span, 0, 1)), 2)


def place(start: float, stop: float, level: float) -> dict:
    return {
        "from": round(float(start), 2),
        "to": round(float(stop), 2),
        "db": round(float(level), 1),
    }


def live_and_rest(track: Track, size: int, hop: int) -> tuple[np.ndarray, np.ndarray]:
    power = levels(track.voice, size, hop, 16)
    live = power.min(1) > SILENCE
    return (
        live,
        live
        & (power.max(1) < track.loud * 10 ** ((UNDER_VOICE_DB + 5) / 10))
        & (power.mean(1) < track.loud * 10 ** (UNDER_VOICE_DB / 10)),
    )


def quiet_places(
    track: Track, own: np.ndarray, noise_db: float, size: int, hop: int
) -> list[dict]:
    rate, length = (RATE / hop, int(PLACE_SECONDS * RATE / hop))
    if len(own) < length:
        return []
    live, _ = live_and_rest(track, size, hop)
    whole = np.minimum(levels(track.voice, size, hop, 1)[:, 0], track.loud)
    alive = np.lib.stride_tricks.sliding_window_view(live, length).mean(1)
    loud = np.lib.stride_tricks.sliding_window_view(whole, length).mean(1)
    noise = np.percentile(
        np.lib.stride_tricks.sliding_window_view(own, length), 30, axis=1
    )
    fit = (alive > PLACE_LIVE) & (
        decibels(noise / track.loud) > noise_db - PLACE_UNDER_DB
    )
    chosen: list[int] = []
    for index in np.argsort(np.where(fit, loud, np.inf)):
        if len(chosen) == 4 or not fit[index]:
            break
        if all(abs(index - other) >= length for other in chosen):
            chosen.append(int(index))
    return [
        place(
            index / rate,
            index / rate + PLACE_SECONDS,
            decibels(noise[index] / track.loud),
        )
        for index in chosen
    ]


def is_mains(hertz: float) -> bool:
    return any(
        abs(hertz - base * round(hertz / base)) < 1.0 and 1 <= round(hertz / base) <= 10
        for base in MAINS_HZ
    )


def exact(power: np.ndarray, index: int, step: float) -> float:
    left, middle, right = np.log(np.maximum(power[index - 1 : index + 2], LEAST))
    bend = left - 2 * middle + right
    return float((index + (0.5 * (left - right) / bend if bend else 0.0)) * step)


def lines_in(
    own: Spectra, theirs: Spectra, chosen: np.ndarray, loud: float
) -> list[dict]:
    middle, band = (
        np.percentile(each.power[chosen], 30, axis=0) for each in (own, theirs)
    )
    over = decibels(middle / np.maximum(running(middle, 12, 50), LEAST))
    band_over = decibels(
        np.maximum(band, SILENCE / RATE)
        / np.maximum(running(band, 12, 50), SILENCE / RATE)
    )
    peaks = (
        np.flatnonzero(
            (middle[2:-2] > middle[1:-3])
            & (middle[2:-2] >= middle[3:-1])
            & (over[2:-2] >= LINE_OVER_DB)
        )
        + 2
    )
    found = []
    for index in peaks:
        hertz, level = (
            exact(middle, index, own.hertz[1]),
            float(decibels(middle[index - 2 : index + 3].sum() / loud)),
        )
        in_band = band_over[index - 1 : index + 2].max() >= LINE_IN_BAND_DB and (
            not is_mains(hertz)
        )
        if LINE_HZ[0] < hertz < LINE_HZ[1] and level >= LINE_LEAST_DB and (not in_band):
            found.append(
                {
                    "hz": round(hertz, 1),
                    "db": round(level, 1),
                    "over_db": round(float(over[index]), 1),
                }
            )
    return found


def lines(track: Track) -> list[dict]:
    own, theirs = (
        spectra(track.voice, WIDE, WIDE // 4),
        spectra(track.others, WIDE, WIDE // 4),
    )
    live, rest = live_and_rest(track, WIDE, WIDE // 4)
    found: list[dict] = []
    for name, chosen, least in (
        ("pauses", rest, LINE_PAUSE_FRAMES),
        ("under the singing", live, LINE_FRAMES),
    ):
        if chosen.sum() >= least:
            found += [
                {**line, "seen_in": name}
                for line in lines_in(own, theirs, chosen, track.loud)
                if all(abs(line["hz"] - other["hz"]) > 2 for other in found)
            ]
    held_note = any(
        line["db"] > UNDER_VOICE_DB and (not is_mains(line["hz"])) for line in found
    )
    return sorted(
        (line for line in found if is_mains(line["hz"]) or not held_note),
        key=lambda line: -line["db"],
    )


def line_find(track: Track, found: list[dict]) -> list[dict]:
    if not found:
        return []
    best = found[0]
    own = spectra(track.voice, LONG, LONG // 4)
    around = own.band(best["hz"] - 8, best["hz"] + 8)
    return [
        {
            "kind": "line",
            "value": {**best, "others": found[1:10]},
            "places": quiet_places(track, around, best["db"], own.size, own.hop),
            "sure": surety(best["over_db"] - LINE_OVER_DB, 15),
        }
    ]


def low_floor(track: Track, own: Spectra, found: list[dict]) -> list[dict]:
    live, rest = live_and_rest(track, own.size, own.hop)
    in_pauses = rest.sum() >= LOW_LEAST_SECONDS * own.rate
    low = own.band(*(LOW_HZ if in_pauses else LOW_UNDER_SINGING_HZ))
    chosen, share = (rest, 50) if in_pauses else (live, 20)
    if chosen.sum() < LOW_LEAST_SECONDS * own.rate:
        return []
    level = float(decibels(np.percentile(low[chosen], share) / track.loud))
    if level < LOW_LEAST_DB:
        return []
    value = {
        "part": "low",
        "db": round(level, 1),
        "seen_in": "pauses" if in_pauses else "under the singing",
        "seconds": round(float(chosen.sum() / own.rate), 1),
        "lines_hz": [line["hz"] for line in found if line["hz"] < LOW_HZ[1]],
    }
    return [
        {
            "kind": "floor",
            "value": value,
            "places": quiet_places(track, low, level, own.size, own.hop),
            "sure": surety(level - LOW_LEAST_DB, 10),
        }
    ]


def noise_share(own: Spectra) -> np.ndarray:
    length, step = (int(STEADY_SECONDS * own.rate), 4)
    kept = own.power[:, (own.hertz >= DENSE_HZ[0]) & (own.hertz < DENSE_HZ[1])]
    sums = np.concatenate(
        [np.zeros((1, kept.shape[1])), np.cumsum(kept, 0, dtype=np.float64)]
    )
    whole = (sums[length:] - sums[:-length])[::step] / length
    around = np.lib.stride_tricks.sliding_window_view(
        np.pad(whole, ((0, 0), (12, 12)), mode="edge"), 25, axis=1
    )
    middle = np.stack([np.median(row, axis=1) for row in around])
    return np.repeat(middle.sum(1) / np.maximum(whole.sum(1), LEAST), step)


def covered(chosen: np.ndarray, length: int) -> np.ndarray:
    whole = np.zeros(len(chosen) + length - 1, bool)
    for index in np.flatnonzero(chosen):
        whole[index : index + length] = True
    return whole


def hiss_floor(track: Track, shares: np.ndarray, share_rate: float) -> list[dict]:
    fine = spectra(track.voice, MIDDLE, MIDDLE // 2)
    own, length = (fine.band(*HISS_HZ), int(STEADY_SECONDS * fine.rate))
    live, _ = live_and_rest(track, MIDDLE, MIDDLE // 2)
    pieces = np.lib.stride_tricks.sliding_window_view(
        decibels(own / track.loud), length
    )
    middle = np.median(pieces, axis=1)
    steady = (
        np.lib.stride_tricks.sliding_window_view(live, length).all(1)
        & (pieces.std(1) < STEADY_DB)
        & (middle < UNDER_VOICE_DB)
    )
    noisy = (
        shares[
            np.minimum(
                (np.arange(len(steady)) / fine.rate * share_rate).astype(int),
                len(shares) - 1,
            )
        ]
        > NOISE_SHARE
    )
    chosen = steady & noisy
    seconds = float(covered(chosen, length).sum() / fine.rate)
    if seconds < HISS_LEAST_SECONDS or np.median(middle[chosen]) < HISS_LEAST_DB:
        return []
    level = float(np.median(middle[chosen]))
    value = {
        "part": "hiss",
        "db": round(level, 1),
        "seen_in": "pauses",
        "seconds": round(seconds, 1),
        "changes_db": round(float(np.ptp(np.percentile(middle[chosen], [10, 90]))), 1),
    }
    return [
        {
            "kind": "floor",
            "value": value,
            "places": quiet_places(track, own, level, fine.size, fine.hop),
            "sure": surety(level - HISS_LEAST_DB, 10),
        }
    ]


def of_band(own: np.ndarray, theirs: np.ndarray, start: int, stop: int) -> bool:
    playing = (theirs > SILENCE) & (own > SILENCE)
    if playing.sum() < 40:
        return False
    playing &= theirs >= np.percentile(theirs[playing], 75)
    leak = np.percentile(own[playing] / theirs[playing], 10)
    around = slice(max(0, start - 2), stop + 2)
    return bool(
        own[start:stop].max() < leak * theirs[around].max() * 10 ** (LEAK_OVER_DB / 10)
    )


def after_voice(voiced: np.ndarray, length: int) -> np.ndarray:
    since = np.concatenate([[0], np.cumsum(voiced)])
    index = np.arange(len(voiced))
    return since[index + 1] > since[np.maximum(index + 1 - length, 0)]


def rises(track: Track, own: Spectra, theirs: Spectra) -> list[dict]:
    live, _ = live_and_rest(track, own.size, own.hop)
    voiced = live & (own.band(*VOICE_HZ) >= track.loud * 10 ** (NO_VOICE_DB / 10))
    length = int(RISE_WINDOW_SECONDS * own.rate)
    free = np.lib.stride_tricks.sliding_window_view(
        live & ~after_voice(voiced, length), length
    ).all(1)
    if free.sum() < 20:
        return []
    marked = {
        RISE_LOW_SECONDS: np.zeros(len(free), bool),
        RISE_HIGH_SECONDS: np.zeros(len(free), bool),
    }
    highest = np.full(len(free), -np.inf)
    for bands, seconds in (
        (RISE_LOW_HZ, RISE_LOW_SECONDS),
        (RISE_HIGH_HZ, RISE_HIGH_SECONDS),
    ):
        for low, high in bands:
            power, band = (own.band(low, high), theirs.band(low, high))
            level = decibels(
                np.percentile(
                    np.lib.stride_tricks.sliding_window_view(power, length), 20, axis=1
                )
                / track.loud
            )
            up = free & (level > max(np.median(level[free]) + RISE_DB, RISE_LEAST_DB))
            for start, stop in joined(runs(up), 2):
                if (stop - start + length) / own.rate >= seconds and (
                    not of_band(power, band, start, stop + length)
                ):
                    marked[seconds][start:stop] = True
                    highest[start:stop] = np.maximum(
                        highest[start:stop], level[start:stop]
                    )
    whole = joined(runs(marked[RISE_LOW_SECONDS] | marked[RISE_HIGH_SECONDS]), length)
    return [
        place(start / own.rate, (stop + length) / own.rate, highest[start:stop].max())
        for start, stop in whole
    ]


def dense(track: Track, shares: np.ndarray, own: Spectra) -> list[dict]:
    length = int(STEADY_SECONDS * own.rate)
    each = levels(track.voice, own.size, own.hop, 1)[:, 0]
    short, power = (decibels(each), np.concatenate([[0.0], np.cumsum(each)]))
    level = decibels((power[length:] - power[:-length]) / length / track.loud)
    count = min(len(level), len(shares))
    loud = (level[:count] > DENSE_LEAST_DB) & (shares[:count] > NOISE_SHARE)
    found = []
    for start, stop in runs(loud):
        spread = np.ptp(np.percentile(short[start : stop + length], [10, 90]))
        if (stop - start) / own.rate >= DENSE_SECONDS and spread < DENSE_SPREAD_DB:
            found.append(
                place(
                    start / own.rate,
                    (stop + length) / own.rate,
                    np.median(level[start:stop]),
                )
            )
    return found


def outside(
    track: Track, own: Spectra, theirs: Spectra, shares: np.ndarray
) -> list[dict]:
    finds = []
    for part, places, sure in (
        ("rises in the pauses", rises(track, own, theirs), 0.5),
        ("covers the voice", dense(track, shares, own), 0.6),
    ):
        if places:
            strongest = sorted(places, key=lambda each: -each["db"])
            seconds = sum(each["to"] - each["from"] for each in places)
            finds.append(
                {
                    "kind": "outside",
                    "value": {
                        "part": part,
                        "count": len(places),
                        "db": strongest[0]["db"],
                        "seconds": round(seconds, 1),
                    },
                    "places": strongest[:MOST_PLACES],
                    "sure": sure,
                }
            )
    return finds


def alone(voiced: np.ndarray, start: int, stop: int, rate: float) -> bool:
    before = voiced[max(0, start - int(AFTER_VOICE_SECONDS * rate)) : start]
    after = voiced[stop : stop + int(BEFORE_VOICE_SECONDS * rate)]
    return not before.any() and (not after.any())


def short_sounds(level: np.ndarray, rate: float) -> list[tuple[int, int, int]]:
    reach, near, far = (int(0.03 * rate), int(0.02 * rate), int(0.35 * rate))
    highest = np.lib.stride_tricks.sliding_window_view(
        np.pad(level, reach, constant_values=-np.inf), 2 * reach + 1
    ).max(1)
    found = []
    for peak in np.flatnonzero((level == highest) & (level > CLICK_LEAST_DB)):
        start = stop = int(peak)
        while (
            start > 0
            and level[start - 1] > level[peak] - 10
            and (peak - start <= CLICK_SECONDS * rate)
        ):
            start -= 1
        while (
            stop < len(level)
            and level[stop] > level[peak] - 10
            and (stop - start <= CLICK_SECONDS * rate)
        ):
            stop += 1
        before, after = (
            level[max(0, start - far) : max(0, start - near)],
            level[stop + 2 * near : stop + far],
        )
        if (
            (stop - start) / rate <= CLICK_SECONDS
            and len(before)
            and len(after)
            and (
                max(np.percentile(before, 85), np.percentile(after, 85))
                < level[peak] - CLICK_OVER_DB
            )
        ):
            found.append((start, int(peak), stop))
    return found


def at_edit(voice: np.ndarray, each: dict) -> bool:
    start, stop = (int(each[side] * RATE) for side in ("from", "to"))
    beside = (
        voice[max(0, start - SHORT * 2) : max(0, start - SHORT)],
        voice[stop + SHORT : stop + SHORT * 2],
    )
    return any(len(part) > 0 and float((part**2).mean()) < SILENCE for part in beside)


def before_breath(level: np.ndarray, each: dict, rate: float) -> bool:
    start, stop = (int(each["from"] * rate), int(each["to"] * rate))
    before = level[max(0, start - int(0.35 * rate)) : max(1, start - int(0.02 * rate))]
    after = level[stop + int(0.03 * rate) : stop + int(BREATH_WITHIN_SECONDS * rate)]
    return any(
        (
            end - begin > VOICE_SECONDS * rate
            for begin, end in runs(after > np.median(before) + BREATH_OVER_DB)
        )
    )


def clicks(track: Track) -> list[dict]:
    own, theirs = (
        spectra(track.voice, SHORT, SHORT // 4),
        spectra(track.others, SHORT, SHORT // 4),
    )
    bands = [(own.band(*band), theirs.band(*band)) for band in CLICK_HZ]
    voiced = np.zeros(len(own.power), bool)
    total = np.maximum(decibels(sum((power for power, _ in bands)) / track.loud), -80)
    for start, stop in runs(total > VOICE_DB):
        voiced[start:stop] = stop - start > VOICE_SECONDS * own.rate
    found: list[dict] = []
    for power, band in bands:
        level = np.maximum(decibels(power / track.loud), -80)
        for start, peak, stop in short_sounds(level, own.rate):
            if alone(voiced, start, stop, own.rate) and (
                not of_band(power, band, start, stop)
            ):
                found.append(
                    place(start / own.rate, stop / own.rate + SHORT / RATE, level[peak])
                )
    single: list[dict] = []
    for each in sorted(found, key=lambda each: -each["db"]):
        if all(abs(each["from"] - other["from"]) > 0.08 for other in single):
            single.append(each)
    if not single or single[0]["db"] < CLICK_TRACK_DB:
        return []
    mouths = sum(before_breath(total, each, own.rate) for each in single)
    value = {
        "count": len(single),
        "db": single[0]["db"],
        "at_edits": sum(at_edit(track.voice, each) for each in single),
        "before_a_breath": mouths,
    }
    sure = surety(single[0]["db"] - CLICK_TRACK_DB, 20) * (1 - mouths / len(single) / 2)
    return [
        {
            "kind": "click",
            "value": value,
            "places": single[:MOST_PLACES],
            "sure": round(sure, 2),
        }
    ]


def pops(track: Track) -> list[dict]:
    own, theirs = (
        spectra(track.voice, POP, POP // 4),
        spectra(track.others, POP, POP // 4),
    )
    power, band = (own.band(*POP_HZ), theirs.band(*POP_HZ))
    level = decibels(power / track.loud)
    found = []
    for start, stop in runs(level > POP_DB - 8):
        if (
            level[start:stop].max() >= POP_DB
            and (stop - start) / own.rate < POP_SECONDS
            and (not of_band(power, band, start, stop))
        ):
            found.append(
                place(
                    start / own.rate,
                    stop / own.rate + POP / RATE,
                    level[start:stop].max(),
                )
            )
    if len(found) < LEAST_POPS:
        return []
    found.sort(key=lambda each: -each["db"])
    return [
        {
            "kind": "pop",
            "value": {"count": len(found), "db": found[0]["db"]},
            "places": found[:MOST_PLACES],
            "sure": surety(len(found) - LEAST_POPS, 25),
        }
    ]


def finds(voice: np.ndarray, others: np.ndarray) -> list[dict]:
    loud = loudness(voice)
    if loud is None:
        return []
    track = Track(voice, others, loud)
    found = lines(track)
    own, theirs = (spectra(voice, LONG, LONG // 4), spectra(others, LONG, LONG // 4))
    shares = noise_share(own)
    return [
        *line_find(track, found),
        *low_floor(track, own, found),
        *hiss_floor(track, shares, own.rate),
        *outside(track, own, theirs, shares),
        *clicks(track),
        *pops(track),
    ]


def of_song(task: tuple[str, str, dict]) -> list[dict]:
    ffmpeg, root, song = task
    waves = {
        name: read(ffmpeg, Path(root) / stem["file"])
        for name, stem in song["stems"].items()
    }
    rooms = [
        read(ffmpeg, Path(root) / room["file"]) for room in song.get("rooms") or []
    ]
    whole = np.zeros(max(len(wave) for wave in [*waves.values(), *rooms]), np.float32)
    for wave in [*waves.values(), *rooms]:
        whole[: len(wave)] += wave
    rows = []
    for name in VOICES:
        if name in waves:
            others = whole[: len(waves[name])] - waves[name]
            rows += [
                {"song": song["song"], "track": name, **find}
                for find in finds(waves[name], others)
            ]
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Noise in the recorded voices: steady lines, a steady "
            "floor, slow noise from outside, clicks and breath that "
            "hits the microphone, each with its level under the "
            "loud voice and the places where it is heard best."
        )
    )
    parser.add_argument("--songs", type=Path, required=True)
    parser.add_argument(
        "--root",
        type=Path,
        required=True,
        help="the folder with the data of all rounds",
    )
    parser.add_argument("--ffmpeg", default=FFMPEG)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--only", nargs="*", help="names of songs, all of them if left out"
    )
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    songs = [
        song
        for song in json.loads(args.songs.read_text(encoding="utf-8"))
        if not args.only or song["song"] in args.only
    ]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = [
            row
            for found in pool.map(
                of_song, [(args.ffmpeg, str(args.root), song) for song in songs]
            )
            for row in found
        ]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(rows, indent=1) + "\n", encoding="utf-8", newline="\n"
    )
    for kind in ("line", "floor", "outside", "click", "pop"):
        emit(kind, len({row["song"] for row in rows if row["kind"] == kind}), "songs")


if __name__ == "__main__":
    main()
