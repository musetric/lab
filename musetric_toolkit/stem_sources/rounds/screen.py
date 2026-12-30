# ruff: noqa: PLR2004
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import cached_property
from itertools import combinations, pairwise
from pathlib import Path

import numpy as np

import musetric_toolkit.stem_sources.rounds.voice_signal as signal
from musetric_toolkit.stem_sources.output import emit
from musetric_toolkit.stem_sources.rounds import rebuild

LEAK_RATE = 22050
LEAK_SIZE = 2048
LEAK_HOP = 512
PAUSE_HZ = (100, 9000)
COPY_HZ = (1000, 9000)
LEAK_FRAMES = 3000
LEAST_FRAMES = 100
CHANCE_SHIFTS = (701, 1303, -907)
CHANCE_FACTOR = 2.0
CHANCE_PLACES = 40
CHANCE_NEAREST = 690
CHANCE_PERCENTILE = 95
PAUSE_BEFORE = 3
PAUSE_AFTER = 8
SOUNDING_DBFS = -85
RETURN_SECONDS = 4
RETURN_FAR_SECONDS = 20
RETURN_PEAK = 12
SHARED_FROM_HZ = 300
SHARED_REACH_SECONDS = 0.2
SHARED_DBFS = -60
SHARED_LIKENESS = 0.6
SHARED_LAG_SAMPLES = 3
SHARED_SPANS = 5
WHOLE = "all instruments"
FULL_RATE = 44100
CLIPPED_RUN = 3
CUT_DROP_DB = 20
NEAR_LAGS = np.arange(-15, 16)
FAR_LAGS = np.concatenate([np.arange(-900, -200, 37), np.arange(200, 901, 37)])
PHRASE_GAP = 10
LEAST_PHRASE = 15
LONGEST_PHRASE = 80
LEAD_WIDENING = 7
PERIODICITY_LIMIT = 0.94
BETWEEN_LIMIT_DB = -5.0
COPY_LIMIT_DB = -30.0
COPY_SHARE = 0.01
LEAK_LIMIT_DB = -45.0
PAUSE_SECONDS = 5.0
WITH_LEAD = 0.8
SAME_WORDS = 0.35
SETTLED = 0.9
SAME_TIME_MS = 60
BOTH_SECONDS = 5.0
VOICE_LIKE = {"voiced": 0.4, "moving": 0.5, "slope": 1.8, "change": 2.2}


@dataclass(frozen=True)
class Job:
    clip: dict
    round_dir: str
    clips_dir: str
    ffmpeg: str
    leads: tuple[str, ...]


@dataclass(frozen=True)
class Song:
    job: Job

    @property
    def tracks(self) -> list[dict]:
        return self.job.clip["tracks"]

    @cached_property
    def vocal_names(self) -> list[str]:
        return [
            track["name"] for track in self.tracks if track["role"] != "instrumental"
        ]

    def track_samples(self, name: str, rate: int) -> np.ndarray:
        path = Path(self.job.clips_dir) / self.job.clip["folder"] / f"{name}.flac"
        return signal.decoded(self.job.ffmpeg, path, rate)[:, 0]

    def source_samples(self, source: dict, rate: int) -> np.ndarray:
        length = round(self.job.clip["samples"] * rate / FULL_RATE)
        samples = signal.decoded(
            self.job.ffmpeg, Path(self.job.round_dir) / source["path"], rate
        )[:, 0]
        if "read_as_rate" in source:
            places = (
                np.arange(int(len(samples) * FULL_RATE / source["read_as_rate"]))
                * source["read_as_rate"]
                / FULL_RATE
            )
            samples = np.interp(places, np.arange(len(samples)), samples)
        return (
            placed(samples, source, rate, length)
            * float(np.sqrt(np.mean(np.square(source.get("gain", 1.0)))))
            * self.level
        )

    @property
    def level(self) -> float:
        return (
            10 ** (self.job.clip["gain"]["db"] / 20) if "gain" in self.job.clip else 1.0
        )

    @cached_property
    def instruments(self) -> list[dict]:
        return [
            source
            for track in self.tracks
            if track["role"] == "instrumental"
            for source in track["sources"]
        ]


def placed(samples: np.ndarray, source: dict, rate: int, length: int) -> np.ndarray:
    total = np.zeros(length)
    for piece in source.get("pieces") or [
        {"offset_samples": source.get("offset_samples", 0)}
    ]:
        offset = round(piece["offset_samples"] * rate / FULL_RATE)
        start = max(round(piece.get("from_sample", 0) * rate / FULL_RATE), -offset, 0)
        end = min(
            round(piece.get("to_sample", length * FULL_RATE / rate) * rate / FULL_RATE),
            len(samples) - offset,
            length,
        )
        if end > start:
            total[start:end] += samples[start + offset : end + offset]
    return total


def spectra(
    samples: np.ndarray, frames: np.ndarray, band: tuple[int, int]
) -> np.ndarray:
    padded = np.concatenate([np.zeros(LEAK_SIZE // 2), samples, np.zeros(LEAK_SIZE)])
    pieces = np.lib.stride_tricks.sliding_window_view(padded, LEAK_SIZE)[::LEAK_HOP][
        frames
    ]
    hz = np.fft.rfftfreq(LEAK_SIZE, 1 / LEAK_RATE)
    chosen = (hz >= band[0]) & (hz <= band[1])
    return np.fft.rfft(pieces * np.hanning(LEAK_SIZE), axis=1)[:, chosen].astype(
        np.complex64
    )


def explained_power(target: np.ndarray, inputs: np.ndarray) -> float:
    turned = inputs.conj().transpose(1, 2, 0)
    gram = turned @ inputs.transpose(1, 0, 2)
    cross = turned @ target.T[:, :, None]
    count = gram.shape[1]
    small = 1e-06 * np.trace(gram, axis1=1, axis2=2).real / count + 1e-12
    filters = np.linalg.solve(
        gram + small[:, None, None] * np.eye(count, dtype=gram.dtype), cross
    )
    return float((cross.conj() * filters).sum().real)


def chosen_frames(mask: np.ndarray) -> np.ndarray:
    found = np.flatnonzero(mask)
    return (
        found
        if len(found) <= LEAK_FRAMES
        else found[np.linspace(0, len(found) - 1, LEAK_FRAMES).astype(int)]
    )


def beyond_chance(share, found: float, count: int) -> bool:
    places = np.linspace(CHANCE_NEAREST, count - CHANCE_NEAREST, CHANCE_PLACES).astype(
        int
    )
    return found > np.percentile([share(place) for place in places], CHANCE_PERCENTILE)


def explained(
    target: np.ndarray,
    inputs: list[np.ndarray],
    mask: np.ndarray,
    band: tuple[int, int],
) -> dict | None:
    frames = chosen_frames(mask)
    if len(frames) < LEAST_FRAMES:
        return None
    wanted = spectra(target, frames, band)
    power = float((np.abs(wanted) ** 2).sum())
    if power <= 0:
        return None

    def share(shift: int) -> float:
        moved = (frames + shift) % len(mask)
        return (
            explained_power(
                wanted,
                np.stack([spectra(samples, moved, band) for samples in inputs], 2),
            )
            / power
        )

    found, chance = (
        share(0),
        float(np.mean([share(shift) for shift in CHANCE_SHIFTS])),
    )
    counts = found > CHANCE_FACTOR * chance and beyond_chance(share, found, len(mask))
    beyond = (found - chance) / max(1 - chance, 0.001) if counts else 0.0
    return {
        "share": found,
        "chance": chance,
        "power": power,
        "explained_power": beyond * power,
    }


def frame_mask(spans: np.ndarray, count: int) -> np.ndarray:
    places = (np.arange(count) * LEAK_HOP / LEAK_RATE * 10).astype(int)
    return spans[np.minimum(places, len(spans) - 1)]


def pauses_of(active: np.ndarray) -> np.ndarray:
    widened = active.copy()
    for start, end in signal.runs(active):
        widened[max(0, start - PAUSE_BEFORE) : end + PAUSE_AFTER] = True
    return ~widened


def mean_level(levels: np.ndarray) -> float:
    return float(signal.decibels(np.mean(10 ** (levels / 10))))


def level_or_none(power: float, against: float) -> float | None:
    return float(10 * np.log10(power / against)) if power > 0 and against > 0 else None


def pause_report(voice: np.ndarray, inputs: dict[str, list[np.ndarray]]) -> dict:
    levels = signal.span_levels(voice, LEAK_RATE // 10)
    active = signal.active_spans(levels)
    sounding = pauses_of(active) & (levels > SOUNDING_DBFS)
    report = {
        "seconds": float(pauses_of(active).sum() / 10),
        "sounding_seconds": float(sounding.sum() / 10),
        "level_db": None,
        "band_db": None,
        "band_share": None,
        "band_chance": None,
    }
    if not sounding.any():
        return report
    report["level_db"] = mean_level(levels[sounding]) - mean_level(levels[active])
    mask = frame_mask(sounding, len(voice) // LEAK_HOP)
    for sources in inputs.values():
        found = explained(voice, sources, mask, PAUSE_HZ)
        if found is None:
            continue
        level = level_or_none(found["explained_power"], found["power"])
        level = None if level is None else level + report["level_db"]
        if report["band_share"] is None or (level or -200) > (
            report["band_db"] or -200
        ):
            report.update(
                {
                    "band_db": level,
                    "band_share": found["share"],
                    "band_chance": found["chance"],
                }
            )
    return report


def copies(instruments: dict[str, np.ndarray], voices: dict[str, np.ndarray]) -> dict:
    together = np.sum(list(voices.values()), axis=0)
    active = signal.active_spans(signal.span_levels(together, LEAK_RATE // 10))
    mask = frame_mask(active, len(together) // LEAK_HOP)
    voice_power = float(
        (np.abs(spectra(together, chosen_frames(mask), COPY_HZ)) ** 2).sum()
    )
    report = {}
    for name, samples in instruments.items():
        found = explained(samples, list(voices.values()), mask, COPY_HZ)
        if found is not None:
            report[name] = {
                "share": found["share"],
                "chance": found["chance"],
                "copy_db": level_or_none(found["explained_power"], voice_power),
            }
    return report


def transform_size(length: int) -> int:
    return 1 << int(np.log2(length)) + 1


def phases(samples: np.ndarray, size: int) -> np.ndarray:
    spectrum = np.fft.rfft(samples, size)
    power = np.abs(spectrum)
    return (spectrum / (power + 0.001 * power.mean() + 1e-12)).astype(np.complex64)


def strongest_return(
    samples: np.ndarray, voices: np.ndarray, size: int
) -> tuple[int, float]:
    peaks = np.abs(np.fft.irfft(phases(samples, size) * voices, size))
    first, last = (LEAK_SIZE // 2, RETURN_SECONDS * LEAK_RATE)
    delay = first + int(np.argmax(peaks[first:last]))
    far = np.sqrt(np.mean(peaks[RETURN_FAR_SECONDS * LEAK_RATE : len(samples)] ** 2))
    return (delay, float(peaks[delay] / far) if far > 0 else 0.0)


def returns(instruments: dict[str, np.ndarray], voices: dict[str, np.ndarray]) -> dict:
    length = len(next(iter(voices.values())))
    size = transform_size(2 * length)
    together = np.conj(phases(np.sum(list(voices.values()), axis=0), size))
    report = {}
    for name, samples in instruments.items():
        delay, peak = strongest_return(samples, together, size)
        if peak >= RETURN_PEAK:
            late = {
                voice: np.concatenate([np.zeros(delay), found])[:length]
                for voice, found in voices.items()
            }
            report[name] = {
                "delay_ms": 1000 * delay / LEAK_RATE,
                "peak": peak,
                **copies({name: samples}, late).get(name, {}),
            }
    return report


def above(samples: np.ndarray, hz: float) -> np.ndarray:
    spectrum = np.fft.rfft(samples)
    spectrum[: int(hz * len(samples) / LEAK_RATE)] = 0
    return np.fft.irfft(spectrum, len(samples))


def likeness(one: np.ndarray, other: np.ndarray) -> tuple[float, int]:
    size, reach = (
        transform_size(2 * len(one)),
        round(SHARED_REACH_SECONDS * LEAK_RATE),
    )
    peaks = np.fft.irfft(
        np.fft.rfft(one, size) * np.conj(np.fft.rfft(other, size)), size
    )
    near = np.abs(np.concatenate([peaks[-reach:], peaks[: reach + 1]]))
    best = int(np.argmax(near))
    return (
        float(near[best] / np.sqrt(np.dot(one, one) * np.dot(other, other))),
        best - reach,
    )


def shared_spans(one: np.ndarray, other: np.ndarray) -> list[tuple[float, int]]:
    half, found = (LEAK_RATE // 2, [])
    for start in range(0, len(one) - 2 * half + 1, half):
        pieces = (one[start : start + 2 * half], other[start : start + 2 * half])
        if min(np.mean(piece**2) for piece in pieces) > 10 ** (SHARED_DBFS / 10):
            like, lag = likeness(*pieces)
            if like >= SHARED_LIKENESS:
                found.append((start / LEAK_RATE, lag))
    middle = np.median([lag for _, lag in found]) if found else 0
    return [
        (start, lag) for start, lag in found if abs(lag - middle) <= SHARED_LAG_SAMPLES
    ]


def shared(voices: dict[str, np.ndarray]) -> list[dict]:
    clear, report = (
        {name: above(samples, SHARED_FROM_HZ) for name, samples in voices.items()},
        [],
    )
    for one, other in combinations(clear, 2):
        spans = shared_spans(clear[one], clear[other])
        if len(spans) >= SHARED_SPANS:
            report.append(
                {
                    "voices": [one, other],
                    "lag_ms": 1000
                    * float(np.median([lag for _, lag in spans]))
                    / LEAK_RATE,
                    "from_seconds": [start for start, _ in spans],
                }
            )
    return report


def cut_off(samples: np.ndarray) -> float | None:
    size = 4096
    frames = np.lib.stride_tricks.sliding_window_view(samples, size)[::size]
    loud = (
        frames[(frames**2).mean(1) > 0.01 * (frames**2).mean()]
        if len(frames)
        else frames
    )
    if not len(loud):
        return None
    spectrum = signal.decibels(
        (np.abs(np.fft.rfft(loud * np.hanning(size), axis=1)) ** 2).mean(0)
    )
    width = round(500 / (FULL_RATE / size))
    places = np.arange(round(10000 * size / FULL_RATE), len(spectrum) - width)
    drops = np.array(
        [
            spectrum[place - width : place].mean()
            - spectrum[place : place + width].mean()
            for place in places
        ]
    )
    best = int(drops.argmax())
    return (
        float(places[best] * FULL_RATE / size) if drops[best] >= CUT_DROP_DB else None
    )


def clipped_runs(samples: np.ndarray) -> int:
    peak = np.abs(samples).max(initial=0)
    if peak < 0.5:
        return 0
    return sum(
        int((ends[:, 1] - ends[:, 0] >= CLIPPED_RUN).sum())
        for ends in (
            signal.runs(channel >= 0.9995 * peak) for channel in np.abs(samples).T
        )
    )


def file_report(song: Song, path: str) -> dict:
    samples = signal.decoded(
        song.job.ffmpeg, Path(song.job.round_dir) / path, FULL_RATE, 2
    )
    mono = samples.mean(1)
    levels = signal.span_levels(mono, FULL_RATE // 10)
    real = levels[levels > -120]
    return {
        "cut_hz": cut_off(mono),
        "clipped_runs": clipped_runs(samples),
        "silent_share": float((levels <= -120).mean()),
        "floor_dbfs": float(np.percentile(real, 5)) if len(real) else None,
    }


def voice_report(voice: signal.Voice) -> dict:
    pitch = voice.pitch
    shares = signal.between_harmonics(voice.samples, pitch)
    return {
        "active_seconds": float(voice.active.sum() / 10),
        "voiced_seconds": float(pitch.voiced.sum() / 100),
        "median_hz": (
            float(np.median(pitch.hz[pitch.voiced])) if pitch.voiced.any() else None
        ),
        "periodicity": (
            float(np.median(pitch.periodicity[pitch.voiced]))
            if pitch.voiced.any()
            else None
        ),
        "between_db": float(np.median(shares)) if len(shares) >= 10 else None,
        "between_windows": len(shares),
    }


def phrases(active: np.ndarray) -> list[tuple[int, int]]:
    joined: list[list[int]] = []
    for start, end in signal.runs(active):
        if joined and start - joined[-1][1] <= PHRASE_GAP:
            joined[-1][1] = int(end)
        else:
            joined.append([int(start), int(end)])
    found = []
    for start, end in joined:
        if end - start >= LEAST_PHRASE:
            edges = np.linspace(
                start, end, int(np.ceil((end - start) / LONGEST_PHRASE)) + 1
            ).astype(int)
            found += [(int(low), int(high)) for low, high in pairwise(edges)]
    return found


def similarity(lead: np.ndarray, piece: np.ndarray, start: int) -> float | None:
    if start < 0 or start + len(piece) > len(lead):
        return None
    other = lead[start : start + len(piece)]
    other = other - other.mean(0)
    size = np.sqrt((other**2).sum() * (piece**2).sum())
    return float((other * piece).sum() / size) if size > 0 else 0.0


def words_together(
    lead: np.ndarray, voice: np.ndarray, start: int, end: int
) -> tuple[float, float, int]:
    piece = voice[start:end] - voice[start:end].mean(0)
    near = [
        (value, int(lag))
        for lag in NEAR_LAGS
        if (value := similarity(lead, piece, start + lag)) is not None
    ]
    far = [
        value
        for lag in FAR_LAGS
        if (value := similarity(lead, piece, start + lag)) is not None
    ]
    best = max(near, default=(0.0, 0))
    return (best[0], float(np.percentile(far, 90)) if far else 0.0, 10 * best[1])


def interval(
    lead: signal.Pitch, voice: signal.Pitch, start: int, end: int
) -> tuple[float | None, float | None]:
    both = lead.voiced[start:end] & voice.voiced[start:end]
    if both.sum() < 50:
        return (None, None)
    apart = 12 * np.log2(voice.hz[start:end][both] / lead.hz[start:end][both])
    middle = float(np.median(apart))
    return (middle, float(np.mean(np.abs(apart - middle) < 1.5)))


def phrase_role(overlap: float, words: float) -> str:
    if overlap < 0.5:
        return "alone"
    return "follows" if overlap >= WITH_LEAD and words >= SAME_WORDS else "other"


def passage(
    lead: signal.Voice, voice: signal.Voice, wide: np.ndarray, start: int, end: int
) -> dict:
    size = min(end, len(wide))
    active = voice.active[start:size]
    overlap = float((active & wide[start:size]).sum() / max(active.sum(), 1))
    first, last = (start * signal.SPAN_FRAMES, end * signal.SPAN_FRAMES)
    words, chance, lag = words_together(lead.words, voice.words, first, last)
    apart, parallel = interval(lead.pitch, voice.pitch, first, last)
    return {
        "from_seconds": start / 10,
        "to_seconds": end / 10,
        "overlap": overlap,
        "words": words,
        "chance": chance,
        "lag_ms": lag,
        "semitones": apart,
        "parallel": parallel,
        "reads": phrase_role(overlap, words),
    }


def widened(voice: signal.Voice) -> np.ndarray:
    return np.convolve(voice.active, np.ones(LEAD_WIDENING), "same") > 0


def line_together(one: signal.Voice, other: signal.Voice) -> tuple[float, float]:
    wide = widened(other)
    both = [
        row
        for start, end in phrases(one.active)
        if (row := passage(other, one, wide, start, end))["reads"] != "alone"
    ]
    lengths = [row["to_seconds"] - row["from_seconds"] for row in both]
    same = [
        length
        for row, length in zip(both, lengths, strict=False)
        if row["words"] >= SAME_WORDS and abs(row["lag_ms"]) <= SAME_TIME_MS
    ]
    return (sum(lengths), sum(same))


def one_line(voices: dict[str, signal.Voice]) -> list[dict]:
    found = []
    for one, other in combinations(voices, 2):
        there, back = (
            line_together(voices[one], voices[other]),
            line_together(voices[other], voices[one]),
        )
        both = there[0] + back[0]
        found.append(
            {
                "voices": [one, other],
                "both_seconds": both / 2,
                "same_share": (there[1] + back[1]) / both if both else 0.0,
            }
        )
    return found


def against_lead(lead: signal.Voice, voice: signal.Voice) -> dict:
    wide = widened(lead)
    found = [
        passage(lead, voice, wide, start, end) for start, end in phrases(voice.active)
    ]
    size = min(len(voice.active), len(wide))
    together = float(
        (voice.active[:size] & wide[:size]).sum() / max(voice.active.sum(), 1)
    )
    total = sum(row["to_seconds"] - row["from_seconds"] for row in found)
    shares = {
        name: (
            sum(
                row["to_seconds"] - row["from_seconds"]
                for row in found
                if row["reads"] == name
            )
            / total
            if total
            else 0.0
        )
        for name in ("follows", "other", "alone")
    }
    return {
        "with_lead": together,
        "seconds": total,
        "shares": shares,
        "reads": track_reading(shares),
        "passages": found,
    }


def track_reading(shares: dict[str, float]) -> str:
    if shares["follows"] >= SETTLED:
        return "harmony"
    return "backing" if shares["follows"] <= 1 - SETTLED else "changes"


def voice_like(samples: np.ndarray) -> dict | None:
    peak = np.abs(samples).max(initial=0)
    if peak < 1e-05:
        return None
    voice = signal.Voice(samples / peak)
    pitch, power = (voice.pitch, signal.mel_power(voice.samples))
    level = signal.decibels(power.sum(1))
    loud = level > np.percentile(level, 99) - 30
    held = (pitch.hz > 0) & (pitch.periodicity > 0.75) & loud
    semitones = 12 * np.log2(np.maximum(pitch.hz, 1))
    held &= np.abs(np.diff(semitones, append=semitones[-1])) < 1
    slope, steady = (np.zeros(len(held)), np.zeros(len(held), bool))
    for start, end in signal.runs(held):
        if end - start >= 10:
            slope[start:end] = 100 * np.abs(
                np.gradient(signal.smoothed(semitones[start:end], 3))
            )
            steady[start:end] = True
    if not steady.any():
        return {
            "voiced": 0.0,
            "moving": 0.0,
            "slope": 0.0,
            "change": 0.0,
            "seconds": float(loud.sum() / 100),
        }
    moving = steady & (slope > 2) & (slope < 60)
    return {
        "voiced": float(steady.sum() / loud.sum()),
        "moving": float(moving.sum() / steady.sum()),
        "slope": float(np.median(slope[steady])),
        "change": float(np.median(timbre_change(power)[steady])),
        "seconds": float(loud.sum() / 100),
    }


def timbre_change(power: np.ndarray) -> np.ndarray:
    bands = power.shape[1]
    bases = np.cos(np.pi * np.arange(1, 10)[:, None] * (np.arange(bands) + 0.5) / bands)
    shape = decibels_above(power) @ bases.T / 12
    change = np.zeros(len(shape))
    change[3:-3] = np.sqrt(((shape[6:] - shape[:-6]) ** 2).sum(1))
    return change


def decibels_above(power: np.ndarray) -> np.ndarray:
    return 10 * np.log10(power / (power.max() * 1e-06) + 1)


def song_report(job: Job) -> dict:
    song = Song(job)
    leaks = {name: song.track_samples(name, LEAK_RATE) for name in song.vocal_names}
    length = len(next(iter(leaks.values())))
    single = {
        source["path"]: fitted(song.source_samples(source, LEAK_RATE), length)
        for source in song.instruments
    }
    whole = fitted(song.track_samples("instrumental", LEAK_RATE), length)
    pauses = {
        name: pause_report(samples, {"sum": [whole], "stems": list(single.values())})
        for name, samples in leaks.items()
    }
    copied = copies({WHOLE: whole, **single}, leaks)
    later, common = (returns({WHOLE: whole, **single}, leaks), shared(leaks))
    del leaks, single, whole
    voices = {
        name: signal.Voice(song.track_samples(name, signal.RATE))
        for name in song.vocal_names
    }
    report = {
        "voices": {
            name: {**voice_report(voice), "pauses": pauses[name]}
            for name, voice in voices.items()
        }
    }
    if job.leads:
        lead = signal.Voice(
            np.sum([voices[name].samples for name in job.leads], axis=0)
        )
        report["lead"] = list(job.leads)
        report["against_lead"] = {
            name: against_lead(lead, voice)
            for name, voice in voices.items()
            if name not in job.leads
        }
    report["one_line"] = one_line(voices)
    report["copies"], report["returns"], report["shared"] = (copied, later, common)
    report["voice_like"] = {
        source["path"]: voice_like(song.source_samples(source, signal.RATE))
        for source in song.instruments
    }
    report["files"] = {
        source["path"]: file_report(song, source["path"])
        for track in song.tracks
        for source in track["sources"]
    }
    return report


def fitted(samples: np.ndarray, length: int) -> np.ndarray:
    return rebuild.cut(samples[:, None], 0, length)[:, 0]


def sounds_like_voice(found: dict | None) -> bool:
    return found is not None and all(
        (found[name] >= limit for name, limit in VOICE_LIKE.items())
    )


def voice_flags(found: dict) -> list[str]:
    flags = []
    if found["periodicity"] is None or found["periodicity"] < PERIODICITY_LIMIT:
        flags.append("periodicity")
    if found["between_db"] is not None and found["between_db"] > BETWEEN_LIMIT_DB:
        flags.append("between harmonics")
    pauses = found["pauses"]
    if pauses["sounding_seconds"] >= PAUSE_SECONDS:  # noqa: SIM102
        if pauses["band_db"] is not None and pauses["band_db"] > LEAK_LIMIT_DB:
            flags.append("the band in the pauses")
    return flags


def number(value, digits: int = 1) -> str:
    return "" if value is None else f"{value:.{digits}f}"


def voice_rows(songs: dict) -> list[str]:
    rows = [
        (
            "| Song | Track | Voice, s | Periodicity | Between "
            "harmonics, dB | Sound in the pauses, s | Its level, dB "
            "| The band in it, dB | Over a limit |"
        ),
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for item, report in songs.items():
        for name, found in report["voices"].items():
            pauses = found["pauses"]
            rows.append(
                f"| {item} | {name} | {number(found['active_seconds'], 0)} | {number(found['periodicity'], 3)} | {number(found['between_db'])} | {number(pauses['sounding_seconds'], 0)} | {number(pauses['level_db'])} | {number(pauses['band_db'])} | {', '.join(voice_flags(found))} |"  # noqa: E501
            )
    return rows


def role_rows(songs: dict) -> list[str]:
    rows = [
        (
            "| Song | Track | Lead | With the lead | Follows it | "
            "Other words | Alone | Reads as |"
        ),
        "| --- | --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for item, report in songs.items():
        for name, found in report.get("against_lead", {}).items():
            shares = " | ".join(
                f"{100 * found['shares'][key]:.0f}%"
                for key in ("follows", "other", "alone")
            )
            rows.append(
                f"| {item} | {name} | {' + '.join(report['lead'])} | {100 * found['with_lead']:.0f}% | {shares} | {found['reads']} |"  # noqa: E501
            )
    return rows


def line_rows(songs: dict) -> list[str]:
    rows = [
        "| Song | Tracks | Heard together, s | The same line at the same time |",
        "| --- | --- | ---: | ---: |",
    ]
    for item, report in songs.items():
        for pair in report.get("one_line", []):
            if pair["both_seconds"] >= BOTH_SECONDS and pair["same_share"] >= SETTLED:
                rows.append(
                    f"| {item} | {named(pair['voices'])} | {number(pair['both_seconds'])} | {pair['same_share']:.0%} |"  # noqa: E501
                )
    return rows


def copy_level(found: dict) -> float | None:
    return found["copy_db"] if found["share"] >= COPY_SHARE else None


def named(paths: list[str]) -> str:
    return ", ".join(f"`{Path(path).name}`" for path in paths)


def instrument_rows(songs: dict) -> list[str]:
    rows = [
        (
            "| Song | Files | Voices in the instrumental, dB | The "
            "most in one file, dB | Files over the limit | Files "
            "that move like a voice |"
        ),
        "| --- | ---: | ---: | ---: | --- | --- |",
    ]
    for item, report in songs.items():
        single = {
            name: level
            for name, found in report["copies"].items()
            if (level := copy_level(found)) is not None
        }
        whole = single.pop(WHOLE, None)
        over = [name for name, level in single.items() if level > COPY_LIMIT_DB]
        like = [
            name
            for name, found in report["voice_like"].items()
            if sounds_like_voice(found)
        ]
        rows.append(
            f"| {item} | {len(report['voice_like'])} | {number(whole)} | {number(max(single.values(), default=None))} | {named(over)} | {named(like)} |"  # noqa: E501
        )
    return rows


def return_rows(songs: dict) -> list[str]:
    rows = [
        (
            "| Song | The voices in an instrument file, later | One "
            "recording in two vocal files |"
        ),
        "| --- | --- | --- |",
    ]
    for item, report in songs.items():
        later = [
            f"`{Path(name).name}` {level:.1f} dB after {found['delay_ms']:.0f} ms"
            for name, found in report.get("returns", {}).items()
            if "share" in found and (level := copy_level(found)) is not None
        ]
        common = [
            f"{named(pair['voices'])} for about {len(pair['from_seconds']) / 2:.0f} s from {pair['from_seconds'][0]:.0f} s"  # noqa: E501
            for pair in report.get("shared", [])
        ]
        rows.append(f"| {item} | {', '.join(later)} | {', '.join(common)} |")
    return rows


def file_rows(songs: dict) -> list[str]:
    rows = [
        (
            "| Song | Files | Cut off below, kHz | Runs of clipped "
            "samples | Quietest 5% of a file, dBFS |"
        ),
        "| --- | ---: | --- | --- | --- |",
    ]
    for item, report in songs.items():
        files = report["files"]
        cuts = sorted(
            {
                round(found["cut_hz"] / 1000, 1)
                for found in files.values()
                if found["cut_hz"]
            }
        )
        clipped = [
            f"`{Path(name).name}` {found['clipped_runs']}"
            for name, found in files.items()
            if found["clipped_runs"]
        ]
        floors = [
            found["floor_dbfs"]
            for found in files.values()
            if found["floor_dbfs"] is not None
        ]
        rows.append(
            f"| {item} | {len(files)} | {', '.join(map(str, cuts))} | {', '.join(clipped)} | {number(min(floors), 0)} to {number(max(floors), 0)} |"  # noqa: E501
        )
    return rows


def leads_of(path: Path | None) -> dict[str, list[str]]:
    return json.loads(path.read_text(encoding="utf-8")) if path else {}


def jobs_of(args: argparse.Namespace) -> list[Job]:
    clips = [
        clip
        for clip in json.loads(args.recipe.read_text(encoding="utf-8"))["clips"]
        if clip["kind"] == "song"
    ]
    leads = leads_of(args.leads)
    unknown = set(args.only or []) - {clip["id"] for clip in clips}
    if unknown:
        raise SystemExit(f"no songs {sorted(unknown)} in {args.recipe}")
    return [
        Job(
            clip,
            str(args.round),
            str(args.clips or args.round),
            args.ffmpeg,
            tuple(leads.get(clip["id"], [])),
        )
        for clip in clips
        if args.only is None or clip["id"] in args.only
    ]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Screen the songs of a recipe before anyone listens, by "
            "signal measures alone: whether a voice track holds a "
            "second voice or the band, whether an instrument file "
            "holds a copy of a voice, at the same moment or up to "
            "four seconds later, or moves like one, whether two "
            "voice tracks hold one recording, and whether each "
            "other voice follows the lead's words. No trained "
            "network is used, nothing is played, and no file of the "
            "round is changed. The measures, their limits and what "
            "they miss are in rounds/round-05/README.md."
        )
    )
    parser.add_argument(
        "--measured",
        type=Path,
        nargs="+",
        help="write only the tables, from these JSON files of earlier runs",
    )
    parser.add_argument(
        "--recipe", type=Path, help="the recipe.json whose clips are built"
    )
    parser.add_argument(
        "--round", type=Path, help="the data folder that holds the recipe's sources"
    )
    parser.add_argument(
        "--clips",
        type=Path,
        help=(
            "the folder that holds the clips at the recipe's paths, "
            "--round by default"
        ),
    )
    parser.add_argument(
        "--leads",
        type=Path,
        help=(
            "a JSON object of the tracks that are taken for the "
            "lead of each song, a guess by their names; without it "
            "no voice is compared with a lead"
        ),
    )
    parser.add_argument("--ffmpeg", help="the ffmpeg executable")
    parser.add_argument("--only", nargs="+", metavar="ITEM", help="only these songs")
    parser.add_argument("--jobs", type=int, default=4, help="songs measured at once")
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="the JSON to write; the tables go beside it as .md",
    )
    args = parser.parse_args()
    if not args.measured and (not (args.recipe and args.round and args.ffmpeg)):
        parser.error("--recipe, --round and --ffmpeg are needed to measure")
    return args


def measured(args: argparse.Namespace) -> dict:
    jobs, songs = (jobs_of(args), {})
    with ProcessPoolExecutor(args.jobs) as pool:
        for job, report in zip(jobs, pool.map(song_report, jobs), strict=False):
            songs[job.clip["id"]] = report
            emit(f"{job.clip['id']} screened", flush=True)
    args.out.write_text(
        json.dumps({"songs": songs}, indent=1) + "\n", encoding="utf-8", newline="\n"
    )
    return songs


def earlier(paths: list[Path]) -> dict:
    return {
        item: report
        for path in paths
        for item, report in json.loads(path.read_text(encoding="utf-8"))[
            "songs"
        ].items()
    }


def main() -> None:
    args = parse_args()
    songs = earlier(args.measured) if args.measured else measured(args)
    tables = [
        voice_rows(songs),
        role_rows(songs),
        line_rows(songs),
        instrument_rows(songs),
        return_rows(songs),
        file_rows(songs),
    ]
    args.out.with_suffix(".md").write_text(
        "\n\n".join("\n".join(rows) for rows in tables) + "\n",
        encoding="utf-8",
        newline="\n",
    )


if __name__ == "__main__":
    main()
