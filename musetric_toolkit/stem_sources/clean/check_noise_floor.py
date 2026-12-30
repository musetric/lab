# ruff: noqa: PLC0415, PLR0913, PLR2004
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf

import musetric_toolkit.denoise_audio.noise_floor as nf
from musetric_toolkit.stem_sources.clean.beside import give_way
from musetric_toolkit.stem_sources.locations import STEM_AUDIO, STEM_PROJECT, catalog
from musetric_toolkit.stem_sources.output import emit
from musetric_toolkit.stem_training.never_noise import refuse_never

SETTINGS = catalog("clean", "check_noise_floor")
ROOT = STEM_PROJECT
if __name__ == "__main__":
    give_way()
DATA = STEM_AUDIO
VOICE, NOISY_OVER_16_KHZ = (
    "voice",
    (
        SETTINGS.get(
            "_voice_noisy_over_16_khz__1", "unconfigured-_voice_noisy_over_16_khz__1"
        ),
    ),
)
PURE, CLEAN, LISTED = (
    DATA / "round-36" / "noises" / "pure.json",
    DATA / "round-36" / "noises" / "clean.json",
    ROOT / "tools" / "clean" / "bank.json",
)
BANK, FULL, LEAST_BED_S = (DATA / "first-training" / "cleaner" / "bank", 32767.0, 1.2)
LEVELS_DB = (-35, -45, -55)
SECONDS, RATE, FADE = (90, 44100, 660)
BURST, BURST_DB = (6615, 5.0)
LOUD_FROM_HZ, MUSIC_HZ = (150.0, (200.0, 6000.0))
GROUPS_HZ = ((30, 150), (150, 600), (600, 2400), (2400, 10000))
WITH_AIR_HZ = (*GROUPS_HZ, (10000, 16000))
THIRDS_HZ = 60 * 2 ** (np.arange(26) / 3)
HALF_S, FREE, HEARD = (0.5, 0.1, 0.0001)
SOFT_FRAMES, SOFT_DB = (11, (-50.0, -20.0))
STRONG, FOLLOWED, EDGE_FRAMES, PHRASE_FRAMES, GAP_FRAMES = (4.0, 2.0, 13, 22, 15)
PARTS = ("voice", "noise", "breath", "lips", "music")
HERTZ = np.arange(nf.BINS) * RATE / nf.SIZE
FOLLOWED_IN = (HERTZ > 80) & (HERTZ < 15000)
FOLLOWED_HZ = ((80, 5000), (5000, 11500), (11500, 15000))


def db(power: float) -> float:
    return float(10 * np.log10(power + 1e-20))


def part(path: Path, start: float, seconds: float) -> np.ndarray:
    with sf.SoundFile(path) as file:
        if file.samplerate != RATE:
            raise ValueError(f"{path} is not at {RATE} Hz")
        file.seek(max(0, round(start * RATE)))
        return file.read(round(seconds * RATE), dtype="float64", always_2d=True).mean(1)


def between(wave: np.ndarray, low: float, high: float) -> np.ndarray:
    hertz = np.fft.rfftfreq(len(wave), 1 / RATE)
    keep = np.clip((hertz - low * 0.8) / (low * 0.2), 0, 1) * np.clip(
        (high * 1.2 - hertz) / (high * 0.2), 0, 1
    )
    return np.fft.irfft(np.fft.rfft(wave) * keep, len(wave))


def loud_power(wave: np.ndarray) -> float:
    held = between(wave, LOUD_FROM_HZ, 12000)
    power = np.square(held[: len(held) // 882 * 882]).reshape(-1, 882).mean(1)
    return float(power[power >= power.max() / 1000].mean())


def faded(wave: np.ndarray, fade: int = FADE) -> np.ndarray:
    made, rise = (wave.copy(), np.sin(np.linspace(0, np.pi / 2, fade)) ** 2)
    made[:fade] *= rise
    made[-fade:] *= rise[::-1]
    return made


def clean_sounds(path: Path, songs: dict) -> dict[str, dict]:
    rows = [
        row
        for row in json.loads(path.read_text(encoding="utf-8"))
        if row["half"] == "testing"
    ]
    rows = [
        {"kind": VOICE, "song": name, "file": songs[name]["stems"]["dry_lead"]["file"]}
        for name in NOISY_OVER_16_KHZ
    ] + rows
    return {
        row["song"] if row["kind"] == VOICE else f"{row['song']} {row['kind']}": row
        for row in rows
    }


def even_pieces(pieces: list[dict]) -> list[np.ndarray]:
    waves = [
        wave
        for wave in (
            part(DATA / row["file"], row["from"], row["to"] - row["from"])
            for row in pieces
        )
        if len(wave) >= BURST
    ]
    if not waves:
        return []
    blocks = [
        np.array(
            [
                in_thirds(wave[at : at + BURST])
                for at in range(0, len(wave) - BURST + 1, BURST // 2)
            ]
        )
        for wave in waves
    ]
    middle = np.median(np.concatenate(blocks), 0)

    def wide(rows):
        return rows[..., 9:24].reshape(*rows.shape[:-1], -1, 3).sum(-1)

    kept = []
    for wave, rows in zip(waves, blocks, strict=False):
        level = np.median(rows[:, 4:].sum(1)) / middle[4:].sum()
        if (wide(rows) / level < 10 ** (BURST_DB / 10) * wide(middle)).all():
            kept.append(wave / np.sqrt(level))
    return kept


def beds_from(noises: Path, outside: bool) -> dict[str, list[np.ndarray]]:
    if outside:
        rows = [
            row
            for row in json.loads(LISTED.read_text(encoding="utf-8"))["recorded noises"]
            if row["kind"] == "steady" and row["half"] == "testing"
        ]
        beds = defaultdict(list)
        for row in rows:
            beds[row["group"]].append(
                np.load(BANK / f"{row['name']}.npy", mmap_mode="r").mean(0) / FULL
            )
        return dict(beds)
    rows = json.loads(noises.read_text(encoding="utf-8"))
    pieces = defaultdict(list)
    for row in (
        rows
        if isinstance(rows, list)
        else next(value for value in rows.values() if isinstance(value, list))
    ):
        if row["half"] == "testing":
            pieces[row["song"]].append(row)
    refuse_never([row for some in pieces.values() for row in some])
    beds = {song: even_pieces(some) for song, some in pieces.items()}
    return {
        song: waves
        for song, waves in beds.items()
        if sum(map(len, waves)) >= LEAST_BED_S * RATE
    }


def bed(waves: list[np.ndarray], length: int, draw: np.random.Generator) -> np.ndarray:
    made, at, fade = (np.zeros(length + 10 * RATE), 0, 2205)
    rise = np.sin(np.linspace(0, np.pi / 2, fade))
    while at < length:
        for index in draw.permutation(len(waves)):
            wave, most = (waves[index], 8 * RATE)
            start = int(draw.integers(max(1, len(wave) - most + 1)))
            wave = np.array(
                wave[start : start + most][:: draw.choice((-1, 1))], np.float64
            )
            if len(wave) < 3 * fade or at >= length:
                continue
            wave[:fade] *= rise
            wave[-fade:] *= rise[::-1]
            made[at : at + len(wave)] += wave
            at += len(wave) - fade
    return made[:length]


def in_thirds(wave: np.ndarray) -> np.ndarray:
    size = max(len(wave), nf.SIZE)
    hertz, power = (
        np.fft.rfftfreq(size, 1 / RATE),
        np.square(np.abs(np.fft.rfft(wave, size))) / len(wave) ** 2,
    )
    return np.array(
        [
            power[(hertz >= low) & (hertz < high)].sum()
            for low, high in itertools.pairwise(THIRDS_HZ)
        ]
    )


def over_noise(sound: np.ndarray, noise: np.ndarray) -> tuple[float, np.ndarray]:
    own = (sound >= noise) & (sound > HEARD * sound.max())
    return (
        db(1 + sound[own].sum() / max(noise[own].sum(), 1e-20)) if own.any() else 0.0,
        own,
    )


def scaled_over(wave: np.ndarray, noise: np.ndarray, wanted: float) -> np.ndarray:
    sound, low, high = (in_thirds(wave), -80.0, 60.0)
    for _ in range(40):
        middle = (low + high) / 2
        if over_noise(sound * 10 ** (middle / 10), noise)[0] < wanted:
            low = middle
        else:
            high = middle
    return wave * 10 ** (high / 20)


def pauses_in(voice: np.ndarray, loud: float) -> list[tuple[int, int]]:
    held = np.square(voice[: len(voice) // 882 * 882]).reshape(-1, 882).mean(1)
    runs = nf.runs_of(held < loud * 10 ** (-4.8))
    return [
        ((first + 5) * 882, (last - 5) * 882)
        for first, last in runs
        if last - first >= 35
    ]


def sounds_at_hand(songs: dict) -> dict[str, list]:
    eyes, listed = (
        DATA / "eyes" / "noises",
        json.loads(
            (ROOT / "tools" / "clean" / "bank.json").read_text(encoding="utf-8")
        ),
    )
    air = {
        (row["voice"], row["from"]): row["air over"]
        for row in json.loads(
            (
                DATA
                / "first-training"
                / "cleaner"
                / "checks"
                / "b1-breaths-in-the-air.json"
            ).read_text(encoding="utf-8")
        )
    }
    breaths = [
        row
        for row in json.loads(
            (eyes / "breaths-seen-by-two.json").read_text(encoding="utf-8")
        )
        if row["sure"]
        and air.get((f"{row['song']} {row['track']}", row["from"]), 0) >= 20
    ]
    return {
        "breath": breaths,
        "lips": [
            row
            for row in listed["lips"]
            if row["song"] in songs and row["track"] in songs[row["song"]]["stems"]
        ],
    }


def one_of(
    kind: str, hand: dict, songs: dict, voice: str, room: int, draw: np.random.Generator
) -> np.ndarray | None:
    for _ in range(30):
        if kind == "music":
            song = songs[str(draw.choice(sorted(songs)))]
            if song["song"] == voice or "instrumental" not in song["stems"]:
                continue
            path, seconds = (
                DATA / song["stems"]["instrumental"]["file"],
                float(draw.uniform(1.0, 3.0)),
            )
            info = sf.info(path)
            if info.samplerate != RATE:
                continue
            wave = between(
                part(path, float(draw.uniform(10, info.duration - 10)), seconds),
                *MUSIC_HZ,
            )
        else:
            row = hand[kind][int(draw.integers(len(hand[kind])))]
            if row["song"] == voice:
                continue
            around = 0.03 if kind == "breath" else 0.025
            path = DATA / songs[row["song"]]["stems"][row["track"]]["file"]
            if sf.info(path).samplerate != RATE:
                continue
            wave = part(
                path, row["from"] - around, row["to"] - row["from"] + 2 * around
            )
        if len(wave) < room and np.square(wave).mean() > 1e-09:
            return faded(wave, FADE if kind != "lips" else 330)
    return None


def planted(
    sound: dict,
    level_db: float,
    songs: dict,
    pieces: dict,
    hand: dict,
    draw: np.random.Generator,
) -> tuple[dict, list[dict]]:
    whole, song = (part(DATA / sound["file"], 0, 10000), sound["song"].split("-")[-1])
    blocks = np.square(whole[: len(whole) // RATE * RATE]).reshape(-1, RATE).mean(1)
    sums = np.convolve(
        blocks > blocks.max() / 1000, np.ones(min(SECONDS, len(blocks))), "valid"
    )
    start = int(np.argmax(sums >= 0.6 * sums.max())) * RATE
    voice = whole[start : start + SECONDS * RATE]
    loud, places = (loud_power(voice), pauses_in(voice, loud_power(voice)))
    beds = [
        str(one)
        for one in draw.permutation([one for one in sorted(pieces) if one != song])[:2]
    ]
    noise = bed(pieces[beds[0]], len(voice), draw)
    noise *= np.sqrt(
        loud
        * 10 ** (level_db / 10)
        / np.square(between(noise, LOUD_FROM_HZ, 12000)).mean()
    )
    steps = []
    if draw.random() < 1 / 3 and places:
        other = bed(pieces[beds[1]], len(voice), draw)
        other *= np.sqrt(
            loud
            * 10 ** (level_db / 10)
            / np.square(between(other, LOUD_FROM_HZ, 12000)).mean()
        )
        first, last = places[len(places) // 2]
        steps = [(first + last) // 2]
        noise[steps[0] :] = other[steps[0] :]
    parts = {
        "voice": voice,
        "noise": noise,
        "breath": np.zeros(len(voice)),
        "lips": np.zeros(len(voice)),
        "music": np.zeros(len(voice)),
    }
    laid = []
    for first, last in places:
        kind = str(
            draw.choice(
                ("nothing", "breath", "lips", "music"), p=(0.35, 0.3, 0.15, 0.2)
            )
        )
        kind = "nothing" if sound["kind"] != VOICE and kind != "music" else kind
        if kind == "nothing" or any(
            first - RATE < step < last + RATE for step in steps
        ):
            continue
        wave = one_of(kind, hand, songs, song, last - first, draw)
        if wave is None:
            continue
        at = int(draw.integers(first, last - len(wave)))
        near = noise[max(0, at - RATE // 2) : at + len(wave) + RATE // 2]
        if kind == "music":
            wanted = float(draw.uniform(5, 15))
            wave = wave * np.sqrt(
                np.square(between(near, *MUSIC_HZ)).mean()
                * 10 ** (wanted / 10)
                / np.square(wave).mean()
            )
        else:
            wanted = float(
                draw.uniform(3, 15) if kind == "breath" else draw.uniform(6, 25)
            )
            thirds = np.mean(
                [
                    in_thirds(near[cut : cut + len(wave)])
                    for cut in range(
                        0, max(1, len(near) - len(wave)), max(1, len(wave) // 2)
                    )
                ],
                0,
            )
            wave = scaled_over(wave, thirds, wanted)
        parts[kind][at : at + len(wave)] += wave
        laid.append(
            {"kind": kind, "at": at, "to": at + len(wave), "over_db": round(wanted, 1)}
        )
    return (
        parts | {"beds": beds, "steps": steps, "loud": loud, "from_s": start / RATE},
        laid,
    )


def kept_and_all(
    power: np.ndarray, left: np.ndarray, where: np.ndarray
) -> tuple[float, float]:
    return (float(left[where].sum()), float(power[where].sum()))


def soft_moments(power: np.ndarray, loud: float) -> list[tuple[int, int]]:
    level = 10 * np.log10(power[:, HERTZ > LOUD_FROM_HZ].sum(1) / loud + 1e-20)
    starts = range(0, len(power) - SOFT_FRAMES + 1, SOFT_FRAMES)
    return [
        (at, at + SOFT_FRAMES)
        for at in starts
        if SOFT_DB[0] < np.median(level[at : at + SOFT_FRAMES]) < SOFT_DB[1]
    ]


def followed_seconds(stands: np.ndarray) -> float:
    held, longest = (np.zeros(stands.shape[1], np.int32), 0)
    for row in stands:
        near = np.maximum(held, np.maximum(np.r_[0, held[:-1]], np.r_[held[1:], 0]))
        held = np.where(row, near + 1, 0)
        longest = max(longest, int(held.max()))
    return round(longest * nf.HOP / RATE, 2)


def edges_of_phrases(sung: np.ndarray) -> list[tuple[str, int, int]]:
    runs = []
    for first, last in nf.runs_of(sung):
        if runs and first - runs[-1][1] < GAP_FRAMES:
            runs[-1][1] = last
        else:
            runs.append([first, last])
    found = []
    for first, last in runs:
        if (
            last - first >= PHRASE_FRAMES
            and first >= EDGE_FRAMES
            and (last + EDGE_FRAMES <= len(sung))
        ):
            found += [
                ("before", first - EDGE_FRAMES, first),
                ("after", last, last + EDGE_FRAMES),
            ]
    return found


def read_trial(  # noqa: C901, PLR0912, PLR0915
    parts: dict,
    laid: list[dict],
    taken: dict[str, np.ndarray],
    breaths: list[tuple[int, int]],
) -> dict:
    power = {name: nf.power_of(parts[name][:, None]) for name in PARTS}
    left = {name: nf.power_of((parts[name] - taken[name])[:, None]) for name in PARTS}
    count, loud = (len(power["noise"]), parts["loud"])
    cuts = [0, *(step // nf.HOP for step in parts["steps"]), count]
    middle = np.concatenate(
        [
            np.repeat(power["noise"][first:last].mean(0)[None], last - first, 0)
            for first, last in itertools.pairwise(cuts)
        ]
    )
    others = sum(power[name] for name in PARTS if name != "noise")
    free = others < FREE * middle
    sung = nf.boxed(
        power["voice"][:, HERTZ > LOUD_FROM_HZ].sum(1), 5, 0
    ) > loud * 10 ** (-3.5)
    quiet = (
        nf.boxed(
            (
                nf.boxed(power["voice"][:, HERTZ > LOUD_FROM_HZ].sum(1), 3, 0)
                > loud * 10 ** (-5)
            ).astype(np.float32),
            3,
            0,
        )
        == 0
    )
    far = np.zeros(count, bool)
    for first, last in nf.runs_of(quiet):
        far[first + 22 : last - 22] = True
    beside = np.zeros(count, bool)
    for first, last in [
        (row["at"], row["to"]) for row in laid if row["kind"] == "breath"
    ] + breaths:
        beside[max(0, first // nf.HOP - 22) : last // nf.HOP + 22] = True
    step, falls = (round(HALF_S * RATE / nf.HOP), [])
    for at in range(0, count - step + 1, step):
        here = slice(at, at + step)
        place = (
            "under the singing"
            if sung[here].mean() > 0.5
            else (
                "beside a breath"
                if beside[here].any()
                else "long pause" if far[here].all() else "between words"
            )
        )
        for low, high in GROUPS_HZ:
            band = (low <= HERTZ) & (high > HERTZ)
            some = free[here][:, band]
            if some.mean() >= 0.3:
                kept, whole = kept_and_all(
                    power["noise"][here][:, band], left["noise"][here][:, band], some
                )
                falls.append(
                    {
                        "place": place,
                        "band": f"{low}-{high}",
                        "fall": round(db(whole) - db(kept), 1),
                        "at": round(at * nf.HOP / RATE, 1),
                    }
                )
    whole_voice = db(np.square(parts["voice"]).mean())
    row = {
        "voice_in_taken_db": round(
            db(np.square(taken["voice"]).mean()) - whole_voice, 1
        ),
        "voice_in_taken_150_up_db": round(
            db(np.square(between(taken["voice"], 150, 12000)).mean()) - whole_voice, 1
        ),
        "falls": falls,
    }
    louder = (others < middle) & (HERTZ >= 30)
    own = nf.boxed(nf.boxed(power["voice"], 3, 0), 5, 1) > middle
    where = np.repeat(sung[:, None], nf.BINS, 1) & (HERTZ >= 30)
    for name, cells in (
        ("own", where & own),
        ("beside", where & ~own),
        ("louder sung", louder & sung[:, None]),
        ("louder rest", louder & (far & ~sung)[:, None]),
    ):
        for low, high in WITH_AIR_HZ:
            kept, whole = kept_and_all(
                power["noise"], left["noise"], cells & (low <= HERTZ) & (high > HERTZ)
            )
            row[f"{name} {low}-{high}"] = [round(whole, 15), round(kept, 15)]
    ideal = nf.in_steps(np.where(others < middle, nf.depths_at(RATE, nf.DEPTH_DB), 1.0))
    best = parts["voice"] - nf.through(parts["voice"][:, None], ideal)[:, 0]
    best_left = nf.power_of(nf.through(parts["noise"][:, None], ideal))
    for name, when in (("sung", sung), ("rest", far & ~sung)):
        for low, high in WITH_AIR_HZ:
            kept, whole = kept_and_all(
                power["noise"],
                best_left,
                louder & when[:, None] & (low <= HERTZ) & (high > HERTZ),
            )
            row[f"ideal louder {name} {low}-{high}"] = [
                round(whole, 15),
                round(kept, 15),
            ]
    row["ideal_voice_in_taken_db"] = round(db(np.square(best).mean()) - whole_voice, 1)
    row["ideal_voice_in_taken_150_up_db"] = round(
        db(np.square(between(best, 150, 12000)).mean()) - whole_voice, 1
    )
    gone, chosen = (nf.power_of(taken["voice"][:, None]), nf.power_of(best[:, None]))
    row["voice_taken_by_band"] = [
        [
            float(values[:, (low <= HERTZ) & (high > HERTZ)].sum())
            for values in (gone, chosen, power["voice"])
        ]
        for low, high in WITH_AIR_HZ
    ]
    strong = (power["voice"] > STRONG * middle) & sung[:, None]
    row["strong"] = [float(gone[strong].sum()), float(power["voice"][strong].sum())]
    row["followed_s"] = followed_seconds(
        (gone > FOLLOWED * middle) & (power["voice"] > STRONG * middle) & FOLLOWED_IN
    )
    row["followed_by_band"] = [
        followed_seconds(
            (gone > FOLLOWED * middle)
            & (power["voice"] > STRONG * middle)
            & (low <= HERTZ)
            & (high > HERTZ)
        )
        for low, high in FOLLOWED_HZ
    ]
    clear = power["voice"] > STRONG * middle
    row["strong_by_band"] = [
        [
            float((values * clear)[:, (low <= HERTZ) & (high > HERTZ)].sum())
            for values in (gone, power["voice"])
        ]
        for low, high in FOLLOWED_HZ
    ]
    row["ideal_followed_s"] = followed_seconds(
        (chosen > FOLLOWED * middle) & (power["voice"] > STRONG * middle) & FOLLOWED_IN
    )
    row["edges"] = []
    for name, first, last in edges_of_phrases(sung):
        for low, high in GROUPS_HZ:
            band = (low <= HERTZ) & (high > HERTZ)
            some = free[first:last][:, band]
            if some.mean() >= 0.2:
                kept, whole = kept_and_all(
                    power["noise"][first:last][:, band],
                    left["noise"][first:last][:, band],
                    some,
                )
                row["edges"].append(
                    [name, f"{low}-{high}", round(db(whole) - db(kept), 1)]
                )
    events, bands = (
        [],
        np.clip(np.searchsorted(THIRDS_HZ, HERTZ, "right") - 1, 0, len(THIRDS_HZ) - 1),
    )
    listed = [dict(one, laid=True) for one in laid] + [
        {"kind": "breath", "at": first, "to": last, "laid": False}
        for first, last in breaths
    ]
    listed += [
        {
            "kind": "soft",
            "at": (first + 1) * nf.HOP,
            "to": (last - 3) * nf.HOP,
            "laid": False,
        }
        for first, last in soft_moments(power["voice"], loud)
    ]
    for one in listed:
        first, last = (max(0, one["at"] // nf.HOP - 1), one["to"] // nf.HOP + 3)
        source = one["kind"] if one["laid"] else "voice"
        sound, noise = (power[source][first:last], middle[first:last])
        s, n, k = (
            np.bincount(bands, values.sum(0), len(THIRDS_HZ))[1:-1]
            for values in (sound, noise, left[source][first:last])
        )
        over, mine = over_noise(s, n)
        around = np.r_[max(0, first - 22) : first, last : min(count, last + 22)]
        low = free[around] & (HERTZ > LOUD_FROM_HZ)
        kept, whole = kept_and_all(power["noise"][around], left["noise"][around], low)
        if one["kind"] == "music":
            gone = nf.power_of(taken["music"][first * nf.HOP : last * nf.HOP][:, None])
            told = {
                "over_db": one["over_db"],
                "taken_share": round(float(gone.sum() / max(sound.sum(), 1e-20)), 4),
                "lost_db": round(
                    db(sound.sum()) - db(left["music"][first:last].sum()), 2
                ),
            }
        elif mine.any():
            told = {
                "over_db": round(over, 1),
                "lost_db": round(db(s[mine].sum()) - db(k[mine].sum()), 2),
            }
        else:
            continue
        events.append(
            {
                "kind": one["kind"],
                "laid": one["laid"],
                "at": round(one["at"] / RATE, 2),
                **told,
                "noise_beside_falls": (
                    round(db(whole) - db(kept), 1) if low.any() else None
                ),
            }
        )
    return row | {"events": events}


def by_rule(mixed: np.ndarray, parts: dict, found: nf.Found) -> dict[str, np.ndarray]:
    return {
        name: parts[name] - nf.through(parts[name][:, None], found.gains)[:, 0]
        for name in PARTS
        if name in parts
    }


def by_network(path: Path, with_floor: bool, device_name: str, together: bool = False):
    import torch

    from musetric_toolkit.stem_training.noise_taker import network_from

    model, device = network_from(path, device_name)

    def taken(mixed: np.ndarray, parts: dict, found: nf.Found) -> dict[str, np.ndarray]:
        names = [name for name in PARTS if name in parts]
        waves = np.stack([parts[name] for name in names])
        floors = (
            torch.from_numpy(found.floor * nf.SIZE / 2).to(device)
            if with_floor
            else None
        )
        known = torch.from_numpy(found.known).to(device) if with_floor else None
        whole = torch.from_numpy(mixed).to(device, torch.float32)[None].expand(2, -1)
        out = (
            model.noise_in(
                whole,
                torch.from_numpy(waves)
                .to(device, torch.float32)[:, None]
                .expand(-1, 2, -1),
                floors,
                known,
            )
            .mean(1)
            .double()
            .cpu()
            .numpy()
        )
        if together:
            rule = np.stack(
                list(
                    by_rule(
                        mixed, dict(zip(names, waves, strict=False)), found
                    ).values()
                )
            )
            out = nf.the_two_together(
                out[:, None], rule[:, None], waves[:, None], found, RATE
            )[:, 0]
        return dict(zip(names, out, strict=False))

    return taken


def told_of(rows: list[dict]) -> str:  # noqa: C901, PLR0912
    lines = []
    falls = [fall for row in rows for fall in row["falls"]]
    usual = {
        f"{low}-{high}": float(
            np.median(
                [
                    fall["fall"]
                    for fall in falls
                    if fall["place"] == "long pause" and fall["band"] == f"{low}-{high}"
                ]
                or [0]
            )
        )
        for low, high in GROUPS_HZ
    }
    lines.append(
        f"1. noise in cells free of all other sound; share of half seconds in which it falls by what it usually falls by in a long pause, {usual} dB, less 3 dB at most:"  # noqa: E501
    )
    for place in (
        "long pause",
        "between words",
        "beside a breath",
        "under the singing",
    ):
        for low, high in GROUPS_HZ:
            some = np.array(
                [
                    fall["fall"] - usual[f"{low}-{high}"]
                    for fall in falls
                    if fall["place"] == place and fall["band"] == f"{low}-{high}"
                ]
            )
            if len(some):
                lines.append(
                    f"   {place:18} {low:5}-{high:5} Hz: {100 * np.mean(some >= -3):5.1f}% of {len(some):4}, middle {np.median(some):5.1f}, worst twentieth {np.quantile(some, 0.05):5.1f}, worst {some.min():5.1f} dB to that"  # noqa: E501
                )
    lines.append("2. voice in what is taken, under the voice, dB:")
    for level in sorted({row["level_db"] for row in rows}, reverse=True):
        some = [row for row in rows if row["level_db"] == level]
        for name in ("voice_in_taken_db", "voice_in_taken_150_up_db"):
            values = [row[name] for row in some]
            lines.append(
                f"   noise {level}: {name} middle {np.median(values):6.1f}, worst {max(values):6.1f} ({some[int(np.argmax(values))]['voice']})"  # noqa: E501
            )
            lines.append(
                f"      the ideal choice {np.median([row['ideal_' + name] for row in some]):6.1f}; over it: middle {np.median([row[name] - row['ideal_' + name] for row in some]):4.1f}, worst {max(row[name] - row['ideal_' + name] for row in some):4.1f} dB"  # noqa: E501
            )
        gone, whole = np.sum([row["strong"] for row in some], 0)
        lines.append(
            f"      of the voice where it is 6 dB and more over the noise {100 * gone / whole:.3f}% goes, worst {max(100 * row['strong'][0] / max(row['strong'][1], 1e-20) for row in some):.3f}%; a line of it can be followed in what is taken for {np.median([row['followed_s'] for row in some]):.2f} s in the middle, {max(row['followed_s'] for row in some):.2f} at most (the ideal choice {max(row['ideal_followed_s'] for row in some):.2f})"  # noqa: E501
        )
    parts = [
        np.array([row["voice_taken_by_band"][at] for row in rows])
        for at in range(len(WITH_AIR_HZ))
    ]
    whole = sum(parts)
    lines.append(
        (
            "   the voice in what is taken over the ideal choice, "
            "and its share in all of the voice that is taken, by "
            "band: "
        )
        + "; ".join(
            (
                f"{low}-{high}: {np.median(10 * np.log10((some[:, 0] + 1e-20) / (some[:, 1] + 1e-20))):.1f} dB, {100 * np.median(some[:, 0] / whole[:, 0]):.0f}%"  # noqa: E501
                for (low, high), some in zip(WITH_AIR_HZ, parts, strict=False)
            )
        )
    )
    told = [
        "%d-%d Hz: %.2f s in the middle, %.2f at most, %.2f%% goes"  # noqa: UP031
        % (
            *bounds,
            np.median([row["followed_by_band"][at] for row in rows]),
            max(row["followed_by_band"][at] for row in rows),
            100
            * np.median(
                [
                    row["strong_by_band"][at][0]
                    / max(row["strong_by_band"][at][1], 1e-20)
                    for row in rows
                ]
            ),
        )
        for at, bounds in enumerate(FOLLOWED_HZ)
    ]
    lines.append(
        (
            "   a line of the voice is followed, and of the voice 6 "
            "dB and more over the noise there goes, by band: "
        )
        + "; ".join(told)
    )
    lines.append(
        "   the 300 ms beside a phrase: how much the noise "
        "falls in cells free of all other sound, against the "
        "long pause, dB:"
    )
    for side in ("before", "after"):
        said = []
        for low, high in GROUPS_HZ:
            values = [
                edge[2] - usual[f"{low}-{high}"]
                for row in rows
                for edge in row["edges"]
                if edge[0] == side and edge[1] == f"{low}-{high}"
            ]
            if values:
                said.append(
                    f"{low}-{high}: middle {np.median(values):.1f}, worst tenth {np.quantile(values, 0.1):.1f}"  # noqa: E501
                )
        lines.append(f"      {side}: " + "; ".join(said))
    events = [
        dict(event, level_db=row["level_db"], voice=row["voice"])
        for row in rows
        for event in row["events"]
    ]
    for kind, laid, bounds in (
        ("breath", True, ((3, 6, 3), (6, 10, 1), (10, 99, 1))),
        ("breath", False, ((3, 6, 3), (6, 10, 1), (10, 99, 1))),
        ("lips", True, ((3, 6, 1), (6, 10, 1), (10, 99, 1))),
        ("soft", False, ((3, 6, 3), (6, 10, 1), (10, 99, 1))),
    ):
        for low, high, most in bounds:
            some = [
                event
                for event in events
                if event["kind"] == kind
                and event["laid"] == laid
                and (low <= event["over_db"] < high)
            ]
            if some:
                lost = np.array([event["lost_db"] for event in some])
                near = [
                    event["noise_beside_falls"]
                    for event in some
                    if event["noise_beside_falls"] is not None
                ] or [0]
                lines.append(
                    f"   {('soft moments' if kind == 'soft' else kind)}{('' if laid else ' of the voice itself')} {low}-{high} dB over: {np.sum(lost > most)} of {len(some)} lose over {most} dB; middle {np.median(lost):.2f}, nine of ten {np.quantile(lost, 0.9):.2f}, worst {lost.max():.2f}; noise beside falls by {np.median(near):.1f} (least {min(near):.1f})"  # noqa: E501
                )
    lines.append("3. music in the pauses, share of its energy in the noise output:")
    for low, high in ((5, 8), (8, 11), (11, 15)):
        some = [
            event
            for event in events
            if event["kind"] == "music" and low <= event["over_db"] < high
        ]
        if some:
            share = np.array([event["taken_share"] for event in some])
            lines.append(
                f"   {low}-{high} dB over: {np.sum(share > 0.1)} of {len(some)} over a tenth; middle {100 * np.median(share):.1f}%, nine of ten {100 * np.quantile(share, 0.9):.1f}%, worst {100 * share.max():.1f}%"  # noqa: E501
            )
    lines.append("4. noise under the singing falls by, dB:")
    for level in sorted({row["level_db"] for row in rows}, reverse=True):
        said = []
        for name in ("own", "beside"):
            for low, high in GROUPS_HZ:
                whole, kept = np.sum(
                    [
                        row[f"{name} {low}-{high}"]
                        for row in rows
                        if row["level_db"] == level
                    ],
                    0,
                )
                said.append(f"{name} {low}-{high}: {db(whole) - db(kept):.1f}")
        lines.append(f"   noise {level}: " + ", ".join(said))
    lines.append(
        "5. cells in which the noise is the louder: it falls "
        "under the singing, and in the long pauses, dB:"
    )
    for level in [*sorted({row["level_db"] for row in rows}, reverse=True), None]:
        said = []
        for low, high in WITH_AIR_HZ:
            fall = [
                db(whole) - db(kept)
                for whole, kept in (
                    np.sum(
                        [
                            row[f"{name} {low}-{high}"]
                            for row in rows
                            if level in (None, row["level_db"])
                        ],
                        0,
                    )
                    for name in ("louder sung", "louder rest", "ideal louder sung")
                )
            ]
            said.append(
                f"{low}-{high}: {fall[0]:.1f} and {fall[1]:.1f}, {fall[1] - fall[0]:.1f} short (the ideal choice {fall[2]:.1f} under the singing)"  # noqa: E501
            )
        lines.append(
            f"   noise {('all' if level is None else level)}: " + "; ".join(said)
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "The planted trial of the noise step: real noise from "
            "our own pure pauses under clean voices, instruments "
            "and bands, with quiet breaths, sounds of the lips and "
            "music laid into the pauses. Each part goes through the "
            "same gains by itself, so the truth is known."
        )
    )
    parser.add_argument("--depth", type=float, default=nf.DEPTH_DB)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument(
        "--clean",
        type=Path,
        default=CLEAN,
        help=(
            "the sounds that are known to be clean; noise is laid "
            "under those of the testing half"
        ),
    )
    parser.add_argument(
        "--only", nargs="*", help="names of such sounds, as the trial prints them"
    )
    parser.add_argument("--levels", nargs="*", type=int, default=LEVELS_DB)
    parser.add_argument(
        "--network",
        type=Path,
        help=(
            "weights of a network for the noise; it is read beside "
            "the rule on the same mixtures"
        ),
    )
    parser.add_argument(
        "--laid",
        action="store_true",
        help=(
            "read the network as it is laid into the passages: with "
            "the limit on its depth, bound by the floor, and with "
            "the rule at both ends and beside the border of its "
            "bands"
        ),
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--noises",
        type=Path,
        default=PURE,
        help="the pieces that hold noise alone; the testing half is laid",
    )
    parser.add_argument(
        "--outside",
        action="store_true",
        help=(
            "lay the recordings of real noise from outside instead, "
            "which serve for tests only"
        ),
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    songs = {
        song["song"]: song
        for song in json.loads(
            (DATA / "first-training" / "compare" / "songs-909e9bb.json").read_text(
                encoding="utf-8"
            )
        )
    }
    pieces, breaths = (beds_from(args.noises, args.outside), defaultdict(list))
    for line in (
        (DATA / "eyes" / "pauses" / "map.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ):
        row = json.loads(line)
        if (
            row["kind"] == "breath"
            and row["sure"] >= 0.6
            and (row["track"] == "dry_lead")
        ):
            breaths[row["song"]].append((row["from"], row["to"]))
    hand, rows, takers = (sounds_at_hand(songs), {}, {"the rule": by_rule})
    if args.network:
        takers |= (
            {"the two together": by_network(args.network, True, args.device, True)}
            if args.laid
            else {
                "the network": by_network(args.network, True, args.device),
                "the network without the floor": by_network(
                    args.network, False, args.device
                ),
            }
        )
    emit(
        "beds, pieces and seconds:",
        {
            name: (len(some), round(sum(map(len, some)) / RATE, 1))
            for name, some in pieces.items()
        },
        flush=True,
    )
    sounds = clean_sounds(args.clean, songs)
    for name in args.only or sounds:
        number = int.from_bytes(hashlib.sha256(name.encode()).digest()[:4], "big")
        for level in args.levels:
            draw = np.random.default_rng([args.seed, number, -level])
            parts, laid = planted(sounds[name], level, songs, pieces, hand, draw)
            mixed = sum(parts[kind] for kind in PARTS)
            found = nf.noise_of(
                mixed[:, None], RATE, args.depth, sounds[name]["kind"] == VOICE
            )
            own = [
                (
                    round((first - parts["from_s"]) * RATE),
                    round((last - parts["from_s"]) * RATE),
                )
                for first, last in breaths[name]
                if first - parts["from_s"] > 0.5
                and last - parts["from_s"] < SECONDS - 0.5
            ]
            for taker, take in takers.items():
                read = read_trial(parts, laid, take(mixed, parts, found), own)
                rows.setdefault(taker, []).append(
                    {
                        "voice": name,
                        "kind": sounds[name]["kind"],
                        "level_db": level,
                        "depth_db": args.depth,
                        "beds": parts["beds"],
                        "steps": [round(step / RATE, 1) for step in parts["steps"]],
                        "takes": [
                            (one["from"], one["to"], one["known"], one["quiet_s"])
                            for one in found.told["takes"]
                        ],
                        "lines": len(found.told["lines"]),
                        **read,
                    }
                )
                emit(
                    name,
                    level,
                    taker,
                    parts["beds"],
                    read["voice_in_taken_db"],
                    "ideal",
                    read["ideal_voice_in_taken_db"],
                    len(read["events"]),
                    "events",
                    flush=True,
                )
    args.out.write_text(json.dumps(rows), encoding="utf-8")
    for taker, some in rows.items():
        for kind in (VOICE, "solo", "band"):
            if those := [row for row in some if row["kind"] == kind]:
                emit(f"\n=== {taker}, {kind}\n{told_of(those)}")


if __name__ == "__main__":
    main()
