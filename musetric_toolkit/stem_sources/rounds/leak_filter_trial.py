# ruff: noqa: PLR0913, PLR2004
from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

import musetric_toolkit.stem_sources.rounds.leak_filter as lf
import musetric_toolkit.stem_sources.rounds.leak_gate as lg
from musetric_toolkit.stem_sources.locations import probe_for
from musetric_toolkit.stem_sources.output import emit
from musetric_toolkit.stem_sources.rounds import rebuild
from musetric_toolkit.stem_sources.rounds.explained_leak import BAND

BOTH_WAYS = "singer in the band"
KINDS = (
    "one room",
    "other levels",
    "fast clock",
    "squeezed",
    "cut in the pauses",
    "suppressed",
    "none",
    BOTH_WAYS,
)
SINGER_DB, SINGER_LATE_S = (30.0, 0.004)
FAST = 2e-05
NOISE_DB = 60.0
MOMENT = 4
OVER_LAID_DB = 6.0
SUPPRESSED_DB, CLOSED_DB = (6.0, -40.0)
MOST_FILES = 8
SAME_BAND_DB = -40.0


def decoded(tools: rebuild.Tools, path: Path) -> np.ndarray:
    plain = rebuild.Recipe({"output": {"rate": lf.RATE}, "resample": "anull"})
    return rebuild.decode(tools, plain, path).T.astype(np.float32)


def files_of(
    name: str, root: Path, rounds: Path, tools: rebuild.Tools, length: int
) -> dict[str, np.ndarray]:
    found = {}
    for path in sorted(rounds.glob("round-*/recipe.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        for clip in data["clips"]:
            if clip["id"] == name:
                recipe, folder, level = (
                    rebuild.Recipe(data),
                    root / Path(data["data_folder"]).name,
                    10 ** (clip["gain"]["db"] / 20),
                )
                for track in clip["tracks"]:
                    if track["role"] == "instrumental":
                        for source in track["sources"]:
                            wave = rebuild.placed_source(
                                rebuild.song_source(
                                    tools, recipe, clip, source, folder
                                ),
                                source,
                                clip["samples"],
                            )
                            found[f"{len(found)} {Path(source['path']).stem}"] = (
                                lf.moved(
                                    (wave.mean(1) * level).astype(np.float32), 0, length
                                )
                            )
    return found


def that_make(band: np.ndarray, files: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    if not files:
        return {}
    whole = band.mean(0)
    missing = float(
        np.square(
            whole - lf.moved(np.sum(list(files.values()), 0), 0, len(whole))
        ).sum()
    )
    return (
        files
        if missing < float(np.square(whole).sum()) * 10 ** (SAME_BAND_DB / 10)
        else {}
    )


def fewer(files: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    strong = sorted(files, key=lambda name: -float(np.square(files[name]).mean()))
    strong = [name for name in strong if np.abs(files[name]).max() > lf.SOUNDS]
    kept = {name: files[name] for name in strong[: MOST_FILES - 1]}
    if len(strong) >= MOST_FILES:
        kept["the rest"] = np.sum([files[name] for name in strong[MOST_FILES - 1 :]], 0)
    return kept


def ways_of(
    band: np.ndarray,
    files: dict[str, np.ndarray],
    others: dict[str, np.ndarray],
    late: int,
    length: int,
    fast: float = 0.0,
) -> dict[str, lf.Known]:
    voices = {name: lf.moved(wave, late, length) for name, wave in others.items()}
    left, right = (lf.moved(one, late, length) for one in band)
    whole = (
        {"left": left, "right": right}
        if np.abs(left - right).max() > 0.0001
        else {"band": left}
    )
    ways = {
        "band": lf.Known(
            (*whole, *voices),
            (*whole.values(), *voices.values()),
            fast=fast,
            voices=tuple(voices),
        )
    }
    if len(files) > 1:
        kept = {
            name: lf.moved(wave, late, length) for name, wave in fewer(files).items()
        }
        ways["files"] = lf.Known(
            (*kept, *voices),
            (*kept.values(), *voices.values()),
            taps=2,
            fast=fast,
            voices=tuple(voices),
        )
    return ways


CLEAR, CLEARER, BETTER = (9.0, 1.1, 1.05)
NEARER = (2.0, 1.0, 0.5, 0.25)
MOST_STEPS = 6


def where(
    voice: lf.Voice, band: np.ndarray, late_s: float, pool: ThreadPoolExecutor
) -> tuple[float, float, lf.Place]:
    place = lf.place_of(voice, band.mean(0), late_s)
    if place.stands < CLEAR:
        return (late_s, 0.0, place)
    still = lf.place_of(voice, band.mean(0), late_s, reaches=())
    if place.stands < CLEARER * place.stands_still:
        return (still.late_s, 0.0, place)

    def gain(late: float, fast: float) -> float:
        known, found = (
            ways_of(
                band, {}, {}, round((late - 0.002) * lf.RATE), len(voice.wave), fast
            )["band"],
            None,
        )
        for _ in range(2):
            found = lf.one_filter(voice, known, found, pool)
        return found.sung.gain

    best, middle = (gain(still.late_s, 0.0) * BETTER, place.parts_in_a_million)
    now = gain(place.late_s, middle)
    if now <= best:
        return (still.late_s, 0.0, place)
    for step in NEARER:
        for _ in range(MOST_STEPS):
            nearby = {
                fast: gain(place.late_s, fast)
                for fast in (middle - step, middle + step)
            }
            better = max(nearby, key=nearby.get)
            if nearby[better] <= now:
                break
            middle, now = (better, nearby[better])
    return (place.late_s, middle, place)


def app_cancel(program: Path, sung: np.ndarray, played: np.ndarray) -> np.ndarray:
    blocks = -(-len(sung) // lf.HOP)
    sounds = (
        np.abs(lf.moved(sung, 0, blocks * lf.HOP).reshape(blocks, lf.HOP)).max(1)
        > lf.DEAD
    )
    kept = np.repeat(sounds, lf.HOP)[: len(sung)]
    taken = np.zeros(len(sung), np.float32)
    if kept.sum() > lf.RATE:
        taken[kept] = app_heard(program, sung[kept], played[:, kept])
    return taken


def app_heard(program: Path, sung: np.ndarray, played: np.ndarray) -> np.ndarray:
    with tempfile.TemporaryDirectory() as folder:
        one, two, out = (
            Path(folder) / name for name in ("sung.f32", "played.f32", "out.f32")
        )
        sung.astype("<f4").tofile(one)
        np.ascontiguousarray(played.T, "<f4").tofile(two)
        subprocess.run(  # noqa: S603
            [str(program), str(one), str(two), str(lf.RATE), str(lf.THREADS), str(out)],
            check=True,
            capture_output=True,
        )
        return sung - np.fromfile(out, "<f4")


def named(text: str) -> tuple[str, Path]:
    name, path = text.split("=", 1)
    return (name, Path(path))


def room(draw: np.random.Generator, wave: np.ndarray, late: float) -> np.ndarray:
    size = len(wave) + lf.RATE
    hertz = np.fft.rfftfreq(size, 1 / lf.RATE)
    low, bright = (draw.uniform(200, 800), draw.uniform(-6, 10))
    curve = (
        (hertz / low) ** 2
        / (1 + (hertz / low) ** 2)
        * 10 ** (bright / 20 * (hertz / 1000) ** 2 / (1 + (hertz / 1000) ** 2))
    )
    falls = draw.uniform(0.2, 0.4)
    clock = np.arange(int(falls * lf.RATE)) / lf.RATE
    tail = draw.standard_normal(len(clock)) * 10 ** (-3 * clock / falls)
    tail *= 10 ** (draw.uniform(-20, -6) / 20) / np.sqrt((tail**2).sum())
    tail[0] += 1
    return np.fft.irfft(
        np.fft.rfft(wave, size)
        * curve
        * np.exp(-2j * np.pi * hertz * late)
        * np.fft.rfft(tail, size),
        size,
    )[: len(wave)]


def squeezed(wave: np.ndarray) -> np.ndarray:
    step = 64
    level = np.sqrt((wave[: len(wave) // step * step].reshape(-1, step) ** 2).mean(1))
    follow = np.zeros_like(level)
    up, down, held = (
        np.exp(-step / lf.RATE / 0.005),
        np.exp(-step / lf.RATE / 0.12),
        0.0,
    )
    for at, value in enumerate(level):
        pace = up if value > held else down
        held = pace * held + (1 - pace) * value
        follow[at] = held
    over = np.maximum(follow / max(np.percentile(follow, 40), 1e-06), 1)
    return wave * np.interp(
        np.arange(len(wave)), np.arange(len(level)) * step, over ** (-0.75)
    )


def suppressed(voice: np.ndarray, leak: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    count = lf.frame_count(len(voice))
    steady = np.zeros(lf.BINS)
    for begin, end in lf.stretches(count):
        steady += (np.abs(lf.spectra(leak, begin, end)) ** 2).sum(0) / count
    kept = (lf.Sound(len(voice)), lf.Sound(len(voice)))
    for begin, end in lf.stretches(count):
        parts = [lf.spectra(wave, begin, end) for wave in (voice, leak)]
        level = lf.smoothed(np.abs(parts[0] + parts[1]) ** 2, 3, 3)
        gain = np.sqrt(
            np.maximum(
                1 - steady * 10 ** (SUPPRESSED_DB / 10) / np.maximum(level, 1e-20),
                10 ** (CLOSED_DB / 10),
            )
        ).astype(np.float32)
        for sound, part in zip(kept, parts, strict=False):
            sound.add(part * gain, begin)
    return (kept[0].whole(len(voice)), kept[1].whole(len(voice)))


def ear_level(wave: np.ndarray, frames: np.ndarray) -> float:
    total = 0.0
    for begin, end in lf.stretches(len(frames)):
        rows = np.flatnonzero(frames[begin:end])
        total += (
            float((np.abs(lf.spectra(wave, begin, end)[rows]) ** 2 * lf.EAR).sum())
            if len(rows)
            else 0.0
        )
    return total / max(int(frames.sum()), 1)


def planted(
    voice: np.ndarray,
    band: np.ndarray,
    files: list[np.ndarray],
    kind: str,
    under: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    draw = np.random.default_rng(seed)
    late, tilt, seed_of_room, length = (
        draw.uniform(0.005, 0.04),
        draw.uniform(0.3, 1.0),
        int(draw.integers(1 << 31)),
        len(voice),
    )
    known = lf.voice_of(voice)
    loud = ear_level(voice, known.sings)
    noise = np.fft.irfft(
        np.fft.rfft(draw.standard_normal(length))
        / np.sqrt(np.maximum(np.arange(length // 2 + 1), 1)),
        length,
    ).astype(np.float32)
    voice = voice + noise * np.sqrt(loud / ear_level(noise, known.sings)) * 10 ** (
        -NOISE_DB / 20
    )
    if kind == "none":
        return (voice.astype(np.float32), np.zeros(length, np.float32), late)
    played = band
    if kind in ("other levels", "squeezed"):
        gains = 10 ** (draw.uniform(-9, 9, len(files)) / 20)
        one = np.sum([wave * gain for wave, gain in zip(files, gains, strict=False)], 0)
        played = np.stack([one, one])
    if kind == "squeezed":
        played = np.stack([squeezed(played[0])] * 2)
    leak = room(np.random.default_rng(seed_of_room), played[0], late) + tilt * room(
        np.random.default_rng(seed_of_room), played[1], late + 0.0002
    )
    if kind == "fast clock":
        leak = np.interp(np.arange(length) * (1 + FAST), np.arange(length), leak)
    leak = (
        leak
        * np.sqrt(loud / ear_level(leak.astype(np.float32), known.sings))
        * 10 ** (-under / 20)
    ).astype(np.float32)
    if kind == "suppressed":
        return (*suppressed(voice.astype(np.float32), leak), late)
    if kind == "cut in the pauses":
        near = np.convolve(known.sings.astype(np.float32), np.ones(9), "same") > 0
        shown = lf.moved(
            np.repeat(near, lf.HOP).astype(np.float32), -(lf.SIZE // 2 - lf.HOP), length
        )
        shown = np.convolve(shown, np.ones(441, np.float32) / 441, "same") * (shown > 0)
        return (
            (voice * shown).astype(np.float32),
            (leak * shown).astype(np.float32),
            late,
        )
    return (voice.astype(np.float32), leak, late)


def with_singer(band: np.ndarray, voice: np.ndarray, seed: int) -> np.ndarray:
    mine = room(np.random.default_rng(seed), voice, SINGER_LATE_S)[: len(voice)]
    return (
        band
        + mine
        * np.sqrt(np.square(band.mean(0)).mean() / np.square(mine).mean())
        * 10 ** (-SINGER_DB / 20)
    ).astype(np.float32)


def islands(power: np.ndarray, rows: np.ndarray) -> tuple[int, int]:
    around = lf.smoothed(power, 7, 15)
    loud = around[rows] > np.quantile(around[rows], 0.5)
    return (int(((power > 10 * around)[rows] & loud).sum()), int(loud.sum()))


def judged(
    clean: lf.Voice, leak: np.ndarray, kept: np.ndarray, left: np.ndarray
) -> dict:
    sums = {
        name: 0.0
        for name in (
            "voice",
            "lost",
            "voice sung",
            "leak sung",
            "left sung",
            "leak paused",
            "left paused",
        )
    }
    peaks = {"leak": np.zeros(2), "left": np.zeros(2)}
    ours, theirs, now, before, after = ([] for _ in range(5))
    for begin, end in lf.stretches(clean.count):
        voice, laid, stays, rest = (
            lf.spectra(wave, begin, end) for wave in (clean.wave, leak, kept, left)
        )

        def ear(spectrum):
            return (np.abs(spectrum) ** 2 * lf.EAR).sum(1)

        sung, paused = (clean.sings[begin:end], clean.quiet[begin:end])
        of_voice = ear(voice)
        for name, value in (
            ("voice", of_voice.sum()),
            ("lost", ear(voice - stays).sum()),
            ("voice sung", of_voice[sung].sum()),
            ("leak sung", ear(laid)[sung].sum()),
            ("left sung", ear(rest)[sung].sum()),
            ("leak paused", ear(laid)[paused].sum()),
            ("left paused", ear(rest)[paused].sum()),
        ):
            sums[name] += float(value)
        rows = np.flatnonzero(sung)
        if len(rows) and np.abs(leak).any():
            for name, spectrum in (("leak", laid), ("left", rest)):
                peaks[name] += islands(np.abs(spectrum[:, 20:1000]) ** 2, rows)
        count = (end - begin) // MOMENT

        def by_moment(
            spectrum: np.ndarray, low: int, moments: int = count
        ) -> np.ndarray:
            power = np.abs(spectrum[: moments * MOMENT, low:]) ** 2 * lf.EAR[low:]
            return power.sum(1).reshape(moments, MOMENT).mean(1)

        for place, spectrum, low in (
            (ours, voice, 140),
            (theirs, laid, 140),
            (now, stays, 140),
            (before, voice + laid, 0),
            (after, stays + rest, 0),
        ):
            place.append(by_moment(spectrum, low))
    ours, theirs, now, before, after = (
        np.concatenate(part) for part in (ours, theirs, now, before, after)
    )
    loud = sums["voice sung"] / max(int(clean.sings.sum()), 1)
    soft = (
        (ours > theirs * 10 ** (OVER_LAID_DB / 10))
        & (ours > loud * 10 ** (-5.5))
        & (ours < loud * 10 ** (-1.5))
    )
    heard = before > loud * 1e-06
    row = {
        "falls_sung": (
            round(float(lf.db(sums["leak sung"]) - lf.db(sums["left sung"])), 1)
            if sums["leak sung"]
            else None
        ),
        "falls_paused": (
            round(float(lf.db(sums["leak paused"]) - lf.db(sums["left paused"])), 1)
            if sums["leak paused"]
            else None
        ),
        "lost_db": round(float(lf.db(sums["lost"]) - lf.db(sums["voice"])), 1),
        "added_db": (
            round(float(lf.db(sums["left sung"]) - lf.db(sums["voice sung"])), 1)
            if not sums["leak sung"]
            else None
        ),
        "soft_changed": (
            round(
                100 * float((np.abs(lf.db(now[soft]) - lf.db(ours[soft])) > 1).mean()),
                1,
            )
            if soft.sum() > 20
            else None
        ),
        "louder_db": round(
            float((lf.db(after[heard]) - lf.db(before[heard])).max()), 2
        ),
    }
    if peaks["leak"][1]:
        row["islands"] = round(
            float(
                peaks["left"][0]
                / peaks["left"][1]
                / max(peaks["leak"][0] / peaks["leak"][1], 1e-06)
            ),
            2,
        )
    return row


def after_loudness(
    heard: lf.Voice, wave: np.ndarray, known: lf.Known, parts: tuple[np.ndarray, ...]
) -> tuple[list[np.ndarray], lf.Loudness]:
    loudness = lf.loudness_fit(heard, wave, known)
    sounds = [lf.Sound(len(wave)) for _ in parts]
    for begin, end in lf.stretches(heard.count):
        gain, _ = lf.lowered(heard, wave, known, loudness, begin, end)
        for sound, part in zip(sounds, parts, strict=False):
            sound.add(lf.spectra(part, begin, end) * gain, begin)
    return ([sound.whole(len(wave)) for sound in sounds], loudness)


def trial(
    voice: np.ndarray,
    band: np.ndarray,
    files: dict[str, np.ndarray],
    kind: str,
    under: float,
    seed: int,
    programs: dict[str, Path],
    pool: ThreadPoolExecutor,
) -> list[dict]:
    begun = time.monotonic()
    voice, leak, late = planted(voice, band, list(files.values()), kind, under, seed)
    if kind == BOTH_WAYS:
        band, files = (with_singer(band, voice, seed), {})
    sung = voice + leak
    clean, heard = (lf.voice_of(voice), lf.voice_of(sung))
    late, fast, _ = where(heard, band, late, pool)
    ways = ways_of(band, files, {}, round((late - 0.002) * lf.RATE), len(voice), fast)
    song = lf.song_filter(heard, ways, pool)
    still = lf.only_lower(heard, lf.taken_by(heard, song.filter))
    ours = lf.split_by(heard, song.filter)
    moving, held = lf.moving_filter(heard, song.filter, ours, pool)
    follows = lf.only_lower(heard, lf.taken_by(heard, moving))
    by_level = ways.get("files", ways["band"])
    rows = [
        {
            "way": "A",
            **judged(clean, leak, voice, leak - still),
            "from": next(
                (name for name, known in ways.items() if known is song.filter.known)
            ),
            "learned": song.filter.learned,
            "read": list(lf.agreed(heard, song.filter)["song"].__dict__.values()),
            "slope": [round(float(one), 2) for one in song.filter.sung.slope],
        },
        {
            "way": "B",
            **judged(clean, leak, voice, leak - follows),
            "held_s": held,
            "fast": round(fast, 1),
        },
    ]
    (kept, left), loudness = after_loudness(heard, sung, by_level, (voice, leak))
    rows.append(
        {
            "way": "C",
            **judged(clean, leak, kept, left),
            "bands": int((loudness.sure > lf.SURE).sum()),
        }
    )
    (kept, left), loudness = after_loudness(
        heard, sung - follows, by_level, (voice, leak - follows)
    )
    share = lf.never_louder(heard, sung - kept - left)
    kept, left = (voice - share * (voice - kept), leak - share * (leak - left))
    rows.append(
        {
            "way": "D",
            **judged(clean, leak, kept, left),
            "bands": int((loudness.sure > lf.SURE).sum()),
        }
    )
    gated = lg.gated_filter(heard, {"song": song.filter.known}, pool)
    through = {
        "bands": int(gated.heard.sum()),
        "read": list(lg.agreed(heard, gated).__dict__.values()),
    }
    behind = lf.only_lower(heard, lg.taken_by(heard, gated))
    rows.append({"way": "E", **judged(clean, leak, voice, leak - behind), **through})
    singer = lf.singer_in(heard, song.filter.known, pool)
    for row in rows:
        row |= {  # noqa: PLW2901
            "singer_in_the_band": [
                round(singer["song"].alike, 2),
                round(singer["song"].alike_sure, 1),
            ],
            "refused": lf.holds_singer(singer),
        }
    for name, program in programs.items():
        for way, played in (
            (name, band),
            (f"{name}, our mix first", np.stack([ours.waves[0], np.zeros_like(sung)])),
        ):
            rows.append(
                {
                    "way": way,
                    **judged(
                        clean,
                        leak,
                        voice,
                        leak - lf.only_alive(heard, app_cancel(program, sung, played)),
                    ),
                }
            )
    rows[-1]["seconds"] = round(time.monotonic() - begun)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Lays known leaks under true singing and tells what "
            "each way takes of them and of the voice."
        )
    )
    parser.add_argument("--songs", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--rounds", type=Path, required=True)
    parser.add_argument("--ffmpeg", required=True)
    parser.add_argument(
        "--app",
        nargs="+",
        type=named,
        default=[],
        help="builds of the canceller of Musetric's app, such as app=app-cancel.exe",
    )
    parser.add_argument("--voices", nargs="+", required=True)
    parser.add_argument(
        "--first",
        type=int,
        default=0,
        help="begin at this place of the voices; bands and draws go by the place",
    )
    parser.add_argument("--bands", nargs="+", required=True)
    parser.add_argument("--kinds", nargs="+", choices=KINDS, default=KINDS)
    parser.add_argument("--under", nargs="+", type=float, default=[40.0, 50.0])
    parser.add_argument(
        "--longest", type=float, default=240.0, help="seconds of a voice"
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    tools = rebuild.Tools(args.ffmpeg, probe_for(args.ffmpeg))
    songs = {
        song["song"]: song
        for song in json.loads(args.songs.read_text(encoding="utf-8"))
    }
    rows = []
    with ThreadPoolExecutor(lf.THREADS) as pool:
        for turn, name in list(enumerate(args.voices))[args.first :]:
            voice = decoded(
                tools, args.root / songs[name]["stems"]["dry_lead"]["file"]
            ).mean(0)[: round(args.longest * lf.RATE)]
            for number, kind in ((KINDS.index(kind), kind) for kind in args.kinds):
                band_of = args.bands[(turn + number) % len(args.bands)]
                band = decoded(tools, args.root / songs[band_of]["stems"][BAND]["file"])
                files = files_of(band_of, args.root, args.rounds, tools, band.shape[1])
                band, files = (
                    np.stack([np.resize(one, len(voice)) for one in band]),
                    {
                        title: np.resize(wave, len(voice))
                        for title, wave in files.items()
                    },
                )
                for under in args.under if kind != "none" else args.under[:1]:
                    for row in trial(
                        voice,
                        band,
                        files,
                        kind,
                        under,
                        100 * turn + 7 * number + 1,
                        dict(args.app),
                        pool,
                    ):
                        rows.append(
                            {
                                "voice": name,
                                "band": band_of,
                                "kind": kind,
                                "under": under if kind != "none" else None,
                                **row,
                            }
                        )
                        emit(json.dumps(rows[-1]), flush=True)
                    args.out.parent.mkdir(parents=True, exist_ok=True)
                    args.out.write_text(
                        json.dumps(rows, indent=1) + "\n",
                        encoding="utf-8",
                        newline="\n",
                    )


if __name__ == "__main__":
    main()
