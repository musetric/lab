# ruff: noqa: PLR2004
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from musetric_toolkit.stem_sources.rounds.noise_bank import decibels, sha256, spectra
from musetric_toolkit.stem_sources.rounds.noise_in_voices import runs
from musetric_toolkit.stem_training.manifest import CATALOG, say
from musetric_toolkit.stem_training.never_noise import left_of, never_in

HERE = CATALOG
RATE = 44100
MOMENT, HOP = (RATE // 20 // 2 * 2, RATE // 40)
OCTAVES = ((250, 500), (500, 1000), (1000, 2000), (2000, 4000), (4000, 8000))
BESIDE = ((20, 250), (8000, 20000))
RISE_DB, RISE_BESIDE_DB, FALLS_DB, SLOPE_DB = (6.0, 9.0, 9.0, 1.5)
LEAST_S, BESIDE_S, UNDER_LOUD_DB, DEAD_DB = (0.5, 0.1, -20.0, -100.0)
MIDDLES_S = 0.4
SILENT, SILENT_S, EDGE_S, FADE_S = (0.00012, 0.1, 0.01, 0.05)
SPEEDS = (0.8, 1.25)
LOWEST_HZ, LOW_TO_HZ, HIGHEST_HZ = (20.0, 200.0, 20000.0)
LEANS_DB, LEANS_FAR_DB, BENT_DB = (15.0, 10.0, 15.0)
NEAREST, NEAREST_FAR = (4, 3)
LINE_FFT, LINE_DB, LINE_ROUNDS = (32768, 3.0, 8)
BESIDE_LINE, BESIDE_LOW_LINE = (101, 31)
VOICES = ("dry_lead", "voices", "double_harmony", "backing")


def levels_of(wave: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    power = spectra(wave, RATE, MOMENT, HOP)
    hertz = np.arange(power.shape[1]) * RATE / 2 / (power.shape[1] - 1)
    bands = np.stack(
        [
            power[:, (hertz >= low) & (hertz < high)].sum(1)
            for low, high in (*OCTAVES, *BESIDE)
        ],
        1,
    )
    return (decibels(bands), decibels(power[:, hertz >= 20].sum(1)))


def loudness(whole: np.ndarray) -> float:
    wide = round(MIDDLES_S * RATE / HOP)
    middle = np.convolve(10 ** (whole / 10), np.ones(wide) / wide, "same")
    return float(decibels(np.percentile(middle[middle > 1e-09], 90)))


def moves(bands: np.ndarray) -> np.ndarray:
    over = bands - np.median(bands, 0)
    return (
        (over > np.array([RISE_DB] * len(OCTAVES) + [RISE_BESIDE_DB] * len(BESIDE)))
        | (over < -FALLS_DB)
    ).any(1)


def calm_pieces(
    wave: np.ndarray, least_s: float = LEAST_S
) -> list[tuple[float, float]]:
    bands, whole = levels_of(wave)
    least, beside = (round(least_s * RATE / HOP), round(BESIDE_S * RATE / HOP))
    rests = (
        (whole < loudness(whole) + UNDER_LOUD_DB)
        & (whole > DEAD_DB)
        & (bands[:, : len(OCTAVES)] > DEAD_DB - 20).all(1)
    )
    found, waiting = ([], [place for place in runs(rests)])
    while waiting:
        first, last = waiting.pop()
        if last - first < least:
            continue
        own = bands[first:last]
        moving = moves(own)
        if moving.any():
            wide = np.convolve(moving, np.ones(2 * beside + 1), "same") > 0
            waiting += [(first + a, first + b) for a, b in runs(~wide)]
            continue
        third = (last - first) // 3
        slope = 10 * np.log10(
            np.mean(10 ** (own[:third] / 10), 0) / np.mean(10 ** (own[-third:] / 10), 0)
        )
        if (np.abs(slope[: len(OCTAVES)]) > SLOPE_DB).any():
            waiting.append(
                (first + beside, last)
                if slope[np.abs(slope[: len(OCTAVES)]).argmax()] > 0
                else (first, last - beside)
            )
            continue
        found.append((first, last))
    return [
        (first * HOP / RATE, (last - 1) * HOP / RATE + MOMENT / RATE)
        for first, last in sorted(found)
    ]


def faster(wave: np.ndarray, speed: float) -> np.ndarray:
    before = len(wave)
    after = round(before / speed)
    kept = min(before, after) // 2 + 1
    return (
        np.fft.irfft(np.fft.rfft(wave, axis=0)[:kept], n=after, axis=0) * after / before
    ).astype(np.float32)


def level_db(wave: np.ndarray) -> float:
    return float(decibels(np.mean(10 ** (levels_of(wave)[1] / 10))))


def strung(
    pieces: list[np.ndarray], wanted: int, draw: np.random.Generator
) -> np.ndarray:
    even = [piece * 10 ** (-level_db(piece) / 20) for piece in pieces]
    fade = round(FADE_S * RATE)
    up = np.sin(np.linspace(0, np.pi / 2, fade, dtype=np.float32))[:, None]
    out, at, last = (np.zeros((wanted + fade, even[0].shape[1]), np.float32), 0, -1)
    while at < len(out):
        last = int(
            draw.choice(
                [index for index in range(len(even)) if index != last or len(even) == 1]
            )
        )
        whole = even[last]
        length = int(
            draw.integers(min(len(whole), round(LEAST_S * RATE)), len(whole) + 1)
        )
        first = int(draw.integers(len(whole) - length + 1))
        piece = whole[first : first + length][
            :: 1 if draw.random() < 0.5 else -1
        ].copy()
        piece[:fade] *= up
        piece[-fade:] *= up[::-1]
        part = out[at : at + len(piece)]
        part += piece[: len(part)]
        at += len(piece) - fade
    return out[fade:]


def long_average(wave: np.ndarray) -> np.ndarray:
    window = np.hanning(LINE_FFT)[:, None]
    return sum(
        (np.abs(np.fft.rfft(wave[at : at + LINE_FFT] * window, axis=0)) ** 2).sum(1)
        for at in range(0, len(wave) - LINE_FFT + 1, LINE_FFT // 2)
    )


def over_neighbours(power: np.ndarray) -> np.ndarray:
    level = decibels(power)
    wide, narrow = (
        np.median(
            np.lib.stride_tricks.sliding_window_view(
                np.pad(level, size // 2, "reflect"), size
            ),
            1,
        )
        for size in (BESIDE_LINE, BESIDE_LOW_LINE)
    )
    return level - np.where(
        np.fft.rfftfreq(LINE_FFT, 1 / RATE) < LOW_TO_HZ, narrow, wide
    )


def without_lines(noise: np.ndarray) -> np.ndarray:
    if len(noise) < LINE_FFT:
        return noise
    hertz, cut = (np.fft.rfftfreq(LINE_FFT, 1 / RATE), np.zeros(LINE_FFT // 2 + 1))
    length = -(-len(noise) // LINE_FFT) * LINE_FFT
    every = np.fft.rfftfreq(length, 1 / RATE)
    whole = np.fft.rfft(noise, n=length, axis=0).astype(np.complex64)
    out = noise
    for _ in range(LINE_ROUNDS):
        over = over_neighbours(long_average(out))
        if (over[hertz >= LOWEST_HZ] < LINE_DB).all():
            break
        wide = np.max([np.roll(over, step) for step in (-1, 0, 1)], 0)
        cut += np.where(
            (wide >= LINE_DB) & (hertz >= LOWEST_HZ), np.maximum(over, 0), 0
        )
        out = np.fft.irfft(
            whole
            * (10 ** (-np.interp(every, hertz, cut) / 20)).astype(np.float32)[:, None],
            n=length,
            axis=0,
        )[: len(noise)].astype(np.float32)
    return out


def sounding(voice: np.ndarray) -> np.ndarray:
    silent = (np.abs(voice) < SILENT).all(1)
    for first, last in runs(silent):
        if last - first < SILENT_S * RATE and first > 0 and (last < len(voice)):
            silent[first:last] = False
    edge = round(EDGE_S * RATE)
    gate = np.ones(len(voice), np.float32)
    rise = np.sin(np.linspace(0, np.pi / 2, edge, dtype=np.float32)) ** 2
    for first, last in runs(~silent):
        wide = min(edge, (last - first) // 2)
        if first > 0:
            gate[first : first + wide] = rise[:wide]
        if last < len(voice):
            gate[last - wide : last] = rise[:wide][::-1]
    gate[silent] = 0
    return gate[:, None]


def noise_under(
    voice: np.ndarray,
    pieces: list[np.ndarray],
    under_db: float,
    draw: np.random.Generator,
    bands: list[tuple[float, float, float]] | None,
) -> tuple[np.ndarray, float]:
    speed = 1.0 if bands is None else float(np.exp(draw.uniform(*np.log(SPEEDS))))
    if bands is None:
        noise = strung(pieces, len(voice), draw)
    else:
        noise = bent(
            [
                without_lines(
                    strung([faster(piece, speed) for piece in pieces], len(voice), draw)
                )
            ],
            bands,
        )[0]
    if (voice[:, 0] == voice[:, -1]).all():
        noise = np.repeat(noise.mean(1, keepdims=True), voice.shape[1], 1)
    wanted = loudness(levels_of(voice)[1]) + under_db
    noise *= 10 ** ((wanted - level_db(noise)) / 20) * sounding(voice)
    return (noise, speed)


def draw_of(song: str, stem: str) -> np.random.Generator:
    return np.random.default_rng(
        int.from_bytes(hashlib.sha256(f"{song} {stem}".encode()).digest()[:8], "little")
    )


def own_bands(
    steady: dict | None, found: list[dict]
) -> list[tuple[float, float, float]]:
    steady, halves = (steady or {}, ((LOWEST_HZ, LOW_TO_HZ), (LOW_TO_HZ, HIGHEST_HZ)))
    if pauses := steady.get("pauses"):
        return [(*halves[0], pauses["low"]), (*halves[1], pauses["high"])]
    sides = [[], []]
    for value in found:
        if value.get("db") is not None:
            low = (
                value["part"] == "low"
                if "part" in value
                else value.get("hz", 0) < LOW_TO_HZ
            )
            sides[0 if low else 1].append(value["db"])
    bands = (steady.get("still") or {}).get("bands")
    if bands and (not all(sides)):
        return [(*map(float, band.split("-")), level) for band, level in bands.items()]
    return [
        (*half, max(side)) for half, side in zip(halves, sides, strict=False) if side
    ]


def leaning(bands: list[tuple[float, float, float]]) -> float:
    if not bands:
        return 0.0
    low, high = (
        sum(
            (
                10 ** (level / 10)
                for first, _, level in bands
                if (first < LOW_TO_HZ) == side
            )
        )
        for side in (True, False)
    )
    return float(np.clip(decibels(high) - decibels(low), -LEANS_DB, LEANS_DB))


def level_between(pieces: list[np.ndarray], first: float, last: float) -> float:
    power = sum(spectra(piece, RATE, MOMENT, HOP).sum(0) for piece in pieces)
    hertz = np.arange(len(power)) * RATE / 2 / (len(power) - 1)
    return float(decibels(power[(hertz >= first) & (hertz < last)].sum()))


def bent(
    pieces: list[np.ndarray], bands: list[tuple[float, float, float]]
) -> list[np.ndarray]:
    if len(bands) < 2:
        return pieces
    gains = np.array(
        [level - level_between(pieces, first, last) for first, last, level in bands]
    )
    gains = np.clip(gains - (gains.max() + gains.min()) / 2, -BENT_DB, BENT_DB)
    if [band[:2] for band in bands] == [
        (LOWEST_HZ, LOW_TO_HZ),
        (LOW_TO_HZ, HIGHEST_HZ),
    ]:
        knots = [LOW_TO_HZ / 2, LOW_TO_HZ * 2]
    else:
        knots = [
            bands[0][0] / 2,
            bands[0][0],
            *((first * last) ** 0.5 for first, last, _ in bands),
            bands[-1][1],
            bands[-1][1] * 2,
        ]
        gains = np.array([0, gains[0], *gains, gains[-1], 0])
    out = []
    for piece in pieces:
        hertz = np.fft.rfftfreq(len(piece), 1 / RATE)
        curve = 10 ** (
            np.interp(np.log2(np.maximum(hertz, 1)), np.log2(knots), gains) / 20
        )
        out.append(
            np.fft.irfft(
                np.fft.rfft(piece, axis=0) * curve[:, None], n=len(piece), axis=0
            ).astype(np.float32)
        )
    return out


def leaning_of(pieces: list[np.ndarray]) -> float:
    return leaning(
        [
            (first, last, level_between(pieces, first, last))
            for first, last in ((LOWEST_HZ, LOW_TO_HZ), (LOW_TO_HZ, HIGHEST_HZ))
        ]
    )


def dealt(
    voices: list[tuple[str, str, float]], sources: dict[str, dict]
) -> dict[tuple[str, str], tuple[str, bool]]:
    fed, out = (
        {name: 0 for name, source in sources.items() if source.get("lent", True)},
        {},
    )
    for song, stem, leans in sorted(
        voices,
        key=lambda voice: hashlib.sha256(f"{voice[0]} {voice[1]}".encode()).digest(),
    ):
        own = [
            name
            for name, source in sources.items()
            if source["song"] == song and source["track"] in VOICES
        ]
        near = sorted(
            fed, key=lambda name: (abs(sources[name]["leans"] - leans), name)
        )[: NEAREST_FAR if abs(leans) >= LEANS_FAR_DB else NEAREST]
        out[song, stem] = (
            (own[0], True)
            if own
            else (min(near, key=lambda name: (fed[name], near.index(name))), False)
        )
        if out[song, stem][0] in fed:
            fed[out[song, stem][0]] += 1
    return out


def laid_db(own_db: float, louder_db: float, most_db: float) -> float:
    return min(own_db + louder_db, most_db)


def read(path: Path) -> np.ndarray:
    wave, rate = sf.read(path, dtype="float32", always_2d=True)
    if rate != RATE:
        raise SystemExit(f"{path}: {rate} Hz, {RATE} are needed")
    return wave


def find(args: argparse.Namespace) -> None:
    for path in args.files:
        say(
            path.name,
            json.dumps(
                [
                    [round(first, 2), round(last, 2)]
                    for first, last in calm_pieces(read(path))
                ]
            ),
        )


def lay(args: argparse.Namespace) -> None:
    songs, sources = (
        json.loads(path.read_text(encoding="utf-8")) for path in (args.list, args.rests)
    )
    levels = {
        (row["song"], row["track"]): row["db"]
        for row in json.loads(args.levels.read_text(encoding="utf-8"))
        if row["db"] is not None
    }
    steady = {
        (row["song"], row["track"]): row["steady"]
        for path in args.steady
        for row in json.loads(path.read_text(encoding="utf-8"))
    }
    found = {}
    for row in json.loads(args.found.read_text(encoding="utf-8")) if args.found else []:
        if row["kind"] in ("line", "floor"):
            found.setdefault((row["song"], row["track"]), []).append(row["value"])
    for source in sources.values():
        source["pieces"] = [
            part
            for first, last in source["pieces"]
            for part in left_of(first, last, never_in(source))
        ]
    cut = {
        name: [
            read(args.root / source["file"])[
                round(first * RATE) : round(last * RATE)
            ].copy()
            for first, last in source["pieces"]
        ]
        for name, source in sources.items()
    }
    for name, pieces in cut.items():
        if loud := [
            place
            for place, piece in zip(sources[name]["pieces"], pieces, strict=False)
            if moves(levels_of(piece)[0]).any()
        ]:
            raise SystemExit(f"{name}: not steady at {loud}")
        sources[name]["leans"] = leaning_of(pieces)
    noisy = [
        (song, stem)
        for song in songs
        for stem in song["stems"]
        if (song["song"], stem) in levels
    ]
    bands = {
        (song["song"], stem): own_bands(
            steady.get((song["song"], stem)), found.get((song["song"], stem), [])
        )
        for song, stem in noisy
    }
    source_of = dealt(
        [(*voice, leaning(told)) for voice, told in bands.items()], sources
    )

    def laid_under(song: dict, stem: str) -> dict:
        pinned, wanted = (song["stems"][stem], bands[song["song"], stem])
        voice, (source, own) = (
            read(args.root / pinned["file"]),
            source_of[song["song"], stem],
        )
        under = laid_db(levels[song["song"], stem], args.louder, args.most)
        noise, speed = noise_under(
            voice,
            cut[source],
            under,
            draw_of(song["song"], stem),
            None if own else wanted,
        )
        was_over = int((np.abs(voice) >= 1).sum())
        voice += noise
        paths = [
            args.out / kind / f"{song['song']}-{stem}.flac"
            for kind in ("voices", "noises")
        ]
        for path, wave in zip(paths, (voice, noise), strict=False):
            path.parent.mkdir(parents=True, exist_ok=True)
            sf.write(path, wave, RATE, subtype="PCM_24")
        told = {
            "song": song["song"],
            "stem": stem,
            "own_db": levels[song["song"], stem],
            "laid_db": round(under, 1),
            "leans": round(leaning(wanted), 1),
            "bands": len(wanted),
            "source": source,
            "own": own,
            "speed": round(speed, 3),
            "over_full": int((np.abs(voice) > 1).sum()),
            "was_over_full": was_over,
        }
        say(json.dumps(told), flush=True)
        return {
            **told,
            "of": pinned["sha256"],
            "file": paths[0].relative_to(args.root).as_posix(),
            "sha256": sha256(paths[0]),
            "noise": paths[1].relative_to(args.root).as_posix(),
        }

    laid = [laid_under(song, stem) for song, stem in noisy]
    for row, (song, stem) in zip(laid, noisy, strict=False):
        song["stems"][stem] = {
            **song["stems"][stem],
            "file": row["file"],
            "sha256": row["sha256"],
        }
    for name, rows in (("laid.json", laid), ("songs.json", songs)):
        (args.out / name).write_text(
            "[\n"
            + ",\n".join(json.dumps(row, ensure_ascii=False) for row in rows)
            + "\n]\n",
            encoding="utf-8",
            newline="\n",
        )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Voices with more noise than they hold, to learn what "
            "the noise in our recordings costs."
        )
    )
    tasks = parser.add_subparsers(required=True)
    finder = tasks.add_parser(
        "find",
        help=(
            "the rests of a recording where a noise stands still: "
            "no moment of 50 ms rises over 6 dB above the middle "
            "in any octave from 250 Hz to 8 kHz. They are looked "
            "at in a picture before they go into the list of "
            "rests, for a faint note or breath can be narrower "
            "than an octave"
        ),
    )
    finder.add_argument("files", type=Path, nargs="+")
    finder.set_defaults(does=find)
    layer = tasks.add_parser(
        "lay",
        help=(
            "Copies of the noisy voices of a list with more "
            "noise: a steady noise from the rests of our own "
            "tracks, so many dB over the one the voice holds, "
            "silent where the file is silent, and a list that "
            "names the copies."
        ),
    )
    layer.add_argument("--list", type=Path, required=True)
    layer.add_argument(
        "--levels",
        type=Path,
        required=True,
        help=(
            "rows of song, track and db, the level of the noise "
            "that a voice holds, in dB under the loud voice"
        ),
    )
    layer.add_argument(
        "--steady",
        type=Path,
        nargs="*",
        default=[],
        help=(
            "what steady_floor.py told of the voices: whether a "
            "noise lies in the lows or in the highs"
        ),
    )
    layer.add_argument(
        "--found",
        type=Path,
        help="the same from noise_in_voices.py, asked where the first says nothing",
    )
    layer.add_argument("--rests", type=Path, default=HERE / "calm_rests.json")
    layer.add_argument(
        "--root",
        type=Path,
        required=True,
        help="the folder with the data of all rounds",
    )
    layer.add_argument(
        "--out",
        type=Path,
        required=True,
        help=(
            "a folder under the root for the copies, the noises "
            "alone, laid.json and songs.json"
        ),
    )
    layer.add_argument("--louder", type=float, default=10.0, metavar="DB")
    layer.add_argument(
        "--most",
        type=float,
        default=-20.0,
        metavar="DB",
        help="never louder than this under the loud voice",
    )
    layer.set_defaults(does=lay)
    args = parser.parse_args(argv)
    args.does(args)


if __name__ == "__main__":
    main()
