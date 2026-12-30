from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf

from musetric_toolkit.denoise_audio.without_hum import without_hum
from musetric_toolkit.stem_sources.clean.beside import give_way
from musetric_toolkit.stem_training.manifest import DATA, say

RECIPE = DATA / "rounds" / "round-15" / "recipe.json"
ORCHESTRA, PEAK = ("instrumental", 0.9)
MAINS_HZ, HUM_HZ, LOOK_S = (50, (100, 2000), 4)
BESIDE, LEAST_PIECES, CARRY_SHARE = ((8, 30), 4, 0.99)


def players_of(recipe: dict, song: str) -> list[dict]:
    built = next(row for row in recipe["clips"] if row["id"] == song)
    return next(
        track["sources"] for track in built["tracks"] if track["name"] == ORCHESTRA
    )


def hum_in(wave: np.ndarray, rate: int) -> float:
    size, window = (LOOK_S * rate, np.hanning(LOOK_S * rate))
    pieces = np.lib.stride_tricks.sliding_window_view(wave, size)[:: size // 2]
    top = (HUM_HZ[1] + MAINS_HZ) * LOOK_S
    power = (
        np.stack(
            [np.square(np.abs(np.fft.rfft(piece * window)[:top])) for piece in pieces]
        )
        * 2
        / np.square(window).sum()
        / size
    )
    whole = 0.0
    for hertz in range(HUM_HZ[0], HUM_HZ[1] + 1, MAINS_HZ):
        line = hertz * LOOK_S
        beside = np.concatenate(
            [
                power[:, line - BESIDE[1] : line - BESIDE[0]],
                power[:, line + BESIDE[0] + 1 : line + BESIDE[1] + 1],
            ],
            1,
        )
        over = power[:, line - 2 : line + 3].sum(1) - 5 * np.median(beside, 1)
        quiet = np.argsort(beside.mean(1))[: max(LEAST_PIECES, len(pieces) // 5)]
        whole += max(0.0, float(np.median(over[quiet])))
    return whole


def who_hums(levels: dict[str, float]) -> list[str]:
    names, left = (sorted(levels, key=levels.get, reverse=True), sum(levels.values()))
    chosen, bound = ([], left * (1 - CARRY_SHARE))
    for name in names:
        if left <= bound:
            break
        chosen.append(name)
        left -= levels[name]
    return chosen


def hum_of_player(job: tuple[Path, float]) -> float:
    path, gain = job
    give_way()
    wave, rate = sf.read(path, always_2d=True, dtype="float64")
    return hum_in(wave.mean(1) * gain, rate)


def one_player(job: tuple[Path, Path]) -> Path:
    path, made = job
    if not made.exists():
        give_way()
        wave, rate = sf.read(path, always_2d=True, dtype="float64")
        beside = made.with_suffix(".part")
        sf.write(
            beside, without_hum(wave.mean(1), rate), rate, subtype="FLOAT", format="WAV"
        )
        beside.replace(made)
    return made


def together(whole: np.ndarray, wave: np.ndarray) -> np.ndarray:
    whole, wave = (whole, wave) if len(whole) >= len(wave) else (wave, whole)
    whole[: len(wave)] += wave
    return whole


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Lay the players of an opera together as its own "
            "downmix has them, the hum of the mains taken out of "
            "each one first, for in the sum of forty recordings "
            "it no longer has one pitch and one phase to be "
            "followed by."
        )
    )
    parser.add_argument(
        "songs",
        nargs="+",
        help="identifiers of the operas in the selected recipe",
    )
    parser.add_argument(
        "--folder", type=Path, required=True, help="where the originals of round 15 are"
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help=(
            "the players that are ready stay in --out, so a pass "
            "that was ended goes on where it was"
        ),
    )
    args = parser.parse_args(argv)
    recipe = json.loads(RECIPE.read_text(encoding="utf-8"))
    args.out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.workers) as pool:
        for song in args.songs:
            sources, whole = (players_of(recipe, song), np.zeros(0))
            paths = [args.folder / source["path"] for source in sources]
            levels = dict(
                zip(
                    map(str, paths),
                    pool.map(
                        hum_of_player,
                        [
                            (path, source["gain"])
                            for path, source in zip(paths, sources, strict=False)
                        ],
                    ),
                    strict=False,
                )
            )
            humming = who_hums(levels)
            say(
                song,
                f"{len(humming)} of {len(paths)} players carry {CARRY_SHARE:.0%} of the hum:",  # noqa: E501
                *(Path(path).stem for path in humming),
                flush=True,
            )
            made = dict(
                zip(
                    humming,
                    pool.map(
                        one_player,
                        [
                            (Path(path), args.out / f"{song} {Path(path).stem}.wav")
                            for path in humming
                        ],
                    ),
                    strict=False,
                )
            )
            for source, path in zip(sources, paths, strict=False):
                wave, rate = sf.read(
                    made.get(str(path), path), dtype="float64", always_2d=True
                )
                whole = together(whole, wave.mean(1) * source["gain"])
            sf.write(
                args.out / f"{song}.flac",
                whole * PEAK / np.abs(whole).max(),
                rate,
                subtype="PCM_24",
            )


if __name__ == "__main__":
    main()
