from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import numpy as np

import musetric_toolkit.stem_sources.rounds.lead_audit as audit
from musetric_toolkit.stem_sources.output import emit

signal, split = (audit.signal, audit.split)
RATE = audit.METER_RATE
SIZE = 4096
HOP = 1024
EDGES_HZ = (80, 200, 400, 800, 1600, 3200, 6400, 12000)
SILENT_DB = -60.0
LONGEST_LAG = RATE // 2
ECHO_SECONDS = 1.2
ECHO_DB = -10.0
OUT_SIZE = 2048
OUT_HOP = 512
OUT_HZ = (200, 5000)
OUT_OVER_REST_DB = 10.0
OUT_UNDER_PEAK_DB = 10.0
SUNG_UNDER_LOUDEST_DB = 30.0
KNOWN_GAINS_DB = (0.0, -6.0, 5.0, 2.0, -3.0, 4.0, -8.0, 1.0, 3.0)


def bands(samples: np.ndarray) -> list[np.ndarray]:
    frames = np.lib.stride_tricks.sliding_window_view(samples, SIZE, axis=0)[
        ::HOP
    ] * np.hanning(SIZE)
    spectra = np.fft.rfft(frames, axis=-1)
    hertz = np.fft.rfftfreq(SIZE, 1 / RATE)
    return [
        spectra[..., (hertz >= low) & (hertz < high)].ravel()
        for low, high in itertools.pairwise(EDGES_HZ)
    ]


def lag_of(mix: np.ndarray, page: np.ndarray) -> int:
    count = min(len(mix), len(page))
    product = np.fft.rfft(mix[:count].sum(1), 2 * count) * np.conj(
        np.fft.rfft(page[:count].sum(1), 2 * count)
    )
    found = np.fft.irfft(product)
    near = np.concatenate([found[-LONGEST_LAG:], found[:LONGEST_LAG]])
    return int(np.argmax(np.abs(near))) - LONGEST_LAG


def levels_in(
    mix: np.ndarray, tracks: dict[str, np.ndarray]
) -> tuple[dict, dict, float]:
    parts = {name: bands(track) for name, track in tracks.items()}
    fitted, page = (dict.fromkeys(tracks, 0.0), dict.fromkeys(tracks, 0.0))
    left = whole = 0.0
    for index, wanted in enumerate(bands(mix)):
        columns = np.stack([part[index] for part in parts.values()], axis=1)
        gains = np.linalg.lstsq(columns, wanted, rcond=None)[0]
        left += np.sum(np.abs(wanted - columns @ gains) ** 2)
        whole += np.sum(np.abs(wanted) ** 2)
        for name, gain, power in zip(
            parts, gains, np.sum(np.abs(columns) ** 2, axis=0), strict=False
        ):
            fitted[name] += abs(gain) ** 2 * power
            page[name] += power
    return (fitted, page, float(signal.decibels(left / whole)))


def levels_at(
    mix: np.ndarray, lag: int, tracks: dict[str, np.ndarray], start: int, end: int
) -> tuple[dict, dict, float]:
    heard = {
        name: track[start:end]
        for name, track in tracks.items()
        if signal.decibels(np.mean(track[start:end] ** 2)) > SILENT_DB
    }
    return levels_in(mix[max(0, start + lag) : end + lag], heard)


def against(levels: dict, lead: str) -> dict[str, float]:
    return {
        name: float(signal.decibels(levels[lead]) - signal.decibels(power))
        for name, power in levels.items()
    }


def cells(samples: np.ndarray) -> np.ndarray:
    frames = np.lib.stride_tricks.sliding_window_view(samples.mean(1), OUT_SIZE)[
        ::OUT_HOP
    ] * np.hanning(OUT_SIZE)
    hertz = np.fft.rfftfreq(OUT_SIZE, 1 / RATE)
    return (
        np.abs(np.fft.rfft(frames)[:, (hertz > OUT_HZ[0]) & (hertz < OUT_HZ[1])]) ** 2
    )


def standing_out(
    mix: np.ndarray, voice: np.ndarray, rest: np.ndarray
) -> tuple[float, int]:
    heard, own, other = (cells(mix), cells(voice), cells(rest))
    peak = own.max(1, keepdims=True)
    out = (
        (own > other * 10 ** (OUT_OVER_REST_DB / 10))
        & (own > peak * 10 ** (-OUT_UNDER_PEAK_DB / 10))
        & (peak > own.max() * 10 ** (-SUNG_UNDER_LOUDEST_DB / 10))
    )
    return (float(signal.decibels(np.median(heard[out] / own[out]))), int(out.sum()))


def sung_level(samples: np.ndarray) -> float:
    power = np.convolve(
        np.mean(samples**2, axis=1), np.ones(RATE // 100) / (RATE // 100), "same"
    )
    return float(
        signal.decibels(
            power[power > power.max() * 10 ** (-SUNG_UNDER_LOUDEST_DB / 10)].mean()
        )
    )


def decoded(args: argparse.Namespace, path: Path) -> np.ndarray:
    return audit.weighted(signal.decoded(args.ffmpeg, path, RATE, 2))


def echoed(samples: np.ndarray, seed: int) -> np.ndarray:
    count = round(ECHO_SECONDS * RATE)
    tail = np.random.default_rng(seed).normal(size=count) * 10 ** (
        -3 * np.arange(count) / count
    )
    tail *= 10 ** (ECHO_DB / 20) / np.sqrt(np.sum(tail**2))
    size = len(samples) + count
    return (
        samples
        + np.fft.irfft(
            np.fft.rfft(samples, size, axis=0) * np.fft.rfft(tail, size)[:, None],
            size,
            axis=0,
        )[: len(samples)]
    )


def made_mix(tracks: dict[str, np.ndarray]) -> np.ndarray:
    return sum(
        (
            10 ** (gain / 20) * echoed(track, seed)
            for seed, (gain, track) in enumerate(
                zip(KNOWN_GAINS_DB, tracks.values(), strict=False)
            )
        )
    )


def show_own(
    mix: np.ndarray, lag: int, tracks: dict[str, np.ndarray], passages: list[str]
) -> None:
    name = next(iter(tracks))
    emit(
        f"| {name} | On the page, dB | In the mix | Gain | Cells |\n| --- | ---: | ---: | ---: | ---: |"  # noqa: E501
    )
    for passage in passages:
        start, end = (
            round(split.seconds_of(edge) * RATE) for edge in passage.split("-")
        )
        rest = sum(
            (track[start:end] for other, track in tracks.items() if other != name)
        )
        gain, count = standing_out(
            mix[start + lag : end + lag], tracks[name][start:end], rest
        )
        level = sung_level(tracks[name][start:end])
        emit(
            f"| {passage} | {level:.1f} | {level + gain:.1f} | {gain:+.1f} | {count} |"
        )


def show(args: argparse.Namespace) -> None:
    folder = args.round / "clips" / args.song
    tracks = {name: decoded(args, folder / f"{name}.flac") for name in args.tracks}
    count = min(len(track) for track in tracks.values())
    tracks = {name: track[:count] for name, track in tracks.items()}
    mix = made_mix(tracks) if args.known else decoded(args, args.round / args.mix)
    lag = 0 if args.known else lag_of(mix, sum(tracks.values()))
    if args.own:
        show_own(mix, lag, tracks, args.passages)
        return
    lead, *others = args.tracks
    emit(
        f"the mix lies {lag} samples late; {lead} over every other track, dB, in the mix and (on the page)"  # noqa: E501
    )
    emit(
        f"| From, to | {' | '.join(others)} | Not explained, dB |\n| --- |{' --- |' * len(others)} ---: |"  # noqa: E501
    )
    for passage in args.passages:
        start, end = (
            round(split.seconds_of(edge) * RATE) for edge in passage.split("-")
        )
        fitted, page, left = levels_at(mix, lag, tracks, start, end)
        found, shown = (against(fitted, lead), against(page, lead))
        cells = [
            f"{found[name]:+.1f} ({shown[name]:+.1f})" if name in found else ""
            for name in others
        ]
        emit(f"| {passage} | {' | '.join(cells)} | {left:.1f} |")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Measure how loud the lead is against every other track "
            "in the published mix itself: the tracks of the page "
            "are fitted to the mix in each passage, one gain in "
            "each of seven bands. Plays nothing and writes nothing."
        )
    )
    parser.add_argument(
        "--round", type=Path, required=True, help="the round's data folder"
    )
    parser.add_argument("--ffmpeg", required=True, help="ffmpeg executable")
    parser.add_argument("--song", required=True, metavar="ID")
    parser.add_argument(
        "--mix", type=Path, help="the published mix, within the round's data folder"
    )
    parser.add_argument(
        "--tracks",
        nargs="+",
        required=True,
        help="every track of the page, the lead first",
    )
    parser.add_argument("--passages", nargs="+", required=True, metavar="M:SS-M:SS")
    parser.add_argument(
        "--known",
        action="store_true",
        help=(
            "fit a mix made here with known gains and a reverb on "
            "every track, to see how well it tells"
        ),
    )
    parser.add_argument(
        "--own",
        action="store_true",
        help=(
            "print how loud the first track is itself, by the mix's "
            "power where that track stands out from the others: "
            "this needs no matching phase, so it holds for a voice "
            "the mix has processed"
        ),
    )
    return parser.parse_args()


if __name__ == "__main__":
    show(parse_args())
