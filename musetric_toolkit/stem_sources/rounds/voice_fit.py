from __future__ import annotations

import argparse
import itertools

import numpy as np

from musetric_toolkit.stem_sources.output import emit
from musetric_toolkit.stem_sources.rounds import role_stems

albumdb = role_stems.albumdb
equaliser = role_stems.equaliser
rebuild = role_stems.rebuild
split = role_stems.split
RATE = role_stems.RATE
LAG_LIMIT = RATE
LENGTHS_MS = (5, 10, 15, 20, 46)
LONG_TAPS = 10240
STEP = RATE // 50
PARTS_MS = (0, 1, 2, 3, 5, 10, 15)
RINGING_MS = 5
RINGING_BELOW_HZ = 400
RIDGE = 1e-07
PAUSE_BELOW_DB = 35
EDGES_HZ = (60, 200, 700, 1500, 3300, 16000)
LOUD_BANDS_HZ = ((100, 630), (630, 2500), (2500, 5000), (5000, 10000), (10000, 16000))
LOUD_WITHIN_DB = 10
END_STEPS = 13
SIZE = 2048
HOP = 512
BLEED_HZ = (200, 1000, 4000, 8000)
SHIFT_SECONDS = 5


def ratio_db(part: np.ndarray, whole: np.ndarray) -> float:
    return split.power_db(float(np.sum(np.abs(part) ** 2) / np.sum(np.abs(whole) ** 2)))


def levels(samples: np.ndarray) -> np.ndarray:
    count = len(samples) // STEP
    return split.levels_db(
        np.mean(samples[: count * STEP].reshape(count, -1) ** 2, axis=1) + 1e-14
    )


def spectrum(samples: np.ndarray, size: int) -> np.ndarray:
    return np.fft.rfft(samples, size)


def lag(dry: np.ndarray, wet: np.ndarray) -> tuple[int, float]:
    size = 1 << int(np.ceil(np.log2(len(dry) + LAG_LIMIT)))
    found = np.fft.irfft(spectrum(wet, size) * np.conj(spectrum(dry, size)), size)
    near = np.concatenate([found[-LAG_LIMIT:], found[: LAG_LIMIT + 1]]) / np.sqrt(
        np.sum(dry**2) * np.sum(wet**2)
    )
    best = int(np.argmax(np.abs(near)))
    return (best - LAG_LIMIT, float(near[best]))


def print_lengths(dry: np.ndarray, wet: np.ndarray) -> None:
    for milliseconds in LENGTHS_MS:
        found = equaliser.fitted(dry, wet, equaliser.taps_of(milliseconds))
        emit(
            f"left by a filter of {milliseconds} ms: {equaliser.left_db(wet, equaliser.applied(dry, found)):.1f} dB"  # noqa: E501
        )
    for name, lead_in in (
        ("after", 0),
        ("before, as a control", LONG_TAPS - equaliser.taps_of(equaliser.MILLISECONDS)),
    ):
        found = equaliser.fitted(dry, wet, LONG_TAPS, lead_in)
        left = equaliser.left_db(wet, equaliser.applied(dry, found, lead_in))
        emit(
            f"left by a filter of {LONG_TAPS / RATE * 1000:.0f} ms, the more {name}: {left:.1f} dB"  # noqa: E501
        )
        if lead_in == 0:
            steps = [
                ratio_db(found[start : start + STEP], found)
                for start in range(STEP, 11 * STEP, STEP)
            ]
            emit(
                "  its energy in each 20 ms from 20 ms on, dB:",
                " ".join(f"{step:.1f}" for step in steps),
            )


def print_filter(found: np.ndarray) -> None:
    gains = np.abs(np.fft.rfft(found, 1 << 15)) ** 2
    hertz = np.fft.rfftfreq(1 << 15, 1 / RATE)
    emit(f"the filter of {equaliser.MILLISECONDS} ms:")
    for low, high in itertools.pairwise(EDGES_HZ):
        emit(
            f"  {low} to {high} Hz: {split.power_db(float(gains[(hertz >= low) & (hertz < high)].mean())):+.1f} dB"  # noqa: E501
        )
    edges = [equaliser.taps_of(part) for part in PARTS_MS]
    parts = " ".join(
        (
            f"{ratio_db(found[start:end], found):.1f}"
            for start, end in itertools.pairwise(edges)
        )
    )
    emit(f"  its energy between {PARTS_MS} ms, dB: {parts}")
    ringing = found[equaliser.taps_of(RINGING_MS) :]
    spectrum_of = np.abs(np.fft.rfft(ringing, 1 << 15)) ** 2
    emit(
        f"  after {RINGING_MS} ms {ratio_db(ringing, found):.1f} dB, {spectrum_of[hertz < RINGING_BELOW_HZ].sum() / spectrum_of.sum():.0%} of it below {RINGING_BELOW_HZ} Hz"  # noqa: E501
    )


def band(samples: np.ndarray, low: float, high: float) -> np.ndarray:
    size = equaliser.fft_size(len(samples), 0)
    found, hertz = (spectrum(samples, size), np.fft.rfftfreq(size, 1 / RATE))
    found[(hertz < low) | (hertz >= high)] = 0
    return np.fft.irfft(found, size)[: len(samples)]


def print_levels(wet: np.ndarray, equalised: np.ndarray) -> None:
    emit(
        "track against the equalised voice in 20 ms frames, dB: "
        "10th, 50th and 90th percentile"
    )
    for low, high in LOUD_BANDS_HZ:
        own, other = (levels(band(equalised, low, high)), levels(band(wet, low, high)))
        loud = own > np.percentile(own, 99.5) - LOUD_WITHIN_DB
        emit(
            f"  {low} to {high} Hz, its loudest {LOUD_WITHIN_DB} dB, {loud.sum()} frames:",  # noqa: E501
            np.round(np.percentile((other - own)[loud], [10, 50, 90]), 1),
        )
    own, other = (levels(equalised), levels(wet))
    pause = own < own.max() - PAUSE_BELOW_DB
    emit(
        "  pauses:",
        np.round(np.percentile((other - own)[pause], [10, 50, 90]), 1),
        f"median levels {np.median(other[pause]):.1f} and {np.median(own[pause]):.1f}",
    )


def phrase_ends(level: np.ndarray) -> list[int]:
    singing, pause = (
        level.max() - split.ACTIVE_WITHIN_DB,
        level.max() - PAUSE_BELOW_DB,
    )
    return [
        at
        for at in range(5, len(level) - END_STEPS)
        if level[at - 5 : at].min() > singing
        and level[at + 3 : at + END_STEPS].max() < pause
    ]


def print_ends(dry: np.ndarray, wet: np.ndarray, equalised: np.ndarray) -> None:
    tracks = {"raw": levels(dry), "equalised": levels(equalised), "track": levels(wet)}
    ends = phrase_ends(tracks["raw"])
    emit(
        f"level in each 20 ms from the end of a phrase, median of {len(ends)} ends, dB:"
    )
    for name, level in tracks.items():
        emit(
            f"  {name}:",
            " ".join(
                f"{np.median([level[at + step] for at in ends]):.1f}"
                for step in range(END_STEPS)
            ),
        )


def pair(args: argparse.Namespace) -> None:
    data, clips = role_stems.open_round(args)
    clip = clips[args.song]
    model = next(track for track in clip["tracks"] if track["name"] == args.track)
    wet = data.audio(clip, model, clip["samples"])[:, 0]
    raw = role_stems.added_track("raw", {"file": args.dry, "channels": "mono"})
    dry = data.audio(clip, raw, clip["samples"])[:, 0]
    emit(
        "lag in samples and correlation: plain",
        lag(dry, wet),
        "of first differences",
        lag(np.diff(dry), np.diff(wet)),
    )
    gain = float(np.sum(dry * wet) / np.sum(dry**2))
    emit(f"left by one gain: {equaliser.left_db(wet, gain * dry):.1f} dB of the track")
    print_lengths(dry, wet)
    found = equaliser.fitted(dry, wet, equaliser.taps_of(equaliser.MILLISECONDS))
    equalised = equaliser.applied(dry, found)
    print_filter(found)
    print_levels(wet, equalised)
    print_ends(dry, wet, equalised)


def frames_of(samples: np.ndarray) -> np.ndarray:
    windows = np.lib.stride_tricks.sliding_window_view(samples, SIZE)[::HOP]
    return np.fft.rfft(windows * np.hanning(SIZE), axis=1)


def with_past(spectra: np.ndarray) -> np.ndarray:
    return np.concatenate(
        [spectra, np.concatenate([np.zeros_like(spectra[:1]), spectra[:-1]])], axis=2
    )


def unexplained(target: np.ndarray, others: np.ndarray) -> np.ndarray:
    left = np.empty_like(target)
    for index in range(target.shape[1]):
        known = others[:, index]
        own = known.conj().T @ known
        own += np.eye(len(own)) * (np.trace(own).real * RIDGE + 1e-12)
        left[:, index] = target[:, index] - known @ np.linalg.solve(
            own, known.conj().T @ target[:, index]
        )
    return left


def band_levels(spectra: np.ndarray, low: float, high: float) -> np.ndarray:
    hertz = np.fft.rfftfreq(SIZE, 1 / RATE)
    power = np.sum(np.abs(spectra[:, (hertz >= low) & (hertz < high)]) ** 2, axis=1)
    return split.levels_db(2 * power / (SIZE * np.sum(np.hanning(SIZE) ** 2)) + 1e-14)


def bleed(args: argparse.Namespace) -> None:
    data, clips = role_stems.open_round(args)
    clip = clips[args.song]
    end = round(args.until * RATE)
    voice = next(track for track in clip["tracks"] if track["name"] == args.track)
    whole = data.audio(clip, voice, clip["samples"]).mean(axis=1)
    band = next(track for track in clip["tracks"] if track["name"] == "instrumental")
    files = [
        data.audio(
            clip, {**band, "channels": source["channels"], "sources": [source]}, end
        )
        for source in band["sources"]
    ]
    others = np.stack(
        [frames_of(audio[:, side]) for audio in files for side in range(2)], axis=2
    )
    target = frames_of(whole[:end])
    shifted = np.roll(others, SHIFT_SECONDS * RATE // HOP, axis=0)
    left, chance = (
        unexplained(target, with_past(others)),
        unexplained(target, with_past(shifted)),
    )
    hertz = np.fft.rfftfreq(SIZE, 1 / RATE)
    for low, high in itertools.pairwise(BLEED_HZ):
        bins = (hertz >= low) & (hertz < high)
        shares = [
            1 - 10 ** (ratio_db(rest[:, bins], target[:, bins]) / 10)
            for rest in (left, chance)
        ]
        emit(
            f"explained by the band from {low} to {high} Hz: {shares[0]:.0%}, by the band {SHIFT_SECONDS} s off: {shares[1]:.0%}"  # noqa: E501
        )
    rest, heard = (
        band_levels(left, *BLEED_HZ[::3]),
        band_levels(target, *BLEED_HZ[::3]),
    )
    after = band_levels(frames_of(whole[end:]), *BLEED_HZ[::3])
    singing = after[after > after.max() - split.ACTIVE_WITHIN_DB]
    loudest = int(np.argmax(rest))
    emit(
        f"up to {args.until} s at {BLEED_HZ[0]} to {BLEED_HZ[-1]} Hz: the file at most {heard.max():.1f} dB, what the band does not explain at most {rest.max():.1f} dB at {(loudest * HOP + SIZE / 2) / RATE:.2f} s, median {np.median(rest):.1f}; the singing after, median {np.median(singing):.1f}"  # noqa: E501
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Two measurements of a vocal track behind the role "
            "stems, printed and not written. Plays nothing."
        )
    )
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")
    both = commands.add_parser(
        "pair",
        help="what lies between a raw voice and the track with its effects",
        description=(
            "Fit the track by the raw voice: by one gain, by fixed "
            "filters of 5 to 46 ms, which are equalisation, and by "
            "one of 232 ms, which can hold a reverb or a delay, "
            "with a control that reaches as far before the voice "
            "instead. Then show the filter the stems are built "
            "with, and compare the track with the voice through it: "
            "where a band is loudest, in pauses and at the ends of "
            "phrases."
        ),
    )
    both.add_argument(
        "--dry", required=True, help="the raw voice, a path of sources.json"
    )
    both.set_defaults(run=pair)
    before = commands.add_parser(
        "bleed",
        help="whether a vocal file holds a voice before a time",
        description=(
            "Fit the file up to --until by the song's instrument "
            "files, one filter per frequency over two frames of "
            "each, with the same files moved 5 s as a control, and "
            "compare the most that is left unexplained with the "
            "singing after that time."
        ),
    )
    before.add_argument(
        "--until", type=float, required=True, help="seconds of the song"
    )
    before.set_defaults(run=bleed)
    for command in (both, before):
        command.add_argument(
            "--song", required=True, help="the song's id in recipe.json"
        )
        command.add_argument(
            "--track", required=True, help="the track's name in recipe.json"
        )
        role_stems.add_inputs(command)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
