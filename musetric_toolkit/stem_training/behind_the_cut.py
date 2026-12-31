from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from torch.nn import functional

from musetric_toolkit.stem_sources.clean.breaths import runs
from musetric_toolkit.stem_sources.clean.stems_apart import loud_power
from musetric_toolkit.stem_training.check_loudness import network, power_of
from musetric_toolkit.stem_training.manifest import say
from musetric_toolkit.stem_training.noise_hand import FFT, evened, kept_by_hand
from musetric_toolkit.stem_training.noise_lesson import (
    TESTING,
    VOICE,
    Recordings,
    SteadyNoises,
    by_people,
    from_hertz,
    listed,
)
from musetric_toolkit.stem_training.song_unet import RATE
from musetric_toolkit.stem_training.voice_levels import run_idle
from musetric_toolkit.stem_training.voice_lost import MOMENT, moments, places_in

LONG_S, SINGS, SHORT_REST_S, SOUNDS_DB = 60, 0.72, 0.25, -50
UNDER_DB, SOFTER_DB, NOISES, FROM_HZ = 38, 8, 2, 250
EVEN, SHUT = "even", "shut"
STEP_FRAMES = 1765
FIRST_HZ, HALF_OCTAVES = 31.25, 20
OVER_THE_MEAN = 10**0.15
BARE_DB, SOUND_DB, QUIET_DB = -30, -75, -20
WIDE, LEAST_FRAMES, BINS = 9, 10, 9
LEAST_FLOOR_DB, DOUBT_DB = -6, (6, 4)
STILL = (5, 9)
RECORDING, CUT = "recording", "the cut"
CUT_BY = "profile.txt"


def decibels(value) -> np.ndarray:
    return 10 * np.log10(np.asarray(value) + 1e-20)


def sounds_in(wave: torch.Tensor) -> tuple[np.ndarray, float]:
    loud = float(loud_power(wave))
    return moments(wave) > loud * 10 ** (SOUNDS_DB / 10), loud


def stretch_that_sings(wave: torch.Tensor) -> int:
    sings, _ = sounds_in(wave)
    before = np.concatenate(([0], np.cumsum(sings)))
    long = LONG_S * RATE // MOMENT
    if len(before) <= long:
        return 0
    share = (before[long:] - before[:-long]) / long
    return int(np.argmin(np.abs(share - SINGS))) * MOMENT


def softer_in_rests(wave: torch.Tensor) -> tuple[torch.Tensor, np.ndarray, float]:
    sings, loud = sounds_in(wave)
    for first, last in runs(~sings):
        if last - first < SHORT_REST_S * RATE / MOMENT:
            sings[first:last] = True
    steps = np.repeat(np.where(sings, 1.0, 10 ** (-SOFTER_DB / 20)), MOMENT)
    around = STEP_FRAMES // 2
    gains = functional.avg_pool1d(
        functional.pad(
            torch.from_numpy(steps).float()[None, None],
            (around, around),
            mode="replicate",
        ),
        STEP_FRAMES,
        1,
    )[0, 0]
    return gains, sings, loud


def lay(voices: Path, noises: Path, folder: Path, songs: list[str]) -> None:
    rows = [
        row
        for row in by_people(listed(voices), TESTING, listed(noises))
        if row["kind"] == VOICE and row["song"] in songs
    ]
    if missing := sorted(set(songs) - {row["song"] for row in rows}):
        raise SystemExit(f"no testing voice of {', '.join(missing)} in {voices}")
    waves = Recordings(rows, True, lambda _: "").waves
    steady = SteadyNoises(listed(noises), TESTING)
    names = sorted(steady.tracks)
    for part in ("mix", "voice", "noise"):
        (folder / part).mkdir(parents=True, exist_ok=True)
    for number, row in enumerate(rows):
        wave = waves[row["file"]].expand(2, -1)
        begin = stretch_that_sings(wave)
        wave = wave[:, begin : begin + LONG_S * RATE]
        gains, sings, loud = softer_in_rests(wave)
        draw = np.random.default_rng([7, number])
        for order, at in enumerate(draw.permutation(len(names))[:NOISES]):
            noise = steady.long(names[int(at)], wave.shape[1], draw).expand(2, -1)
            level = from_hertz(noise, FROM_HZ).square().mean().sqrt()
            noise = noise / level * (loud * 10 ** (-UNDER_DB / 10)) ** 0.5
            shut = torch.zeros_like(noise)
            shut[:, : len(gains)] = noise[:, : len(gains)] * gains
            for way, laid in ((EVEN, noise), (SHUT, shut)):
                name = f"{row['song']}-{way}-{order}"
                parts = {"mix": wave + laid, "voice": wave, "noise": laid}
                for part, sound in parts.items():
                    path = folder / part / f"{name}.wav"
                    sf.write(path, sound.numpy().T, RATE, subtype="FLOAT")
                say(
                    f"{name}: {names[int(at)]} from {begin / RATE:.1f} s,"
                    f" sings {sings.mean():.2f}",
                    flush=True,
                )


def cut(folder: Path) -> None:
    from musetric_toolkit.denoise_audio.inference import denoise  # noqa: PLC0415

    (folder / "cut").mkdir(exist_ok=True)
    said = folder / "cut" / CUT_BY
    for path in sorted((folder / "mix").glob("*.wav")):
        out = folder / "cut" / f"{path.stem}-cleaned.flac"
        if out.exists():
            continue
        audio, rate = sf.read(path, always_2d=True)
        layers = denoise(audio, rate)
        profile = layers.details["parameters"]["profile"]
        if both_cut(folder) and (
            not said.exists() or said.read_text(encoding="utf-8").strip() != profile
        ):
            raise SystemExit(
                f"{said.parent} holds cuts of another profile than {profile}: "
                f"cut into a new folder"
            )
        said.write_text(profile + "\n", encoding="utf-8")
        partial = out.with_suffix(".partial")
        sf.write(partial, layers.remainder, rate, subtype="PCM_24", format="FLAC")
        partial.replace(out)
        say(path.stem, flush=True)


def opened(path: Path) -> torch.Tensor:
    return torch.from_numpy(sf.read(path, dtype="float32", always_2d=True)[0].T.copy())


def both_cut(folder: Path) -> list[Path]:
    return [
        path
        for path in sorted((folder / "mix").glob("*.wav"))
        if (folder / "cut" / f"{path.stem}-cleaned.flac").exists()
    ]


def tell(folder: Path, weights: Path, device: torch.device) -> None:
    net = network(weights, device)
    (folder / "told").mkdir(exist_ok=True)
    for path in both_cut(folder):
        wave = opened(path)
        with torch.no_grad():
            noise, sound, _ = net(wave.to(device))
        np.savez(
            folder / "told" / f"{path.stem}.npz",
            wave=wave.numpy(),
            voice=opened(folder / "cut" / f"{path.stem}-cleaned.flac").numpy(),
            noise=noise.cpu().numpy().astype(np.float32),
            sound=sound.cpu().numpy().astype(np.float32),
        )
        say(path.stem, flush=True)


def half_octaves() -> list[tuple[int, int]]:
    edges = [
        0,
        *(
            round(FFT * FIRST_HZ * 2 ** (step / 2) / RATE)
            for step in range(1, HALF_OCTAVES)
        ),
        FFT // 2 + 1,
    ]
    return [(low, high) for low, high in itertools.pairwise(edges) if high > low]


def smooth(line: torch.Tensor, size: int, mode: str) -> torch.Tensor:
    around = size // 2
    if mode == "replicate":
        return functional.avg_pool1d(
            functional.pad(line[None], (around, around), mode=mode), size, 1
        )[0]
    return functional.avg_pool1d(line[None], size, 1, around)[0]


def as_one(
    wave: torch.Tensor,
    left_by_the_cut: torch.Tensor,
    noise: torch.Tensor,
    sound: torch.Tensor,
) -> tuple[torch.Tensor, list[int], float] | None:
    length = min(wave.shape[1], left_by_the_cut.shape[1])
    wave, left = wave[:, :length], left_by_the_cut[:, :length]
    powers = [power_of(part) for part in (wave, left, wave - left)]
    frames = min(powers[0].shape[1], noise.shape[1])
    whole, kept, taken, noise, sound = (
        part[:, :frames] for part in (*powers, noise, sound)
    )
    bare = (kept.mean(0) < 10 ** (BARE_DB / 10) * taken.mean(0)) & (
        whole.mean(0) > 10 ** (SOUND_DB / 10) * whole.mean()
    )
    wide = smooth(bare.float(), WIDE, "zeros") > 0.999  # noqa: PLR2004
    if int(wide.sum()) < LEAST_FRAMES:
        return None
    mean = smooth(evened(whole[:, wide], 1, 1).mean(1), BINS, "replicate")
    floor = mean * OVER_THE_MEAN
    told, fits, against = noise[:, wide].mean(1), torch.empty(len(floor)), []
    for low, high in half_octaves():
        over = float(
            decibels(told[low:high].mean())
            - decibels(floor[low:high].mean() / OVER_THE_MEAN)
        )
        fits[low:high] = float(over >= LEAST_FLOOR_DB)
        against.append(round(over))
    over_floor = 10 * torch.log10(
        (noise + 1e-20) / (floor[:, None] / OVER_THE_MEAN + 1e-20)
    )
    quiet = (kept.mean(0) < 10 ** (QUIET_DB / 10) * taken.mean(0)).float()
    quiet = functional.max_pool1d(quiet[None], 3, 1, 1)[0]
    begins, within = DOUBT_DB
    doubt = ((over_floor - begins) / within).clamp(0, 1) * (1 - quiet)[None]
    believed = torch.where(
        over_floor > 0, noise * 10 ** (-over_floor * doubt / 10), noise
    )
    sound = sound + (noise - believed).clamp(min=0)
    still = (believed - evened(taken, *STILL)).clamp(min=0) * fits[:, None]
    return (
        kept_by_hand(left, still, sound)[0],
        against,
        float(wide.float().mean()),
    )


def one(told: Path, out: Path, name: str) -> None:
    for path in sorted(told.glob("*.npz")):
        with np.load(path) as held:
            wave, left = (
                torch.from_numpy(held[part]).expand(2, -1) for part in ("wave", "voice")
            )
            made = as_one(
                wave,
                left,
                *(torch.from_numpy(held[part]) for part in ("noise", "sound")),
            )
            channels = held["wave"].shape[0]
        if made is None:
            say(f"{path.stem}: no bare rest known, so no floor; nothing is made")
            continue
        kept, against, bare = made
        wave = wave[:, : kept.shape[1]]
        folder = out / path.stem / name
        folder.mkdir(parents=True, exist_ok=True)
        taken = wave - kept
        parts = {"as-it-was": wave, "cleaned": wave - taken, "taken": taken}
        for part, sound in parts.items():
            samples = sound.numpy().T.astype(np.float64)[:, :channels]
            sf.write(folder / f"{part}.flac", samples, RATE, subtype="PCM_24")

        def share(sound: torch.Tensor, whole: torch.Tensor = wave) -> float:
            return float(
                decibels(sound.double().square().mean())
                - decibels(whole.double().square().mean())
            )

        say(
            f"{path.stem}: bare {bare:.0%}; told in the bare rests over the floor, dB,"
            f" half octave by half octave from 30 Hz: {against}; takes"
            f" {share(taken):.1f} dB, the cut"
            f" {share(wave - left[:, : wave.shape[1]]):.1f}",
            flush=True,
        )


def errors(voice: torch.Tensor, outs: dict[str, torch.Tensor]) -> dict[str, dict]:
    places, whole, found = places_in(voice), moments(voice), {}
    for name, out in outs.items():
        both = min(out.shape[1], voice.shape[1])
        off = moments(
            functional.pad(out[:, :both] - voice[:, :both], (0, voice.shape[1] - both))
        )
        for kind, spans in places.items():
            found.setdefault(kind, {})[name] = [
                float(
                    10
                    * np.log10(
                        (off[first:last].sum() + 1e-20)
                        / (whole[first:last].sum() + 1e-20)
                    )
                )
                for first, last in spans
                if whole[first:last].sum() > 0
            ]
    return found


def read(folder: Path, names: list[str]) -> list[str]:
    got: dict[tuple[str, str], dict[str, list[float]]] = {}
    for path in both_cut(folder):
        made = {
            name: folder / "one" / path.stem / name / "cleaned.flac" for name in names
        }
        if not all(one.exists() for one in made.values()):
            continue
        outs = {
            RECORDING: opened(path),
            CUT: opened(folder / "cut" / f"{path.stem}-cleaned.flac"),
            **{name: opened(one) for name, one in made.items()},
        }
        way = path.stem.split("-")[1]
        for kind, by_name in errors(opened(folder / "voice" / path.name), outs).items():
            for name, values in by_name.items():
                got.setdefault((way, kind), {}).setdefault(name, []).extend(values)
    lines = [
        f"{way:5} {kind:24} "
        + " | ".join(
            f"{name} {np.median(values):.1f},"
            f" worst tenth {np.quantile(values, 0.9):.1f}"
            for name, values in by_name.items()
        )
        + f" ({len(by_name[RECORDING])})"
        for (way, kind), by_name in got.items()
    ]
    for (way, kind), by_name in got.items():
        for name in names:
            more = np.array(by_name[name]) - np.array(by_name[CUT])
            lines.append(
                f"{way:5} {kind:24} {name} against the cut alone: middle"
                f" {np.median(more):+.1f}, worst tenth {np.quantile(more, 0.9):+.1f},"
                f" worse by over 1 dB in {np.mean(more > 1):.0%}"
            )
    return lines


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "The cut and the noise network as one: the cut goes first, and of what it"
            " left goes what the network still tells as noise beyond what the cut has"
            " taken. The floor of every frequency is read in the bare rests, where the"
            " cut left nothing; the network counts nowhere louder than that floor, and"
            " a half octave in which it tells 6 dB less than the floor goes the cut's"
            " way. A recording without bare rests is left as it is. In the order of the"
            " work: lay, cut, tell, one, read."
        )
    )
    steps = parser.add_subparsers(dest="step", required=True)
    laid = steps.add_parser(
        "lay",
        help=(
            "a minute of each testing voice with a testing noise 38 dB under its loud"
            " singing, once even and once 8 dB softer where nobody sings"
        ),
    )
    laid.add_argument(
        "voices", type=Path, help="list of recordings of the noise lesson"
    )
    laid.add_argument("noises", type=Path, help="list of its noises")
    laid.add_argument("folder", type=Path)
    laid.add_argument("--songs", nargs="+", required=True)
    steps.add_parser("cut", help="the steady cut of each mix").add_argument(
        "folder", type=Path
    )
    told = steps.add_parser("tell", help="what a noise network tells of each mix")
    told.add_argument("folder", type=Path)
    told.add_argument("weights", type=Path)
    told.add_argument("--device", default="cpu")
    made = steps.add_parser("one", help="the two as one, from what was told")
    made.add_argument(
        "told",
        type=Path,
        help="folder of .npz with wave, voice (what the cut left), noise and sound",
    )
    made.add_argument("out", type=Path)
    made.add_argument("name", help="name of the folder beside those of other networks")
    seen = steps.add_parser(
        "read",
        help=(
            "error against the true voice under the voice itself, dB, by kind of moment"
        ),
    )
    seen.add_argument("folder", type=Path)
    seen.add_argument("names", nargs="+")
    asked = parser.parse_args(argv)
    run_idle()
    if asked.step == "lay":
        lay(asked.voices, asked.noises, asked.folder, asked.songs)
    elif asked.step == "cut":
        cut(asked.folder)
    elif asked.step == "tell":
        tell(asked.folder, asked.weights, torch.device(asked.device))
    elif asked.step == "one":
        one(asked.told, asked.out, asked.name)
    else:
        say("\n".join(read(asked.folder, asked.names)))


if __name__ == "__main__":
    main()
