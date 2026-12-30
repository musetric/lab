# ruff: noqa: PLC0415
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import soundfile as sf

import musetric_toolkit.denoise_audio.noise_floor as nf
from musetric_toolkit.stem_sources.clean.beside import give_way
from musetric_toolkit.stem_sources.locations import STEM_AUDIO, STEM_PROJECT
from musetric_toolkit.stem_sources.output import emit

ROOT = STEM_PROJECT
if __name__ == "__main__":
    give_way()
DATA = STEM_AUDIO


def written(path: Path, wave: np.ndarray, rate: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial.flac")
    sf.write(partial, wave, rate, subtype="PCM_24")
    if not np.array_equal(sf.read(partial, dtype="float64", always_2d=True)[0], wave):
        raise SystemExit(f"{path} does not hold the wave to the bit")
    os.replace(partial, path)


def as_it_is_heard(audio: np.ndarray, rate: int) -> np.ndarray:
    import torch

    from musetric_toolkit.stem_training.noise_taker import HEARD_FROM_HZ, from_hertz_up
    from musetric_toolkit.stem_training.song_unet import RATE as HEARD_AT

    if rate != HEARD_AT:
        raise SystemExit(f"the cut is made at {HEARD_AT} Hz, not {rate}")
    return nf.as_written(
        from_hertz_up(torch.from_numpy(audio.T.copy()), HEARD_FROM_HZ).numpy().T,
        np.ones_like(audio),
    )


WHOLE_UNDER_DB = 30.0


def by_network(path: Path, device_name: str, free: bool = False, told: bool = False):
    import torch

    from musetric_toolkit.stem_training.noise_taker import network_from
    from musetric_toolkit.stem_training.song_unet import RATE as HEARD_AT

    model, device = network_from(
        path,
        device_name,
        **{"heard_from_hz": 0.0, "whole_under_db": WHOLE_UNDER_DB} if free else {},
    )

    def noise_in(
        audio: np.ndarray, rate: int, found: nf.Found, depth_db: float, alone: bool
    ) -> np.ndarray:
        if rate != HEARD_AT:
            raise SystemExit(f"the network hears {HEARD_AT} Hz, not {rate}")
        wave = torch.from_numpy(audio.T.astype(np.float32)).to(device).expand(2, -1)
        if free and (not told):
            return nf.as_written(
                model.noise_in(wave)[0][: audio.shape[1]].double().cpu().numpy().T,
                audio,
            )
        floors, known = (
            torch.from_numpy(found.floor * nf.SIZE / 2).to(device),
            torch.from_numpy(found.known).to(device),
        )
        if free:
            return nf.as_written(
                model.noise_in(wave, floors=floors, known=known)[0][: audio.shape[1]]
                .double()
                .cpu()
                .numpy()
                .T,
                audio,
            )
        noise = (
            model.noise_in(wave, floors=floors, known=known)[:, : audio.shape[1]]
            .double()
            .cpu()
            .numpy()
        )
        made = (
            nf.not_too_deep(noise, audio.T[None], rate, depth_db)
            if alone
            else nf.the_two_together(
                noise, found.noise.T[None], audio.T[None], found, rate, depth_db
            )
        )
        return nf.as_written(made[0].T, audio)

    return noise_in


def main() -> None:  # noqa: C901, PLR0915
    parser = argparse.ArgumentParser(
        description=(
            "Take the recording's own noise out of whole voices by "
            "the noise step, and cut the passages of a round from "
            "the result. For each voice the noise, the gains that "
            "made it and what was found; for each passage "
            "taken-noise.flac and without-noise.flac, which add up "
            "to as-it-was.flac to the bit."
        )
    )
    parser.add_argument(
        "--passages", type=Path, nargs="+", default=[DATA / "round-36" / "passages"]
    )
    parser.add_argument(
        "--out", type=Path, required=True, help="where the whole voices go"
    )
    parser.add_argument("--only", nargs="*")
    parser.add_argument("--depth", type=float, default=nf.DEPTH_DB)
    parser.add_argument(
        "--network",
        type=Path,
        help=(
            "weights of a network for the noise: it takes the noise "
            "instead of the rule, which gives it only the floor, "
            "and the passages get taken-noise-2.flac and "
            "without-noise-2.flac beside the rule's files"
        ),
    )
    parser.add_argument(
        "--alone",
        action="store_true",
        help=(
            "the network takes the noise everywhere, with the limit "
            "on its depth only; else the rule does it under 150 Hz, "
            "over 10.5 kHz and beside the border of the network's "
            "first two bands, and the network takes no more than "
            "the floor"
        ),
    )
    parser.add_argument(
        "--free",
        action="store_true",
        help=(
            "the network takes the noise everywhere, with no rule "
            "behind it: neither the floor nor a limit on the depth, "
            "and a cell whose rest is more than 30 dB under what "
            "was taken from it goes out whole. What nobody hears is "
            "cut from the recording first, all of it under 18 Hz "
            "and nothing over 20, so it is in neither part"
        ),
    )
    parser.add_argument(
        "--as-taken",
        type=Path,
        help=(
            "take nothing anew: whole voices with their "
            "taken-noise-2.flac, cut like the recording, so that "
            "they can stand beside what --free makes; needs --cuts"
        ),
    )
    parser.add_argument(
        "--told",
        action="store_true",
        help=(
            "with --free: the network is told the floor that the "
            "rule's tool finds in the recording, for a network that "
            "learned with it; nothing bounds what it takes"
        ),
    )
    parser.add_argument(
        "--lows-by-rule",
        action="store_true",
        help=(
            "with --free: under the singer's lowest note, and never "
            "over 100 Hz, only what stands over its usual level "
            "beside the singing stays as the network left it, from "
            "10 dB over; the rest goes out whole"
        ),
    )
    parser.add_argument(
        "--cuts",
        type=Path,
        help=(
            "where the cuts of the passages go, each into a folder "
            "of its own with as-it-was.flac beside; by default "
            "beside the passages' own files"
        ),
    )
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.lows_by_rule and (not args.free):
        parser.error("--lows-by-rule goes with --free")
    if (args.free and (not (args.network and args.cuts))) or (
        args.as_taken and (args.network or not args.cuts)
    ):
        parser.error(
            "--free needs --network and --cuts, and --as-taken "
            "needs --cuts and no network: neither ever goes beside "
            "the files the listener has heard"
        )
    network, ending = (
        (
            by_network(args.network, args.device, args.free, args.told)
            if args.network
            else None
        ),
        "-2" if args.network and (not args.cuts) else "",
    )
    songs = {
        song["song"]: song
        for song in json.loads(
            (DATA / "first-training" / "compare" / "songs-909e9bb.json").read_text(
                encoding="utf-8"
            )
        )
    }
    voices: dict[tuple[str, str], list[tuple[Path, dict]]] = {}
    for folder in sorted(
        folder for passages in args.passages for folder in passages.iterdir()
    ):
        if (folder / "place.json").exists() and (
            not args.only or folder.name in args.only
        ):
            place = json.loads((folder / "place.json").read_text(encoding="utf-8"))
            voices.setdefault((place["song"], place["voice"]), []).append(
                (folder, place)
            )
    for (song, voice), places in voices.items():
        own = places[0][1].get("file")
        source = {"file": own} if own else songs[song]["stems"][voice]
        recorded, rate = sf.read(DATA / source["file"], dtype="float64", always_2d=True)
        cut_low = bool(args.free or args.as_taken)
        audio = as_it_is_heard(recorded, rate) if cut_low else recorded
        found, home = (
            nf.noise_of(recorded, rate, args.depth, "plays" not in places[0][1]),
            args.out / song / voice,
        )
        home.mkdir(parents=True, exist_ok=True)
        noise = (
            network(audio, rate, found, args.depth, args.alone)
            if network
            else found.noise
        )
        if args.as_taken:
            noise = as_it_is_heard(
                sf.read(
                    args.as_taken / song / voice / "taken-noise-2.flac",
                    dtype="float64",
                    always_2d=True,
                )[0],
                rate,
            )
        noise = (
            nf.usual_lows_out(noise, audio, found, rate) if args.lows_by_rule else noise
        )
        noise = nf.as_written(noise, recorded) if cut_low else noise
        written(home / f"taken-noise{ending}.flac", noise, rate)
        if not network and (not args.as_taken):
            np.savez_compressed(home / "gains.npz", gains=found.gains)
            (home / "floor.json").write_text(
                json.dumps(
                    {
                        "rate": rate,
                        "samples": len(audio),
                        "source": source,
                        **found.told,
                    },
                    indent=1,
                ),
                encoding="utf-8",
                newline="\n",
            )
        known = sum(
            take["to"] - take["from"] for take in found.told["takes"] if take["known"]
        )
        emit(
            song,
            voice,
            f"{len(audio) / rate:.0f} s, floor known over {known:.0f}, takes {len(found.told['takes'])}, lines {len(found.told['lines'])}",  # noqa: E501
            "exact",
            bool(np.array_equal(audio - noise + noise, audio)),
            flush=True,
        )
        for folder, place in places:
            heard, same = sf.read(
                folder / "as-it-was.flac", dtype="float64", always_2d=True
            )
            first = round(place["from_s"] * rate)
            cut = slice(first, first + len(heard))
            if (
                same != rate
                or heard.shape != recorded[cut].shape
                or (not np.array_equal(heard, recorded[cut]))
            ):
                raise SystemExit(
                    f"{folder.name} is not the cut of its voice that place.json says"
                )
            heard = audio[cut]
            taken, without = (noise[cut], heard - noise[cut])
            if not np.array_equal(taken + without, heard):
                raise SystemExit(
                    f"{folder.name}: the two parts do not add up to the source"
                )
            goes_to = args.cuts / folder.name if args.cuts else folder
            if args.cuts:
                written(goes_to / "as-it-was.flac", heard, rate)
            written(goes_to / f"taken-noise{ending}.flac", taken, rate)
            written(goes_to / f"without-noise{ending}.flac", without, rate)
            (goes_to / f"taken-noise{ending}.json").write_text(
                json.dumps(
                    {
                        "by": (
                            args.network.parent.name
                            + "/"
                            + args.network.name
                            + (
                                " and the small rule for the lows"
                                if args.lows_by_rule
                                else "" if args.alone or args.free else " and the rule"
                            )
                            if network
                            else (
                                f"what {args.as_taken.name} holds"
                                if args.as_taken
                                else "the rule"
                            )
                        ),
                        "whole_from_hz": 20 if cut_low else None,
                        "whole": str(
                            home.relative_to(DATA)
                            if home.is_relative_to(DATA)
                            else home
                        ).replace("\\", "/"),
                        "first_sample": first,
                        "samples": len(heard),
                        "depth_db": None if cut_low else args.depth,
                    },
                    indent=1,
                ),
                encoding="utf-8",
                newline="\n",
            )
            emit("  ", folder.name, flush=True)


if __name__ == "__main__":
    main()
