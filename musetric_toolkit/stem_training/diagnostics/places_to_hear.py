from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional

from musetric_toolkit.stem_training.diagnostics.label_audit import HALF, TINY, level
from musetric_toolkit.stem_training.diagnostics.label_looks import (
    RUNS,
    VOICELESS,
    late,
    model_of,
    named,
    write,
    young,
)
from musetric_toolkit.stem_training.manifest import say
from musetric_toolkit.stem_training.separate import DATA, read_audio
from musetric_toolkit.stem_training.song_unet import lowest_to_the_band
from musetric_toolkit.stem_training.voice_levels import run_idle

LONG = 4
APART = 10
PLAYS_DB = -20.0
HEARD_DB = -20.0
QUIET_DB = -30.0
MOST = 2
BANDS, VOICES, KNOWN = ("instrumental",), ("vocal", "single"), ("known",)
LIMITS = (
    f"over {LONG / 2:g} s a judge hears it when the part of the band that he takes for"
    f" a voice, in the whole mix, is over {HEARD_DB:g} dB of the mix there, or the part"
    f" of a voice track that he takes for a band, the track alone, over {HEARD_DB:g} dB"
    " of the track; db is the median of the judges; under_limit: fewer than half of"
    f" them hear it; quiet: every judge stays under {QUIET_DB:g} dB and the mix, or the"
    f" voice track, is over {PLAYS_DB:g} dB of its mean"
)


def by_halves(waves: torch.Tensor) -> np.ndarray:
    halves = waves.shape[-1] // HALF
    return (
        waves[..., : halves * HALF]
        .unflatten(-1, (halves, HALF))
        .square()
        .mean((-1, -3))
        .double()
        .cpu()
        .numpy()
    )


def moving(power: np.ndarray) -> np.ndarray:
    summed = np.cumsum(
        np.concatenate((np.zeros((*power.shape[:-1], 1)), power), -1), -1
    )
    return (summed[..., LONG:] - summed[..., :-LONG]) / LONG


def heard_in(track: np.ndarray, strange: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    whole = moving(track)
    return (
        level(moving(strange) / np.maximum(whole, TINY)),
        level(whole / max(track.mean(), TINY)) > PLAYS_DB,
    )


def clearest(track: np.ndarray, strange: np.ndarray, count: int = MOST) -> list[dict]:
    if len(track) < LONG:
        return []
    ratios, plays = heard_in(track, strange)
    middle, found = np.where(plays, np.median(ratios, 0), -np.inf), []
    for at in map(int, np.argsort(-middle, kind="stable")):
        if len(found) == count or not np.isfinite(middle[at]):
            break
        if all(abs(at / 2 - other["from"]) >= APART / 2 for other in found):
            heard_by = int((ratios[:, at] > HEARD_DB).sum())
            found.append(
                {
                    "from": at / 2,
                    "to": (at + LONG) / 2,
                    "score": round(float(middle[at]), 1),
                    "judges": heard_by,
                    "under_limit": 2 * heard_by < len(ratios),
                }
            )
    return found


def quiet_in(track: np.ndarray, strange: np.ndarray) -> list[list[float]]:
    if len(track) < LONG:
        return []
    ratios, plays = heard_in(track, strange)
    stretches: list[list[float]] = []
    for at in np.flatnonzero(plays & (ratios.max(0) < QUIET_DB)):
        if stretches and at / 2 <= stretches[-1][1]:
            stretches[-1][1] = float((at + LONG) / 2)
        else:
            stretches.append([float(at / 2), float((at + LONG) / 2)])
    return stretches


def products(one: torch.Tensor, other: torch.Tensor) -> np.ndarray:
    halves = one.shape[-1] // HALF
    both = (one * other)[..., : halves * HALF]
    return both.unflatten(-1, (halves, HALF)).mean((-1, -3)).double().cpu().numpy()


def taken_for_a_voice(
    band: torch.Tensor,
    voices: torch.Tensor,
    others: torch.Tensor,
    models: list,
    batch: int,
) -> np.ndarray:
    voices, mix = (
        lowest_to_the_band(torch.stack((voices, torch.zeros_like(voices))), VOICELESS)[
            0
        ],
        band + voices + others,
    )
    return np.stack(
        [
            products(model.separate(mix, batch=batch)[:4].sum(0) - voices, band)
            for model in models
        ]
    )


def taken_for_a_band(voice: torch.Tensor, models: list, batch: int) -> np.ndarray:
    low = lowest_to_the_band(torch.stack((voice, torch.zeros_like(voice))), VOICELESS)[
        1
    ]
    return np.stack(
        [by_halves(model.separate(voice, batch=batch)[4] - low) for model in models]
    )


def items_of(path: Path) -> list[dict]:
    held = json.loads(path.read_text(encoding="utf-8"))
    if "items" in held:
        return held["items"]

    def part(track: dict) -> dict:
        kind = (
            "solo"
            if track["kind"] in BANDS and track["name"] != "instrumental"
            else track["kind"]
        )
        return {"file": track["name"], "kind": kind}

    return [
        {
            "id": song["item"],
            "dir": song["item"],
            "parts": [part(track) for track in song["tracks"]],
        }
        for song in held["songs"]
    ]


def compute(  # noqa: PLR0913
    clips: Path,
    items: list[dict],
    kept: Path,
    judges: list[str],
    batch: int,
    kinds: tuple[str, ...],
) -> None:
    torch.cuda.set_per_process_memory_fraction(0.4)
    torch.backends.cuda.cufft_plan_cache.max_size = 4
    device, models = torch.device("cuda"), []
    for item in items:
        left = [
            part
            for part in item["parts"]
            if part["kind"] in kinds
            and not (kept / item["dir"] / f"{part['file']}.npz").exists()
        ]
        if not left:
            continue
        models = models or [model_of(RUNS / one, device) for one in judges]
        tracks = {
            part["file"]: read_audio(clips / item["dir"] / f"{part['file']}.flac")
            for part in item["parts"]
        }
        long = max(track.shape[1] for track in tracks.values())
        tracks = {
            name: functional.pad(track, (0, long - track.shape[1])).to(device)
            for name, track in tracks.items()
        }
        voices = [
            part["file"] for part in item["parts"] if part["kind"] in (*VOICES, *KNOWN)
        ]
        for part in left:
            name = part["file"]
            with torch.inference_mode():
                if part["kind"] in BANDS:
                    summed = sum(
                        (tracks[voice] for voice in voices),
                        torch.zeros_like(tracks[name]),
                    )
                    strange = taken_for_a_voice(
                        tracks[name],
                        summed,
                        sum(tracks.values()) - summed - tracks[name],
                        models,
                        batch,
                    )
                else:
                    strange = taken_for_a_band(tracks[name], models, batch)
            beside = sum(tracks.values()) if part["kind"] in BANDS else tracks[name]
            write(
                kept / item["dir"] / f"{name}.npz",
                track=by_halves(beside),
                strange=strange,
            )
            with np.load(kept / item["dir"] / f"{name}.npz") as held:
                say(item["dir"], name, clearest(**dict(held)), flush=True)
        torch.cuda.empty_cache()


def told(items: list[dict], kept: Path) -> dict:
    songs = {}
    for item in items:
        tracks = {}
        for part in item["parts"]:
            path = kept / item["dir"] / f"{part['file']}.npz"
            if path.exists() and part["kind"] in (*BANDS, *VOICES):
                with np.load(path) as held:
                    looks = dict(held)
                tracks[part["file"]] = {
                    "kind": (
                        "voice in the band"
                        if part["kind"] in BANDS
                        else "band in the voice"
                    ),
                    "places": clearest(**looks),
                    "quiet": quiet_in(**looks),
                }
        songs[item["id"]] = tracks
    return songs


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Where is it worth listening? The judges of the audit separate the whole"
            " mix of every song of a round's page, and every voice track alone. Told"
            " are the places of each track in which most of a band goes to the voices,"
            " or most of a voice to the band, whether that is much or little, and the"
            " stretches in which no judge hears anything, for controls. It says where,"
            " never what is right. Tracks of wind instruments are left out, since the"
            " judges take them for a voice everywhere."
        )
    )
    parser.add_argument(
        "clips", type=Path, help="folder of <song>/<track>.flac under the data folder"
    )
    parser.add_argument(
        "meta",
        type=Path,
        help=(
            "listen-meta.json or songs.json of the round, which name the kind of every"
            " track"
        ),
    )
    parser.add_argument(
        "out",
        type=Path,
        help=(
            "the JSON file; what the judges say of every half second is kept beside it"
        ),
    )
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument(
        "--bands", action="store_true", help="only the bands, not the voice tracks"
    )
    args = parser.parse_args(argv)
    run_idle()
    judges, kept = [*young(), late()], args.out.with_suffix("")
    items = items_of(args.meta)
    compute(
        DATA / args.clips,
        items,
        kept,
        judges,
        args.batch,
        BANDS if args.bands else (*BANDS, *VOICES),
    )
    args.out.write_text(
        json.dumps(
            {
                "round": args.clips.parts[0],
                "judges": [named(one) for one in judges],
                "limits": LIMITS,
                "songs": told(items, kept),
            },
            indent=1,
        )
        + "\n",
        encoding="utf-8",
        newline="\n",
    )


if __name__ == "__main__":
    main()
