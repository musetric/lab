# ruff: noqa: PLR2004
from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np
import torch

from musetric_toolkit.stem_training.examples import Examples, Recipe, decibels
from musetric_toolkit.stem_training.manifest import CATALOG, DATA, say
from musetric_toolkit.stem_training.song_unet import (
    RATE,
    STEMS,
    SongUNet,
    SongUNetConfig,
)
from musetric_toolkit.stem_training.stem_loss import (
    DEMANDS,
    SOUNDING_WEIGHT,
    backward,
    demand_parts,
    sounding_error,
)
from musetric_toolkit.stem_training.train import optimiser

SONGS = CATALOG / "songs.json"
WINDOW = 882 * 199
VISIT = 8 * RATE
VISITS = 3
MOMENT = RATE // 20
WINDOWS_PER_SONG = 6
LEAD, GUEST = (STEMS.index("dry_lead"), STEMS.index("backing"))
GUEST_UNDER_DB = 8.0
VOICES_DB = 12.0


def sung_level(voice: torch.Tensor) -> torch.Tensor:
    power = voice.square().mean(0).unfold(0, RATE // 10, RATE // 10).mean(1)
    return power[power > power.max() * 10 ** (-2.4)].mean().sqrt()


def singing_place(
    voice: torch.Tensor, length: int, draw: np.random.Generator, tries: int = 16
) -> int:
    peaks = voice.abs().amax(0).unfold(0, MOMENT, MOMENT).amax(1)
    sung = np.cumsum((peaks > 0.1 * voice.square().mean().sqrt()).cpu().numpy())
    starts = [int(at) for at in draw.integers(voice.shape[1] - length, size=tries)]
    return max(
        starts,
        key=lambda at: sung[min((at + length) // MOMENT, len(sung) - 1)]
        - sung[at // MOMENT],
    )


def made_song(
    examples: Examples, by: str, draw: np.random.Generator
) -> tuple[torch.Tensor, list[int]]:
    host, guest, band = (
        int(i) for i in draw.choice(len(examples.songs), 3, replace=False)
    )
    voices = [examples.stem(index, "dry_lead") for index in (host, guest)]
    voices = [voice / sung_level(voice) for voice in voices]
    under = GUEST_UNDER_DB if by == "loudness" else 0.0
    both = decibels(draw.uniform(-VOICES_DB, VOICES_DB)) if by == "loudness" else 1.0
    voices = [voices[0] * both, voices[1] * both * decibels(-under)]
    music = examples.stem(band, "instrumental")
    length = min(voices[0].shape[1], music.shape[1])
    stems = torch.zeros(len(STEMS), 2, length, device=music.device)
    stems[-1] = 0.7 * music[:, :length] / music.square().mean().sqrt()
    stems[LEAD] = voices[0][:, :length]
    visits = []
    for _ in range(VISITS):
        at, taken = (
            singing_place(stems[LEAD], VISIT, draw),
            singing_place(voices[1], VISIT, draw),
        )
        stems[GUEST, :, at : at + VISIT] = voices[1][:, taken : taken + VISIT]
        stems[LEAD, :, at : at + VISIT] = 0
        visits.append(at)
    starts = []
    for _ in range(WINDOWS_PER_SONG):
        if draw.random() < 0.5:
            at = visits[int(draw.integers(VISITS))]
            starts.append(
                at + singing_place(stems[GUEST, :, at : at + VISIT], WINDOW, draw, 4)
            )
        else:
            starts.append(singing_place(stems[LEAD], WINDOW, draw, 8))
    return (stems, starts)


def batch(
    examples: Examples,
    model: SongUNet,
    args: argparse.Namespace,
    draw: np.random.Generator,
):
    windows, levels, starts = ([], [], [])
    for _ in range(args.songs_per_step):
        stems, places = made_song(examples, args.by, draw)
        mixture = stems.sum(0)
        level = mixture.square().mean().sqrt()
        heard = torch.zeros_like(mixture) if args.without_song else mixture / level
        levels += [model.song_levels(heard)] * len(places)
        cut = [stems[:, :, at : at + WINDOW] for at in places]
        windows += [
            one / (one.sum(0).square().mean().sqrt() if args.without_song else level)
            for one in cut
        ]
        starts += [0.0 if args.without_song else float(at) for at in places]
    return (
        torch.stack(windows),
        torch.stack(levels),
        torch.tensor(starts, device=levels[0].device),
    )


@torch.no_grad()
def right_share(
    examples: Examples, model: SongUNet, args: argparse.Namespace, rounds: int
) -> dict:
    draw, told, count, in_band = (
        np.random.default_rng(10**6),
        {"lead": 0, "guest": 0},
        {"lead": 0, "guest": 0},
        [],
    )
    for _ in range(rounds):
        wanted, levels, starts = batch(examples, model, args, draw)
        found = model(wanted.sum(1), levels, starts)
        voice = wanted[:, LEAD] + wanted[:, GUEST]
        shares = (found * voice[:, None]).sum((2, 3)) / voice.square().sum((1, 2))[
            :, None
        ]
        in_band.append(shares[:, STEMS.index("instrumental")])
        truth = (
            wanted[:, LEAD].square().sum((1, 2)) > wanted[:, GUEST].square().sum((1, 2))
        ).tolist()
        for is_lead, says_lead in zip(
            truth, (shares[:, LEAD] > shares[:, GUEST]).tolist(), strict=False
        ):
            name = "lead" if is_lead else "guest"
            count[name] += 1
            told[name] += is_lead == says_lead
    return {
        **{name: f"{told[name]} of {count[name]}" for name in told},
        "right": round(sum(told.values()) / sum(count.values()), 3),
        "left_in_band": round(float(torch.cat(in_band).mean()), 3),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Does a window use the rest of the song? One voice "
            "sings through a made song, another takes its place "
            "in three spots of 8 s. A window holds one voice, and "
            "only the song tells whether it is the lead or the "
            "guest. Prints the share of windows where the network "
            "puts the voice into the right stem."
        )
    )
    parser.add_argument(
        "--by",
        choices=("loudness", "singer"),
        default="loudness",
        help=(
            "the guest is 8 dB quieter than the lead, both at a "
            "random level against the band; or it is as loud, and "
            "only its voice differs"
        ),
    )
    parser.add_argument(
        "--without-song",
        action="store_true",
        help=(
            "the network is given a silent song and a window at "
            "its own level: what the window alone can tell, by "
            "loudness two of three at best"
        ),
    )
    parser.add_argument(
        "--stems-only",
        action="store_true",
        help="do not also ask the bottom of the network which voice sounds",
    )
    parser.add_argument("--minutes", type=float, default=20)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--optimiser", choices=("adamw", "muon"), default="adamw")
    parser.add_argument("--rate", type=float, default=0.0003)
    parser.add_argument("--songs-per-step", type=int, default=2)
    args = parser.parse_args(argv)
    device = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.7)
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.cufft_plan_cache.max_size = 32
    torch.manual_seed(1)
    model = SongUNet(
        SongUNetConfig(width=args.width, heads=args.heads, depth=args.depth)
    ).to(device)
    model.spare_memory()
    listed = json.loads(SONGS.read_text(encoding="utf-8"))
    whole = [
        song
        for song in listed
        if song.get("dry") and {"dry_lead", "instrumental"} <= song["stems"].keys()
    ]
    examples = Examples(whole, DATA, Recipe(), device)
    steps = optimiser(model, args.optimiser, args.rate)
    weights = torch.tensor(
        [[float(name in ("lead", "backing", "instrumental")) for name in DEMANDS]],
        device=device,
    )
    parts, draw = (demand_parts(STEMS), np.random.default_rng(1))
    begun, step, told = (time.monotonic(), 0, 0)
    while (used := ((time.monotonic() - begun) / 60)) < args.minutes:
        fall = 0.5 * (1 + math.cos(math.pi * used / args.minutes))
        for group in steps.param_groups:
            group["lr"] = (
                args.rate
                * min(1.0, (step + 1) / 100)
                * (0.05 + 0.95 * fall)
                * group.get("times", 1.0)
            )
        wanted, levels, starts = batch(examples, model, args, draw)
        found, said = model.stems_and_sounding(wanted.sum(1), levels, starts)
        asked = weights.expand(len(wanted), -1)
        beside = (
            None
            if args.stems_only
            else SOUNDING_WEIGHT * sounding_error(said, wanted, asked)
        )
        backward(found, wanted, asked, parts, beside, 4)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        steps.step()
        steps.zero_grad(set_to_none=True)
        step += 1
        if used > (told + 1) * args.minutes / 8:
            told += 1
            say(
                json.dumps(
                    {
                        "minutes": round(used, 1),
                        "steps": step,
                        **right_share(examples, model, args, 6),
                    }
                ),
                flush=True,
            )
    say(
        json.dumps(
            {
                "minutes": round(used, 1),
                "steps": step,
                **right_share(examples, model, args, 20),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
