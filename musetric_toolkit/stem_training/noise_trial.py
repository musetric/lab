# ruff: noqa: PLR2004
from __future__ import annotations

import argparse
import copy
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional

from musetric_toolkit.stem_training import train
from musetric_toolkit.stem_training.check import CHECK, stems_of
from musetric_toolkit.stem_training.examples import decibels
from musetric_toolkit.stem_training.known_noise import (
    FLOOR_FFT,
    known_cells,
    known_noise_error,
    known_share,
    own_floor,
)
from musetric_toolkit.stem_training.manifest import CATALOG, say
from musetric_toolkit.stem_training.noise_found import (
    missed_where_louder,
    recorded_over,
)
from musetric_toolkit.stem_training.recorded_noises import recorded_noises
from musetric_toolkit.stem_training.separate import SONGS, keep_to, load_model
from musetric_toolkit.stem_training.stem_loss import (
    cells_error,
    noise_error,
    octaves_error,
    spectra,
)
from musetric_toolkit.stem_training.voice_levels import run_idle

LEVELS_DB = (-20, -25, -30, -35, -40, -45)


def trials() -> dict:
    return json.loads((CATALOG / "noise_trials.json").read_text(encoding="utf-8"))


PLACES, UNDER_DB, POOL, WINDOWS, STARTS, AT_ONCE = (6, -30.0, 6, 4, 8, 1)
ERRORS = {"today": noise_error, "cells": cells_error, "octaves": octaves_error}
FREE = ("rows", "head", "block")


class Answer(torch.nn.Module):

    def __init__(self, model, free: str) -> None:
        super().__init__()
        self.free, self.config, self.masks, self.cuts = (
            free,
            model.config,
            model.masks,
            model.cuts,
        )
        self.block = copy.deepcopy(model.decoders[0]) if free == "block" else None
        self.head = copy.deepcopy(model.head)
        for parameter in self.parameters():
            parameter.requires_grad_(True)
        if free == "rows":
            for parameter in self.head[:-1].parameters():
                parameter.requires_grad_(False)

    def forward(
        self, before_block: torch.Tensor, after_block: torch.Tensor, frames: int
    ) -> torch.Tensor:
        x = self.block(before_block) if self.block else after_block
        said = self.head[-2](self.head[1](self.head[0](x)))
        last = self.head[-1]
        bands, bins = (self.config.bands, said.shape[2])
        weight = last.weight.unflatten(0, (bands, self.cuts, 4))[
            :, self.masks :
        ].flatten(0, 2)
        bias = last.bias.unflatten(0, (bands, self.cuts, 4))[:, self.masks :].flatten()
        masks = functional.conv2d(said, weight, bias)[..., :frames]
        masks = masks.reshape(len(x), bands, 1, 2, 2, bins, frames).permute(
            0, 2, 1, 5, 3, 6, 4
        )
        return functional.pad(
            masks.reshape(len(x), 1, 2 * bands * bins, frames, 2), (0, 0, 0, 0, 0, 2)
        )


class Trunk:

    def __init__(self, model) -> None:
        self.model, self.before = (model, None)
        model.decoders[0].register_forward_pre_hook(
            lambda _, given: setattr(self, "before", given[0])
        )

    @torch.no_grad()
    def __call__(
        self, mix: torch.Tensor, levels: torch.Tensor, starts: torch.Tensor
    ) -> tuple[torch.Tensor, ...]:
        found = self.model(mix, levels, starts)
        before, self.before = (self.before.detach(), None)
        after, self.model.before_masks = (self.model.before_masks.detach(), None)
        return (found[:, -1].clone(), self.model.said_noise, before, after)

    def wave(
        self,
        answer: Answer,
        mix: torch.Tensor,
        before: torch.Tensor,
        after: torch.Tensor,
    ) -> torch.Tensor:
        fft, hop, taper = (
            self.model.config.fft,
            self.model.config.hop,
            self.model.taper,
        )
        batch, _, length = mix.shape
        spectrum = torch.stft(
            mix.flatten(0, 1), fft, hop, window=taper, return_complex=True
        )
        frames = spectrum.shape[-1]
        rows = (
            torch.view_as_real(spectrum)
            .reshape(batch, 2, -1, frames, 2)
            .transpose(1, 2)
            .reshape(batch, fft + 2, frames, 2)
        )
        with torch.autocast(mix.device.type, torch.bfloat16):
            mask = answer(before, after, frames)
        part = torch.view_as_complex(
            mask[:, 0].float().contiguous()
        ) * torch.view_as_complex(rows.contiguous())
        part = part.reshape(batch, -1, 2, frames).transpose(1, 2).flatten(0, 1)
        return torch.istft(part, fft, hop, window=taper, length=length).reshape(
            batch, 2, length
        )


def ideal(
    noise: torch.Tensor, mix: torch.Tensor, fft: int = 4096, hop: int = 882
) -> torch.Tensor:
    window = torch.hann_window(fft, device=mix.device)
    true, whole = (
        torch.stft(wave.flatten(0, 1), fft, hop, window=window, return_complex=True)
        for wave in (noise, mix)
    )
    power = true.abs().square()
    kept = whole * power / (power + (whole - true).abs().square() + 1e-12)
    return torch.istft(kept, fft, hop, window=window, length=mix.shape[-1]).reshape(
        mix.shape
    )


@torch.no_grad()
def honest(noise: torch.Tensor, song: torch.Tensor) -> tuple[torch.Tensor, float]:
    window, hop = (torch.hann_window(FLOOR_FFT, device=song.device), FLOOR_FFT // 4)
    true, rest = (spectra(noise[None], FLOOR_FFT), spectra(song[None], FLOOR_FFT))
    known, power = (
        known_cells(true, own_floor(song[None]), FLOOR_FFT),
        true.abs().square(),
    )
    kept = (
        (true + rest) * power / (power + rest.abs().square() + 1e-12) * known[:, None]
    )
    share = (power.mean(1) * known).sum() / power.mean(1).sum().clamp(min=1e-12)
    return (
        torch.istft(kept[0], FLOOR_FFT, hop, window=window, length=noise.shape[1]),
        float(share),
    )


class Drawn:

    def __init__(self, examples, model, seed: int) -> None:
        (
            self.examples,
            self.model,
            self.seed,
            self.step,
            self.given,
            self.pool,
            self.card,
        ) = (examples, model, seed, 0, 0, [], examples.device)

    def example(self) -> dict:
        while True:
            self.step += 1
            draw = np.random.default_rng([self.seed, 5, self.step])
            try:
                made = self.examples.draw(draw)
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                continue
            if made.asks_noise:
                break
        mix = made.stems.sum(0)
        level = mix.square().mean().sqrt() + 1e-06
        levels = self.model.song_levels(mix / level)
        starts = [
            self.examples.window_start(made, self.model.config.window, draw)
            for _ in range(STARTS)
        ]
        return {
            "starts": starts,
            "waves": torch.stack((mix, made.noise, made.stems[-1]))
            .div_(level)
            .half()
            .cpu(),
            "levels": levels,
            "notes": made.notes.get("noise"),
        }

    def batch(self) -> tuple[torch.Tensor, ...]:
        self.given += 1
        while len(self.pool) < POOL or self.given % 2 == 0:
            self.pool = [*self.pool[-POOL + 1 :], self.example()]
            if len(self.pool) == POOL:
                break
        draw = np.random.default_rng([self.seed, 6, self.given])
        chosen = [
            self.pool[int(at)] for at in draw.integers(len(self.pool), size=WINDOWS)
        ]
        window = self.model.config.window
        starts = [one["starts"][int(draw.integers(STARTS))] for one in chosen]
        waves = (
            torch.stack(
                [
                    one["waves"][:, :, start : start + window]
                    for one, start in zip(chosen, starts, strict=False)
                ]
            )
            .to(self.card)
            .float()
        )
        return (
            waves[:, 0],
            waves[:, 1],
            waves[:, 2],
            torch.stack([one["levels"] for one in chosen]),
            torch.tensor(starts, device=self.card, dtype=torch.float32),
            [one["notes"] for one in chosen],
        )


def error_of(  # noqa: PLR0913
    kind: str,
    said: torch.Tensor,
    band: torch.Tensor,
    noise: torch.Tensor,
    mix: torch.Tensor,
    instrumental: torch.Tensor,
) -> torch.Tensor:
    wanted = torch.stack((mix - instrumental, instrumental), 1)
    return ERRORS[kind](
        said, band, noise, wanted, torch.ones(len(mix), device=mix.device)
    )


def causes(trunk: Trunk, drawn: Drawn, batches: int) -> dict:
    rows, pulls = ([], defaultdict(list))
    last = trunk.model.head[-1]
    for _ in range(batches):
        mix, noise, instrumental, levels, starts, notes = drawn.batch()
        found, said, before, after = trunk(mix, levels, starts)
        answers = {
            "silence": torch.zeros_like(noise),
            "network": said,
            "ideal mask": ideal(noise, mix),
            "truth": noise,
        }
        for at in range(len(mix)):
            one = slice(at, at + 1)
            under = float(
                10
                * torch.log10(noise[at].square().sum() / mix[at].square().sum() + 1e-12)
            )
            rows.append(
                {
                    "under_db": round(under, 1),
                    "notes": notes[at],
                    "errors": {
                        kind: {
                            name: round(
                                float(
                                    error_of(
                                        kind,
                                        answer[one],
                                        found[one],
                                        noise[one],
                                        mix[one],
                                        instrumental[one],
                                    )
                                ),
                                4,
                            )
                            for name, answer in answers.items()
                        }
                        for kind in ERRORS
                    },
                }
            )
        for kind in ERRORS:
            answer = Answer(trunk.model, "rows")
            wave = trunk.wave(answer, mix, before, after)
            error_of(kind, wave, found, noise, mix, instrumental).backward()
            pulls[kind].append(
                trunk.model.noise_rows(answer.head[-1].weight.grad)
                .flatten()
                .float()
                .cpu()
            )
    told = {
        "rows": rows,
        "size_of_the_rows": {
            "noise": round(
                float(
                    trunk.model.noise_rows(last.weight).float().square().mean().sqrt()
                ),
                5,
            ),
            "all": round(float(last.weight.float().square().mean().sqrt()), 5),
        },
    }
    for kind, each in pulls.items():
        each = torch.stack(each)  # noqa: PLW2901
        sizes = each.norm(dim=1)
        toward = functional.normalize(each, dim=1)
        alike = (toward @ toward.T)[~torch.eye(len(each), dtype=torch.bool)]
        told[f"pull, {kind}"] = {
            "median": float(sizes.median()),
            "of_the_mean": float(each.mean(0).norm()),
            "alike_median": round(float(alike.median()), 3),
            "alike_below_zero": round(float((alike < 0).float().mean()), 3),
        }
    return told


def in_db(share: torch.Tensor) -> float:
    return round(float(10 * torch.log10(share + 1e-12)), 1)


@torch.no_grad()
def on_fresh_examples(trunk: Trunk, drawn: Drawn, windows: int) -> list[dict]:
    rows = []
    while len(rows) < windows:
        mix, noise, instrumental, levels, starts, notes = drawn.batch()
        found, said, _, _ = trunk(mix, levels, starts)
        answers = {
            "silence": torch.zeros_like(noise),
            "network": said,
            "ideal mask": ideal(noise, mix),
            "truth": noise,
        }
        shares, wanted = (
            known_share(noise, mix - noise),
            torch.stack((mix - instrumental, instrumental), 1),
        )
        for at in range(len(mix)):
            one = slice(at, at + 1)
            costs = {
                name: float(
                    known_noise_error(
                        answer[one],
                        found[one],
                        noise[one],
                        wanted[one],
                        torch.ones(1, device=mix.device),
                    )
                )
                for name, answer in answers.items()
            }
            rows.append(
                {
                    "laid": bool(noise[at].any()),
                    "under_db": in_db(
                        noise[at].square().sum() / mix[at].square().sum()
                    ),
                    "known": round(float(shares[at]), 3),
                    "notes": notes[at],
                    "costs": costs,
                }
            )
    return rows


def fresh_told(rows: list[dict]) -> dict:
    groups = {
        "all asked": rows,
        "laid": [row for row in rows if row["laid"]],
        "laid and known": [row for row in rows if row["laid"] and row["known"] >= 0.5],
        "nothing laid": [row for row in rows if not row["laid"]],
    }
    return {
        name: {
            "windows": len(held),
            **{
                answer: round(float(np.mean([row["costs"][answer] for row in held])), 4)
                for answer in held[0]["costs"]
            },
        }
        for name, held in groups.items()
        if held
    }


@torch.no_grad()
def from_the_song(said: torch.Tensor, song: torch.Tensor, window: int) -> dict:
    sums = torch.zeros(3, dtype=torch.float64)
    for here in range(0, song.shape[1], window):
        own, mine = (
            song[None, :, here : here + window],
            said[None, :, here : here + window],
        )
        true = spectra(own, FLOOR_FFT)
        music, power = (
            known_cells(true, own_floor(own), FLOOR_FFT),
            spectra(mine, FLOOR_FFT).abs().square().mean(1),
        )
        sums += torch.tensor(
            [
                float((power * music).sum()),
                float((power * ~music).sum()),
                float(true.abs().square().mean(1).sum()),
            ]
        )
    return {
        "music_taken_db": in_db(sums[0] / sums[2]),
        "floor_taken_db": in_db(sums[1] / sums[2]),
    }


@torch.no_grad()
def on_new_songs(
    trunk: Trunk, answers: dict[str, Answer], device: torch.device
) -> list[dict]:
    listed = {
        song["song"]: song for song in json.loads(SONGS.read_text(encoding="utf-8"))
    }
    checked = {
        song["song"]: song
        for song in json.loads(CHECK.read_text(encoding="utf-8"))
        if "place" not in song
    }
    rows, withheld, window = ([], recorded_noises("testing"), trunk.model.config.window)
    for number, name in enumerate(trials()["songs"]):
        stems = stems_of(checked[name], listed, torch.device("cpu"))
        mix = stems.sum(0)
        level = mix.square().mean().sqrt()
        mix = mix / level
        starts = torch.linspace(0, mix.shape[1] - window, PLACES + 2)[1:-1].long()
        laid = {
            "nothing": {"nothing": np.zeros(mix.shape[1], np.float32)},
            "recorded": recorded_over(mix.shape[1], number, withheld)["steady"],
        }
        for by, waves in laid.items():
            for kind, wave in waves.items():
                noise = (torch.from_numpy(wave) * decibels(UNDER_DB)).expand(2, -1)
                levels = trunk.model.song_levels(mix + noise)[None]
                pieces, shares = (defaultdict(list), [])
                for start in starts:
                    here = slice(int(start), int(start) + window)
                    heard = (mix[:, here] + noise[:, here])[None].to(device)
                    _, said, before, after = trunk(
                        heard, levels, start[None].to(device, torch.float32)
                    )
                    pieces["mix"].append(mix[:, here].to(device))
                    pieces["noise"].append(noise[:, here].to(device))
                    pieces["before the trial"].append(said[0])
                    if by != "nothing":
                        best, share = honest(pieces["noise"][-1], pieces["mix"][-1])
                        pieces["honest"].append(best)
                        shares.append(share)
                    for told, answer in answers.items():
                        pieces[told].append(trunk.wave(answer, heard, before, after)[0])
                whole = {key: torch.cat(each, 1) for key, each in pieces.items()}
                for told in (
                    "before the trial",
                    *answers,
                    *(("honest",) if shares else ()),
                ):
                    row = {
                        "song": name,
                        "by": by,
                        "kind": kind,
                        "answer": told,
                        "known": round(float(np.mean(shares)), 3) if shares else 0.0,
                        "said_under_mix_db": round(
                            float(
                                10
                                * torch.log10(
                                    whole[told].square().sum()
                                    / whole["mix"].square().sum()
                                    + 1e-12
                                )
                            ),
                            1,
                        ),
                    }
                    row |= (
                        from_the_song(whole[told], whole["mix"], window)
                        if by == "nothing"
                        else missed_where_louder(
                            whole[told] - whole["noise"], whole["noise"], whole["mix"]
                        )
                    )
                    rows.append(
                        {
                            key: (
                                float(value)
                                if isinstance(value, np.floating)
                                else value
                            )
                            for key, value in row.items()
                        }
                    )
    return rows


def learn(
    trunk: Trunk, drawn: Drawn, steps: int, rate: float, out: Path
) -> dict[str, Answer]:
    answers = {
        f"{kind}, {free}": Answer(trunk.model, free) for kind in ERRORS for free in FREE
    }
    optimisers = {
        told: torch.optim.AdamW(
            [p for p in answer.parameters() if p.requires_grad],
            lr=rate,
            betas=(0.9, 0.99),
            weight_decay=0.0,
        )
        for told, answer in answers.items()
    }
    held, begun = (defaultdict(list), time.monotonic())
    for step in range(steps):
        mix, noise, instrumental, levels, starts, _ = drawn.batch()
        found, _, before, after = trunk(mix, levels, starts)
        for told, answer in answers.items():
            for group in optimisers[told].param_groups:
                group["lr"] = (
                    rate
                    * min(1.0, (step + 1) / 50)
                    * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * step / steps)))
                )
            kind, error = (told.split(",")[0], 0.0)
            for some in torch.arange(len(mix)).split(AT_ONCE):
                some = slice(int(some[0]), int(some[-1]) + 1)  # noqa: PLW2901
                part = (
                    error_of(
                        kind,
                        trunk.wave(answer, mix[some], before[some], after[some]),
                        found[some],
                        noise[some],
                        mix[some],
                        instrumental[some],
                    )
                    * (some.stop - some.start)
                    / len(mix)
                )
                part.backward()
                error += float(part.detach())
            torch.nn.utils.clip_grad_norm_(answer.parameters(), 1.0)
            optimisers[told].step()
            optimisers[told].zero_grad(set_to_none=True)
            with torch.no_grad():
                held[told].append(
                    (
                        error,
                        float(
                            error_of(
                                kind,
                                torch.zeros_like(noise),
                                found,
                                noise,
                                mix,
                                instrumental,
                            )
                        ),
                    )
                )
        if (step + 1) % 100 == 0:
            row = {
                "step": step + 1,
                "seconds": round(time.monotonic() - begun),
                **{
                    told: [
                        round(float(np.mean([pair[at] for pair in pairs[-100:]])), 4)
                        for at in (0, 1)
                    ]
                    for told, pairs in held.items()
                },
            }
            say(json.dumps(row), flush=True)
            with (out / "learning.jsonl").open(
                "a", encoding="utf-8", newline="\n"
            ) as file:
                file.write(json.dumps(row) + "\n")
    return answers


def told_by_song(rows: list[dict], quiet: tuple[str, ...] | None = None) -> dict:
    if quiet is None:
        quiet = tuple(trials()["quiet"])
    told = {}
    for answer in dict.fromkeys(row["answer"] for row in rows):
        mine = [row for row in rows if row["answer"] == answer]
        laid = [row for row in mine if row["by"] == "recorded"]
        told[answer] = {
            f"missed, {floor}": round(
                float(
                    np.mean(
                        [
                            row["clear_db"]
                            for row in laid
                            if floor == "all"
                            or (row["song"] in quiet) == (floor == "quiet floor")
                        ]
                    )
                ),
                2,
            )
            for floor in ("all", "quiet floor", "loud floor")
        }
        if known := [row["clear_db"] for row in laid if row["known"] >= 0.1]:
            told[answer]["missed, a tenth known"] = round(float(np.mean(known)), 2)
        told[answer]["nothing laid"] = {
            row["song"]: [row["music_taken_db"], row["floor_taken_db"]]
            for row in mine
            if row["by"] == "nothing"
        }
    return told


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Why the noise output stays silent, and which error "
            "wakes it. The weights stay frozen. First, on "
            "examples drawn as the training draws them: what "
            "silence, the network, an ideal mask and the truth "
            "cost under today's error and under one that counts "
            "every cell alike, by the level of the noise; and "
            "whether the pull on the rows of the noise in the "
            "last matrix points the same way from batch to batch. "
            "Then copies of those rows, of the whole head and of "
            "the last block with the head learn side by side on "
            "the same batches, with either error. At the end each "
            "is held against silence on songs by new singers with "
            "recorded noise that nothing learns from."
        )
    )
    parser.add_argument("weights", type=Path)
    parser.add_argument(
        "--plan",
        type=Path,
        required=True,
        help="plan.json of the run whose examples are drawn",
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batches", type=int, default=60)
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--rate", type=float, default=0.001)
    parser.add_argument("--gib", type=float, default=3.0)
    parser.add_argument(
        "--read",
        type=int,
        default=0,
        metavar="WINDOWS",
        help=(
            "learn nothing: hold these weights against silence on "
            "so many fresh windows and on the new songs"
        ),
    )
    args = parser.parse_args(argv)
    run_idle()
    keep_to(args.gib)
    torch.set_float32_matmul_precision("high")
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    examples, _ = train.examples_of(
        train.plan_from(json.loads(args.plan.read_text(encoding="utf-8"))), device
    )
    model = load_model(args.weights, device)
    trunk = Trunk(model)
    if args.read:
        fresh, songs = (
            on_fresh_examples(trunk, Drawn(examples, model, 31), args.read),
            on_new_songs(trunk, {}, device),
        )
        for name, rows in (("fresh.jsonl", fresh), ("new-songs.jsonl", songs)):
            (args.out / name).write_text(
                "".join(json.dumps(row) + "\n" for row in rows),
                encoding="utf-8",
                newline="\n",
            )
        say(
            json.dumps({"fresh": fresh_told(fresh), **told_by_song(songs)}, indent=1),
            flush=True,
        )
        return
    with torch.enable_grad():
        told = causes(trunk, Drawn(examples, model, 11), args.batches)
        (args.out / "causes.json").write_text(
            json.dumps(told) + "\n", encoding="utf-8", newline="\n"
        )
        say(
            time.strftime("%H:%M:%S"),
            "causes",
            json.dumps({key: value for key, value in told.items() if key != "rows"}),
            flush=True,
        )
        answers = (
            learn(trunk, Drawn(examples, model, 12), args.steps, args.rate, args.out)
            if args.steps
            else {}
        )
    torch.save(
        {name: answer.state_dict() for name, answer in answers.items()},
        args.out / "answers.pt",
    )
    rows = on_new_songs(trunk, answers, device)
    (args.out / "new-songs.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8", newline="\n"
    )
    say(
        time.strftime("%H:%M:%S"),
        "done,",
        f"{torch.cuda.max_memory_reserved() / 2 ** 30:.2f} GiB at most",
        flush=True,
    )


if __name__ == "__main__":
    main()
