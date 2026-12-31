from __future__ import annotations

import argparse
import json
import math
import os
import platform
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np
import torch

from musetric_toolkit.stem_sources.clean.bank import (
    BANK,
    LEARNING,
    LISTED,
    SONGS,
    TESTING,
    allowed,
    only_to_hear,
)
from musetric_toolkit.stem_sources.clean.beside import BELOW_NORMAL_CLASS, give_way
from musetric_toolkit.stem_sources.clean.stems_apart import (
    Apart,
    Bank,
    CleanRecipe,
    StemsApart,
)
from musetric_toolkit.stem_sources.fetch import authors
from musetric_toolkit.stem_sources.locations import STEM_PROJECT, catalog
from musetric_toolkit.stem_sources.output import emit
from musetric_toolkit.stem_training.cleaner import (
    OUTPUTS,
    Cleaner,
    CleanerConfig,
    backward,
    begun_from,
)
from musetric_toolkit.stem_training.examples import read_file
from musetric_toolkit.stem_training.kept_back import kept_back
from musetric_toolkit.stem_training.train import (
    DATA,
    DECODED,
    FFT_PLANS,
    commit,
    optimiser,
    save,
    share_of,
)

SETTINGS = catalog(
    "clean",
    "train_cleaner",
    "the songs whose bands test the cleaner and the one whose band is left out",
)
ROOT = STEM_PROJECT
ASKED_COMMIT_GB = 12.0
if __name__ == "__main__":
    give_way(BELOW_NORMAL_CLASS, ASKED_COMMIT_GB)
RUNS = DATA / "first-training" / "cleaner" / "runs"
ASKS = (*OUTPUTS, "clean", "clean+noise", "clean+reverb")
LOG_EVERY, SAVE_SECONDS = (50, 300)
NOT_ITS_SHAPE = ("masks", "gates", "frames", "whose", "together")


@dataclass(frozen=True)
class CleanPlan:
    steps: int
    batch: int
    pool: int
    rate: float
    warmup: int
    seed: int
    kept_every: int
    shape: dict = field(default_factory=dict)
    recipe: dict = field(default_factory=dict)
    begin: str = ""


def without_band() -> tuple[str, ...]:
    return SETTINGS["without_band_2"], *only_to_hear()


def bands_of(half: str) -> list[tuple[str, torch.Tensor]]:
    songs = json.loads(SONGS.read_text(encoding="utf-8"))
    known, found = (
        authors.entries(authors.load(ROOT / "tools" / "fetch" / "authors.json")),
        [],
    )
    for song in songs:
        pinned = song["stems"].get("instrumental")
        shut = any(
            known[authors.plain(who)]["state"] in authors.SHUT
            for who in song["heard"]["band"]
        )
        if (
            not pinned
            or shut
            or song["song"] in without_band()
            or ((song["song"] in SETTINGS["testing_bands"]) != (half == TESTING))
        ):
            continue
        gain = song.get("gain_db", 0.0)
        kept = (
            DECODED if (DECODED / f"{pinned['sha256']}_{gain:g}.npy").exists() else BANK
        )
        found.append((song["song"], read_file(DATA, pinned, gain, kept)))
    if theirs := kept_back([name for name, _ in found]):
        raise SystemExit(f"kept back for the second guard: {', '.join(theirs)}")
    return found


def places_of(half: str, listed: dict, songs: dict[str, dict]) -> dict[str, dict]:
    found = {}
    for row in listed.get("marks", ()):
        if row["half"] != half:
            continue
        gain = songs.get(row["song"], {}).get("gain_db") or 0.0
        kept = DECODED if (DECODED / f"{row['sha256']}_{gain:g}.npy").exists() else BANK
        found.setdefault(row["song"], {})[f"{row['song']} {row['stem']}"] = (
            read_file(DATA, row, gain, kept),
            row["places"],
        )
    return found


def bank_of(half: str, device: torch.device) -> Bank:
    songs, listed = (
        allowed(json.loads(SONGS.read_text(encoding="utf-8"))),
        json.loads(LISTED.read_text(encoding="utf-8")),
    )
    return Bank(
        listed, BANK, half, device, bands_of(half), places_of(half, listed, songs)
    )


class CleanRun:

    def __init__(
        self, folder: Path, plan: CleanPlan, device: torch.device, spared: int
    ) -> None:
        self.folder, self.plan, self.device = (folder, plan, device)
        torch.manual_seed(plan.seed)
        self.model = self.new_model()
        self.optimiser = optimiser(self.model, "muon", plan.rate)
        self.average = {
            name: value.detach().clone()
            for name, value in self.model.state_dict().items()
        }
        self.step, self.minutes = (0, 0.0)
        kept = next(
            (
                path
                for path in (folder / "last.pt", folder / "previous.pt")
                if path.exists()
            ),
            None,
        )
        if kept:
            state = torch.load(kept, map_location=device, weights_only=True)
            self.model.load_state_dict(state["model"])
            self.optimiser.load_state_dict(state["optimiser"])
            self.average, self.step, self.minutes = (
                state["average"],
                state["step"],
                state["minutes"],
            )
        self.model.spare_memory(spared)
        self.slots = [None] * plan.pool

    def new_model(self) -> Cleaner:
        model = Cleaner(CleanerConfig(**self.plan.shape)).to(self.device)
        if self.plan.begin:
            begun_from(
                model,
                torch.load(
                    self.plan.begin, map_location=self.device, weights_only=True
                )["weights"],
            )
        return model

    def rate_now(self) -> float:
        fall = 0.5 * (1 + math.cos(math.pi * min(1.0, self.step / self.plan.steps)))
        return (
            self.plan.rate
            * min(1.0, (self.step + 1) / self.plan.warmup)
            * (0.05 + 0.95 * fall)
        )

    @torch.no_grad()
    def fill(self, examples: StemsApart, step: int) -> dict:
        made = examples.draw(np.random.default_rng([self.plan.seed, 0, step]))
        levels = self.model.song_levels(made.stems.sum(0))
        made.stems = made.stems.half()
        self.slots[step % self.plan.pool] = (made, levels)
        return {"step": step, "asked": [made.reverb, made.noise], **made.notes}

    def starting(self, made: Apart, draw: np.random.Generator) -> int:
        window = self.model.config.window
        last = made.stems.shape[2] - window
        if made.where is None:
            return int(draw.integers(last + 1))
        marked = made.where.nonzero()[:, 0]
        return min(
            last,
            max(
                0,
                int(marked[int(draw.integers(len(marked)))])
                - int(draw.integers(window)),
            ),
        )

    def batch(self) -> tuple[torch.Tensor, ...]:
        draw, window = (
            np.random.default_rng([self.plan.seed, 1, self.step]),
            self.model.config.window,
        )
        chosen = [
            self.slots[int(at)]
            for at in draw.integers(len(self.slots), size=self.plan.batch)
        ]
        starts = [self.starting(made, draw) for made, _ in chosen]
        stems = torch.stack(
            [
                made.stems[..., start : start + window].float()
                for (made, _), start in zip(chosen, starts, strict=False)
            ]
        )
        asked = torch.tensor(
            [[made.reverb, made.noise] for made, _ in chosen], device=self.device
        )
        where = torch.stack(
            [
                (
                    made.where[start : start + window]
                    if made.where is not None
                    else stems.new_ones(window)
                )
                for (made, _), start in zip(chosen, starts, strict=False)
            ]
        )
        return (
            stems,
            torch.stack([levels for _, levels in chosen]),
            torch.tensor(starts, device=self.device, dtype=torch.float32),
            asked,
            where,
        )

    def update(self) -> tuple[torch.Tensor, torch.Tensor]:
        for group in self.optimiser.param_groups:
            group["lr"] = self.rate_now() * group.get("times", 1.0)
        stems, levels, starts, asked, where = self.batch()
        errors = backward(
            self.model(stems.sum(1), levels, starts),
            stems,
            asked[:, 0],
            asked[:, 1],
            where,
        )
        size = torch.nn.utils.clip_grad_norm_(
            [p for p in self.model.parameters() if p.grad is not None], 1.0
        )
        if torch.isfinite(size):
            self.optimiser.step()
        self.optimiser.zero_grad(set_to_none=True)
        self.step += 1
        torch._foreach_lerp_(
            list(self.average.values()),
            list(self.model.state_dict().values()),
            share_of(self.step, 1000),
        )
        return (errors, size)

    def write(self, name: str, row: dict) -> None:
        with (self.folder / name).open("a", encoding="utf-8", newline="\n") as file:
            file.write(json.dumps(row) + "\n")

    def keep(self) -> None:
        save(
            self.folder / f"weights-{self.step:07d}.pt",
            {
                "config": asdict(self.model.config),
                "weights": self.average,
                "step": self.step,
            },
        )

    def checkpoint(self) -> None:
        if (self.folder / "last.pt").exists():
            os.replace(self.folder / "last.pt", self.folder / "previous.pt")
        save(
            self.folder / "last.pt",
            {
                "model": self.model.state_dict(),
                "optimiser": self.optimiser.state_dict(),
                "average": self.average,
                "step": self.step,
                "minutes": self.minutes,
            },
        )

    def go(self, examples: StemsApart, until: float, last_step: int | None) -> None:
        plan, stop = (self.plan, self.folder / "STOP")
        stop.unlink(missing_ok=True)
        self.write(
            "starts.jsonl",
            {
                "step": self.step,
                "code": commit(),
                "python": platform.python_version(),
                "torch": torch.__version__,
                "recipe": asdict(examples.recipe),
                "rooms": examples.rooms,
                "noises": {
                    track: round(sum(row["seconds"] for row in rows), 1)
                    for track, rows in examples.laid.items()
                },
                "asked in their place": sorted(
                    track
                    for tracks in examples.bank.places.values()
                    for track in tracks
                ),
                "bands": sorted(examples.bank.bands),
            },
        )
        for earlier in range(self.step - plan.pool + 1, self.step):
            self.fill(examples, earlier if earlier >= 0 else earlier + plan.pool)
        summed, counted, sizes = (
            torch.zeros(len(ASKS), device=self.device),
            torch.zeros(len(ASKS), device=self.device),
            [],
        )
        clock = saved = time.monotonic()
        while (
            self.step < min(plan.steps, last_step or plan.steps)
            and (not stop.exists())
            and (self.minutes < until)
        ):
            self.write("examples.jsonl", self.fill(examples, self.step))
            errors, size = self.update()
            summed += errors.sum(0)
            counted += (errors > 0).sum(0)
            sizes.append(size)
            if self.step % LOG_EVERY == 0:
                now = time.monotonic()
                self.minutes += (now - clock) / 60
                row = {
                    "step": self.step,
                    "minutes": round(self.minutes, 2),
                    **{
                        name: round(value, 4)
                        for name, value in zip(
                            ASKS, (summed / counted.clamp(min=1)).tolist(), strict=False
                        )
                    },
                    "gradient": round(float(torch.stack(sizes).median()), 3),
                    "step_seconds": round((now - clock) / LOG_EVERY, 3),
                }
                if self.device.type == "cuda":
                    row["peak_gib"] = round(torch.cuda.max_memory_reserved() / 2**30, 2)
                self.write("log.jsonl", row)
                emit(row, flush=True)
                clock, sizes = (now, [])
                (summed.zero_(), counted.zero_())
            if self.step % plan.kept_every == 0:
                self.keep()
            if time.monotonic() - saved > SAVE_SECONDS:
                self.checkpoint()
                saved = time.monotonic()
        self.checkpoint()
        self.keep()


def shape_of(begin: str) -> dict:
    if not begin:
        return {}
    own, theirs = (
        CleanerConfig(),
        torch.load(begin, map_location="cpu", weights_only=True)["config"],
    )
    return {
        name: value
        for name, value in theirs.items()
        if name not in NOT_ITS_SHAPE and value != getattr(own, name, value)
    }


def plan_of(args: argparse.Namespace) -> CleanPlan:
    path = args.run / "plan.json"
    if path.exists():
        return CleanPlan(**json.loads(path.read_text(encoding="utf-8")))
    plan = CleanPlan(
        args.steps,
        args.batch,
        args.pool,
        args.rate,
        args.warmup,
        args.seed,
        args.kept_every,
        {**shape_of(args.begin), **json.loads(args.shape)},
        json.loads(args.recipe),
        args.begin,
    )
    CleanRecipe(**plan.recipe)
    args.run.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(asdict(plan), indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    return plan


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Train the network that takes one stem apart into the "
            "clean sound, its reverb and its noise. A run whose "
            "folder exists goes on by its own plan.json; a file "
            "named STOP in the folder ends it after the next step."
        )
    )
    parser.add_argument("run", type=Path, help="folder of the run, outside git")
    parser.add_argument("--steps", type=int, default=4500)
    parser.add_argument("--batch", type=int, default=8, help="windows of a step")
    parser.add_argument(
        "--pool",
        type=int,
        default=8,
        help="examples held at once; one of them is made anew every step",
    )
    parser.add_argument("--rate", type=float, default=0.0003)
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--kept-every", type=int, default=1500)
    parser.add_argument(
        "--shape",
        default="{}",
        help=(
            "fields of CleanerConfig as JSON; what is not named is "
            "taken from the weights to begin from"
        ),
    )
    parser.add_argument("--recipe", default="{}", help="fields of CleanRecipe as JSON")
    parser.add_argument(
        "--begin",
        default="",
        help=(
            "weights of a separator to begin from: its effect "
            "becomes the reverb, what is left over the voices the "
            "noise"
        ),
    )
    parser.add_argument(
        "--spared",
        type=int,
        default=4,
        help="levels of the network that are computed twice to spare memory",
    )
    parser.add_argument(
        "--memory", type=float, default=7.0, help="GiB of the graphics card at most"
    )
    parser.add_argument(
        "--until",
        type=float,
        default=math.inf,
        help="minutes of the run after which it stops",
    )
    parser.add_argument("--last-step", type=int)
    parser.add_argument(
        "--cpu", action="store_true", help="on the processor, for small shapes"
    )
    args = parser.parse_args()
    SETTINGS.check()
    plan = plan_of(args)
    device = torch.device("cpu" if args.cpu else "cuda")
    if device.type == "cuda":
        if "RTX 5070 Ti" not in torch.cuda.get_device_name():
            raise SystemExit(f"the wrong card: {torch.cuda.get_device_name()}")
        torch.cuda.set_per_process_memory_fraction(
            min(1.0, args.memory * 2**30 / torch.cuda.mem_get_info()[1])
        )
        torch.backends.cuda.cufft_plan_cache.max_size = FFT_PLANS
        torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")
    run = CleanRun(args.run, plan, device, args.spared)
    run.go(
        StemsApart(bank_of(LEARNING, device), replace(CleanRecipe(), **plan.recipe)),
        args.until,
        args.last_step,
    )


if __name__ == "__main__":
    main()
