from __future__ import annotations

import argparse
import json
import math
import platform
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import torch

from musetric_toolkit.stem_sources.clean.beside import BELOW_NORMAL_CLASS, give_way
from musetric_toolkit.stem_sources.clean.noise_laid import (
    BAND,
    LISTS,
    SOLO,
    VOICE,
    CleanSounds,
    NoiseLaid,
    NoiseRecipe,
    PureNoises,
    listed,
    measured_floor,
)
from musetric_toolkit.stem_sources.clean.room_echoes import recorded_rooms
from musetric_toolkit.stem_sources.clean.train_cleaner import (
    LOG_EVERY,
    NOT_ITS_SHAPE,
    SAVE_SECONDS,
    CleanPlan,
    CleanRun,
)
from musetric_toolkit.stem_sources.locations import STEM_PROJECT
from musetric_toolkit.stem_sources.output import emit
from musetric_toolkit.stem_training.noise_taker import (
    SUNG_STEP,
    TOO_MUCH,
    NoiseTaker,
    NoiseTakerConfig,
    backward,
    begun_from,
    sung_loud,
)
from musetric_toolkit.stem_training.song_unet import RATE
from musetric_toolkit.stem_training.train import DECODED, FFT_PLANS, commit, share_of

ROOT = STEM_PROJECT
ASKED_COMMIT_GB = 12.0
if __name__ == "__main__":
    give_way(BELOW_NORMAL_CLASS, ASKED_COMMIT_GB)
ERRORS = ("too much or too little taken", "what is left")
FIRST_LOOK = 500
AHEAD, MEASURED_AT_ONCE = (8, 3)


@dataclass(frozen=True)
class NoisePlan(CleanPlan):
    too_much: float = TOO_MUCH
    dear: float = 0.0
    by_level: bool = False


class NoiseRun(CleanRun):

    def __init__(self, *given) -> None:
        super().__init__(*given)
        self.made: dict[int, tuple[dict, tuple]] = {}
        self.measurers = ThreadPoolExecutor(MEASURED_AT_ONCE)

    def new_model(self) -> NoiseTaker:
        model = NoiseTaker(NoiseTakerConfig(**self.plan.shape)).to(self.device)
        if self.plan.begin:
            begun_from(
                model,
                torch.load(
                    self.plan.begin, map_location=self.device, weights_only=True
                )["weights"],
            )
        return model

    @torch.no_grad()
    def new(self, examples: NoiseLaid, step: int) -> tuple[dict, tuple]:
        made = examples.draw(np.random.default_rng([self.plan.seed, 0, step]))
        parts, floor = (
            self.model.heard(torch.stack((made.clean, made.noise))),
            made.floor,
        )
        if floor is None:
            floor = self.measurers.submit(
                measured_floor,
                (made.clean + made.noise).T.cpu().numpy(),
                made.notes["kind"] not in (BAND, SOLO),
            )
        sung = (
            sung_loud(parts[0])
            if self.plan.dear and made.notes["kind"] == VOICE
            else torch.zeros(parts.shape[-1] // SUNG_STEP + 1, device=self.device)
        )
        return (
            {"step": step, **made.notes},
            (
                parts.half(),
                floor,
                made.known,
                self.model.song_levels(parts.sum(0)),
                sung,
            ),
        )

    def fill(self, examples: NoiseLaid, step: int) -> dict:
        for later in range(step, step + 1 + (AHEAD if examples.recipe.measured else 0)):
            if later not in self.made:
                self.made[later] = self.new(examples, later)
        notes, (parts, floor, known, levels, sung) = self.made.pop(step)
        if isinstance(floor, Future):
            floor, found = (
                torch.from_numpy(values).to(self.device) for values in floor.result()
            )
            known = found * known
            notes["floor"] = round(float(known.mean()), 2)
        self.slots[step % self.plan.pool] = (parts, floor, known, levels, sung)
        return notes

    def batch(self) -> tuple[torch.Tensor, ...]:
        draw, window = (
            np.random.default_rng([self.plan.seed, 1, self.step]),
            self.model.config.window,
        )
        chosen = [
            self.slots[int(at)]
            for at in draw.integers(len(self.slots), size=self.plan.batch)
        ]
        starts = [
            int(draw.integers(parts.shape[-1] - window + 1)) for parts, *_ in chosen
        ]
        seconds = [
            min(len(floor) - 1, round((start + window / 2) / RATE))
            for (_, floor, *_), start in zip(chosen, starts, strict=False)
        ]
        parts = torch.stack(
            [
                parts[..., start : start + window].float()
                for (parts, *_), start in zip(chosen, starts, strict=False)
            ]
        )
        floor = torch.stack(
            [floor[at] for (_, floor, *_), at in zip(chosen, seconds, strict=False)]
        )
        known = torch.stack(
            [known[at] for (_, _, known, *_), at in zip(chosen, seconds, strict=False)]
        )
        frames = torch.arange(window // SUNG_STEP + 1, device=self.device)
        sung = torch.stack(
            [
                sung[(frames + round(start / SUNG_STEP)).clamp(max=len(sung) - 1)]
                for (*_, sung), start in zip(chosen, starts, strict=False)
            ]
        )
        return (
            parts,
            floor,
            known,
            torch.stack([levels for *_, levels, _ in chosen]),
            torch.tensor(starts, device=self.device, dtype=torch.float32),
            sung,
        )

    def update(self) -> tuple[torch.Tensor, torch.Tensor]:
        for group in self.optimiser.param_groups:
            group["lr"] = self.rate_now() * group.get("times", 1.0)
        parts, floor, known, levels, starts, sung = self.batch()
        windows, noise = (parts.sum(1), parts[:, 1])
        errors = backward(
            self.model(windows, levels, starts, floor, known),
            windows,
            noise,
            self.plan.too_much,
            sung,
            self.plan.dear,
            self.plan.by_level,
        )
        size = torch.nn.utils.clip_grad_norm_(
            [value for value in self.model.parameters() if value.grad is not None], 1.0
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

    def go(self, examples: NoiseLaid, until: float, last_step: int | None) -> None:
        plan, stop = (self.plan, self.folder / "STOP")
        stop.unlink(missing_ok=True)
        clean = {
            kind: {song: [row["track"] for row in rows] for song, rows in songs.items()}
            for kind, songs in examples.clean.by_kind.items()
        }
        self.write(
            "starts.jsonl",
            {
                "step": self.step,
                "code": commit(),
                "python": platform.python_version(),
                "torch": torch.__version__,
                "recipe": asdict(examples.recipe),
                "noises": {
                    name: round(examples.noises.seconds[name], 1)
                    for name in examples.noises.tracks
                },
                "clean": clean,
                "whole songs": examples.clean.whole,
            },
        )
        for earlier in range(self.step - plan.pool + 1, self.step):
            self.fill(examples, earlier if earlier >= 0 else earlier + plan.pool)
        summed, sizes, clock = (
            torch.zeros(len(ERRORS), device=self.device),
            [],
            time.monotonic(),
        )
        saved = clock
        while (
            self.step < min(plan.steps, last_step or plan.steps)
            and (not stop.exists())
            and (self.minutes < until)
        ):
            self.write("examples.jsonl", self.fill(examples, self.step))
            errors, size = self.update()
            summed += errors.mean(0)
            sizes.append(size)
            if self.step % LOG_EVERY == 0:
                now = time.monotonic()
                self.minutes += (now - clock) / 60
                row = {
                    "step": self.step,
                    "minutes": round(self.minutes, 2),
                    **{
                        name: round(value / LOG_EVERY, 4)
                        for name, value in zip(ERRORS, summed.tolist(), strict=False)
                    },
                    "gradient": round(float(torch.stack(sizes).median()), 3),
                    "step_seconds": round((now - clock) / LOG_EVERY, 3),
                }
                if self.device.type == "cuda":
                    row["peak_gib"] = round(torch.cuda.max_memory_reserved() / 2**30, 2)
                self.write("log.jsonl", row)
                emit(row, flush=True)
                clock, sizes = (now, [])
                summed.zero_()
            if self.step % plan.kept_every == 0 or self.step == FIRST_LOOK:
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
        NoiseTakerConfig(),
        torch.load(begin, map_location="cpu", weights_only=True)["config"],
    )
    return {
        name: value
        for name, value in theirs.items()
        if name not in NOT_ITS_SHAPE and value != getattr(own, name, value)
    }


def plan_of(args: argparse.Namespace) -> NoisePlan:
    path = args.run / "plan.json"
    if path.exists():
        return NoisePlan(**json.loads(path.read_text(encoding="utf-8")))
    plan = NoisePlan(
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
        args.too_much,
        args.dear,
        args.by_level,
    )
    NoiseRecipe(**plan.recipe)
    args.run.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(asdict(plan), indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    return plan


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Train the network that takes the recording's noise, "
            "and nothing else, out of any clean sound: a voice, an "
            "instrument, a band or a whole song. Real noise that "
            "was looked at is laid under sounds that are known to "
            "be clean. A run whose folder exists goes on by its own "
            "plan.json; a file named STOP in the folder ends it "
            "after the next step."
        )
    )
    parser.add_argument("run", type=Path, help="folder of the run, outside git")
    parser.add_argument("--steps", type=int, default=7000)
    parser.add_argument("--batch", type=int, default=8, help="windows of a step")
    parser.add_argument(
        "--pool",
        type=int,
        default=10,
        help="examples held at once; one of them is made anew every step",
    )
    parser.add_argument("--rate", type=float, default=0.0003)
    parser.add_argument("--warmup", type=int, default=150)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--kept-every", type=int, default=1000)
    parser.add_argument(
        "--shape",
        default="{}",
        help=(
            "fields of NoiseTakerConfig as JSON; what is not named "
            "is taken from the weights to begin from"
        ),
    )
    parser.add_argument("--recipe", default="{}", help="fields of NoiseRecipe as JSON")
    parser.add_argument(
        "--begin",
        default="",
        help=(
            "weights to begin from; those of a cleaner begin with "
            "an empty output, those of a network for the noise go "
            "on whole"
        ),
    )
    parser.add_argument(
        "--dear",
        type=float,
        default=0.0,
        help=(
            "what noise left between the partials of loud singing "
            "costs on top; a bit of voice lost there costs a "
            "quarter"
        ),
    )
    parser.add_argument(
        "--by-level",
        action="store_true",
        help=(
            "where the sound covers the noise, ask only how loud "
            "the taken noise is over a tenth of a second, and let "
            "what stands out of it cost --too-much; which cell "
            "holds the noise is asked where the noise is the louder "
            "one"
        ),
    )
    parser.add_argument(
        "--too-much",
        type=float,
        default=TOO_MUCH,
        help=(
            "what noise taken in excess costs beside the plain "
            "error; at 0 it costs as much as noise that is left"
        ),
    )
    parser.add_argument("--noises", type=Path, default=LISTS / "pure-and-hum.json")
    parser.add_argument("--clean", type=Path, default=LISTS / "heard-clean.json")
    parser.add_argument(
        "--spared",
        type=int,
        default=4,
        help="levels of the network that are computed twice to spare memory",
    )
    parser.add_argument(
        "--memory", type=float, default=7.5, help="GiB of the graphics card at most"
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
    plan, device = (plan_of(args), torch.device("cpu" if args.cpu else "cuda"))
    if device.type == "cuda":
        if "RTX 5070 Ti" not in torch.cuda.get_device_name():
            raise SystemExit(f"the wrong card: {torch.cuda.get_device_name()}")
        torch.cuda.set_per_process_memory_fraction(
            min(1.0, args.memory * 2**30 / torch.cuda.mem_get_info()[1])
        )
        torch.backends.cuda.cufft_plan_cache.max_size = FFT_PLANS
        torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")
    examples = NoiseLaid(
        CleanSounds(listed(args.clean, "learning"), DECODED),
        PureNoises(listed(args.noises, "learning"), DECODED),
        replace(NoiseRecipe(), **plan.recipe),
        device,
        recorded_rooms("learning") if plan.recipe.get("roomed") else None,
    )
    NoiseRun(args.run, plan, device, args.spared).go(
        examples, args.until, args.last_step
    )


if __name__ == "__main__":
    main()
