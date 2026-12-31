from __future__ import annotations

import argparse
import json
import math
import os
import platform
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import torch

from musetric_toolkit.stem_sources.clean.room_echoes import recorded_rooms
from musetric_toolkit.stem_sources.clean.train_cleaner import (
    LOG_EVERY,
    SAVE_SECONDS,
    CleanPlan,
    CleanRun,
)
from musetric_toolkit.stem_sources.fetch import authors
from musetric_toolkit.stem_training.asked import fault_of as fault_of_asked
from musetric_toolkit.stem_training.lesson_room import beside_others
from musetric_toolkit.stem_training.licensed import (
    REGISTER,
    by_licence_alone,
    people_of,
)
from musetric_toolkit.stem_training.manifest import AUTHORS_FILE, say
from musetric_toolkit.stem_training.noise_lesson import (
    ALONE_STEP,
    LEARNING,
    TESTING,
    LessonRecipe,
    NoiseLesson,
    Recordings,
    SteadyNoises,
    by_people,
    listed,
    longest_s,
)
from musetric_toolkit.stem_training.own_noise import CELL
from musetric_toolkit.stem_training.song_unet import RATE
from musetric_toolkit.stem_training.train import (
    FFT_PLANS,
    commit,
    refuse_kept_back,
    share_of,
)
from musetric_toolkit.stem_training.two_loudnesses import (
    Truth,
    TwoLoudnesses,
    TwoLoudnessesConfig,
    learn_loudnesses,
    quietest,
)
from musetric_toolkit.stem_training.verify import studied

if __name__ == "__main__":
    beside_others()
ERRORS = ("loudness of the noise", "loudness of the sound")
FIRST_LOOK = 500


@dataclass(frozen=True)
class LoudnessPlan(CleanPlan):
    noises: str = ""
    clean: str = ""


class LoudnessRun(CleanRun):

    def new_model(self) -> TwoLoudnesses:
        return TwoLoudnesses(TwoLoudnessesConfig(**self.plan.shape)).to(self.device)

    @torch.no_grad()
    def fill(self, examples: NoiseLesson, step: int) -> dict:
        made = examples.draw(np.random.default_rng([self.plan.seed, 0, step]), step)
        mixed = made.clean + made.noise
        quiet = quietest(self.model.power_of(mixed))
        self.slots[step % self.plan.pool] = (
            torch.stack((made.clean, made.noise)),
            self.model.song_levels(mixed),
            quiet,
            made.counted,
            made.limit,
            made.top_hz,
            made.alone,
        )
        return {"step": step, **made.notes}

    def batch(self) -> tuple:
        draw, window = (
            np.random.default_rng([self.plan.seed, 1, self.step]),
            self.model.config.window,
        )
        chosen = [
            self.slots[int(at)]
            for at in draw.choice(
                len(self.slots),
                self.plan.batch,
                replace=len(self.slots) < self.plan.batch,
            )
        ]
        starts = [
            int(draw.integers(parts.shape[-1] - window + 1)) for parts, *_ in chosen
        ]
        parts = torch.stack(
            [
                parts[..., start : start + window]
                for (parts, *_), start in zip(chosen, starts, strict=False)
            ]
        )
        levels, quiet = (torch.stack([slot[at] for slot in chosen]) for at in (1, 2))
        frames = (
            torch.arange(self.model.config.frames, device=self.device)
            * self.model.config.hop
        )
        counted, limit = (
            torch.stack(
                [
                    slot[at][
                        :, ((begin + frames) // CELL).clamp(max=slot[at].shape[1] - 1)
                    ]
                    for slot, begin in zip(chosen, starts, strict=False)
                ]
            )
            for at in (3, 4)
        )
        for index, (slot, begin) in enumerate(zip(chosen, starts, strict=False)):
            if (
                slot[6] is not None
                and longest_s(
                    slot[6][begin // ALONE_STEP : (begin + window) // ALONE_STEP]
                )
                < self.plan.recipe["gated_alone_s"]
            ):
                counted[index], limit[index] = (0.0, torch.inf)
        start, top_hz = (
            torch.tensor(values, device=self.device, dtype=torch.float32)
            for values in (starts, [slot[5] for slot in chosen])
        )
        return (
            parts.sum(1),
            levels,
            start,
            quiet,
            Truth(parts[:, 1], counted, limit, top_hz),
        )

    def update(self) -> tuple[torch.Tensor, torch.Tensor]:
        for group in self.optimiser.param_groups:
            group["lr"] = self.rate_now() * group.get("times", 1.0)
        errors = learn_loudnesses(self.model, *self.batch())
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

    def go(self, examples: NoiseLesson, until: float, last_step: int | None) -> None:
        plan, stop = (self.plan, self.folder / "STOP")
        stop.unlink(missing_ok=True)
        if self.device.type == "cuda" and (
            fault := fault_of_asked(self.folder, asdict(plan))
        ):
            raise SystemExit(f"this lesson does not start: {fault}")
        if examples.recipe.dealt:
            examples.deal(
                plan.steps, plan.batch * self.model.config.window / RATE, plan.seed
            )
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
                    name: round(share, 4)
                    for name, share in examples.noises.share.items()
                },
                "rooms": len(examples.rooms),
                "clean": clean,
                "heard most": examples.heard[:20],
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
                    "not finite": int((~torch.isfinite(torch.stack(sizes))).sum()),
                    "step_seconds": round((now - clock) / LOG_EVERY, 3),
                }
                if self.device.type == "cuda":
                    row["peak_gib"] = round(torch.cuda.max_memory_reserved() / 2**30, 2)
                self.write("log.jsonl", row)
                say(row, flush=True)
                clock, sizes = (now, [])
                summed.zero_()
            if self.step % plan.kept_every == 0 or self.step == FIRST_LOOK:
                self.keep()
            if time.monotonic() - saved > SAVE_SECONDS:
                self.checkpoint()
                saved = time.monotonic()
        self.checkpoint()
        self.keep()


def plan_of(args: argparse.Namespace) -> LoudnessPlan:
    path = args.run / "plan.json"
    if path.exists():
        return LoudnessPlan(**json.loads(path.read_text(encoding="utf-8")))
    if not args.noises or not args.clean:
        raise SystemExit("a new run needs its two lists, --noises and --clean")
    plan = LoudnessPlan(
        args.steps,
        args.batch,
        args.pool,
        args.rate,
        args.warmup,
        args.seed,
        args.kept_every,
        json.loads(args.shape),
        json.loads(args.recipe),
        "",
        str(args.noises),
        str(args.clean),
    )
    (LessonRecipe(**plan.recipe), TwoLoudnessesConfig(**plan.shape))
    args.run.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(asdict(plan), indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    return plan


def learning_rows(clean: list[dict], noises: list[dict]) -> list[dict]:
    recordings = by_people(clean, LEARNING, noises)
    selected = [*recordings, *by_people(noises, LEARNING)]
    refuse_kept_back(selected)
    entries = studied(authors.load(AUTHORS_FILE))

    def authors_in(rows: list[dict]) -> set[str]:
        return {
            entries.get(key, {}).get("author", key)
            for row in rows
            for key in people_of(row)
        }

    testing = [row for row in (*clean, *noises) if row["half"] == TESTING]
    if both := authors_in(selected) & authors_in(testing):
        raise SystemExit(f"contributor on both sides: {', '.join(sorted(both))}")
    if alone := by_licence_alone(selected, entries):
        say(
            f"{len(alone)} people have no entry in {AUTHORS_FILE.name} and stand by "
            f"the licence of their recordings alone, as {REGISTER.name} has it"
        )
    return recordings


def examples_of(plan: LoudnessPlan, device: torch.device) -> NoiseLesson:
    recipe = replace(LessonRecipe(), **plan.recipe)
    clean, noises = (listed(Path(plan.clean)), listed(Path(plan.noises)))
    return NoiseLesson(
        Recordings(learning_rows(clean, noises), device.type == "cpu"),
        SteadyNoises(noises),
        recipe,
        device,
        recorded_rooms(LEARNING) if recipe.roomed else None,
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Train a network that tells, for each cell of a "
            "recording, how loud its noise is and how loud its "
            "sound. Real steady noise is laid over clean "
            "recordings; an octave in which it does not stand 10 "
            "dB over the recording's own noise is not counted. A "
            "run whose folder exists goes on by its own "
            "plan.json; a file named STOP in the folder ends it "
            "after the step it is at."
        )
    )
    parser.add_argument("run", type=Path, help="folder of the run, outside git")
    parser.add_argument("--noises", type=Path, help="the list of steady noises")
    parser.add_argument(
        "--clean",
        type=Path,
        help="the list of clean recordings with their own noise by octaves",
    )
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--last-step", type=int)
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
        "--shape", default="{}", help="fields of TwoLoudnessesConfig as JSON"
    )
    parser.add_argument("--recipe", default="{}", help="fields of LessonRecipe as JSON")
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
    parser.add_argument(
        "--cpu", action="store_true", help="on the processor, for small shapes"
    )
    args = parser.parse_args(argv)
    if args.cpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    plan, device = (plan_of(args), torch.device("cpu" if args.cpu else "cuda"))
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise SystemExit("CUDA unavailable, pass --cpu")
        torch.cuda.set_per_process_memory_fraction(
            min(1.0, args.memory * 2**30 / torch.cuda.mem_get_info()[1])
        )
        torch.backends.cuda.cufft_plan_cache.max_size = FFT_PLANS
        torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")
    LoudnessRun(args.run, plan, device, args.spared).go(
        examples_of(plan, device), args.until, args.last_step
    )


if __name__ == "__main__":
    main()
