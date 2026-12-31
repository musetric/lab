from __future__ import annotations

import argparse
import json
import shutil
import statistics
import tempfile
import time
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

import torch

from musetric_toolkit.stem_training import train
from musetric_toolkit.stem_training.manifest import say
from musetric_toolkit.stem_training.song_unet import HALVINGS, STEMS
from musetric_toolkit.stem_training.stem_loss import demand_parts

if TYPE_CHECKING:
    from musetric_toolkit.stem_training.examples import Examples

WARM = 20
ON_THE_CARD = {"kernel", "gpu_memcpy", "gpu_memset"}
KINDS = (
    ("convolutions", ("conv",)),
    ("attention", ("scaled_dot_product",)),
    ("Fourier transforms", ("fft",)),
    ("matrix products", ("mm", "linear", "matmul")),
    (
        "copies and new shapes",
        (
            "copy",
            "cat",
            "stack",
            "memcpy",
            "memset",
            "zero",
            "fill",
            "roll",
            "flip",
            "pad",
            "index",
        ),
    ),
)


class Clock:

    def __init__(self) -> None:
        self.spent = defaultdict(list)

    def of(self, name: str, call):

        def timed(*args, **kwargs):
            torch.cuda.synchronize()
            begun = time.perf_counter()
            result = call(*args, **kwargs)
            torch.cuda.synchronize()
            self.spent[name].append(time.perf_counter() - begun)
            return result

        return timed


def one_step(run: train.Run, pool: train.Pool, parts: list[list[int]]) -> None:
    pool.fill(run.step)
    run.update(*pool.batch(run.step), parts)


def timed(call, steps: int, times: int = 4) -> tuple[list[float], list[float]]:
    whole, handed = ([], [])
    for _ in range(times):
        torch.cuda.synchronize()
        begun = time.perf_counter()
        for _ in range(steps // times):
            call()
        handed.append(1000 * (time.perf_counter() - begun) / (steps // times))
        torch.cuda.synchronize()
        whole.append(1000 * (time.perf_counter() - begun) / (steps // times))
    return (whole, handed)


def as_trained(run: train.Run, examples: Examples, steps: int) -> list[float]:
    log = run.folder / "log.jsonl"
    run.go(examples, float("inf"), run.step + steps + train.LOG_EVERY)
    return [
        1000 * json.loads(line)["step_seconds"]
        for line in log.read_text(encoding="utf-8").splitlines()
    ][1:]


def by_parts(run, pool, parts, steps: int) -> dict[str, float]:
    clock, kept = (Clock(), {})
    places = [
        (pool, "fill", "examples: a song made"),
        (pool, "batch", "examples: windows cut"),
        (run.model, "true_stems", "true stems"),
        (run.model, "stems_and_sounding", "forward"),
        (run.model, "network", "of it, the network without the transforms"),
        (train, "sounding_error", "loss beside"),
        (train, "whose_error", "loss beside"),
        (train, "together_error", "loss beside"),
        (train, "backward", "loss and backward"),
        (torch.autograd, "backward", "of it, backward of the network"),
        (torch.nn.utils, "clip_grad_norm_", "clipping"),
        (run.optimiser, "step", "optimiser"),
        (torch, "_foreach_lerp_", "mean of the weights"),
    ]
    for where, name, title in places:
        kept[where, name] = getattr(where, name)
        setattr(where, name, clock.of(title, kept[where, name]))
    try:
        for _ in range(steps):
            one_step(run, pool, parts)
    finally:
        for (where, name), call in kept.items():
            setattr(where, name, call)
    return {title: 1000 * sum(spent) / steps for title, spent in clock.spent.items()}


def by_modules(run, batch: tuple, parts, steps: int) -> dict[str, tuple[float, float]]:
    model, begun, ahead, back = (run.model, {}, defaultdict(float), defaultdict(float))
    named = {
        "song pass": [model.song],
        "attention over time, song and bands": [*model.grid],
        "head": [model.head],
        "between the levels": [model.enter, *model.downs, *model.ups, *model.joins],
    }
    named.update(
        {
            f"level {level + 1}, blocks": [model.encoders[level], model.decoders[level]]
            for level in range(HALVINGS)
        }
    )

    def now() -> float:
        torch.cuda.synchronize()
        return time.perf_counter()

    def start(module, *_):
        begun[module] = now()

    def end(title: str, spent: dict):

        def add(module, *_):
            spent[title] += now() - begun[module]

        return add

    hooks = []
    for title, modules in named.items():
        for module in modules:
            hooks += [
                module.register_forward_pre_hook(start),
                module.register_forward_hook(end(title, ahead)),
            ]
            if module is not model.song:
                hooks += [
                    module.register_full_backward_pre_hook(start),
                    module.register_full_backward_hook(end(title, back)),
                ]
    try:
        for _ in range(steps):
            run.update(*batch, parts)
    finally:
        for hook in hooks:
            hook.remove()
    return {
        title: (1000 * ahead[title] / steps, 1000 * back[title] / steps)
        for title in named
    }


def kind_of_work(name: str) -> str:
    return next(
        (kind for kind, words in KINDS if any(word in name.lower() for word in words)),
        "sums, products and the rest, value by value",
    )


def covered(spans: list[tuple[float, float]]) -> float:
    total, reached = (0.0, float("-inf"))
    for begun, ended in sorted(spans):
        total += max(0.0, ended - max(begun, reached))
        reached = max(reached, ended)
    return total


def by_kernels(
    call, folder: Path, steps: int
) -> tuple[float, float, dict[str, float], list[tuple[str, float, float]]]:
    trace = folder / "trace.json"
    order = torch.profiler.schedule(wait=1, warmup=2, active=steps, repeat=1)
    kinds = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    with torch.profiler.profile(
        activities=kinds,
        schedule=order,
        on_trace_ready=lambda seen: seen.export_chrome_trace(str(trace)),
    ) as seen:
        for _ in range(3 + steps):
            call()
            seen.step()
    events = json.loads(trace.read_text(encoding="utf-8"))["traceEvents"]
    asked = {
        event["args"]["External id"]: event["name"]
        for event in events
        if event.get("cat") == "cpu_op" and "External id" in event.get("args", {})
    }
    work = [event for event in events if event.get("cat") in ON_THE_CARD]
    spans = [(event["ts"], event["ts"] + event["dur"]) for event in work]
    whole = max((ended for _, ended in spans)) - min((begun for begun, _ in spans))
    spent, count = (defaultdict(float), defaultdict(int))
    for event in work:
        name = asked.get(event["args"].get("External id"), event["name"])
        spent[name] += event["dur"] / 1000 / steps
        count[name] += 1
    groups = defaultdict(float)
    for name, took in spent.items():
        groups[kind_of_work(name)] += took
    return (
        whole / 1000 / steps,
        covered(spans) / whole,
        dict(sorted(groups.items(), key=lambda one: -one[1])),
        [
            (name, took, count[name] / steps)
            for name, took in sorted(spent.items(), key=lambda one: -one[1])
        ],
    )


def shown(times: list[float]) -> str:
    return f"{statistics.median(times):6.1f} ms ({', '.join(f'{time:.0f}' for time in times)})"  # noqa: E501


def main(argv: list[str] | None = None) -> None:  # noqa: PLR0915
    parser = argparse.ArgumentParser(
        description=(
            "Where does the time of a training step go? Trains "
            "some steps by train.py's own loop, then on one and "
            "the same batch that lies on the card, then only "
            "makes the examples; tells the time of a step of "
            "each, of its parts with the card waited for around "
            "each, and of the work on the card. Keeps nothing."
        )
    )
    parser.add_argument(
        "plan", type=Path, help="plan.json of a run, whose shape and recipe are taken"
    )
    parser.add_argument(
        "--list", type=Path, help="the list of songs, in place of the plan's"
    )
    parser.add_argument(
        "--shape",
        default="{}",
        help="fields of the shape as JSON, in place of the plan's",
    )
    parser.add_argument("--width", type=int, help="the width, in place of the plan's")
    parser.add_argument(
        "--spared",
        type=int,
        default=train.HALVINGS + 1,
        help=(
            "levels of the unet that are computed twice to spare "
            "memory, from the finest down"
        ),
    )
    parser.add_argument(
        "--at-once",
        type=int,
        help=(
            "windows of a step that go through the network "
            "together, all of them if left out"
        ),
    )
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument(
        "--parts",
        action="store_true",
        help="also the parts of a step, of the network and of the work on the card",
    )
    parser.add_argument(
        "--kernels",
        type=int,
        default=0,
        help="with --parts, so many of the longest operations on the card by name",
    )
    parser.add_argument(
        "--memory", type=float, default=11.0, help="GiB of the graphics card at most"
    )
    args = parser.parse_args(argv)
    plan = train.plan_from(json.loads(args.plan.read_text(encoding="utf-8")))
    plan = replace(
        plan,
        shape={**plan.shape, **json.loads(args.shape)},
        width=args.width or plan.width,
        listed=str(args.list or plan.listed),
        steps=100000,
        kept_every=10**9,
        kept_at=[],
    )
    device = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(
        min(1.0, args.memory * 2**30 / torch.cuda.mem_get_info()[1])
    )
    torch.backends.cuda.cufft_plan_cache.max_size = train.FFT_PLANS
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")
    folder = Path(tempfile.mkdtemp())
    try:
        run = train.Run(folder, plan, device, args.spared, args.at_once)
        examples, _ = train.examples_of(plan, device)
        rows = as_trained(run, examples, args.steps)
        say(
            f"width {plan.width} {plan.shape}, {args.spared} levels computed twice, {run.at_once} windows at once, {sum(p.numel() for p in run.model.parameters()) / 1000000.0:.1f} million; {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GiB used at most, {torch.cuda.max_memory_reserved() / 2 ** 30:.2f} held",  # noqa: E501
            flush=True,
        )
        say(f"  as trained             {shown(rows)}")
        pool, parts = (train.Pool(examples, run.model, plan), demand_parts(STEMS))
        pool.resume(run.step)
        pool.fill(run.step)
        batch = pool.batch(run.step)
        before = batch[0].clone()
        timed(lambda: run.update(*batch, parts), WARM, 1)
        whole, handed = timed(lambda: run.update(*batch, parts), args.steps)
        say(
            f"  one batch on the card  {shown(whole)}, handed over by "
            f"the processor in {statistics.median(handed):.0f}"
        )
        if not torch.equal(before, batch[0]):
            raise SystemExit("the batch was changed by the steps")

        def example() -> None:
            pool.fill(run.step)
            pool.batch(run.step)
            run.step += 1

        whole, handed = timed(example, args.steps)
        say(
            f"  only the examples      {shown(whole)}, handed over by "
            f"the processor in {statistics.median(handed):.0f}",
            flush=True,
        )
        if args.parts:
            say("  parts, the card waited for around each:")
            for title, spent in by_parts(run, pool, parts, args.steps // 2).items():
                say(f"    {title:<44}{spent:7.1f} ms")
            say(
                "  parts of the network, forward and backward, the "
                "second computing within backward:"
            )
            for title, (ahead, back) in by_modules(
                run, batch, parts, args.steps // 4
            ).items():
                say(f"    {title:<44}{ahead:7.1f}{back:8.1f} ms")
            for title, call in (
                ("as trained", lambda: one_step(run, pool, parts)),
                ("one batch on the card", lambda: run.update(*batch, parts)),
            ):
                step, busy, groups, names = by_kernels(call, folder, 6)
                say(
                    f"  {title}, under the profiler: {step:.0f} ms a step, the card computes {100 * busy:.1f}% of it"  # noqa: E501
                )
                for name, spent in groups.items():
                    say(f"    {name:<44}{spent:7.1f} ms")
                for name, spent, count in names[: args.kernels]:
                    say(f"      {name[:58]:<60}{spent:7.1f} ms {count:6.0f} times")
    finally:
        shutil.rmtree(folder, ignore_errors=True)


if __name__ == "__main__":
    main()
