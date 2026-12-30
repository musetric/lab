from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

from musetric_toolkit.stem_training.manifest import say

TOLD = "asked.json"
ALL, SOFT = ("asked", "asked of soft noises")
LEAST_ASKED = {(ALL, "voice"): 0.22, (ALL, "mix"): 0.2, (SOFT, "voice"): 0.09}
LOUDNESSES_DB, SOFT_DB = ((-60, -50, -40, -30, -20), -40)


def sha_of(path: str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def lesson_of(plan: dict) -> dict:
    return {
        "clean": sha_of(plan["clean"]),
        "noises": sha_of(plan["noises"]),
        "recipe": plan["recipe"],
        "steps": plan["steps"],
        "seed": plan["seed"],
    }


def middle(shares: list[float]) -> float | None:
    return round(sum(shares) / len(shares), 3) if shares else None


def counted(rows: list[dict]) -> dict:
    asked = [row for row in rows if row["noise"] and row.get("asked") is not None]

    def loudest(row):
        return max((level for _, level in row["noise"]))

    def of(kinds):
        return [row for row in asked if row["kind"] in kinds]

    def by_loudness(some):
        return {
            f"{low} to {high} dB": [middle([row["asked"] for row in part]), len(part)]
            for low, high in itertools.pairwise(LOUDNESSES_DB)
            if (part := [row for row in some if low <= loudest(row) < high])
        }

    return {
        "examples": len(rows),
        ALL: {
            kind: [middle([row["asked"] for row in of((kind,))]), len(of((kind,)))]
            for kind in sorted({row["kind"] for row in asked})
        },
        "by the loudness of the noise": {
            kind: by_loudness(of((kind,)))
            for kind in sorted({row["kind"] for row in asked})
        },
        "by what plays": {
            name: [middle([row["asked"] for row in some]), len(some)]
            for name in sorted(
                {name for row in asked if row["kind"] != "voice" for name in row["of"]}
            )
            if (some := [row for row in asked if name in row["of"]])
        },
        SOFT: {
            kind: round(
                sum(row["asked"] for row in of((kind,)) if loudest(row) < SOFT_DB)
                / len(of((kind,))),
                3,
            )
            for kind in sorted({row["kind"] for row in asked})
        },
    }


def share_at(told: dict, kind: str, level_db: float) -> float | None:
    low = max(edge for edge in LOUDNESSES_DB if edge <= level_db)
    return (
        told["by the loudness of the noise"]
        .get(kind, {})
        .get(f"{low} to {low + 10} dB")
        or [None]
    )[0]


def fault_of(folder: Path, plan: dict) -> str:
    path = folder / TOLD
    if not path.exists():
        return (
            f"nobody has counted how much of the time noise is asked "
            f"for while somebody sings; asked.py {folder} does"
        )
    told = json.loads(path.read_text(encoding="utf-8"))
    if told["lesson"] != lesson_of(plan):
        return f"{path} was counted for another lesson"

    def share_of(what, kind):
        return (
            (told[ALL].get(kind) or [None])[0] if what == ALL else told[SOFT].get(kind)
        )

    shares = {
        (what, kind): share_of(what, kind)
        for what, kind in LEAST_ASKED
        if plan["recipe"].get("under", {kind: 1}).get(kind)
    }
    short = [
        f"{kind}, {what}: {share}, at least {LEAST_ASKED[what, kind]}"
        for (what, kind), share in shares.items()
        if share is None or share < LEAST_ASKED[what, kind]
    ]
    return (
        f"noise is asked for in too little of the time and octaves while "
        f"somebody sings: {'; '.join(short)}"
        if short
        else ""
    )


def drawn(folder: str, steps: list[int]) -> list[dict]:
    import numpy as np  # noqa: PLC0415
    import torch  # noqa: PLC0415

    from musetric_toolkit.stem_training.train_loudness import (  # noqa: PLC0415
        LoudnessPlan,
        examples_of,
    )

    torch.set_num_threads(2)
    plan = LoudnessPlan(
        **json.loads((Path(folder) / "plan.json").read_text(encoding="utf-8"))
    )
    lesson = examples_of(plan, torch.device("cpu"))
    if lesson.recipe.dealt:
        from musetric_toolkit.stem_training.song_unet import RATE  # noqa: PLC0415
        from musetric_toolkit.stem_training.two_loudnesses import (  # noqa: PLC0415
            TwoLoudnessesConfig,
        )

        lesson.deal(
            plan.steps,
            plan.batch * TwoLoudnessesConfig(**plan.shape).window / RATE,
            plan.seed,
        )
    return [
        {
            "step": step,
            **lesson.draw(np.random.default_rng([plan.seed, 0, step]), step).notes,
        }
        for step in steps
    ]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Draw examples of a lesson as the trainer draws them "
            "and count in how much of the time and of the octaves "
            "from 250 Hz to 8 kHz noise is asked for while "
            "somebody sings. The trainer refuses a lesson that "
            "was not counted or falls short, a voice alone and a "
            "voice with instruments each by itself."
        )
    )
    parser.add_argument("run", type=Path, help="folder of the run with its plan.json")
    parser.add_argument(
        "--examples",
        type=int,
        help=(
            "so many of them, evenly spread over the steps; "
            "without it every example is drawn, and the count is "
            "no sample"
        ),
    )
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args(argv)
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    plan = json.loads((args.run / "plan.json").read_text(encoding="utf-8"))
    examples = min(args.examples or plan["steps"], plan["steps"])
    steps = [at * plan["steps"] // examples for at in range(examples)]
    with ProcessPoolExecutor(args.workers, get_context("spawn")) as workers:
        rows = [
            row
            for some in workers.map(
                drawn,
                [str(args.run)] * args.workers,
                [steps[at :: args.workers] for at in range(args.workers)],
            )
            for row in some
        ]
    told = {"lesson": lesson_of(plan), **counted(rows)}
    (args.run / TOLD).write_text(
        json.dumps(told, indent=1) + "\n", encoding="utf-8", newline="\n"
    )
    say(json.dumps(told, indent=1))
    say(fault_of(args.run, plan) or "this lesson may start")


if __name__ == "__main__":
    main()
