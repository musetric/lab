from __future__ import annotations

import argparse
import json
from dataclasses import fields, replace
from pathlib import Path
from statistics import mean, median

from musetric_toolkit.stem_training import played, second_guard
from musetric_toolkit.stem_training.manifest import say
from musetric_toolkit.stem_training.markers import OUT
from musetric_toolkit.stem_training.solo_probe import kept_at, rows_of
from musetric_toolkit.stem_training.train import NEVER, Plan, options, planned, rate_at

STEPS, WARMUP, SEEDS = 3000, 100, (11, 12)
LEAST_GAIN_DB = 0.2
TO_STOP = 3
MOST_RISE = {"URMP": 4.5, "the 25": 4.0}
NOT_OF_A_FALL = {
    "kept_at": [],
    "means": [],
    "begin_seed": 0,
    "strange_from": 0,
    "heavy_from": 0,
    "held_authors": NEVER,
}
NEVER_FALLS = ("only_at",)
FROM_A_STEP = {
    "strange_from": ("strange_bands", "strange_softer"),
    "heavy_from": ("heavy_bands", "heavy_softer", "heavy_list"),
}
OPTIONS, PATHS = {"listed": "--list"}, ("begin", "listed")


def plan_of_fall(
    run: Path, step: int, seed: int, told: dict, without: list[str]
) -> Plan:
    if unknown := set(told) - {one.name for one in fields(Plan)}:
        raise SystemExit(
            f"{run.name} was made with what this code does not know:"
            f" {', '.join(sorted(unknown))}"
        )
    if by_heart := [name for name in NEVER_FALLS if told.get(name)]:
        raise SystemExit(
            f"{run.name} was a measurement with {', '.join(by_heart)}, and nothing goes"
            " on from its weights"
        )
    plan = Plan(**told)
    not_yet = {
        name: getattr(Plan, name)
        for first, theirs in FROM_A_STEP.items()
        if step <= getattr(plan, first)
        for name in theirs
        if getattr(plan, first)
    }
    return replace(
        plan,
        **{**NOT_OF_A_FALL, **not_yet},
        begin=str((run / f"weights-{step:07}.pt").resolve()),
        steps=STEPS,
        kept_every=STEPS,
        warmup=WARMUP,
        seed=seed,
        rate=float(f"{rate_at(step, plan):.3g}"),
        songs=[name for name in plan.songs if name not in without],
        without=list(dict.fromkeys([*plan.without, *without])),
    )


def written(value: object) -> list[str]:
    if value is True:
        return []
    if isinstance(value, dict):
        return [
            Path(value["file"]).as_posix() if "sha256" in value else json.dumps(value)
        ]
    return [",".join(value) if isinstance(value, list) else str(value)]


def arguments_of(plan: Plan) -> list[str]:
    given = []
    for one in fields(plan):
        value = getattr(plan, one.name)
        if value is False or value in ([], {}) or value == one.default:
            continue
        given += [
            OPTIONS.get(one.name, f"--{one.name.replace('_', '-')}"),
            *([Path(value).as_posix()] if one.name in PATHS else written(value)),
        ]
    return given


def refuse_another_recipe(plan: Plan, arguments: list[str]) -> None:
    taken = planned(options().parse_known_args(["fall", *arguments])[0])
    if lost := [
        one.name
        for one in fields(plan)
        if getattr(taken, one.name) != getattr(plan, one.name)
    ]:
        raise SystemExit(
            f"a fall does not take over from the plan of the run: {', '.join(lost)}"
        )


def fall_of(
    run: Path, step: int, seed: int, told: dict, without: list[str]
) -> list[str]:
    plan = plan_of_fall(run, step, seed, told, without)
    arguments = arguments_of(plan)
    refuse_another_recipe(plan, arguments)
    return arguments


def rows_for(  # noqa: PLR0913
    run: Path,
    step: int,
    commit: str,
    without: list[str],
    listed: Path | None = None,
    seeds: tuple[int, ...] = SEEDS,
) -> list[dict]:
    plan = json.loads((run / "plan.json").read_text(encoding="utf-8")) | (
        {"listed": str(listed.resolve())} if listed else {}
    )
    return [
        {
            "name": f"{run.name}-{step // 1000}k-{seed}",
            "commit": commit,
            "arguments": fall_of(run, step, seed, plan, without),
        }
        for seed in seeds
    ]


def new_singers(rows: list[dict], stem: str) -> dict[str, float]:
    return {
        row["song"]: row["db"][stem]
        for row in rows
        if row["group"].startswith("new singer") and stem in row["db"]
    }


def heard(fall: Path) -> dict[str, float]:
    weights = fall / f"weights-{STEPS:07}.pt"
    checked = [
        row
        for row in map(
            json.loads, (fall / "check.jsonl").read_text(encoding="utf-8").splitlines()
        )
        if row["step"] == STEPS
    ]
    guard, second = played.followed_takes(), second_guard.guard()
    of_guard = played.heard_takes(
        rows_of(OUT / f"played-{kept_at(weights).name}"), guard
    )
    of_second = played.heard_takes(
        rows_of(OUT / f"second-{kept_at(weights).name}"), second
    )
    if len(of_second) != len(second):
        raise SystemExit(
            f"{fall.name}: {len(of_second)} of {len(second)} takes of the second guard"
            " are heard"
        )
    songs = new_singers(checked, "instrumental")
    return {
        "songs": songs,
        "instrumental": mean(songs.values()),
        "lead": mean(new_singers(checked, "lead").values()),
        "URMP": 100 * float(played.one_by_one(of_guard, "heard").mean()),
        "the 25": 100 * float(played.one_by_one(of_second, "heard").mean()),
    }


def best_of(marks: list[dict]) -> dict:
    return max(marks, key=lambda one: one["instrumental"])


def turned(marks: list[dict]) -> dict:
    best, short = marks[0]["instrumental"], 0
    for number, mark in enumerate(marks[1:], 1):
        why = [
            f"{guard} rose by {mark[guard] - lowest:.1f} points"
            for guard, most in MOST_RISE.items()
            if mark[guard] - (lowest := min(before[guard] for before in marks[:number]))
            > most
        ]
        short = short + 1 if mark["instrumental"] - best < LEAST_GAIN_DB else 0
        best = max(best, mark["instrumental"])
        if short == 2:  # noqa: PLR2004
            rests_on = [best_of(marks[: number - 1]), marks[number - 1], mark]
            asks = sorted(one["step"] for one in rests_on if one["falls"] < TO_STOP)
            if asks and not why:
                return {
                    "stops": False,
                    "at": mark["step"],
                    "asks": asks,
                    "keep": best_of(marks[:number])["step"],
                }
            if not asks:
                why.append(f"twice less than {LEAST_GAIN_DB} dB for the new singers")
        if why:
            return {
                "stops": True,
                "at": mark["step"],
                "why": why,
                "keep": best_of(marks[:number])["step"],
            }
    return {"stops": False, "keep": best_of(marks)["step"]}


def of_falls(step: int, falls: list[dict]) -> dict:
    return {
        "step": step,
        "falls": len(falls),
        "songs": {
            song: mean(fall["songs"][song] for fall in falls)
            for song in falls[0]["songs"]
        },
        **{
            what: mean(fall[what] for fall in falls)
            for what in ("instrumental", "lead", *MOST_RISE)
        },
    }


def by_song(which: str, now: dict, before: dict) -> str:
    gains = [now["songs"][song] - level for song, level in before["songs"].items()]
    return (
        f"| {which} | {mean(gains):+.2f} | {median(gains):+.2f} |"
        f" {sum(gain > 0 for gain in gains)} of {len(gains)} |"
    )


def told(marks: dict[int, dict[str, dict]]) -> str:
    what = ("instrumental", "lead", *MOST_RISE)
    lines = [
        "| Mark | Fall | " + " | ".join(what) + " |",
        "| ---: | --- |" + " ---: |" * len(what),
    ]
    songs = [
        (
            "| Instrumental of the new singers, song by song | mean | middle one |"
            " songs that gained |"
        ),
        "| --- | ---: | ---: | ---: |",
    ]
    means = [
        of_falls(step, list(falls.values())) for step, falls in sorted(marks.items())
    ]
    for number, (step, falls) in enumerate(sorted(marks.items())):
        lines += [
            f"| {step:,} | {name} | "
            + " | ".join(f"{fall[one]:.2f}" for one in what)
            + " |"
            for name, fall in falls.items()
        ]
        if len(falls) > 1:
            lines.append(
                f"| {step:,} | **apart** | "
                + " | ".join(
                    f"{max(fall[one] for fall in falls.values()) - min(fall[one] for fall in falls.values()):.2f}"  # noqa: E501
                    for one in what
                )
                + " |"
            )
            lowest, *_, highest = sorted(
                falls.values(), key=lambda fall: fall["instrumental"]
            )
            songs.append(
                by_song(f"{step:,}: its highest fall over its lowest", highest, lowest)
            )
        if number:
            before = best_of(means[:number])
            songs.append(
                by_song(
                    f"{step:,} over {before['step']:,}, the best before",
                    means[number],
                    before,
                )
            )
    state = turned(means)
    if state["stops"]:
        said = (
            f"It stops at {state['at']:,}: {' and '.join(state['why'])}. Kept is"
            f" {state['keep']:,}."
        )
    elif "asks" in state:
        said = (
            f"At {state['at']:,} the new singers gained twice less than {LEAST_GAIN_DB}"
            f" dB. It stops only if that holds with {TO_STOP} falls a mark: missing at"
            f" {', '.join(f'{step:,}' for step in state['asks'])}."
        )
    else:
        said = f"It goes on. The best so far is {state['keep']:,}."
    if any(len(falls) < 2 for falls in marks.values()):  # noqa: PLR2004
        said += " Some mark has one fall only, so this is no verdict."
    return "\n".join([*lines, "", *songs, "", said])


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "A mark of a long run: two falls of 3,000 steps from the weights kept"
            " there, and what is read of them. It never judges weights without a fall."
        )
    )
    ways = parser.add_subparsers(dest="way", required=True)
    falls = ways.add_parser("falls", help="print the rows for queue.jsonl")
    falls.add_argument("run", type=Path)
    falls.add_argument("step", type=int)
    falls.add_argument("--commit", required=True)
    falls.add_argument(
        "--without",
        type=lambda names: names.split(","),
        default=[],
        help=(
            "songs that the run may have learned from and that nothing may learn from"
            " any more"
        ),
    )
    falls.add_argument(
        "--list",
        type=Path,
        help=(
            "the list the run learned from, if its plan does not name one and"
            " songs.json is another by now"
        ),
    )
    falls.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=SEEDS,
        help="13 for the third fall, which a stop because of the new singers asks for",
    )
    read = ways.add_parser("read", help="tell the marks and whether the run stops")
    read.add_argument(
        "marks", nargs="+", help="step=fall,fall with the folders of the falls"
    )
    args = parser.parse_args(argv)
    if args.way == "falls":
        say(
            "\n".join(
                json.dumps(row)
                for row in rows_for(
                    args.run,
                    args.step,
                    args.commit,
                    args.without,
                    args.list,
                    args.seeds,
                )
            )
        )
        return
    marks = {
        int(step): {Path(fall).name: heard(Path(fall)) for fall in folders.split(",")}
        for step, folders in (mark.split("=") for mark in args.marks)
    }
    say(told(marks))


if __name__ == "__main__":
    main()
