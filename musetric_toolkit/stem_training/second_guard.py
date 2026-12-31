from __future__ import annotations

import argparse
import hashlib
import time
from functools import cache
from pathlib import Path

import torch

from musetric_toolkit.stem_training.coverage_map import mean, table
from musetric_toolkit.stem_training.kept_back import GUARD
from musetric_toolkit.stem_training.manifest import CATALOG, say, told_by
from musetric_toolkit.stem_training.markers import OUT
from musetric_toolkit.stem_training.played import Played, heard_takes, one_by_one
from musetric_toolkit.stem_training.separate import DATA
from musetric_toolkit.stem_training.solo_probe import (
    kept_at,
    points,
    rows_of,
    take_the_card,
    waited_until,
)
from musetric_toolkit.stem_training.voice_levels import run_idle

FIRST, FREE = "Ghent, first violins", CATALOG / "other_violins.json"


@cache
def guard() -> list[dict]:
    return told_by(GUARD, "the players of whom nothing is learned")


@cache
def beside() -> list[dict]:
    return told_by(FREE, "the violinists who are free to be learned from")


def first_violins() -> list[dict]:
    return [take for take in guard() if take["place"] == FIRST]


class SecondGuard(Played):
    def wave(self, take: dict) -> torch.Tensor:
        if (
            hashlib.sha256((DATA / take["file"]).read_bytes()).hexdigest()
            != take["sha256"]
        ):
            raise SystemExit(f"not the pinned file: {take['file']}")
        return super().wave(take)


def of_each(takes: list[dict], what: str) -> dict[str, list]:
    found = {}
    for take in takes:
        found.setdefault(take[what], []).append(take)
    return found


def share(takes: list[dict], what: str = "heard") -> str:
    units = one_by_one(takes, what)
    return (
        points(units).lstrip("" if what == "more" else "+")
        if len(units) > 1
        else f"{100 * units[0]:.1f}" if len(units) else "-"
    )


def among(takes: list[dict], heard: list[dict]) -> list[dict]:
    names = {take["name"] for take in takes}
    return [take for take in heard if take["name"] in names]


def side_by_side(heard: dict[str, list[dict]]) -> str:
    whole = {
        name
        for name, takes in heard.items()
        if len(among(guard(), takes)) == len(guard())
    }

    def line(title, listed, told):
        return [
            title,
            len(of_each(listed, "group")),
            *(
                (
                    told(among(listed, takes))
                    if name in whole or listed is not guard()
                    else "-"
                )
                for name, takes in heard.items()
            ),
        ]

    towns = of_each(
        [{**take, "town": take["place"].split(",")[0]} for take in guard()], "town"
    )

    def each_town(takes):
        return f"{100 * mean([float(one_by_one(among(listed, takes), 'heard').mean()) for listed in towns.values()]):.1f}"  # noqa: E501

    lines = [
        line(place, listed, share)
        for place, listed in of_each(guard(), "place").items()
    ]
    lines += [
        line(
            "**the guard, each player once**",
            guard(),
            lambda takes: f"**{share(takes)}**",
        ),
        ["the guard, each town once", len(towns), *line("", guard(), each_town)[2:]],
    ]
    lines += [
        line(f"free: {who}, {', '.join(of_each(listed, 'music'))}", listed, share)
        for who, listed in of_each(beside(), "group").items()
    ]
    return table(["Place", "players", *(f"{name}, %" for name in heard)], lines)


def against_the_first(heard: dict[str, list[dict]]) -> str:
    (first, before), *others = heard.items()
    was, lines = {take["name"]: take["heard"] for take in before}, []
    for name, takes in others:
        more = [
            {**take, "more": take["heard"] - was[take["name"]]}
            for take in among(guard(), takes)
            if take["name"] in was
        ]
        units = one_by_one(more, "more")
        lines.append(
            [
                f"{name} less {first}",
                f"{share(more, 'more')} ({len(units)})",
                int((units > 0.02).sum()),  # noqa: PLR2004
                int((units < -0.02).sum()),  # noqa: PLR2004
                *(
                    share(among(listed, more), "more")
                    for listed in of_each(guard(), "place").values()
                ),
            ]
        )
    return table(
        [
            "Player by player, points",
            "all, players",
            "with more",
            "with less",
            *of_each(guard(), "place"),
        ],
        lines,
    )


def each_player(heard: dict[str, list[dict]]) -> str:
    def row(listed, what):
        return " / ".join(f"{value:.0f}" for value in what(listed)) or "-"

    lines = [
        [
            who,
            listed[0]["place"],
            row(listed, lambda takes: [take["moves"] for take in takes]),
            *(
                row(
                    among(listed, takes),
                    lambda got: [100 * take["heard"] for take in got],
                )
                for takes in heard.values()
            ),
        ]
        for who, listed in of_each(guard(), "group").items()
    ]
    return table(
        ["Player", "place", "strays, cents", *(f"{name}, %" for name in heard)], lines
    )


def told(heard: dict[str, list[dict]]) -> str:
    return "\n\n".join(
        [
            side_by_side(heard),
            *([against_the_first(heard)] if len(heard) > 1 else []),
            each_player(heard),
        ]
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "The second guard: 25 violinists of Ghent, Duesseldorf and Paris of whom"
            " nothing is learned, heard as URMP's takes are. It says whether players of"
            " one instrument whom a network does not know are taken for a voice, and is"
            " never put in one mean with URMP. Beside it stand four violinists who are"
            " free to be learned from. Without --card it prints what the kept rows say."
        )
    )
    parser.add_argument("weights", type=Path, nargs="*")
    parser.add_argument(
        "--card",
        action="store_true",
        help="hear the passages on the card, by its rules",
    )
    parser.add_argument("--minutes", type=float, default=10)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args(argv)
    run_idle()
    torch.set_num_threads(args.threads)
    until = waited_until(args.minutes)
    if args.card:
        take_the_card()
        for weights in args.weights:
            probe = SecondGuard(
                weights,
                OUT / f"second-{kept_at(weights).name}",
                torch.device("cuda"),
                until,
            )
            for take in [*guard(), *beside()]:
                if not probe.may_go_on():
                    raise SystemExit(f"stopped in {weights.parent.name}")
                probe.take(take)
            say(time.strftime("%H:%M:%S"), weights.parent.name, "heard", flush=True)
    heard = {
        weights.parent.name: heard_takes(
            rows_of(OUT / f"second-{kept_at(weights).name}"), [*guard(), *beside()]
        )
        for weights in args.weights
    }
    if heard := {name: takes for name, takes in heard.items() if takes}:
        say(told(heard))


if __name__ == "__main__":
    main()
