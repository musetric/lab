from __future__ import annotations

import argparse
from pathlib import Path

import torch

from musetric_toolkit.stem_training.coverage_map import mean, percent, table
from musetric_toolkit.stem_training.coverage_probe import (
    HALF,
    HEARD,
    LOUD_PART,
    SOLO_GAIN,
    densest,
    leveled,
    looped,
    power,
)
from musetric_toolkit.stem_training.manifest import CATALOG, say, setting, told_by
from musetric_toolkit.stem_training.markers import OUT
from musetric_toolkit.stem_training.played import Played
from musetric_toolkit.stem_training.rooms import second_voices
from musetric_toolkit.stem_training.separate import DATA, learned_songs
from musetric_toolkit.stem_training.solo_probe import (
    OTHER_THAN_FX,
    SOLO_S,
    THREADS,
    UNTOUCHED,
    kept_at,
    points,
    rows_of,
    singer_of_the_probe,
    solo_layout,
    take_the_card,
    waited_until,
)
from musetric_toolkit.stem_training.voice_levels import read, run_idle

LIST = CATALOG / "held_sounds.json"
IN_A_ROOM = "room 5 dB over"
WAYS = (UNTOUCHED, IN_A_ROOM)
SECOND = [2, 3]
MEASURES = {"heard": "as any voice", "second": "as harmony or backing"}


def held() -> list[dict]:
    return told_by(
        LIST, "sounds that hold their notes, by makers of whom nothing is learned"
    )


def bands() -> tuple[str, ...]:
    return tuple(setting("held_sounds", "bands", "the bands a held sound is laid over"))


def share_heard(
    found: torch.Tensor,
    before: torch.Tensor,
    asked: torch.Tensor,
    loud: torch.Tensor,
    stems: list[int],
) -> float:
    return round(
        float(
            (power(found[stems].sum(0)) - power(before[stems].sum(0)) > HEARD * asked)[
                loud
            ]
            .float()
            .mean()
        ),
        3,
    )


class Held(Played):
    def sound(self, item: dict) -> None:
        dry = leveled(densest(read(DATA / item["file"]), SOLO_S))
        dry = dry[:, : dry.shape[1] // HALF * HALF]
        for way, wave in (
            (UNTOUCHED, dry),
            (IN_A_ROOM, leveled(second_voices(dry)[IN_A_ROOM])),
        ):
            for band in bands():
                about = {"part": "held", "name": item["name"], "band": band, "way": way}
                if not self.asked(**about):
                    continue
                if not self.may_go_on():
                    return
                voice, played, alone, _ = solo_layout(
                    self.singer(singer_of_the_probe()), SOLO_GAIN * wave
                )
                before = self.reference(band, singer_of_the_probe(), wave.shape[1])[
                    ..., alone
                ]
                found = self.near(
                    voice + played + looped(self.band(band), voice.shape[1]),
                    alone.start,
                    alone.stop,
                )
                asked = power(played[:, alone])
                loud = asked > LOUD_PART * asked.max()
                self.keep(
                    {
                        **about,
                        "heard": share_heard(found, before, asked, loud, OTHER_THAN_FX),
                        "second": share_heard(found, before, asked, loud, SECOND),
                    }
                )


def by_maker(
    rows: list[dict], items: list[dict], way: str, what: str
) -> dict[tuple[str, str], float]:
    over = {}
    for row in rows:
        if row["way"] == way:
            over.setdefault(row["name"], {})[row["band"]] = row[what]
    makers = {}
    for item in items:
        if len(shares := over.get(item["name"], {})) == len(bands()):
            makers.setdefault((item["kind"], item["by"]), []).append(
                mean(shares.values())
            )
    return {maker: mean(shares) for maker, shares in makers.items()}


def told(runs: dict[str, list[dict]], items: list[dict]) -> str:
    lines = []
    for kind in ("all but the choirs", *dict.fromkeys(item["kind"] for item in items)):
        some = [
            item
            for item in items
            if (
                item["kind"] != "sampled choir"
                if kind.startswith("all")
                else item["kind"] == kind
            )
        ]
        for way in WAYS:
            for what, name in MEASURES.items():
                shares = [
                    list(by_maker(rows, some, way, what).values())
                    for rows in runs.values()
                ]
                lines.append(
                    [
                        kind,
                        len({(item["kind"], item["by"]) for item in some}),
                        way,
                        name,
                        *(percent(mean(share)) if share else "-" for share in shares),
                    ]
                )
    return table(["Held sounds", "makers", "way", "heard", *runs], lines)


def less(old: list[list[dict]], new: list[list[dict]], items: list[dict]) -> str:
    lines = []
    for way in WAYS:
        for what, name in MEASURES.items():
            before, after = (
                [by_maker(rows, items, way, what) for rows in runs]
                for runs in (old, new)
            )
            makers = [
                maker
                for maker in before[0]
                if maker[0] != "sampled choir"
                and all(maker in shares for shares in (*before, *after))
            ]
            lines.append(
                [
                    way,
                    name,
                    len(makers),
                    points(
                        [
                            mean(shares[maker] for shares in after)
                            - mean(shares[maker] for shares in before)
                            for maker in makers
                        ]
                    ),
                ]
            )
    return table(["Way", "heard", "makers", "new less old, points"], lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Whether instruments that hold their notes are heard as a voice: organs,"
            " pads, string ensembles and sampled choirs by makers nobody learned from,"
            " over four bands, as they are and in a room 5 dB louder than they are. It"
            " guards a recipe that puts second voices into a room. The choirs are told"
            " apart and count nowhere, since nobody has said yet where they belong."
        )
    )
    parser.add_argument("weights", type=Path, nargs="+")
    parser.add_argument(
        "--new",
        type=Path,
        nargs="+",
        default=[],
        help="weights that are set against the others, maker by maker",
    )
    parser.add_argument(
        "--card",
        action="store_true",
        help="measure on the card what is not kept yet; only print otherwise",
    )
    parser.add_argument("--minutes", type=float, default=40)
    parser.add_argument("--threads", type=int, choices=range(1, THREADS + 1), default=2)
    args = parser.parse_args(argv)
    run_idle()
    torch.set_num_threads(args.threads)
    items = held()
    kept = {
        weights: OUT / f"held-{kept_at(weights).name}"
        for weights in (*args.weights, *args.new)
    }
    if args.card:
        until = waited_until(args.minutes)
        take_the_card()
        for weights, out in kept.items():
            if taught := {item["song"] for item in items if "song" in item} & set(
                learned_songs(weights)
            ):
                raise SystemExit(
                    f"{weights.parent.name} has learned from"
                    f" {', '.join(sorted(taught))}"
                )
            probe = Held(weights, out, torch.device("cuda"), until)
            for item in items:
                if not probe.may_go_on():
                    raise SystemExit(f"stopped at {item['name']}")
                probe.sound(item)
    rows = {weights: rows_of(out) for weights, out in kept.items()}
    say(told({weights.parent.name: some for weights, some in rows.items()}, items))
    if args.new:
        say(
            "",
            less(
                [rows[weights] for weights in args.weights],
                [rows[weights] for weights in args.new],
                items,
            ),
            sep="\n",
        )


if __name__ == "__main__":
    main()
