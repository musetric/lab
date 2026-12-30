from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import torch

from musetric_toolkit.stem_training.against_production import (
    by_production,
    load_production,
)
from musetric_toolkit.stem_training.check import CHECK, FLOOR_DB, SONGS, stems_of
from musetric_toolkit.stem_training.examples import (
    decibels,
    level_beside,
    sung_together,
)
from musetric_toolkit.stem_training.manifest import say
from musetric_toolkit.stem_training.separate import learned_songs, load_model, ratio_db
from musetric_toolkit.stem_training.song_unet import RATE, STEMS

LEAD, FX, HARMONY, BACKING, BAND = range(len(STEMS))
OUTS = {"lead": (LEAD, FX), "others": (HARMONY, BACKING), "band": (BAND,)}
WHOLE, HARDLY = (0.7, 0.3)
FEWEST = 0.02
FFT, HOP = (4096, 1024)
OCTAVES = (150, 300, 600, 1200, 2400, 4800, 9600)
LOUDER_BY = (-12.0, -6.0, 0.0, 6.0)


class Production:

    def __init__(self, device: torch.device) -> None:
        self.model = load_production(device)

    def separate(self, song: torch.Tensor) -> torch.Tensor:
        found, silent = (by_production(self.model, song), torch.zeros_like(song))
        return torch.stack(
            (
                found["lead+fx"],
                silent,
                found["harmony+backing"],
                silent,
                found["instrumental"],
            )
        )


def by_loudness(
    lead: torch.Tensor, double: torch.Tensor, came: torch.Tensor, found: torch.Tensor
) -> dict[str, list[float]]:
    window = torch.hann_window(FFT, device=lead.device)
    edges = [round(hertz * FFT / RATE) for hertz in OCTAVES]

    def tiles(one: torch.Tensor, other: torch.Tensor) -> torch.Tensor:
        first, second = (
            torch.stft(wave, FFT, HOP, window=window, return_complex=True)
            for wave in (one, other)
        )
        both = (first.conj() * second).real.sum(0)
        both = torch.stack(
            [both[low:high].sum(0) for low, high in itertools.pairwise(edges)]
        )
        return both.unfold(1, RATE // HOP, RATE // HOP).sum(2)

    power, own, shared = (tiles(double, double), tiles(lead, lead), tiles(lead, double))
    louder = 10 * torch.log10(power.clamp(min=1e-09) / own.clamp(min=1e-09))
    group = torch.bucketize(louder, torch.tensor(LOUDER_BY, device=lead.device))
    outs = {name: tiles(double, came[list(of)].sum(0)) for name, of in OUTS.items()}
    kept_with, kept_against = (
        tiles(true, found[list(OUTS["lead"])].sum(0)) for true in (lead, double)
    )
    kept = (kept_with * power - kept_against * shared) / (
        own * power - shared.square()
    ).clamp(min=1e-12)
    rows = {}
    for name, value, weight in (
        *((name, out, power) for name, out in outs.items()),
        ("lead_kept", kept.clamp(-1, 2) * own, own),
    ):
        rows[name] = [
            float(value[group == at].sum() / weight[group == at].sum().clamp(min=1e-09))
            for at in range(len(LOUDER_BY) + 1)
        ]
    rows["weight"] = [
        float(power[group == at].sum() / power.sum())
        for at in range(len(LOUDER_BY) + 1)
    ]
    return rows


def held_by_others(
    came: torch.Tensor, true: torch.Tensor, moment: int
) -> tuple[torch.Tensor, torch.Tensor]:
    others, lead = (
        (came[list(OUTS[name])].sum(0) * true).unfold(1, moment, moment).sum((0, 2))
        for name in ("others", "lead")
    )
    sung = true.square().unfold(1, moment, moment).sum((0, 2))
    return (others / (others + lead).clamp(min=0.1 * sung), sung)


def jumps(share: torch.Tensor) -> int:
    sides = share[(share > WHOLE) | (share < HARDLY)] > WHOLE
    return int((sides[1:] != sides[:-1]).sum())


def told_by_loudness(title: str, rows: list[dict[str, list[float]]]) -> None:
    ranges = ("under -12", "-12 to -6", "-6 to 0", "0 to +6", "over +6")
    for at, named in enumerate(ranges):
        held = [row for row in rows if row["weight"][at] > FEWEST]
        if held:
            cells = "  ".join(
                f"{name} {100 * np.mean([row[name][at] for row in held]):4.0f}%"
                for name in OUTS
            )
            say(
                f"{title:<24} double {named:>9} dB against the lead there ({len(held)} songs): goes to  {cells}   the lead's own kept {100 * np.mean([row['lead_kept'][at] for row in held]):4.0f}%",  # noqa: E501
                flush=True,
            )


def asked_of_song(
    model: torch.nn.Module, stems: torch.Tensor, under: list[float]
) -> tuple[float, int, list[dict], list[dict]]:
    double = stems[HARMONY]
    heard = sung_together(stems[LEAD], double)

    def cut(wave: torch.Tensor) -> torch.Tensor:
        return wave[..., : len(heard)][..., heard]

    rest = stems.clone()
    rest[HARMONY] = 0
    without = cut(model.separate(rest.sum(0)))
    published = level_beside(stems[LEAD], double)
    rows, tiled = ([], [])
    for down in under:
        quiet = double * decibels(-down - published)
        found = cut(model.separate(rest.sum(0) + quiet))
        true, came = (cut(quiet), found - without)
        shares = {
            name: float((came[list(outs)].sum(0) * true).sum() / true.square().sum())
            for name, outs in OUTS.items()
        }
        of_voices, sung = held_by_others(came, true, RATE)
        weight = sung / sung.sum()
        others = cut(rest[BACKING]) + true
        tiled.append(
            {"under": down, **by_loudness(cut(stems[LEAD]), true, came, found)}
        )
        rows.append(
            {
                "under": down,
                "seconds": int(heard.sum()) // RATE,
                **shares,
                "apart": float(weight[of_voices > WHOLE].sum()),
                "swapped": float(weight[of_voices < HARDLY].sum()),
                "jumps": jumps(held_by_others(came, true, RATE // 2)[0])
                * 60
                * RATE
                / true.shape[1],
                "lead_db": max(ratio_db(cut(stems[LEAD]), found[LEAD]), FLOOR_DB),
                "others_db": max(
                    ratio_db(others, found[[HARMONY, BACKING]].sum(0)), FLOOR_DB
                ),
            }
        )
    return (published, int(heard.sum()) // RATE, rows, tiled)


def told(title: str, rows: list[dict]) -> None:
    for down in sorted({row["under"] for row in rows}):
        same = [row for row in rows if row["under"] == down]
        for counted in (None, [row["seconds"] for row in same])[: min(len(same), 2)]:
            mean = {
                name: np.average([row[name] for row in same], weights=counted)
                for name in same[0]
                if name not in ("under", "seconds")
            }
            shares = "  ".join(f"{name} {100 * mean[name]:4.0f}%" for name in OUTS)
            named = title if counted is None else "  the same by seconds"
            say(
                f"{named:<24} {down:>3.0f} dB under: the double goes to  {shares}   lead {mean['lead_db']:+5.1f} dB, others {mean['others_db']:+5.1f} dB   seconds apart {100 * mean['apart']:3.0f}%, swapped {100 * mean['swapped']:3.0f}%, jumps {mean['jumps']:4.1f} a minute",  # noqa: E501
                flush=True,
            )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "What becomes of a double that is much quieter than "
            "its lead? In songs with a true harmony it is set to "
            "given levels under the lead, over the seconds where "
            "both sound, and all else stays as it is. A song is "
            "separated without its double too, and what the "
            "double adds to every stem is projected on it: the "
            "share of the double that goes there. Beside it how "
            "near the lead, and harmony with backing, are to the "
            "true ones in those seconds. The next two numbers "
            "look at every second by itself, weighed by the "
            "double: apart is where more than 70%% of what the "
            "voices' stems get of it is in harmony with backing, "
            "swapped where less than 30%% is; the rest is torn "
            "between the two. Jumps are how often a minute the "
            "double changes from one side to the other, by "
            "half-seconds, the torn ones passed over. Songs the "
            "weights learned from stand apart. Under the mean of "
            "several songs stands the same mean weighed by the "
            "seconds each song has of both voices."
        )
    )
    parser.add_argument(
        "weights", type=Path, nargs="*", help="weights kept by a run, inside its folder"
    )
    parser.add_argument(
        "--production",
        action="store_true",
        help=(
            "ask the production model the same, scored against "
            "the same truth; needs the environment of the lab"
        ),
    )
    parser.add_argument(
        "--under", default="0,5,10,15,20", help="dB under the lead, by commas"
    )
    parser.add_argument("--songs", required=True)
    parser.add_argument("--every", action="store_true", help="print every song too")
    parser.add_argument(
        "--tiles",
        action="store_true",
        help=(
            "also apart by how loud the double is against the "
            "lead in every octave of every second: where the "
            "double goes there, and how much of the lead's own "
            "stays in the lead"
        ),
    )
    parser.add_argument(
        "--baseline-songs",
        nargs="*",
        default=[],
        help="Known training IDs of the comparison model",
    )
    args = parser.parse_args(argv)
    device = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.3)
    listed = {
        song["song"]: song for song in json.loads(SONGS.read_text(encoding="utf-8"))
    }
    checked = {
        song["song"]: song for song in json.loads(CHECK.read_text(encoding="utf-8"))
    }
    songs = {
        name: stems_of(checked[name], listed, device).cpu()
        for name in args.songs.split(",")
    }
    under = [float(down) for down in args.under.split(",")]
    for path in [*args.weights, *([None] if args.production else [])]:
        held, held_tiles = ({"unseen": [], "learned": []} for _ in range(2))
        if path is None:
            model, learned_from = (Production(device), set(args.baseline_songs))
            say("\nproduction, baseline")
        else:
            model, learned_from = (load_model(path, device), learned_songs(path))
            say(f"\n{path.parent.name}, {path.stem}")
        for name, stems in songs.items():
            published, sung, rows, tiled = asked_of_song(model, stems.to(device), under)
            group = "learned" if name in learned_from else "unseen"
            held[group] += rows
            held_tiles[group] += tiled
            if args.every:
                told(f"{name} {group}, {sung} s, {published:+.0f}", rows)
                for down in under if args.tiles else ():
                    told_by_loudness(
                        f"{name}, {down:.0f} dB under",
                        [row for row in tiled if row["under"] == down],
                    )
        for group, rows in held.items():
            if rows:
                told(f"{group}, {len(rows) // len(under)} songs", rows)
                for down in under if args.tiles else ():
                    told_by_loudness(
                        f"{group}, {down:.0f} dB under",
                        [row for row in held_tiles[group] if row["under"] == down],
                    )


if __name__ == "__main__":
    main()
