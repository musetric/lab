from __future__ import annotations

import argparse
import json
import subprocess
import time
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional

from musetric_toolkit.stem_training.card import CREATE_NO_WINDOW, beside, free_gib
from musetric_toolkit.stem_training.check import (
    CHECK,
    FLOOR_DB,
    TARGETS,
    checked_songs,
    picked,
    scored,
    silent_leaks,
    stems_of,
    went_to,
)
from musetric_toolkit.stem_training.coverage_probe import shares
from musetric_toolkit.stem_training.effect_apart import laid_effect
from musetric_toolkit.stem_training.effect_apart import shares as parts_of_laid
from musetric_toolkit.stem_training.examples import as_loud_as, decibels
from musetric_toolkit.stem_training.manifest import say, setting
from musetric_toolkit.stem_training.markers import memory
from musetric_toolkit.stem_training.noise_found import (
    BAND,
    NOISE,
    VOICES,
    band_alone,
    missed_where_louder,
    power,
    recorded_over,
)
from musetric_toolkit.stem_training.own_effects import own_effects, parts_of
from musetric_toolkit.stem_training.recorded_noises import recorded_noises
from musetric_toolkit.stem_training.recorded_rooms import rooms_for
from musetric_toolkit.stem_training.separate import (
    SONGS,
    keep_to,
    learned_songs,
    load_model,
    ratio_db,
)
from musetric_toolkit.stem_training.solo_probe import (
    Near,
    front_parts,
    louder,
    over_db,
    rows_of,
    together,
)
from musetric_toolkit.stem_training.song_unet import RATE
from musetric_toolkit.stem_training.start_run import command_of_module, surroundings
from musetric_toolkit.stem_training.voice_levels import run_idle

ROOMS, OWN = "recorded rooms", "of their own"
LAID_DB, UNDER_DB, OVER_DB = -10.0, -30.0, (0, 3, 6)
STEMS_TOLD = {
    "instrumental": "band",
    "lead": "lead",
    "lead+fx": "lead with effect",
    "harmony": "harmony",
    "backing": "backing",
    "harmony+backing": "harmony and backing",
}
CARD_GIB, RAM_GIB, PROMISED_GIB = 3.0, 8.0, 11.0
NEED_GIB = beside(CARD_GIB)
LEFT_OUT = (15_000,)
FULL = (2_393, 4_786, 7_000, *range(10_000, 60_001, 10_000))
LAST, LOOK_SECONDS, TRIES = 60_000, 15, 2


def songs_for(what: str) -> tuple[str, ...]:
    return tuple(
        setting(
            "curve_points",
            what,
            "songs of check_songs.json, or for the swaps also of a round",
        )
    )


def group_of(name: str) -> str:
    return "new singers" if name in songs_for("new singers") else "known singers"


def asked_stems(song: dict) -> list[str]:
    asked = list(song["asked"])
    if "lead" in asked and "lead+fx" not in asked:
        asked.append("lead+fx")
    if "harmony" in asked and "harmony+backing" not in asked:
        asked.append("harmony+backing")
    return [name for name in asked if name in STEMS_TOLD]


def where_it_goes(  # noqa: PLR0913
    model,
    lead: torch.Tensor,
    mixture: torch.Tensor,
    plain: torch.Tensor,
    wet: torch.Tensor,
    kind: str,
) -> dict[str, float]:
    copy = as_loud_as(wet, lead)
    to_wet, to_copy = (
        parts_of_laid(plain, model.separate(mixture + laid), laid)
        for laid in (wet, copy)
    )
    told = {
        "effect found": to_wet[1] - to_copy[1],
        "effect in the lead": to_wet[0],
        "effect in the band": to_wet[BAND],
        "copy of the lead taken for an effect": to_copy[1],
    }
    return {f"{what}, {kind}": 100 * share for what, share in told.items()}


def effect_of(
    model, stems: torch.Tensor, plain: torch.Tensor, number: int, rooms: list
) -> dict[str, float]:
    wet = laid_effect(stems[0], number, 0, rooms)[0] * decibels(LAID_DB)
    return where_it_goes(model, stems[0], stems.sum(0), plain, wet, ROOMS)


def own_effect_rows(model, step: int, learned: set[str]) -> list[dict]:
    rows = []
    for song in own_effects():
        lead, mixture, wet = parts_of(song)
        told = where_it_goes(model, lead, mixture, model.separate(mixture), wet, OWN)
        rows.append(
            {
                "step": step,
                "song": song["song"],
                "group": "known singers",
                "learned": song["song"] in learned,
                "seconds": round(lead.shape[1] / RATE, 1),
                "untouched": {},
                "percent": told,
            }
        )
    return rows


def part_of(laid: torch.Tensor, change: torch.Tensor) -> float:
    return 100 * float((change * laid).sum()) / power(laid)


def noise_of(
    model, stems: torch.Tensor, plain: torch.Tensor, number: int, withheld: list[dict]
) -> dict[str, float]:
    mixture, told = stems.sum(0), {}
    where = band_alone(stems).float().repeat_interleave(RATE)
    where = functional.pad(where, (0, mixture.shape[1] - len(where)))
    laid = recorded_over(mixture.shape[1], number, withheld)["steady"]
    wave = (
        torch.from_numpy(next(iter(laid.values()))).to(mixture)
        * mixture.square().mean().sqrt()
        * decibels(UNDER_DB)
    ).expand(2, -1)
    found = model.separate(mixture + wave, noise=model.config.noise)
    if where.any():
        told["noise in the voices, recorded"] = (
            100 * power((found - plain)[VOICES].sum(0) * where) / power(wave * where)
        )
        told["noise in the band where nobody sings, recorded"] = part_of(
            wave * where, (found - plain)[BAND]
        )
    told["noise in the band all along, recorded"] = part_of(wave, (found - plain)[BAND])
    if model.config.noise:
        told["noise missed, recorded"] = missed_where_louder(
            (found - plain)[NOISE] - wave, wave, mixture
        )["clear_db"]
    return told


def swaps_of(model, parts: dict[str, torch.Tensor]) -> list[dict]:
    lead, second, rows = parts["lead"], parts["second"], []
    rest = parts["others"] + parts["band"]
    for begin, end in together(lead, second):
        here = slice(begin, end)
        natural = over_db(second[:, here], lead[:, here])
        for db in OVER_DB:
            raised = louder(second, decibels(db - natural), begin, end)
            found = Near(model, begin, end).separate(lead + raised + rest)
            true = [
                wave[:, here] for wave in (lead, raised, parts["others"], parts["band"])
            ]
            true = [
                wave
                for at, wave in enumerate(true)
                if at < 2 or wave.square().mean() > 1e-10  # noqa: PLR2004
            ]
            in_lead = shares(found[0], *true)
            rows.append(
                {
                    "db": db,
                    "at": [begin / RATE, end / RATE],
                    "lead": round(in_lead[0], 3),
                    "second": round(in_lead[1], 3),
                    "swapped": in_lead[1] > in_lead[0],
                }
            )
    return rows


@torch.inference_mode()
def measured(weights: Path, device: torch.device, only: str = "") -> list[dict]:
    model, step = load_model(weights, device), int(weights.stem.split("-")[1])
    listed = {
        song["song"]: song for song in json.loads(SONGS.read_text(encoding="utf-8"))
    }
    checked = {
        song["song"]: song for song in checked_songs(CHECK) if "place" not in song
    }
    learned, withheld, rooms = (
        learned_songs(weights),
        recorded_noises("testing"),
        rooms_for("testing"),
    )
    rows = [] if only == "noise" else own_effect_rows(model, step, learned)
    for number, name in enumerate(
        (*songs_for("new singers"), *songs_for("known singers"))
    ):
        if only and name not in songs_for(only):
            continue
        stems = stems_of(checked[name], listed, torch.device("cpu"))
        mixture, asked = stems.sum(0), asked_stems(checked[name])
        plain = model.separate(mixture, noise=model.config.noise)
        row = {
            "step": step,
            "song": name,
            "group": group_of(name),
            "learned": name in learned,
            "seconds": round(mixture.shape[1] / RATE, 1),
        }
        if only:
            rows.append(
                row
                | {
                    "untouched": {},
                    "percent": (
                        effect_of(model, stems, plain[: BAND + 1], number, rooms)
                        if only == "effect"
                        else {
                            key: value
                            for key, value in noise_of(
                                model, stems, plain, number, withheld
                            ).items()
                            if "missed" not in key
                        }
                    ),
                }
            )
            continue
        row["db"] = {
            STEMS_TOLD[key]: value
            for key, value in scored(stems, plain[: BAND + 1], asked).items()
        }
        row["untouched"] = {
            STEMS_TOLD[key]: ratio_db(picked(stems, TARGETS[key]), mixture)
            for key in asked
        }
        row |= {
            "went_to": went_to(stems, plain[: BAND + 1]),
            "silent_leak_db": silent_leaks(stems, plain[: BAND + 1]),
        }
        row["percent"] = (
            effect_of(model, stems, plain[: BAND + 1], number, rooms)
            if name in songs_for("effect")
            else {}
        )
        if name in songs_for("noise"):
            for key, value in noise_of(model, stems, plain, number, withheld).items():
                row["db" if "missed" in key else "percent"][key] = value
        rows.append(row)
        del stems, mixture, plain
    probe = SimpleNamespace(check=checked, listed=listed)
    for name in () if only else songs_for("swaps"):
        passages = swaps_of(model, front_parts(name, probe))
        rows.append(
            {
                "step": step,
                "song": name,
                "group": group_of(name),
                "learned": name in learned,
                "passages": passages,
            }
        )
    return rows


def told_rows(run: str, rows: list[dict]) -> list[dict]:
    held = defaultdict(list)
    for row in rows:
        if row["learned"]:
            continue
        for unit in ("db", "percent"):
            for stem, value in row.get(unit, {}).items():
                held[row["group"], stem, unit].append(
                    (
                        row["song"],
                        max(value, FLOOR_DB) if stem in STEMS_TOLD.values() else value,
                        row["seconds"],
                        row["untouched"].get(stem),
                    )
                )
        for db in OVER_DB if row.get("passages") else ():
            here = [passage for passage in row["passages"] if passage["db"] == db]
            long = [passage["at"][1] - passage["at"][0] for passage in here]
            held[row["group"], f"swapped, second voice {db:+d} dB", "percent"].append(
                (
                    row["song"],
                    100 * float(np.mean([passage["swapped"] for passage in here])),
                    sum(long),
                    None,
                )
            )
    told = []
    for (group, stem, unit), found in held.items():
        shared = [
            value
            for song, value, _, _ in found
            if song not in songs_for("learned by the old run")
        ]
        names, values, seconds, untouched = zip(*found, strict=False)
        told.append(
            {
                "run": run,
                "step": rows[0]["step"],
                "group": group,
                "stem": stem,
                "unit": unit,
                "value": round(float(np.mean(values)), 2),
                "by_seconds": round(float(np.average(values, weights=seconds)), 2),
                "untouched": (
                    round(
                        float(np.mean([max(value, FLOOR_DB) for value in untouched])), 2
                    )
                    if untouched[0] is not None
                    else None
                ),
                "songs": names,
                "without_what_the_old_run_learned": (
                    round(float(np.mean(shared)), 2) if shared else None
                ),
                "songs_without": len(shared),
            }
        )
    return told


def add(path: Path, rows: list[dict]) -> None:
    with path.open("a", encoding="utf-8", newline="\n") as file:
        file.writelines(json.dumps(row) + "\n" for row in rows)


def measure(weights: Path, only: str = "") -> None:
    keep_to(CARD_GIB)
    torch.set_float32_matmul_precision("high")
    begun = time.time()
    rows = measured(weights, torch.device("cuda"), only)
    run = weights.parent
    add(run / "curve-songs.jsonl", rows)
    add(run / "curve.jsonl", told_rows(run.name, rows))
    say(
        time.strftime("%H:%M:%S"),
        run.name,
        rows[0]["step"],
        f"{time.time() - begun:.0f} s, at most"
        f" {torch.cuda.max_memory_reserved() / 2**30:.2f} GiB of the card",
        flush=True,
    )


def waiting(runs: list[Path], tried: dict) -> tuple[str, Path] | None:
    for run in runs:
        curve, full = (
            {row["step"] for row in rows_of(run / name)}
            for name in ("curve.jsonl", "check.jsonl")
        )
        for path in sorted(run.glob("weights-*.pt")):
            step = int(path.stem.split("-")[1])
            for what, asked in (
                ("curve", step not in LEFT_OUT and step not in curve),
                ("full", run == runs[0] and step in FULL and step not in full),
            ):
                if (
                    asked
                    and tried[what, path] < TRIES
                    and time.time() - path.stat().st_mtime > LOOK_SECONDS
                ):
                    return what, path
    return None


def has_room() -> bool:
    asked = {"physical": RAM_GIB, "commit": PROMISED_GIB}
    return free_gib() >= NEED_GIB and all(
        place["free"] >= asked[name] for name, place in memory().items()
    )


def errand(folder: Path) -> tuple[str, Path] | None:
    ended = {
        row["step"] for row in rows_of(folder / "cost.jsonl") if row["what"] == "errand"
    }
    return next(
        (
            ("errand", Path(row["name"]))
            for row in rows_of(folder / "errands.jsonl")
            if row["name"] not in ended
        ),
        None,
    )


def command_of(what: str, path: Path, folder: Path) -> list[str]:
    if what == "errand":
        return command_of_module(
            *next(
                row["command"]
                for row in rows_of(folder / "errands.jsonl")
                if row["name"] == path.name
            )
        )
    if what == "curve":
        return command_of_module("curve_points", str(folder), "--weights", str(path))
    return command_of_module(
        "check",
        str(path.parent),
        "--steps",
        str(int(path.stem.split("-")[1])),
        "--gib",
        str(CARD_GIB),
    )


def follow(folder: Path, runs: list[Path]) -> None:
    tried = defaultdict(int)
    while not (folder / "END").exists():
        found = waiting(runs, tried) or errand(folder)
        if found is None and LAST in {
            row["step"] for row in rows_of(runs[0] / "check.jsonl")
        }:
            return
        if found is None or not has_room():
            time.sleep(LOOK_SECONDS)
            continue
        what, path = found
        tried[found] += 1
        begun, step = time.time(), (
            path.name if what == "errand" else int(path.stem.split("-")[1])
        )
        with (folder / "readings.log").open("a", encoding="utf-8") as told:
            ended = subprocess.run(  # noqa: S603
                command_of(what, path, folder),
                stdout=told,
                stderr=told,
                env=surroundings(),
                creationflags=CREATE_NO_WINDOW,
                check=False,
            ).returncode
        add(
            folder / "cost.jsonl",
            [
                {
                    "what": what,
                    "run": path.parent.name,
                    "step": step,
                    "begun": time.strftime("%H:%M:%S", time.localtime(begun)),
                    "seconds": round(time.time() - begun),
                    "ended": ended,
                }
            ],
        )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "The curve of a run: at every kept age the same songs of new singers and"
            " of known ones, which the run does not learn from, and songs with two"
            " voices for the swapped roles, all named in curve_points.settings.json."
            " One row per age, group and stem goes to curve.jsonl of the run's folder,"
            " one per song to curve-songs.jsonl. With --follow it waits for new"
            " weights of the runs, the first run first, and reads one age at a time in"
            f" at most {CARD_GIB:.0f} GiB of the card, and begins only where"
            f" {NEED_GIB:.1f} are free, by the rule of card.py. The first run is also"
            f" read whole with check.py at {', '.join(f'{step:,}' for step in FULL)}."
            " Commands of errands.jsonl in the folder, each a name and a command, that"
            " is a module of this folder and its arguments, run once each when nothing"
            " is left to read. A file END in the folder ends it."
        )
    )
    parser.add_argument(
        "folder", type=Path, help="folder of readings.log, cost.jsonl and errands.jsonl"
    )
    parser.add_argument(
        "--weights", type=Path, help="read these weights and nothing else"
    )
    parser.add_argument(
        "--only",
        choices=("effect", "noise"),
        default="",
        help=(
            "with --weights: only the rows of the effect, or only where a laid noise"
            " goes"
        ),
    )
    parser.add_argument("--follow", type=Path, nargs="+")
    args = parser.parse_args(argv)
    run_idle()
    if args.weights:
        measure(args.weights, args.only)
        return
    follow(args.folder, args.follow)


if __name__ == "__main__":
    main()
