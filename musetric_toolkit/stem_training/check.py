from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
from torch.nn import functional

from musetric_toolkit.stem_training.examples import (
    LEAD_OVER_BAND_DB,
    Examples,
    Recipe,
    decibels,
    read_pinned,
    seconds,
)
from musetric_toolkit.stem_training.manifest import CATALOG, DATA, say, setting
from musetric_toolkit.stem_training.separate import (
    EXACT_LAST,
    keep_to,
    learned_songs,
    load_model,
    ratio_db,
    write_stems,
)
from musetric_toolkit.stem_training.song_unet import RATE, STEMS, lowest_to_the_band
from musetric_toolkit.stem_training.voice_levels import run_idle

if TYPE_CHECKING:
    from collections.abc import Collection, Mapping

SONGS = CATALOG / "songs.json"
CHECK = CATALOG / "check_songs.json"
LEAD_SIDE_DB = 5.0
TARGETS = {
    "instrumental": ("instrumental",),
    "voices": STEMS[:-1],
    "lead": ("dry_lead",),
    "lead+fx": ("dry_lead", "fx"),
    "fx": ("fx",),
    "harmony": ("double_harmony",),
    "backing": ("backing",),
    "harmony+backing": ("double_harmony", "backing"),
}
ROLES = {"lead": "dry_lead", "harmony": "double_harmony", "backing": "backing"}
OVERLAPS = ("lead", "harmony", "backing", "band")
FLOOR_DB = -20.0
VOICELESS = 4
PLACES = ("wide", "panned", "one side")


def files_of_check(song: dict) -> list[str]:
    return [name for names in song.get("tracks", {}).values() for name in names] + (
        [song["band"]] if "band" in song else []
    )


def read_track(song: dict, name: str) -> torch.Tensor:
    audio, found = read_pinned(DATA, {"file": name})
    if found != song["sha256"][name]:
        raise ValueError(f"{name} is not the file that was pinned")
    return torch.from_numpy(audio.T.copy())


def summed(waves: list[torch.Tensor]) -> torch.Tensor:
    length = max(wave.shape[1] for wave in waves)
    return sum(
        functional.pad(wave.expand(2, -1), (0, length - wave.shape[1]))
        for wave in waves
    )


def stems_of(
    song: dict,
    listed: dict[str, dict],
    device: torch.device,
    voiceless: int = VOICELESS,
) -> torch.Tensor:
    if "tracks" not in song:
        return lowest_to_the_band(
            Examples([listed[song["song"]]], DATA, Recipe(), device).plain(0).stems,
            voiceless,
        )
    waves = {
        stem: summed([read_track(song, name) for name in names])
        for stem, names in song["tracks"].items()
    }
    if "band" in song:
        lead, band = (waves["dry_lead"], read_track(song, song["band"]))
        band = band.repeat(1, -(-lead.shape[1] // band.shape[1]))[:, : lead.shape[1]]
        level = lead.square().mean().sqrt() * decibels(-LEAD_OVER_BAND_DB)
        waves["instrumental"] = band * level / band.square().mean().sqrt()
    length = max(wave.shape[1] for wave in waves.values())
    silent = torch.zeros(2, length)
    stems = torch.stack(
        [
            (
                functional.pad(waves[name], (0, length - waves[name].shape[1]))
                if name in waves
                else silent
            )
            for name in STEMS
        ]
    )
    for start, end in song.get("skip", ()):
        stems[:, :, int(seconds(start) * RATE) : int(seconds(end) * RATE)] = 0
    if "until" in song:
        stems = stems[:, :, : int(seconds(song["until"]) * RATE)]
    return lowest_to_the_band(stems.to(device), voiceless)


def moved(stems: torch.Tensor, place: str) -> torch.Tensor:
    lead = stems[0]
    one = lead.mean(0)
    if place == "wide":
        late = functional.pad(one, (int(0.012 * RATE), 0))[: len(one)] * decibels(
            -LEAD_SIDE_DB
        )
        there = torch.stack((one + late, one - late))
    else:
        there = torch.stack((one * (0.5 if place == "panned" else 0.0), one))
    return torch.cat(
        (
            (there * (lead.square().mean() / there.square().mean()).sqrt())[None],
            stems[1:],
        )
    )


def picked(stems: torch.Tensor, names: tuple[str, ...]) -> torch.Tensor:
    return stems[[STEMS.index(name) for name in names]].sum(0)


def asked_of(stems: torch.Tensor) -> list[str]:
    sounds = {
        name for name, stem in zip(STEMS, stems, strict=False) if stem.abs().max() > 0
    }
    asked = ["instrumental", "voices", "lead"]
    asked += [
        name
        for name, stem in (
            ("fx", "fx"),
            ("harmony", "double_harmony"),
            ("backing", "backing"),
        )
        if stem in sounds
    ]
    return asked


def went_to(stems: torch.Tensor, found: torch.Tensor) -> dict[str, dict[str, float]]:
    outs = {
        "lead": picked(found, ("dry_lead", "fx")),
        "harmony": picked(found, ("double_harmony",)),
        "backing": picked(found, ("backing",)),
        "band": found[-1],
    }
    rows = {}
    for role, stem in ROLES.items():
        true = stems[STEMS.index(stem)]
        if true.abs().max() > 0:
            rows[role] = {
                name: round(float((out * true).sum() / true.square().sum()), 2)
                for name, out in outs.items()
            }
    return rows


def silent_leaks(stems: torch.Tensor, found: torch.Tensor) -> dict[str, float]:
    whole = stems.sum(0).square().sum()
    leaks = {}
    for name, true, out in zip(STEMS, stems, found, strict=False):
        if true.abs().max() == 0:
            leaks[name] = round(
                float(10 * torch.log10(out.square().sum() / whole + 1e-12)), 1
            )
    return leaks


def scored(
    stems: torch.Tensor, found: torch.Tensor, asked: list[str]
) -> dict[str, float]:
    return {
        name: ratio_db(picked(stems, TARGETS[name]), picked(found, TARGETS[name]))
        for name in asked
    }


def checked_songs(path: Path) -> list[dict]:
    listed = json.loads(path.read_text(encoding="utf-8"))
    if path != CHECK:
        return listed["songs"]
    learned = setting("check", "learned", "the learned songs that are looked at too")
    placed = setting("check", "placed", "the songs whose lead is moved to other places")
    if strangers := set(placed) - {song["song"] for song in listed}:
        raise SystemExit(f"placed, but not in {path.name}: {', '.join(strangers)}")
    return (
        listed
        + [{"song": name} for name in learned]
        + [
            {**song, "place": place}
            for song in listed
            if song["song"] in placed
            for place in PLACES
        ]
    )


def belongs(song: dict, learned_from: Collection[str]) -> bool:
    if "place" in song:
        return song["song"] not in learned_from
    return "asked" in song or song["song"] in learned_from


def singers_of(learned_from: Mapping[str, dict], checked: list[dict]) -> set[str]:
    return {song["singer"] for song in learned_from.values()} | {
        song["singer"]
        for song in checked
        if song["song"] in learned_from and "singer" in song
    }


def group_of(
    song: dict, learned_from: Collection[str], singers: Collection[str]
) -> str:
    if song["song"] in learned_from:
        return "learned"
    if "place" in song:
        return f"lead {song['place']}"
    if "row" in song:
        return song["row"]
    singer = "known singer" if song["singer"] in singers else "new singer"
    return f"{singer}, " + (
        "several voices" if {"voices"} & set(song["asked"]) else "one voice"
    )


def means(rows: list[dict]) -> dict[str, dict[str, dict]]:
    held = defaultdict(lambda: defaultdict(list))
    for row in rows:
        for name, value in row["db"].items():
            held[row["group"]][name].append(
                (max(value, FLOOR_DB), max(row["mixture_db"][name], FLOOR_DB))
            )
    return {
        group: {
            name: {
                "db": round(float(np.mean([a for a, _ in pairs])), 2),
                "mixture_db": round(float(np.mean([b for _, b in pairs])), 2),
                "songs": len(pairs),
            }
            for name, pairs in names.items()
        }
        for group, names in held.items()
    }


def printed(step: int, told: dict) -> None:
    for group in sorted(told):
        cells = [
            f"{name} {cell['db']:+.1f} ({cell['mixture_db']:+.1f}, {cell['songs']})"
            for name, cell in told[group].items()
        ]
        say(f"{step:>7} {group:<29} " + "  ".join(cells), flush=True)


def pin() -> None:
    songs = json.loads(CHECK.read_text(encoding="utf-8"))
    for song in songs:
        if "tracks" in song:
            song["sha256"] = {
                name: read_pinned(DATA, {"file": name})[1]
                for name in files_of_check(song)
            }
    rows = ",\n".join("  " + json.dumps(song, ensure_ascii=False) for song in songs)
    CHECK.write_text(f"[\n{rows}\n]\n", encoding="utf-8", newline="\n")


def main(argv: list[str] | None = None) -> None:  # noqa: C901, PLR0912, PLR0915
    parser = argparse.ArgumentParser(
        description=(
            "Separate the songs of check_songs.json, which the "
            "comparison runs do not learn from, and a few learned "
            "ones, with the weights that a run kept. Prints for "
            "every group of songs the mean nearness of every stem "
            "to the true one in dB, beside it in brackets that of "
            "the untouched mixture and the number of songs. Every "
            "song goes into check.jsonl of the run's folder."
        )
    )
    parser.add_argument("run", type=Path, nargs="?", help="folder of the run")
    parser.add_argument(
        "--steps",
        help=(
            "which kept weights, by commas; all that check.jsonl "
            "does not hold yet if left out"
        ),
    )
    parser.add_argument(
        "--songs",
        help=(
            "names, by commas; all if left out; nothing is "
            "written to check.jsonl then"
        ),
    )
    parser.add_argument(
        "--list",
        type=Path,
        default=CHECK,
        help=(
            "another list of songs in the form of "
            "check_songs.json, such as "
            "rounds/wide-check/songs.json; its rows go to <folder "
            "of the list>.jsonl, and the means are told by its "
            "rows"
        ),
    )
    parser.add_argument(
        "--out", type=Path, help="folder for <song>/<stem>.flac of the last weights"
    )
    parser.add_argument(
        "--gib",
        type=float,
        help=(
            "how much of the card it may take, beside a training: "
            "the network alone is on it then, and the songs stay "
            "in RAM; half of the card if left out"
        ),
    )
    parser.add_argument(
        "--exact-last",
        action="store_true",
        help=f"{EXACT_LAST}; the rows go to check-exact.jsonl",
    )
    parser.add_argument(
        "--pin",
        action="store_true",
        help=(
            "write the SHA-256 of every file into "
            "check_songs.json, and do nothing else"
        ),
    )
    args = parser.parse_args(argv)
    if args.pin:
        return pin()
    device = torch.device("cuda")
    if args.gib:
        run_idle()
        keep_to(args.gib)
    else:
        torch.cuda.set_per_process_memory_fraction(0.5)
    torch.set_float32_matmul_precision("high")
    listed = {
        song["song"]: song for song in json.loads(SONGS.read_text(encoding="utf-8"))
    }
    checked = checked_songs(args.list)
    if args.songs:
        checked = [song for song in checked if song["song"] in args.songs.split(",")]
    told = (
        args.run
        / f"{('check' if args.list == CHECK else args.list.parent.name)}{('-exact' if args.exact_last else '')}.jsonl"  # noqa: E501
    )
    done = (
        set()
        if args.songs or not told.exists()
        else {
            (row["step"], row["song"])
            for row in map(json.loads, told.read_text(encoding="utf-8").splitlines())
        }
    )
    kept = {
        int(path.stem.split("-")[1]): path
        for path in sorted(args.run.glob("weights-*.pt"))
    }
    wanted = {int(step) for step in args.steps.split(",")} if args.steps else set(kept)
    models = {
        step: load_model(
            path, device, **{"exact_last": True} if args.exact_last else {}
        )
        for step, path in kept.items()
        if step in wanted
    }
    if args.gib:
        device = torch.device("cpu")
    learned = {step: learned_songs(kept[step]) for step in models}
    singers = {step: singers_of(songs, checked) for step, songs in learned.items()}
    rows = defaultdict(list)
    for song in checked:
        title = f"{song['song']} {song['place']}" if "place" in song else song["song"]
        asked_by = {
            step: model
            for step, model in models.items()
            if (step, title) not in done and belongs(song, learned[step])
        }
        if not asked_by:
            continue
        stems = stems_of(song, listed, device)
        song.setdefault("asked", asked_of(stems))
        if "place" in song:
            stems = moved(stems, song["place"])
        mixture = stems.sum(0)
        untouched = {
            name: ratio_db(picked(stems, TARGETS[name]), mixture)
            for name in song["asked"]
        }
        for step, model in asked_by.items():
            found = model.separate(mixture)
            rows[step].append(
                {
                    "step": step,
                    "song": title,
                    "group": group_of(song, learned[step], singers[step]),
                    "db": scored(stems, found, song["asked"]),
                    "mixture_db": untouched,
                    "went_to": (
                        went_to(stems, found)
                        if "harmony" in song["asked"] or "backing" in song["asked"]
                        else {}
                    ),
                    "silent_leak_db": (
                        silent_leaks(stems, found)
                        if song.get("truth") != "predicted"
                        else {}
                    ),
                }
            )
            if args.out and step == max(models):
                write_stems(args.out / title, found)
            del found
    for step in sorted(rows):
        if not args.songs:
            with told.open("a", encoding="utf-8", newline="\n") as file:
                file.writelines(json.dumps(row) + "\n" for row in rows[step])
        printed(step, means(rows[step]))
        for row in rows[step] if args.songs else ():
            say("   ", json.dumps(row))


if __name__ == "__main__":
    main()
