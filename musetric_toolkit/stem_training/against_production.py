from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional

from musetric_toolkit.stem_training.check import (
    CHECK,
    DATA,
    FLOOR_DB,
    SONGS,
    TARGETS,
    VOICELESS,
    asked_of,
    picked,
    scored,
    singers_of,
    stems_of,
)
from musetric_toolkit.stem_training.manifest import WORKSPACE, say
from musetric_toolkit.stem_training.separate import learned_songs, load_model
from musetric_toolkit.stem_training.song_unet import RATE, lowest_to_the_band

TOLD = DATA / "first-training" / "production.jsonl"
PRODUCTION = WORKSPACE / "models" / "mel-band-roformer-duality-kara2-student"
WINDOW = 441 * 1099
STEP = 8 * RATE
ASKED = {
    "instrumental": ("instrumental",),
    "voices": ("voices", "instrumental"),
    "lead+fx": ("lead", "lead+fx"),
    "harmony+backing": ("harmony", "backing", "harmony+backing"),
}


def names_of(asked: list[str]) -> list[str]:
    return [name for name, any_of in ASKED.items() if set(any_of) & set(asked)]


def load_production(device: torch.device) -> torch.nn.Module:
    import yaml  # noqa: PLC0415
    from safetensors.torch import load_file  # noqa: PLC0415

    from musetric_toolkit.separate_audio.roformer.lead_backing_roformer import (  # noqa: PLC0415
        LeadBackingRoformer,
    )

    model = LeadBackingRoformer(
        **yaml.safe_load((PRODUCTION / "config.yaml").read_text(encoding="utf-8"))[
            "model"
        ]
    )
    model.load_state_dict(load_file(PRODUCTION / "model.safetensors"))
    return model.eval().to(device)


@torch.inference_mode()
def by_production(
    model: torch.nn.Module, mixture: torch.Tensor
) -> dict[str, torch.Tensor]:
    length = mixture.shape[1]
    padded = functional.pad(mixture, (0, WINDOW))
    rise = torch.linspace(0.001, 1, WINDOW - STEP, device=mixture.device)
    fade = torch.cat((rise, rise.new_ones(2 * STEP - WINDOW), rise.flip(0)))
    summed, weight = (
        padded.new_zeros(2, 2, length + WINDOW),
        padded.new_zeros(length + WINDOW),
    )
    for start in range(0, length, STEP):
        with torch.autocast("cuda", torch.float16):
            found = model.separate(padded[None, :, start : start + WINDOW])
        for index, name in enumerate(("vocals", "backing")):
            summed[index, :, start : start + WINDOW] += found[name][0].float() * fade
        weight[start : start + WINDOW] += fade
    voices, others = (summed[..., :length] / weight[:length]).unbind(0)
    lead, others, band = lowest_to_the_band(
        torch.stack((voices - others, others, mixture - voices)), VOICELESS
    )
    return {
        "instrumental": band,
        "voices": lead + others,
        "lead+fx": lead,
        "harmony+backing": others,
    }


def nearness(wanted: torch.Tensor, found: torch.Tensor) -> float:
    return round(
        float(
            10 * torch.log10(wanted.square().sum() / (wanted - found).square().sum())
        ),
        2,
    )


def measure_production(
    songs: list[dict], listed: dict[str, dict], device: torch.device
) -> None:
    model, rows = (load_production(device), [])
    for song in songs:
        torch.cuda.empty_cache()
        stems = stems_of(song, listed, device)
        mixture, names = (stems.sum(0), names_of(song.get("asked") or asked_of(stems)))
        found = by_production(model, mixture)
        rows.append(
            {
                "song": song["song"],
                "db": {
                    name: nearness(picked(stems, TARGETS[name]), found[name])
                    for name in names
                },
                "mixture_db": {
                    name: nearness(picked(stems, TARGETS[name]), mixture)
                    for name in names
                },
            }
        )
        say(json.dumps(rows[-1]), flush=True)
    TOLD.write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8", newline="\n"
    )


def compare(
    weights: Path, songs: list[dict], listed: dict[str, dict], device: torch.device
) -> None:
    production = {
        row["song"]: row
        for row in map(json.loads, TOLD.read_text(encoding="utf-8").splitlines())
    }
    learned_from, model, held = (
        learned_songs(weights),
        load_model(weights, device),
        {},
    )
    singers = singers_of(learned_from, songs)
    for song in songs:
        stems = stems_of(song, listed, device)
        group = (
            "learned"
            if song["song"] in learned_from
            else "known singer" if song["singer"] in singers else "new singer"
        )
        beside = production[song["song"]]
        ours = scored(stems, model.separate(stems.sum(0)), list(beside["db"]))
        cells = []
        for name, value in ours.items():
            row = [
                max(told, FLOOR_DB)
                for told in (value, beside["db"][name], beside["mixture_db"][name])
            ]
            for among in {group, "learned" if group == "learned" else "unseen"}:
                held.setdefault((among, name), []).append(row)
            cells.append("{} {:+.1f} / {:+.1f} ({:+.1f})".format(name, *row))
        say(f"{song['song']:<4} {group:<13} " + "  ".join(cells), flush=True)
    say("\nmean dB near the truth, ours / production's (the untouched mixture)")
    for (group, name), rows in sorted(held.items()):
        rows = np.array(rows)  # noqa: PLW2901
        ours, theirs, mixture = rows.mean(0)
        say(
            f"{group:<13} {name:<16} {ours:+6.2f} / {theirs:+6.2f} ({mixture:+6.2f}), ours ahead in {int((rows[:, 0] > rows[:, 1]).sum())} of {len(rows)}"  # noqa: E501
        )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Put weights of a run beside the production model on "
            "the songs of check_songs.json: how near the "
            "instrumental, all voices, the lead with its effects, "
            "and harmony with backing are to the true ones, in "
            "dB, apart for songs the run learned from and songs "
            "it did not. The production model is only scored "
            "against the same truth, once; nothing learns from it "
            "and it judges nothing."
        )
    )
    parser.add_argument(
        "weights", type=Path, nargs="?", help="weights kept by a run, inside its folder"
    )
    parser.add_argument(
        "--measure-production",
        action="store_true",
        help=f"separate the songs with the production model first and "
        f"write {TOLD.name}; needs the environment of the lab, the rest does not",
    )
    args = parser.parse_args(argv)
    device = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.42)
    listed = {
        song["song"]: song for song in json.loads(SONGS.read_text(encoding="utf-8"))
    }
    songs = json.loads(CHECK.read_text(encoding="utf-8"))
    if args.measure_production:
        measure_production(songs, listed, device)
    if args.weights:
        compare(args.weights, songs, listed, device)


if __name__ == "__main__":
    main()
