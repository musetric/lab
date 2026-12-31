# ruff: noqa: PLC0415
from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from musetric_toolkit.denoise_audio.audio_io import decoded, digest, save_layer
from musetric_toolkit.denoise_audio.parameters import RATE
from musetric_toolkit.multitracks import trial
from musetric_toolkit.multitracks.project_songs import looked_at_twice
from musetric_toolkit.multitracks.project_tables import (
    LEARNING,
    NOISE,
    TESTING,
    Dataset,
)

if TYPE_CHECKING:
    from collections.abc import Iterator

TRAIN, AUDIO = Path("tools") / "train", Path("audio")
CUTS = AUDIO / "first-training" / "cleaner" / "songs-1"
TOLD = ("seconds", "floor_known_s", "floor_not_known_s", "made_silent_s")
ONE_STEP_OF_16_BITS = 256


@dataclass(frozen=True)
class Cut:
    track: str
    song: str
    stem: str
    run: dict
    layer: str
    looked_at: bool

    @property
    def voice(self) -> str:
        return f"{self.song}.{self.stem}"

    @property
    def archived(self) -> str:
        return self.run["layers"]["cleaned"]["sha256"]

    @property
    def measured(self) -> int | None:
        return max(
            (check["cleaned"]["max"] for check in self.run.get("render_checks") or ()),
            default=None,
        )

    @property
    def strays(self) -> bool:
        return (self.measured or 0) > ONE_STEP_OF_16_BITS


def run_of(row: dict, twice: str) -> dict:
    counted = row.get("joint_assessment") or {}
    runs = {
        run["trial_id"]: run
        for run in row["noise_replays"]
        if not twice or run["layers"]["cleaned"]["sha256"] == twice
    }
    key = counted.get("trial_id")
    if twice and runs and key not in runs:
        key = next(iter(runs))
    if key not in runs:
        raise ValueError(f"{row['id']}: the dataset does not hold its chosen cut")
    return runs[key]


def chosen(data: Dataset) -> Iterator[Cut]:
    for key, row in data.processing.items():
        if key not in data.stems:
            continue
        counted = (row.get("joint_assessment") or {}).get("counted")
        twice = looked_at_twice(data, key)
        side = data.usage[NOISE, key]["side"]
        if not (counted or twice) or side not in (LEARNING, TESTING):
            continue
        run = run_of(row, twice)
        song, stem = data.tracks[key]["recording"], data.stems[key]
        layer = f"less-headphones/{song}/{stem}" if run.get("headphone_id") else ""
        yield Cut(key, song, stem, run, layer, bool(twice))


def replayed(root: Path, project: Path, cut: Cut) -> dict:
    folder = project / CUTS / cut.song / cut.stem
    if (folder / "cut.json").is_file():
        return json.loads((folder / "cut.json").read_text(encoding="utf-8"))
    part = folder.with_name(f"{cut.stem}.part")
    if part.exists():
        shutil.rmtree(part)
    part.parent.mkdir(parents=True, exist_ok=True)
    report = trial.replay(root, cut.run["trial_id"], part, flac=True)
    was = part / "as-it-was.flac"
    if cut.layer:
        cleaned, taken = (
            decoded(part / name, RATE)[0] for name in ("cleaned.flac", "taken.flac")
        )
        source = project / AUDIO / cut.layer / f"{cut.track}.flac"
        source.parent.mkdir(parents=True, exist_ok=True)
        save_layer(source, cleaned + taken, RATE, flac=True)
    else:
        (source,) = (project / AUDIO / "stems" / cut.song).glob(f"{cut.stem}.*")
    shutil.copyfile(source, was)
    told = {
        "commit": report["recorded_profile"],
        "file": source.resolve().as_posix(),
        "trial": report["trial_id"],
        "archive_match": report["archive_match"],
        "sha256": digest(part / "cleaned.flac"),
        "told": {
            name: report["analysis"][name]
            for name in TOLD
            if name in report["analysis"]
        },
    }
    (part / "cut.json").write_text(
        json.dumps(told, indent=1) + "\n", encoding="utf-8", newline="\n"
    )
    part.rename(folder)
    return told


def word(data: Dataset, cut: Cut, told: dict) -> dict:
    leakage = data.processing[cut.track]["leakage"]
    return {
        "song": cut.song,
        "stem": cut.stem,
        "noise": "not asked",
        "headphones": "not known",
        "of": data.tracks[cut.track]["sha256"],
        "file": told["sha256"],
        "how": [f"the published trial {told['trial']}"],
        "why": f"{leakage['group']}, headphones {leakage['headphones']}",
        "by": "the dataset",
        "at": time.strftime("%Y-%m-%d %H:%M"),
    }


def looks(cut: Cut, told: dict) -> list[dict]:
    from musetric_toolkit.stem_training.review import GOOD, LOOKERS

    return [
        {
            "song": cut.song,
            "stem": cut.stem,
            "sound": told["sha256"],
            "commit": told["commit"],
            "by": looker,
            "verdict": GOOD,
            "looked_at": cut.archived,
            "archive_match": told["archive_match"],
            "largest_known_difference": cut.measured,
        }
        for looker in LOOKERS
    ]


def pointed(held: list[dict], cuts: list[tuple[Cut, dict]]) -> list[dict]:
    made = {cut.archived: told["sha256"] for cut, told in cuts}
    return [
        (
            {**row, "of": made[archived], "archived": archived}
            if (archived := row.get("archived", row.get("of"))) in made
            else row
        )
        for row in held
    ]


def lines(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
        newline="\n",
    )


def listed(path: Path, rows: object) -> None:
    path.write_text(
        json.dumps(rows, indent=1, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def of_this_dataset(root: Path, project: Path) -> None:
    told = project / "project.json"
    if not told.is_file():
        raise ValueError(f"{project} is not a project: no project.json")
    tables = json.loads(told.read_text(encoding="utf-8"))["tables"]
    if changed := [name for name, sha in tables.items() if digest(root / name) != sha]:
        raise ValueError(
            f"The dataset has changed since the project was written, write it anew: "
            f"{', '.join(changed)}"
        )


def cut_voices(
    root: Path, project: Path, voices: list[str] | None = None
) -> list[tuple[Cut, dict]]:
    from musetric_toolkit.stem_training.review import NOT_HEARD

    of_this_dataset(root, project)
    data = Dataset(root)
    cuts = list(chosen(data))
    if unknown := set(voices or ()) - {cut.voice for cut in cuts}:
        raise ValueError(
            f"The dataset counts no cut that teaches or tests for "
            f"{', '.join(sorted(unknown))}"
        )
    made = []
    for cut in cuts:
        if cut.strays:
            logging.warning(
                "%s, %s: refused. A replay strayed %d steps of 24 bits from the "
                "archived sound, and %d are allowed. Nobody has judged that sound",
                cut.voice,
                cut.run["trial_id"],
                cut.measured,
                ONE_STEP_OF_16_BITS,
            )
            continue
        there = (project / CUTS / cut.song / cut.stem / "cut.json").is_file()
        if not there and voices and cut.voice not in voices:
            continue
        told = replayed(root, project, cut)
        logging.info(
            "%s, %s: %s",
            cut.voice,
            told["trial"],
            "the archived sound" if told["archive_match"] else "not the archived bytes",
        )
        made.append((cut, told))
    folder = project / CUTS
    folder.mkdir(parents=True, exist_ok=True)
    lines(
        folder / "words.jsonl",
        [word(data, cut, told) for cut, told in made if not cut.layer],
    )
    seen = [(cut, told) for cut, told in made if cut.looked_at]
    lines(folder / "looked-at.jsonl", [look for one in seen for look in looks(*one)])
    listed(
        project / TRAIN / "accepted_cuts.json",
        {
            "versions": [
                {"commit": commit, NOT_HEARD: "both technical checks of the dataset"}
                for commit in dict.fromkeys(told["commit"] for _, told in seen)
            ]
        },
    )
    held = project / TRAIN / "held_seconds.json"
    listed(held, pointed(json.loads(held.read_text(encoding="utf-8")), made))
    return made


def main_cli(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Replay the noise cuts that the dataset counts as clean or that passed "
            "both of its checks, for the voices that teach or test the noise "
            "network, and write what the lesson asks about them."
        )
    )
    parser.add_argument("dataset", type=Path)
    parser.add_argument(
        "project", type=Path, help="the folder that the project command wrote"
    )
    parser.add_argument(
        "--voices", nargs="+", help="only these, as r0054.dry_lead; the rest later"
    )
    parser.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default=os.environ.get("MUSETRIC_DENOISE_DEVICE", "cpu"),
    )
    parser.add_argument(
        "--log-level", default="info", choices=["debug", "info", "warn", "error"]
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=args.log_level.upper(), format="%(message)s")
    os.environ["MUSETRIC_DENOISE_DEVICE"] = args.device
    made = cut_voices(
        args.dataset.resolve(strict=True),
        args.project.resolve(strict=True),
        args.voices,
    )
    exact = sum(told["archive_match"] for _, told in made)
    logging.info(
        "%d voices cut, %d of them to the byte as archived. The others differ by "
        "what another device or library rounds. Nobody has looked at these files",
        len(made),
        exact,
    )


if __name__ == "__main__":
    main_cli()
