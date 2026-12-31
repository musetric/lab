from __future__ import annotations

import argparse
import csv
import json
import logging
from pathlib import Path

from musetric_toolkit.denoise_audio.audio_io import digest
from musetric_toolkit.multitracks import project_lists as lists
from musetric_toolkit.multitracks import project_songs as songs
from musetric_toolkit.multitracks.project_pauses import EVERY_VOICE
from musetric_toolkit.multitracks.project_tables import TABLES, Audio, Dataset

TRAIN, FETCH, EYES, ROUNDS = (
    Path("tools") / name for name in ("train", "fetch", "eyes", "rounds")
)
ROOMS = Path("audio") / "first-training" / "critique" / "truth"


def written(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=1, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def tabled(path: Path, columns: tuple[str, ...], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        table = csv.DictWriter(file, columns, delimiter="\t", lineterminator="\n")
        table.writeheader()
        table.writerows(rows)


def project(root: Path, output: Path, *, link: bool = False) -> dict[str, int]:
    root = root.resolve(strict=True)
    if output.exists() or output.resolve().is_relative_to(root):
        raise ValueError("Use a new directory outside the dataset")
    data = Dataset(root)
    audio = Audio(data, output / "audio")
    learned = songs.learning_songs(data, audio)
    credited = songs.authors(data)
    known = songs.people_on_both_sides(data, learned.songs)
    voices, seconds = lists.single_seconds(data)
    files = {
        TRAIN / "songs.json": learned.songs,
        TRAIN / "not_learned.json": learned.left_out,
        TRAIN / "guest_bands.json": {"without-its-voice": learned.guests},
        TRAIN / "authors.json": credited,
        FETCH / "authors.json": credited,
        TRAIN / "check_songs.json": songs.check_songs(data, audio),
        TRAIN / "second_guard.json": songs.second_guard(data),
        TRAIN / "outlook.json": songs.outlook(data),
        TRAIN / "noise_sides.json": songs.noise_sides(data, learned.songs),
        TRAIN / "held_seconds.json": lists.held_seconds(data),
        TRAIN / "held_seconds.settings.json": lists.held_seconds_settings(data),
        TRAIN / "check_loudness.settings.json": {"long held": [], "of the opera": []},
        TRAIN / "heard_clean.json": [],
        TRAIN / "owners_words.json": {"words": []},
        ROOMS / "own-noise.json": lists.rooms(data, teach=True),
        ROOMS / "testing" / "own-noise.json": lists.rooms(data, teach=False),
        TRAIN / "never_noise.json": lists.never_noise(data, audio),
        TRAIN / "never_clean.json": lists.never_clean(data),
        TRAIN
        / "moved_places.json": lists.moved(data, learned.songs, (songs.BAND,), "band"),
        TRAIN
        / "second_leads.json": lists.moved(data, learned.songs, songs.LEADS, "lead"),
        TRAIN / "bands_that_stay.json": lists.bands_that_stay(data),
        TRAIN / "clean_bands.json": lists.clean_bands(data, audio),
        TRAIN / "synthesised_tracks.json": [],
        TRAIN / "computed_stems.json": lists.computed_stems(data),
        TRAIN / "tops.json": lists.tops(data),
        EYES / "pause_names.json": lists.pause_names(data),
        EYES / "pause_marks.json": lists.pause_marks(data),
        EYES / "clean_marks.json": lists.clean_marks(data),
        EVERY_VOICE: lists.every_voice(data, audio),
        ROUNDS / "steady_noises.json": lists.steady_noises(data, audio),
        ROUNDS / "steady_noises.settings.json": lists.steady_noises_settings(data),
        EYES / "pause_noise.settings.json": lists.pause_noise_settings(data),
    }
    if missing := audio.missing():
        raise ValueError(
            f"{len(missing)} audio files are missing in the dataset: "
            + ", ".join(missing[:5])
        )
    output.mkdir(parents=True)
    for name, value in files.items():
        written(output / name, value)
    tabled(output / TRAIN / "voices-1.tsv", lists.VOICES, voices)
    tabled(output / TRAIN / "seconds-1.tsv", lists.SECONDS, seconds)
    audio.lay(link=link)
    written(
        output / "project.json",
        {
            "tables": {place: digest(root / place) for place, _ in TABLES.values()},
            "people on both sides of stem_separation": known,
        },
    )
    if known:
        logging.warning(
            "%d of the people whom the large network learns from are tested in "
            "other recordings, which are no tests of a new singer or player. "
            "project.json names the recordings of %s",
            len(known),
            "; ".join(known),
        )
    return {
        **{
            name.as_posix().removeprefix("tools/").removeprefix("audio/"): len(value)
            for name, value in files.items()
        },
        "stems": sum(len(song["stems"]) for song in learned.songs),
        "audio": len(audio.wanted),
    }


def main_cli(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Write the lists and the audio that stem_sources, denoise_audio and "
            "stem_training read, from a local copy of the dataset."
        )
    )
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path, help="a new folder outside the dataset")
    parser.add_argument(
        "--link",
        action="store_true",
        help=(
            "hard links in place of copies of the audio; a program that changes "
            "such a file changes the dataset"
        ),
    )
    parser.add_argument(
        "--log-level", default="info", choices=["debug", "info", "warn", "error"]
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=args.log_level.upper(), format="%(message)s")
    counts = project(args.dataset, args.output, link=args.link)
    for name, count in counts.items():
        logging.info("%s: %d", name, count)
    logging.info("What stays out of the songs and why: tools/train/not_learned.json")


if __name__ == "__main__":
    main_cli()
