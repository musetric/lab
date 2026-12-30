from __future__ import annotations

import argparse
import json
from pathlib import Path

from musetric_toolkit.stem_sources.output import emit


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Write the round's sources.json from the chosen places "
            "and the clips built from them, and into the data "
            "folder the list of places as the training reads them, "
            "answers still empty."
        )
    )
    parser.add_argument("places", type=Path)
    parser.add_argument("data", type=Path, help="the round's data folder")
    parser.add_argument("round", type=Path, help="the round's folder in the repository")
    args = parser.parse_args()
    chosen = json.loads(args.places.read_text(encoding="utf-8"))
    clips = json.loads((args.data / "work" / "clips.json").read_text(encoding="utf-8"))
    page = [place for place in chosen["page"] if place["id"] in clips]
    if len(page) != len(chosen["page"]):
        raise SystemExit("not every place has its clip")
    songs = {}
    for place in page:
        songs.setdefault(
            place["name"],
            {
                key: place[key]
                for key in (
                    "name",
                    "author",
                    "title",
                    "album",
                    "page",
                    "licence",
                    "from",
                    "path",
                    "sha256",
                    "part",
                    "named",
                )
            }
            | {
                "mix": clips[place["id"]]["mix"],
                "mix_sha256": clips[place["id"]]["mix_sha256"],
                "mix_gain_db": clips[place["id"]]["mix_gain_db"],
            },
        )
    sources = {
        "round": "round-10",
        "data_folder": f"tmp/separation/from-scratch/{args.data.name}",
        "written_on": "2026-12-25",
        "fields": {
            "songs[].path": "the file as fetched, from tmp/separation/from-scratch",
            "songs[].sha256": "of that file",
            "songs[].mix": "the whole mix as FLAC at 44.1 kHz, from the data folder",
            "songs[].mix_gain_db": "the gain it was written with, so that it does not clip",  # noqa: E501
            "songs[].part": "learn or check, by the author's name",
            "places[].clip": "seconds in the song",
            "places[].start_sample": "the first sample of the clip in the mix, 44.1 kHz",  # noqa: E501
            "places[].place": "seconds in the song where the voice was heard",
            "places[].kind": "new: only 40,000 steps hear a voice; old: 20,000 too",
            "places[].level_db": (
                "the voice stems of 40,000 steps against the mean power " "of the song"
            ),
            "places[].proven": "the song's own voice files are silent through the clip",
            "places[].gain_db": (
                "of the clip of the song and of what the network took " "for a voice"
            ),
        },
        "songs": list(songs.values()),
        "places": [
            {
                key: place[key]
                for key in (
                    "id",
                    "name",
                    "kind",
                    "place",
                    "clip",
                    "level_db",
                    "before_db",
                    "proven",
                )
            }
            | {
                key: clips[place["id"]][key]
                for key in (
                    "start_sample",
                    "samples",
                    "gain_db",
                    "song_sha256",
                    "heard_sha256",
                )
            }
            for place in page
        ],
    }
    (args.round / "sources.json").write_text(
        json.dumps(sources, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    training = [
        {
            "place": place["id"],
            "file": f"{args.data.name}/{clips[place['id']]['mix']}",
            "sha256": clips[place["id"]]["mix_sha256"],
            "start": place["clip"][0],
            "end": place["clip"][1],
            "part": place["part"],
            "proven": place["proven"],
            "answer": None,
        }
        for place in page
    ]
    (args.data / "work" / "places-for-training.json").write_text(
        json.dumps(training, indent=1) + "\n", encoding="utf-8"
    )
    emit(f"{len(page)} places, {len(songs)} songs")


if __name__ == "__main__":
    main()
