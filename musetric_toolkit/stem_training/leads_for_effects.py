from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from musetric_toolkit.stem_training.manifest import say, setting
from musetric_toolkit.stem_training.reverb import samples, steepest_fall


def without_a_return(songs: list[dict]) -> list[dict]:
    return [
        song
        for song in songs
        if "dry_lead" in song["stems"]
        and (not song.get("rooms"))
        and (not song.get("wet"))
    ]


def sieved(
    songs: list[dict], falls: dict[str, float], seen: dict[str, str]
) -> tuple[list[dict], list[dict], float]:
    line = statistics.median(falls[song["song"]] for song in songs if song.get("dry"))
    stay, go = ([], [])
    for song in without_a_return(songs):
        name = song["song"]
        fall = round(falls[name], 1)
        if song.get("dry"):
            stay.append(
                {"song": name, "why": "dry by the owner's ear", "fall_db": fall}
            )
        elif falls[name] >= line and name not in seen:
            stay.append(
                {"song": name, "why": "falls as steeply as a dry lead", "fall_db": fall}
            )
        else:
            go.append(
                {
                    "song": name,
                    "why": seen.get(name, "falls more slowly than the middle dry lead"),
                    "fall_db": fall,
                }
            )
    return (stay, go, line)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "The leads that a trial may lay an effect over: those "
            "the owner calls dry, and of those nobody has "
            "judged the ones that fall within 96 ms as steeply as "
            "the middle one of the dry, by the measure of round "
            "31, and that show no tail after a word. A sieve for "
            "a trial and no label: it hears a strong reverb and "
            "misses many a faint one."
        )
    )
    parser.add_argument("--list", type=Path, required=True, help="the songs of the run")
    parser.add_argument(
        "--root",
        type=Path,
        required=True,
        help="the folder with the data of all rounds",
    )
    parser.add_argument("--ffmpeg", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    songs = json.loads(args.list.read_text(encoding="utf-8"))
    falls = {
        song["song"]: steepest_fall(
            samples(args.ffmpeg, args.root / song["stems"]["dry_lead"]["file"])
        )
        for song in songs
        if song.get("dry") or song in without_a_return(songs)
    }
    stay, go, line = sieved(
        songs,
        falls,
        setting(
            "leads_for_effects",
            "tail seen",
            "the leads whose tail was seen though no fall told of it, with the reason",
        ),
    )
    args.out.write_text(
        "[\n" + ",\n".join(" " + json.dumps(row) for row in stay) + "\n]\n",
        encoding="utf-8",
        newline="\n",
    )
    say(
        f"line at {line:.1f} dB; {len(stay)} stay, {sum(row['why'].startswith('dry') for row in stay)} of them dry; {len(go)} go"  # noqa: E501
    )
    for row in sorted(go, key=lambda row: row["fall_db"]):
        say(row["song"], row["fall_db"], row["why"])


if __name__ == "__main__":
    main()
