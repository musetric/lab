from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

from musetric_toolkit.stem_sources.locations import STEM_PROJECT
from musetric_toolkit.stem_sources.output import emit

ROOT = STEM_PROJECT
WANTED, OF_A_SONG, OF_AN_AUTHOR, PROVEN = (60, 3, 4, 5)
QUIET_DB = -35.0
LONGEST_SONG = 420.0
WE_LACK = re.compile(
    (
        "trombone|clarinet|oboe|bassoon|steel|sax|horn|trumpet|"
        "brass|theremin|vocoder|talk "
        "?box|(lead|solo).{0,9}(synth|moog)|moog|synth lead"
    ),
    re.I,
)


def digest(text: str) -> str:
    return sha256(text.encode("utf-8")).hexdigest()


def author_key(name: str) -> str:
    return re.sub("^the ", "", re.sub("[_\\s]+", " ", name.lower()).strip())


def musicians(author: str) -> list[str]:
    return [
        author_key(name)
        for name in re.split(
            (
                "\\s*(?:&|,|;|\\+|/|\\bfeat\\b\\.?|\\bft\\b\\.?|\\bfeaturing\\b|\\"
                "bwith\\b|\\bvs\\b\\.?|\\band\\b)\\s*"
            ),
            author,
            flags=re.I,
        )
        if author_key(name)
    ] or [author_key(author)]


def circles(authors: set[str]) -> dict[str, str]:
    leader = {}

    def root(name: str) -> str:
        while leader.setdefault(name, name) != name:
            name = leader[name]
        return name

    for author in sorted(authors):
        first, *others = map(root, musicians(author))
        for other in others:
            leader[max(first, root(other))] = first = min(first, root(other))
    return {author: root(musicians(author)[0]) for author in authors}


def part_of(circle: str, learned: set[str]) -> str:
    return (
        "check"
        if circle not in learned and int(digest(circle), 16) % 3 == 0
        else "learn"
    )


def variety(track: dict) -> int:
    named = " ".join([*track["named"], track["title"] or "", track.get("album") or ""])
    return 0 if WE_LACK.search(named) else 1 if track["named"] else 2


def apart(place: dict, taken: list[dict]) -> bool:
    return all(
        place["clip"][1] <= other["clip"][0] or place["clip"][0] >= other["clip"][1]
        for other in taken
        if other["name"] == place["name"]
    )


def by_turns(places: list[dict], taken: list[dict], wanted: int) -> list[dict]:
    chosen, queues = (list(taken), defaultdict(list))
    for place in sorted(places, key=lambda place: -place["level_db"]):
        queues[author_key(place["author"])].append(place)
    while len(chosen) < wanted and any(queues.values()):
        turn = []
        for author, queue in queues.items():
            while queue:
                place = queue.pop(0)
                if (
                    apart(place, chosen)
                    and sum(other["name"] == place["name"] for other in chosen)
                    < OF_A_SONG
                    and (
                        sum(author_key(other["author"]) == author for other in chosen)
                        < OF_AN_AUTHOR
                    )
                ):
                    turn.append(place)
                    break
        turn.sort(
            key=lambda place: (
                place["variety"] if place["kind"] == "old" else 0,
                -place["level_db"],
            )
        )
        if not turn:
            break
        chosen += turn[: wanted - len(chosen)]
    return chosen


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Choose the places of a page by the rule of "
            "rounds/round-10/README.md: new errors first, then old "
            "ones, authors in turns, and a few places that the "
            "song's own files prove."
        )
    )
    parser.add_argument("places", type=Path, nargs="+")
    parser.add_argument("--tracks", type=Path, nargs="+", required=True)
    parser.add_argument(
        "--left-out",
        type=Path,
        help="JSON object of track names and why each is left out",
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    tracks = {
        track["name"]: track
        for path in args.tracks
        for track in json.loads(path.read_text(encoding="utf-8"))
    }
    left_out = (
        json.loads(args.left_out.read_text(encoding="utf-8")) if args.left_out else {}
    )
    circle = circles(
        {track["author"] for track in tracks.values()}
        | {
            song["singer"]
            for song in json.loads(
                (ROOT / "tools/train/songs.json").read_text(encoding="utf-8")
            )
        }
    )
    learned = {
        circle[song["singer"]]
        for song in json.loads(
            (ROOT / "tools/train/songs.json").read_text(encoding="utf-8")
        )
    }
    places = [
        place
        for path in args.places
        for place in json.loads(path.read_text(encoding="utf-8"))
        if place["kind"] != "mended"
        and place["name"] not in left_out
        and (place["seconds"] <= LONGEST_SONG)
    ]
    for place in places:
        place["variety"] = variety(tracks[place["name"]])
        place["part"] = part_of(circle[place["author"]], learned)
    proven = [place for place in places if place.get("proven")]
    unheard = [
        place
        for place in places
        if "proven" not in place
        and (
            tracks[place["name"]].get("instrumental")
            or (
                place["kind"] == "new"
                and place["elsewhere_db"] is not None
                and (place["elsewhere_db"] < QUIET_DB)
            )
        )
    ]
    best = {}
    for place in sorted(proven, key=lambda place: -place["level_db"]):
        best.setdefault(place["name"], place)
    tests = list(best.values())[:PROVEN]
    chosen = by_turns(
        [place for place in unheard if place["kind"] == "new"], [], WANTED - len(tests)
    )
    chosen = by_turns(
        [place for place in unheard if place["kind"] == "old"],
        chosen,
        WANTED - len(tests),
    )
    page = [{**place, "proven": False} for place in chosen] + tests
    page.sort(key=lambda place: digest(f"{place['name']} {place['clip'][0]}"))
    for number, place in enumerate(page, 1):
        track = tracks[place["name"]]
        place |= {  # noqa: PLW2901
            "id": f"p{number:02d}",
            **{
                key: track.get(key)
                for key in (
                    "title",
                    "album",
                    "page",
                    "licence",
                    "from",
                    "path",
                    "sha256",
                    "named",
                    "words",
                )
            },
        }
    rest = [place for place in proven if place not in tests]
    args.out.write_text(
        json.dumps(
            {"page": page, "proven_and_not_played": rest}, ensure_ascii=False, indent=1
        )
        + "\n",
        encoding="utf-8",
    )
    emit(
        f"{len(page)} places by {len({author_key(place['author']) for place in page})} authors in {len({place['name'] for place in page})} songs; {len(proven)} places are proven by files, {len(tests)} of them played"  # noqa: E501
    )
    for what in ("kind", "part", "from", "variety"):
        emit(what, dict(Counter(place[what] for place in page)))
    emit(
        "authors in the check:",
        len(
            {author_key(place["author"]) for place in page if place["part"] == "check"}
        ),
    )
    emit(
        "named:",
        dict(
            Counter(word for place in page for word in place["named"]).most_common(25)
        ),
    )


if __name__ == "__main__":
    main()
