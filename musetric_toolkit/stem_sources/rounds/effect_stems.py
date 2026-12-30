# ruff: noqa: PLR2004
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np
from scipy.signal import istft, stft

import musetric_toolkit.stem_sources.rounds.effects_check as check
from musetric_toolkit.stem_sources.output import emit
from musetric_toolkit.stem_sources.rounds import copies, overloads, role_stems

effects = check.effects
split, rebuild, albumdb = (role_stems.split, role_stems.rebuild, role_stems.albumdb)
RATE = role_stems.RATE
EFFECTS_PAGE = "effects-check"
MASK_WINDOW = 2048
SECOND_RETURN = "second-take-fx"
SOURCES = {
    "page answer": (
        "What the listener chose for the track on the page of "
        "rounds/effects-check, or, for a voice alone, his yes "
        'to "one voice, dry without fx".'
    ),
    "effect answers": (
        "The track is fx by the way it was made "
        "(rounds/effects). The owner said yes to both questions "
        "about it: it is only the reverb or echo of the lead, "
        "and with it the song sounds natural."
    ),
    "split return": (
        "On the page fx held the reverb of both takes. The part "
        "that belongs to the second take goes with that take, "
        "as split_return says."
    ),
}
SILENCED = {
    "silenced": (
        "He hears a voice in the track at the places under "
        "silenced of its song, and it cannot be taken out of "
        "them. They are in no stem, so the rest of the track is "
        "an instrumental without voice."
    )
}
SILENCED_RULE = (
    "Every stem of the song is silent from from to to, with "
    "the reason under why: all tracks fade out linearly "
    "over the first 50 ms of the place and in over its last "
    "50 ms. The song keeps its length and its times."
)
FADE = role_stems.split.LOUD_CROSSFADE
START_RULE = (
    "A song with a start begins there: what lies before it "
    "is in no stem, and every time of the song counts from "
    "it."
)
SPLIT_RULE = f"One impulse response of 3 s for each take, both fitted at once to the published wet voice over its loudest minute, says what of the reverb each take makes: all of the response but its direct part. What the two responses leave unexplained is divided between them in every moment and band (windows of {MASK_WINDOW} samples) as the powers of the two parts are there, so that lead, fx and double_harmony still add up to the published wet voice."  # noqa: E501
LEVEL = (
    "The level of the page: every track at the gains of "
    "rounds/effects-check/plan.json and the one gain of its "
    "song, level.gain_db of records.json there, which "
    "brings the sum of the song's tracks to -24 LUFS, or "
    "less where a true peak of -3 dBTP limits it. No other "
    "gain."
)


@dataclass(frozen=True)
class Page:
    song: check.Song
    clip: dict
    start: int
    silenced: tuple[tuple[int, int], ...] = ()

    @property
    def tools(self):
        return self.song.tools

    @cached_property
    def gain(self) -> float:
        return 10 ** (self.clip["gain"]["db"] / 20)

    @cached_property
    def tracks(self) -> dict[str, np.ndarray]:
        tracks = check.song_tracks(self.song)[0]
        if "effect" in self.song.plan and "voices" in self.song.effect_plan:
            tracks["fx"], tracks[SECOND_RETURN] = split_return(
                tracks["fx"], *self.song.voices_and_returns[1]
            )
        return {
            name: self.with_silences(samples[self.start :]) * self.gain
            for name, samples in tracks.items()
        }

    def with_silences(self, samples: np.ndarray) -> np.ndarray:
        kept = np.ones((len(samples), 1))
        for first, last in self.silenced:
            fade = np.linspace(1, 0, FADE)[:, None]
            kept[first:last] = np.concatenate(
                [fade, np.zeros((last - first - 2 * FADE, 1)), fade[::-1]]
            )
        return samples * kept

    def audio(self, clip: dict, track: dict, length: int) -> np.ndarray:
        return self.tracks[track["name"]][:length]

    def source(self, clip: dict, source: dict) -> np.ndarray:
        return self.song.source(source["planned"])[self.start :] * self.gain

    def heard(self) -> np.ndarray:
        folder = self.song.args.page / "clips" / check.folder_of(self.song.plan)
        heard = sum(
            effects.decoded(self.tools, folder / f"{name}.flac")
            for name in self.clip["heard"]
        )[self.start :]
        return self.with_silences(heard)


def split_return(
    whole: np.ndarray, first: np.ndarray, second: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    shapes = {"fs": RATE, "nperseg": MASK_WINDOW}
    powers = [np.abs(stft(part, axis=0, **shapes)[2]) ** 2 for part in (first, second)]
    rest = stft(whole - first - second, axis=0, **shapes)[2]
    own = istft(
        rest * powers[0] / (powers[0] + powers[1] + 1e-30),
        time_axis=-1,
        freq_axis=0,
        **shapes,
    )[1]
    own = effects.moved(own if own.shape[1] == 2 else own.T, 0, len(whole))
    return (first + own, whole - first - own)


def planned_sources(plan: dict) -> list[dict]:
    return [
        {
            "path": source.get("file") or f"share of {source['share_of']}",
            "planned": source,
        }
        for source in plan.get("sources", {}).get("instrumental", [])
    ]


def opened(args: argparse.Namespace, label: dict) -> Page:
    plan = next(
        item
        for item in split.read_json(args.plan)["items"]
        if item["id"] == label["id"]
    )
    record = next(
        song
        for song in split.read_json(args.records)["songs"]
        if song["id"] == label["id"]
    )
    song = check.Song(args, plan)
    start = (
        round(split.seconds_of(label["start"]["at"]) * RATE) if "start" in label else 0
    )
    tracks = [
        {
            "name": track["name"],
            "role": (
                "instrumental" if track["label"]["role"] == "instrumental" else "vocal"
            ),
            "sources": (
                planned_sources(plan)
                if track["label"]["role"] == "instrumental"
                else [{"gain": 1.0}]
            ),
        }
        for track in label["tracks"]
    ]
    clip = {
        "id": label["id"],
        "song": label["song"],
        "kind": "song",
        "samples": song.samples - start,
        "heard": list(record["tracks"]),
        "gain": {"db": record["level"]["gain_db"]},
        "tracks": tracks,
    }
    silenced = tuple(
        tuple(round(split.seconds_of(place[edge]) * RATE) for edge in ("from", "to"))
        for place in label.get("silenced", ())
    )
    return Page(song, clip, start, silenced)


def check_labels(labels: dict, plan: dict) -> None:
    named = sorted(song["id"] for song in labels["songs"] + labels["not_built"])
    if named != sorted(item["id"] for item in plan["items"]):
        raise SystemExit(f"the labels name {named}, not the items of the plan")
    for song in labels["songs"]:
        for track in song["tracks"]:
            label = track["label"]
            chosen = [
                role_stems.ANSWER_STEMS.get(answer)
                for key, answer in label.get("answers", {}).items()
                if key.startswith("set")
            ]
            if (
                label["source"] not in {**SOURCES, **SILENCED}
                or label["role"] not in role_stems.STEMS
                or any(stem != label["role"] for stem in chosen)
            ):
                raise SystemExit(
                    f"{song['id']} {track['name']}: unknown source or role, or not the role of the answer: {label}"  # noqa: E501
                )


def cited_answers(songs: list[dict]) -> dict[str, dict]:
    return {
        song["id"]: {
            key: answer
            for held in (song, *(track["label"] for track in song["tracks"]))
            for key, answer in held.get("answers", {}).items()
        }
        for song in songs
    }


def song_roles(job: tuple[argparse.Namespace, dict]) -> dict:
    args, label = job
    page = opened(args, label)
    record = role_stems.song_record(page, page.clip, label)
    kept = {
        key: label[key]
        for key in ("id", "class", "kind", "song", "answers", "start", "silenced")
        if key in label
    }
    return {**kept, **{key: value for key, value in record.items() if key not in kept}}


def later_settings(songs: list[dict]) -> dict:
    sources = {track["label"]["source"] for song in songs for track in song["tracks"]}
    rules = {
        "end": role_stems.settings()["end"],
        "silenced": SILENCED_RULE,
        "start": START_RULE,
    }
    used = {
        key: rule for key, rule in rules.items() if any(key in song for song in songs)
    }
    return {
        **used,
        **({"split_return": SPLIT_RULE} if "split return" in sources else {}),
    }


def settings(page: str, songs: list[dict]) -> dict:
    known = role_stems.settings()
    used = SILENCED if any("silenced" in song for song in songs) else {}
    note = (
        "The owner's note on the track on the same page: the "
        "passage it names, at the song time it gives."
    )
    sources = {
        name: text.replace(f"rounds/{EFFECTS_PAGE}", f"rounds/{page}")
        for name, text in {**SOURCES, **used, "note": note}.items()
    }
    return {
        "stems": {
            "names": {
                name: role_stems.STEM_TEXTS[name]
                for name in (
                    "dry_lead",
                    "fx",
                    "double_harmony",
                    "backing",
                    "instrumental",
                )
            },
            "level": LEVEL.replace(f"rounds/{EFFECTS_PAGE}", f"rounds/{page}"),
            "format": known["stems"]["format"],
            "steps": known["stems"]["steps"],
        },
        "sources": sources,
        **later_settings(songs),
        **{key: known[key] for key in ("active_level", "cutting", "lead_silence")},
    }


def side_by_side(args: argparse.Namespace, work, songs: list[dict]) -> list[dict]:
    chosen = [song for song in songs if not args.only or song["id"] in args.only]
    with ProcessPoolExecutor(args.jobs) as pool:
        return list(pool.map(work, [(args, song) for song in chosen]))


def write_roles(args: argparse.Namespace) -> None:
    labels = split.read_json(args.labels)
    check_labels(labels, split.read_json(args.plan))
    split.check_passage_answers(cited_answers(labels["songs"]), args.answers)
    songs = side_by_side(args, song_roles, labels["songs"])
    for song in songs:
        cuts = [cut for track in song["tracks"] for cut in track["cuts"]]
        emit(
            f"{song['id']}: {len(cuts)} cuts, {sum(cut['loud'] for cut in cuts)} loud, {len(song['harmony_alone'])} passages of harmony alone"  # noqa: E501
        )
    roles = {
        **{key: labels[key] for key in ("round", "about", "plan", "answers")},
        **settings(labels["round"], songs),
        "not_built": labels["not_built"],
        "songs": songs,
    }
    albumdb.write_text(args.out, albumdb.compact(roles) + "\n")


def sounding_seconds(samples: np.ndarray) -> float:
    count = len(samples) // effects.FRAME
    power = (
        np.square(samples[: count * effects.FRAME])
        .mean(axis=1)
        .reshape(count, -1)
        .mean(axis=1)
    )
    return round(
        float(np.sum(power > power.max() * 10 ** (-effects.AUDIBLE_DB / 10)))
        * effects.FRAME
        / RATE,
        1,
    )


def song_stems(job: tuple[argparse.Namespace, dict]) -> dict:
    args, song = job
    page = opened(args, song)
    mix = role_stems.mixed(page, page.clip, song)
    float_error = float(np.max(np.abs(sum(mix.stems.values()) - mix.total)))
    sounds = {
        name: sounding_seconds(samples)
        for name, samples in mix.stems.items()
        if name != "instrumental"
    }
    stems, decoded, _ = role_stems.written_stems(
        page, mix, set(), args.out / song["id"]
    )
    report = {
        "id": song["id"],
        "gain_db": page.clip["gain"]["db"],
        "seconds": round(song["samples"] / RATE, 3),
        "stems": stems,
        "sounds_seconds": sounds,
        "float_max_abs_error": float_error,
        "sum_check": role_stems.difference(decoded, mix.total),
        "page_check": role_stems.difference(page.heard()[: song["samples"]], mix.total),
    }
    if page.start:
        report["before_start"] = {
            "seconds": page.start / RATE,
            "peak_dbfs": role_stems.peak_db(
                sum(check.song_tracks(page.song)[0].values())[: page.start] * page.gain
            ),
        }
    return report


def write_stems(args: argparse.Namespace) -> None:
    songs = split.read_json(args.roles)["songs"]
    present = [
        str(args.out / song["id"])
        for song in songs
        if (not args.only or song["id"] in args.only)
        and (args.out / song["id"]).exists()
    ]
    if present:
        raise SystemExit(f"{present} already exist; nothing is overwritten")
    check_path = args.out / split.CHECK_NAME
    reports = role_stems.kept_reports(check_path, args.only) + side_by_side(
        args, song_stems, songs
    )
    order = [song["id"] for song in songs]
    reports.sort(key=lambda report: order.index(report["id"]))
    for report in reports:
        emit(
            f"{report['id']}: {report['sounds_seconds']}, sum within {report['sum_check']['error_db']} dB, the page within {report['page_check']['error_db']} dB"  # noqa: E501
        )
    albumdb.write_text(check_path, json.dumps({"songs": reports}, indent=1) + "\n")


def looked_at(job: tuple[argparse.Namespace, dict]) -> dict:
    args, song = job
    page = opened(args, song)
    lead = overloads.track_report(page, page.clip, "lead")
    clip = {
        **page.clip,
        "tracks": [
            track
            for track in page.clip["tracks"]
            if track["name"] not in ("fx", SECOND_RETURN)
        ],
    }
    return {
        "id": song["id"],
        "copies": copies.song_report(page, clip, True),
        "lead_overloads": lead,
    }


def write_looks(args: argparse.Namespace) -> None:
    found = side_by_side(args, looked_at, split.read_json(args.roles)["songs"])
    for song in found:
        lead = song["lead_overloads"]
        emit(
            json.dumps(
                {**song, "lead_overloads": {**lead, "bursts": len(lead["bursts"])}}
            )
        )
    albumdb.write_text(args.out, json.dumps(found, indent=1) + "\n")


def stem_rows(report: dict) -> list[str]:
    names = [
        name
        for name in role_stems.STEMS
        if any(name in song["stems"] for song in report["songs"])
    ]
    rows = [
        f"| Item | Song gain, dB | Length, s | {' | '.join(names)} | Sum error, dB | Against the page, dB |",  # noqa: E501
        "| --- | ---: | ---: |" + " ---: |" * (len(names) + 2),
    ]
    for song in report["songs"]:
        peaks = [
            f"{song['stems'][name]['peak_dbfs']:.2f}" if name in song["stems"] else ""
            for name in names
        ]
        rows.append(
            f"| {song['id']} | {song['gain_db']:+.2f} | {song['seconds']:.1f} | {' | '.join(peaks)} | {song['sum_check']['error_db']:.1f} | {song['page_check']['error_db']:.1f} |"  # noqa: E501
        )
    return rows


def seconds_rows(report: dict) -> list[str]:
    names = ("dry_lead", "fx", "double_harmony", "backing")
    rows = [
        "| Item | Length | Lead | Its effect | Harmony | Backing |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for song in report["songs"]:
        found = [
            (
                f"{song['sounds_seconds'][name]:.1f}"
                if name in song["sounds_seconds"]
                else ""
            )
            for name in names
        ]
        rows.append(f"| {song['id']} | {song['seconds']:.1f} | {' | '.join(found)} |")
    return rows


def write_tables(args: argparse.Namespace) -> None:
    roles, report = (split.read_json(args.roles), split.read_json(args.check))
    tables = {
        "the seconds": seconds_rows(report),
        "the stems": stem_rows(report),
        "the cuts": split.cut_rows(roles),
        "the harmony alone": role_stems.alone_rows(roles),
        "the stems' PCM md5": role_stems.md5_rows(report),
    }
    role_stems.checked_tables(args, tables)


def add_inputs(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--plan",
        type=Path,
        required=True,
        help="the page's plan.json: the files, gains and places of every track",
    )
    parser.add_argument(
        "--records",
        type=Path,
        required=True,
        help="the page's records.json: the gain of every song",
    )
    parser.add_argument(
        "--rounds", type=Path, required=True, help="the folder with effects/plan.json"
    )
    parser.add_argument(
        "--data",
        type=Path,
        required=True,
        help="the folder with effects, pool and pool-fx",
    )
    parser.add_argument(
        "--page",
        type=Path,
        required=True,
        help="the page's data folder, with the clips he heard",
    )
    parser.add_argument(
        "--ffmpeg",
        required=True,
        help="ffmpeg executable; ffprobe is taken from the same folder",
    )
    parser.add_argument("--only", nargs="+", metavar="ID", help="only these songs")
    parser.add_argument(
        "--jobs", type=int, default=4, help="songs worked on side by side"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build the stems of the songs and voices that the "
            "listener accepted on a page of effects_check.py, from "
            "the tracks he heard there and with the cutting of the "
            "rounds. Run roles, stems and tables in this order; "
            "looks searches the songs for copies and overloads. "
            "Runs headless and plays nothing."
        )
    )
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")
    roles = commands.add_parser(
        "roles",
        help="find the cuts and write roles.json",
        description=(
            "Read the labels of --labels, check every answer they "
            "cite against the page's answers file, find the cuts "
            "and the passages of harmony without the lead, and "
            "write roles.json. Everything but the labels is written "
            "anew, so the committed roles.json must come out byte "
            "for byte the same."
        ),
    )
    roles.add_argument(
        "--labels",
        type=Path,
        required=True,
        help="a roles.json, such as the committed one",
    )
    add_inputs(roles)
    roles.add_argument(
        "--answers", type=Path, required=True, help="the page's answers file"
    )
    roles.add_argument(
        "--out", type=Path, required=True, help="the roles.json to write"
    )
    roles.set_defaults(run=write_roles)
    stems = commands.add_parser(
        "stems",
        help="write the stems of every song",
        description=(
            "Write <out>/<song>/<stem>.flac, check that each file "
            "decodes to what was written, that the stems of a song "
            "sum to its tracks and these to the clips he heard, and "
            "write the md5s, peaks, errors and the seconds in which "
            "every voice sounds to <out>/check.json. No song's "
            "folder is overwritten."
        ),
    )
    stems.add_argument(
        "--roles", type=Path, required=True, help="the roles.json that roles wrote"
    )
    add_inputs(stems)
    stems.add_argument(
        "--out", type=Path, required=True, help="the folder of the stems"
    )
    stems.set_defaults(run=write_stems)
    looks = commands.add_parser(
        "looks",
        help="look for copies and overloads",
        description=(
            "Do what copies.py --instruments does with the voices "
            "and instrument files of every song, and what "
            "overloads.py does with its lead, on the tracks as they "
            "lie on the page."
        ),
    )
    looks.add_argument(
        "--roles", type=Path, required=True, help="the roles.json that roles wrote"
    )
    add_inputs(looks)
    looks.add_argument("--out", type=Path, required=True, help="the JSON file to write")
    looks.set_defaults(run=write_looks)
    tables = commands.add_parser(
        "tables",
        help="write the tables of split.md",
        description=(
            "Write split.md's tables as Markdown and, with --doc, "
            "check that each is in it as written."
        ),
    )
    tables.add_argument(
        "--roles", type=Path, required=True, help="the roles.json that roles wrote"
    )
    tables.add_argument(
        "--check",
        type=Path,
        required=True,
        help="the check.json the stems subcommand wrote",
    )
    tables.add_argument(
        "--out", type=Path, required=True, help="the Markdown file to write"
    )
    tables.add_argument(
        "--doc", type=Path, help="split.md, to check the tables against"
    )
    tables.set_defaults(run=write_tables)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    args.run(args)
