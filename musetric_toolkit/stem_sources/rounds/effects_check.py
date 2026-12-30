from __future__ import annotations

import argparse
import json
import tempfile
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np

import musetric_toolkit.stem_sources.rounds.lead_effect as effects
import musetric_toolkit.stem_sources.rounds.split_result as result
from musetric_toolkit.stem_sources.locations import probe_for
from musetric_toolkit.stem_sources.output import emit

check, split, rebuild = (result.check, result.split, effects.rebuild)
RATE = check.RATE
LEVEL = rebuild.Recipe(
    {
        "output": {"rate": RATE},
        "loudness": {"integrated_lufs": -24.0, "true_peak_dbtp": -3.0},
    }
)
STEMS = {
    "harmony": "double_harmony",
    "backing": "backing",
    "instrumental": "instrumental",
}
MIXED_DRY, MIXED = ("stems_mixed_dry", "stems_mixed")
FRAMES_A_SECOND = RATE // effects.FRAME
TAIL_FRAMES = 6
PHRASE_FRAMES = 10
PHRASE_DB = 25
ENOUGH_OVER_DB = 20
ALONE_WEIGHT = 2
STILL_HEARD_DB = 40
SILENCE_DB = -200.0
APART_SECONDS = 3
BEFORE_LOUDEST_SECONDS = 1
BEFORE_TAIL_SECONDS = 2
CUT_REST = RATE // 100
PLAYED_ONLY = ("effect", "alone")


@dataclass(frozen=True)
class Song:
    args: argparse.Namespace
    plan: dict

    @cached_property
    def tools(self):
        ffmpeg = Path(self.args.ffmpeg)
        return rebuild.Tools(str(ffmpeg), probe_for(ffmpeg))

    @cached_property
    def effect_plan(self) -> dict:
        songs = split.read_json(self.args.rounds / "effects" / "plan.json")["songs"]
        return next(song for song in songs if song["id"] == self.plan["effect"])

    @cached_property
    def lead(self) -> np.ndarray:
        return self.decoded(self.plan["lead"])

    @cached_property
    def effect(self) -> np.ndarray:
        return self.decoded(f"effects/{self.plan['effect']}/fx.flac")

    @cached_property
    def samples(self) -> int:
        return (
            round(self.plan["seconds"] * RATE)
            if "seconds" in self.plan
            else len(self.lead)
        )

    @cached_property
    def voices_and_returns(self) -> tuple[list[np.ndarray], list[np.ndarray]]:
        wet = self.placed(self.effect_plan["wet"], None)
        middles = []
        for files in self.effect_plan["voices"]:
            middle = self.placed(files, None).mean(axis=1)
            middles.append(
                effects.moved(
                    middle, effects.lag_of(middle, wet.mean(axis=1))[0], len(wet)
                )
            )
        part = effects.loudest(sum(middles), effects.MEASURED)
        direct = slice(
            effects.BEFORE - effects.DIRECT,
            effects.BEFORE
            + effects.equaliser.taps_of(self.effect_plan["equaliser_ms"])
            + 1,
        )
        near, late = ([np.zeros_like(wet) for _ in middles] for _ in range(2))
        for side in range(2):
            found = effects.responses(
                [middle[part] for middle in middles], wet[part, side]
            )[0]
            for voice, tail, middle, taps in zip(
                near, late, middles, found, strict=False
            ):
                kept = np.zeros_like(taps)
                kept[direct] = taps[direct]
                voice[:, side] = effects.applied(middle, kept)
                tail[:, side] = effects.applied(middle, taps - kept)
        times = times_of(sum(near), self.lead)
        return ([voice * times for voice in near], [tail * times for tail in late])

    @cached_property
    def return_fit(self) -> tuple[list, dict]:
        voices = sorted(
            [self.effect_plan["lead"], *self.effect_plan["others"]], key=json.dumps
        )
        whole = self.placed(self.effect_plan["return"], None)
        middles = [self.placed(files, len(whole)).mean(axis=1) for files in voices]
        return (voices, effects.joint_fit(middles, whole))

    def decoded(self, path: str) -> np.ndarray:
        return effects.decoded(self.tools, self.args.data / path)

    def placed(self, files: list, length: int | None) -> np.ndarray:
        samples = effects.matched(self.tools, self.args.data, files)
        return samples if length is None else effects.moved(samples, 0, length)

    def share_of_the_return(self, files: list) -> np.ndarray:
        voices, fit = self.return_fit
        middle = self.placed(files, None).mean(axis=1)
        return np.stack(
            [
                effects.applied(middle, taps[voices.index(files)])
                for taps in fit["taps"]
            ],
            axis=1,
        )

    def only_between(
        self, samples: np.ndarray, first: float, last: float
    ) -> np.ndarray:
        start, end = (round(first * RATE), round(last * RATE))
        kept = np.zeros_like(samples)
        kept[start:end] = samples[start:end]
        edges = [
            samples[max(0, place - CUT_REST) : place + CUT_REST]
            for place in (start, end)
        ]
        if any(np.any(edge) for edge in edges):
            raise SystemExit(
                f"{self.plan['id']}: the file is not silent where {first} to {last} s is cut out of it"  # noqa: E501
            )
        return kept

    def source(self, source: dict) -> np.ndarray:
        if "voice" in source:
            samples = self.voices_and_returns[0][source["voice"]]
        elif "share_of" in source:
            samples = self.share_of_the_return([source["share_of"]])
        else:
            samples = self.decoded(source["file"])
        if "only_seconds" in source:
            samples = self.only_between(samples, *source["only_seconds"])
        return effects.moved(
            samples * np.array(source.get("gain", 1.0)),
            source.get("lag_samples", 0),
            self.samples,
        )


def times_of(own: np.ndarray, other: np.ndarray) -> float:
    count = min(len(own), len(other))
    return float(np.sum(own[:count] * other[:count]) / np.sum(own[:count] ** 2))


def left_db(own: np.ndarray, whole: np.ndarray) -> float:
    count = min(len(own), len(whole))
    return effects.rounded(
        effects.db(
            np.sum((whole[:count] - own[:count]) ** 2) / np.sum(whole[:count] ** 2)
        )
    )


def album_tracks(song: Song) -> tuple[dict[str, np.ndarray], np.ndarray]:
    album = song.plan["album"]
    recipe = split.read_json(song.args.rounds / "round-02" / "recipe.json")
    roles = split.read_json(song.args.rounds / "round-02" / "roles.json")
    clip = next(clip for clip in recipe["clips"] if clip["id"] == song.plan["effect"])
    records = {
        track["name"]: track
        for entry in roles["songs"]
        if entry["id"] == clip["id"]
        for track in entry["tracks"]
    }
    gain = 10 ** (roles["stems"]["gain_db"] / 20)
    stems = {name: np.zeros((clip["samples"], 2)) for name in split.STEMS}
    mixed = np.zeros((clip["samples"], 2))
    for track in clip["tracks"]:
        folder = MIXED_DRY if track["name"] in album.get("dry", []) else MIXED
        audio = (
            sum(
                song.decoded(
                    "round-2/" + source["path"].replace(f"/{MIXED_DRY}/", f"/{folder}/")
                )
                for source in track["sources"]
            )
            * gain
        )
        if len(audio) != clip["samples"]:
            raise SystemExit(
                f"{clip['id']}: {track['name']} has {len(audio)} samples, the recipe says {clip['samples']}"  # noqa: E501
            )
        mixed += audio
        split.add_track(stems, audio, records[track["name"]])
    return (
        {name: stems[stem] for name, stem in STEMS.items() if np.any(stems[stem])},
        mixed,
    )


def lead_tracks(song: Song) -> tuple[dict[str, np.ndarray], dict]:
    lead, effect, plan = (song.lead, song.effect, song.plan)
    record = {}
    if "wet" in plan:
        wet = song.decoded(plan["wet"])[: len(lead)]
        scale = times_of(lead + effect, wet)
        record["lead_and_fx_against_the_wet_file_db"] = left_db(
            (lead + effect) * scale, wet
        )
        lead, effect = (lead * scale * plan["gain"], effect * scale * plan["gain"])
    elif "dry" in plan:
        dry = song.decoded(plan["dry"])
        scale = times_of(lead, dry)
        record["lead_against_the_dry_file_db"] = left_db(lead * scale, dry)
        lead, effect = (
            lead * scale * plan["gain"],
            effect * scale * plan["return_gain"],
        )
    tracks = {"lead": lead, "fx": effect}
    return (
        {
            name: effects.moved(samples, 0, song.samples)
            for name, samples in tracks.items()
        },
        record,
    )


def song_tracks(song: Song) -> tuple[dict[str, np.ndarray], dict, np.ndarray | None]:
    tracks, record = lead_tracks(song) if "effect" in song.plan else ({}, {})
    mixed = None
    if "album" in song.plan:
        others, mixed = album_tracks(song)
        tracks |= others
    for name, sources in song.plan.get("sources", {}).items():
        tracks[name] = sum(song.source(source) for source in sources)
    return (tracks, record, mixed)


def published_left(song: Song, summed: np.ndarray, mixed: np.ndarray | None) -> dict:
    against = song.plan["against"]
    if "files" in against:
        whole = effects.moved(
            song.placed(against["files"], None),
            against.get("lag_samples", 0),
            song.samples,
        )
        return {
            "against": against["what"],
            "left_db": left_db(summed * times_of(summed, whole), whole),
        }
    whole = (
        mixed
        if mixed is not None
        else sum(song.source(source) for source in against["sources"])
    )
    return {"against": against["what"], "left_db": left_db(summed, whole)}


def loudest_place(tail: np.ndarray) -> int:
    around = np.convolve(10 ** (tail / 10), np.ones(FRAMES_A_SECOND), mode="same")
    return int(np.argmax(around))


def tail_place(voice: np.ndarray, tail: np.ndarray, taken: int) -> tuple[int, float]:
    phrase = np.lib.stride_tricks.sliding_window_view(voice, PHRASE_FRAMES).max(axis=1)
    after = [
        np.convolve(
            10 ** (levels / 10), np.ones(TAIL_FRAMES) / TAIL_FRAMES, mode="valid"
        )
        for levels in (voice, tail)
    ]
    places = np.arange(PHRASE_FRAMES, len(voice) - TAIL_FRAMES)
    places = places[phrase[places - PHRASE_FRAMES] > voice.max() - PHRASE_DB]
    places = places[np.abs(places - taken) > APART_SECONDS * FRAMES_A_SECOND]
    beside, heard = (10 * np.log10(levels[places] + 1e-20) for levels in after)
    score = ALONE_WEIGHT * np.minimum(heard - beside, ENOUGH_OVER_DB) + heard
    best = int(np.argmax(np.where(heard > tail.max() - STILL_HEARD_DB, score, -np.inf)))
    return (int(places[best]), float(heard[best] - beside[best]))


def button_places(song: Song, tracks: dict[str, np.ndarray]) -> dict:
    voices = tracks["lead"] + tracks.get("second-take", 0)
    voice, tail = (
        effects.frame_levels(samples.mean(axis=1)) for samples in (voices, tracks["fx"])
    )
    for first, last in song.plan.get("left_out", []):
        place = slice(
            int(split.seconds_of(first) * FRAMES_A_SECOND),
            int(split.seconds_of(last) * FRAMES_A_SECOND) + 1,
        )
        voice[place], tail[place] = (SILENCE_DB, SILENCE_DB)
    loudest = loudest_place(tail)
    end, over = tail_place(voice, tail, loudest)
    return {
        "loudest_seconds": max(
            0, round(loudest / FRAMES_A_SECOND - BEFORE_LOUDEST_SECONDS)
        ),
        "phrase_end_seconds": max(
            0, round(end / FRAMES_A_SECOND - BEFORE_TAIL_SECONDS, 1)
        ),
        "fx_over_the_lead_after_the_phrase_db": effects.rounded(over),
        "fx_there_against_its_loudest_db": effects.rounded(
            effects.db(np.mean(10 ** (tail[end : end + TAIL_FRAMES] / 10)))
            - float(tail.max())
        ),
    }


def levelled(
    song: Song, tracks: dict[str, np.ndarray]
) -> tuple[dict[str, np.ndarray], dict]:
    song.args.out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=song.args.out) as stage:
        levels = rebuild.song_levels(
            song.tools, LEVEL, song.plan["id"], tracks, Path(stage)
        )
    times = 10 ** (levels.gain["db"] / 20) * check.FULL_SCALE
    found = {name: np.round(samples * times) for name, samples in tracks.items()}
    if (
        max(
            float(np.abs(samples).max())
            for samples in [*found.values(), sum(found.values())]
        )
        >= check.FULL_SCALE - 1
    ):
        raise SystemExit(f"{song.plan['id']}: a track or the sum would clip")
    after = {
        key: round(levels.gain["sum_before"][key] + levels.gain["db"], 1)
        for key in ("I", "TP")
    }
    return (
        found,
        {
            "gain_db": levels.gain["db"],
            "lufs": after["I"],
            "true_peak_dbtp": after["TP"],
            "limited_by": levels.gain["limited_by"],
        },
    )


def folder_of(plan: dict) -> str:
    return plan.get("folder", plan["id"])


def built(job: tuple[argparse.Namespace, dict]) -> dict:
    args, plan = job
    song = Song(args, plan)
    tracks, record, mixed = song_tracks(song)
    record |= published_left(song, sum(tracks.values()), mixed)
    if "fx" in tracks:
        record["buttons"] = button_places(song, tracks)
    tracks, record["level"] = levelled(song, tracks)
    writer = check.Tools(args.ffmpeg)
    record["seconds"] = round(song.samples / RATE, 2)
    record["tracks"] = {
        name: {
            "sounds_seconds": check.sounding_seconds(samples),
            "peak_dbfs": round(
                20 * float(np.log10(np.abs(samples).max() / check.FULL_SCALE)), 1
            ),
            "pcm_md5": writer.write(
                args.out / "clips" / folder_of(plan) / f"{name}.flac", samples
            ),
        }
        for name, samples in tracks.items()
    }
    return {"id": plan["id"], **record}


def uploads(args: argparse.Namespace) -> dict[int, dict]:
    found = {}
    for path in [
        args.data / "pool" / "sources.json",
        *sorted((args.data / "pool-fx").glob("sources*.json")),
    ]:
        found |= {
            entry["upload_id"]: entry
            for entry in split.read_json(path).get("uploads", [])
        }
    return found


def credit_line(upload: dict) -> str:
    version = upload["licence"]["name"].split("(")[1].rstrip(")")
    return f"CC BY {version}: {upload['licence']['line']}"


def credit(args: argparse.Namespace, plan: dict) -> dict:
    if "round" in plan:
        source = check.source_item(
            args.rounds, {"round": plan["round"], "id": plan.get("song", plan["id"])}
        )
        return {key: source[key] for key in ("artist", "title", "url", "license")}
    known = uploads(args)
    first, *others = (known[number] for number in plan["uploads"])
    lines = [
        credit_line(first),
        *(f"{credit_line(other)}, {other['page']}" for other in others),
    ]
    return {
        "artist": plan.get("artist", first["artist"]),
        "title": f"“{plan.get('title', first['title'])}”",
        "url": first["page"],
        "license": "; ".join(lines),
    }


def page_parts(plan: dict, page: dict, record: dict) -> list[dict]:
    known = {name: page["tracks"][name] for name in record["tracks"]}
    return [
        {
            "file": name,
            "name": track["name"],
            "kind": "played" if plan["questions"] in PLAYED_ONLY else track["kind"],
            "about": plan["about"].get(name, track.get("about", "")),
        }
        for name, track in known.items()
    ]


def page_questions(plan: dict, page: dict, record: dict) -> list[dict]:
    places = record.get("buttons")
    questions = []
    for name in page["asked"][plan["questions"]]:
        asked = page["questions"][name]
        question = {
            "id": f"{plan['id']}.{name}",
            "text": asked["text"],
            "parts": [
                check.radio(asked["options"]),
                check.where_text("comment", asked.get("placeholder", "")),
            ],
        }
        if asked.get("buttons"):
            question["at"] = [places["loudest_seconds"], places["phrase_end_seconds"]]
        questions.append(question)
    return [
        *questions,
        {
            "id": f"{plan['id']}.notes",
            "text": "Notes",
            "optional": True,
            "parts": [{"kind": "notes"}],
        },
    ]


def page_item(args: argparse.Namespace, plan: dict, page: dict, record: dict) -> dict:
    window = (
        f"0:00 to {plan['to']}"
        if "to" in plan
        else f"the whole song, {check.page_clock(record['seconds'])}"
    )
    return {
        "id": plan["id"],
        "type": "set",
        "dir": folder_of(plan),
        "role": page["parts"][plan["part"]],
        **credit(args, plan),
        "window": window,
        "gains": plan.get("gains", page["gains"]),
        "cuts": plan.get("lines", []),
        "notes": [],
        "parts": page_parts(plan, page, record),
        "questions": page_questions(plan, page, record),
    }


def build(args: argparse.Namespace) -> None:
    plan = split.read_json(args.plan)
    page, before = (plan["page"], {})
    if args.only or args.texts:
        known = {
            record["id"]: record for record in split.read_json(args.records)["songs"]
        }
        before = {
            name: record
            for name, record in known.items()
            if name not in (args.only or [])
        }
    jobs = [(args, item) for item in plan["items"] if item["id"] not in before]
    with ProcessPoolExecutor(args.jobs) as pool:
        for record in pool.map(built, jobs):
            emit(json.dumps(record), flush=True)
            before[record["id"]] = record
    records = [before[item["id"]] for item in plan["items"]]
    result.replaced(
        args.records,
        {
            "about": (
                "What effects_check.py wrote for the page. left_db is "
                "what the sum of the item's tracks leaves of the "
                "recording named in against; level is the one gain of "
                "the song; buttons are the two places that question 1 "
                "goes to."
            ),
            "songs": records,
        },
    )
    items = [
        page_item(args, item, page, record)
        for item, record in zip(plan["items"], records, strict=False)
    ]
    result.replaced(
        args.meta,
        {
            **{
                key: page[key]
                for key in ("title", "summary_title", "options", "part_kinds")
            },
            "items": items,
        },
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build the page that plays each lead with its effect "
            "and the rest of the song, and asks whether the effect "
            "is clean. Plays nothing."
        )
    )
    parser.add_argument(
        "--plan",
        type=Path,
        required=True,
        help="plan.json: the songs, their files, gains and lines",
    )
    parser.add_argument(
        "--rounds",
        type=Path,
        required=True,
        help="the folder with effects/plan.json and round-NN",
    )
    parser.add_argument(
        "--data",
        type=Path,
        required=True,
        help="the folder with effects, round-N, pool and pool-fx",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="the page's data folder; clips/<song> are written into it",
    )
    parser.add_argument(
        "--records", type=Path, required=True, help="records.json to write"
    )
    parser.add_argument(
        "--meta", type=Path, required=True, help="the page's metadata to write"
    )
    parser.add_argument(
        "--ffmpeg",
        required=True,
        help="ffmpeg executable; ffprobe is taken from the same folder",
    )
    parser.add_argument("--jobs", type=int, default=4, help="songs built side by side")
    parser.add_argument(
        "--only",
        nargs="+",
        metavar="ID",
        help="build only these songs and keep the others as --records has them",
    )
    parser.add_argument(
        "--texts",
        action="store_true",
        help="build no audio: write the page again from --records and the plan",
    )
    return parser.parse_args()


if __name__ == "__main__":
    build(parse_args())
