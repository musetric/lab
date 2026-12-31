from __future__ import annotations

from collections import defaultdict
from typing import TYPE_CHECKING

from musetric_toolkit.multitracks.project_songs import (
    BAND,
    SINGER_INSIDE,
    decided,
    once,
    sides_of_people,
)
from musetric_toolkit.multitracks.project_tables import (
    LEARNING,
    NEITHER,
    NOISE,
    SINGING,
    TESTING,
    UNDECIDED,
    Audio,
    Dataset,
)

if TYPE_CHECKING:
    from collections.abc import Iterator

HALVES = {"learning": LEARNING, "held_out": TESTING}
MAY_GIVE_NOISE = {LEARNING: (LEARNING,), TESTING: (TESTING, NEITHER)}
FORBIDS = {"noise": "noise", "clean": "clean sound"}
EXCLUDED = {"reviewed_exclusion", "take_exclusion", "headphone_bound"}
QUIET, SURE = ("quiet_between_sounds", {"low": 1, "medium": 2, "high": 3})
BANDS_LEFT_OUT = {
    "background_between_sounds": (
        "noise is seen between the notes or in the last tones"
    ),
    "noise_belongs_to_music": "noise is played as part of the music",
    "background_not_visible": "the music never lets its noise be seen",
}
ROOM = ("sha256", "room_db", "under_db")
SECONDS = ("voice", "from", "to", "kind")
VOICES = (
    "voice",
    "song",
    "stem",
    "group",
    "headphones",
    "of",
    "layer",
    "seconds",
    "beat",
    "single_notes",
)


def held_of(data: Dataset, event: dict) -> Iterator[dict]:
    if event["target"] == "aligned":
        named = data.voice(event["track"])
    else:
        named = event["track"]
    place = {
        "voice": named,
        "from": event["start_s"],
        "to": event["end_s"],
        "reason": event["summary"],
    }
    if place["from"] is None or place["to"] is None:
        raise ValueError(f"{event['id']}: a held place needs a beginning and an end")
    rules = defaultdict(set)
    for rule in event["recipe_rules"]:
        if rule["layer"] not in FORBIDS or rule["binding"] not in (
            "any_recipe",
            "cleaned_sha256",
        ):
            raise ValueError(f"{event['id']}: a rule of an unknown kind")
        rules[rule["layer"]].add(rule["recipe_sha256"])
    if event["target"] != "aligned" and set(rules) != {"noise"}:
        raise ValueError(f"{event['id']}: of a source only the noise can be held")
    for layer, cuts in sorted(rules.items()):
        for cut in sorted(cuts, key=str):
            yield {
                **place,
                "forbids": FORBIDS[layer],
                **({"of": cut} if cut else {}),
            }


def held_seconds(data: Dataset) -> list[dict]:
    return [
        row
        for event in data.events
        if EXCLUDED & set(event["evidence_types"])
        for row in held_of(data, event)
    ]


def held_seconds_settings(data: Dataset) -> dict:
    return {
        "over the quarter": {
            data.voice(row["track"]): "stays" for row in decided(data, "clean_voice")
        }
    }


def rooms(data: Dataset, *, teach: bool) -> dict:
    return {
        "voices": [
            {"voice": data.voice(key), **{name: row[name] for name in ROOM}}
            for key, row in data.rooms.items()
            if (data.usage[NOISE, key]["side"] == LEARNING) == teach
        ]
    }


def of_kind(data: Dataset, kind: str) -> list[dict]:
    return [row for row in data.noise_intervals if row["kind"] == kind]


def never_noise(data: Dataset, audio: Audio) -> list[dict]:
    rows: dict[tuple[str, str], dict] = {}
    for row in of_kind(data, "never_noise"):
        key, why = row["track"], row["reason"] or row["training_exclusion"]
        if not key or not why:
            raise ValueError(f"{row['id']}: a passage needs a track and a reason")
        rows.setdefault(
            (key, why),
            {
                "song": row["recording"],
                "track": data.stems[key],
                **audio.track(key),
                "pieces": [],
                "why": why,
            },
        )["pieces"].append([row["start_s"], row["end_s"]])
    for row in rows.values():
        row["pieces"].sort()
    return list(rows.values())


def noise_piece(data: Dataset, audio: Audio, row: dict) -> dict:
    key = row["track"]
    people = data.performers(key)
    return {
        "noise": data.voice(key),
        **audio.track(key),
        "person": people[0],
        "people": people,
        "from": row["start_s"],
        "to": row["end_s"],
    }


def steady_noises(data: Dataset, audio: Audio) -> dict:
    pieces, left_out, sides = ([], [], sides_of_people(data))
    for row in of_kind(data, "steady_noise"):
        piece = noise_piece(data, audio, row)
        half = HALVES[row["usage"]]
        track = data.usage[NOISE, row["track"]]["side"]
        people = {sides.get(name, UNDECIDED) for name in piece["people"]}
        if people != {half} or track not in MAY_GIVE_NOISE[half]:
            told = f"the track is {track}, its performers {', '.join(sorted(people))}"
            left_out.append({**piece, "why": f"meant for {half}, but {told}"})
            continue
        pieces.append(
            {
                **piece,
                "half": half,
                "kind": row["label"],
                "level_db": row["level_db"],
                "mono": row["mono"],
                "rate": row["sample_rate"],
                "top_hz": row["top_hz"],
                "mains_hz": row["mains_hz"],
                "lines_hz": row["lines_hz"],
                "seconds": round(row["end_s"] - row["start_s"], 2),
            }
        )
    lengths: dict[str, float] = defaultdict(float)
    for piece in pieces:
        lengths[piece["noise"]] += piece["seconds"]
    for piece in pieces:
        piece["noise_seconds"] = round(lengths[piece["noise"]], 2)
    left_out += [
        {**noise_piece(data, audio, row), "why": row["reason"] or "not even enough"}
        for row in of_kind(data, "steady_noise_excluded")
        if row["target"] == "aligned"
    ]
    return {
        "what": "Steady noises alone, from the pauses of the recordings.",
        "pieces": pieces,
        "left_out": left_out,
    }


def steady_noises_settings(data: Dataset) -> dict:
    return {"halves_by_hand": sides_of_people(data)}


def pause_noise_settings(data: Dataset) -> dict:
    return {
        "band_holds_the_singer": once(
            event["recording"]
            for event in data.events
            if SINGER_INSIDE in event["labels"]
        ),
        "cleaner_tests": once(
            track["recording"]
            for key, track in data.tracks.items()
            if data.stems[key].partition("-")[0] in SINGING
            and data.usage[NOISE, key]["side"] != LEARNING
        ),
    }


def clean_bands(data: Dataset, audio: Audio) -> list[dict]:
    bands: dict[str, dict] = {}
    for row in of_kind(data, "clean_band"):
        key = row["file_id"]
        if row["target"] == "aligned":
            pinned, name = audio.track(key), data.stems[key]
        else:
            pinned, name = audio.source(key), data.files[key].get("label") or key
        if pinned["sha256"] != row["sha256"]:
            raise ValueError(f"{row['id']}: the label is about another file than {key}")
        band = bands.setdefault(
            row["recording"],
            {
                "song": row["recording"],
                "why": row["reason"] or "its noise lies low under its playing",
                "tracks": [],
            },
        )
        band["tracks"].append({"name": name, **pinned, "gain_db": row["gain_db"]})
    for recording, band in bands.items():
        people = once(
            name
            for key in data.of_recording(recording)
            if data.stems[key] == BAND
            for name in data.performers(key)
        )
        if not people:
            raise ValueError(f"{recording}: nobody is named for its band")
        band["person"] = people[0]
    return list(bands.values())


def computed_stems(data: Dataset) -> list[dict]:
    return [
        {
            "song": data.tracks[key]["recording"],
            "stem": data.stems[key],
            "sha256": row["sha256"],
            "operations": row["operations"],
            "unexplained_db": row["unexplained_db"],
            "why": row["summary"],
        }
        for key, row in data.computed.items()
    ]


def every_voice(data: Dataset, audio: Audio) -> list[dict]:
    return [
        {
            "song": recording,
            "only": "to be read by the tools, never a list to learn from",
            "stems": {
                data.stems[key]: audio.track(key)
                for key in data.of_recording(recording)
                if data.tracks[key]["role"] != "fx"
            },
        }
        for recording in once(track["recording"] for track in data.tracks.values())
    ]


def clean_marks(data: Dataset) -> dict:
    marks = {
        "clean": [],
        "solos": [],
        "left out": {
            "voices": {},
            "bands": {what: [] for what in BANDS_LEFT_OUT.values()},
            "solos": {},
        },
    }
    out = marks["left out"]
    for event in data.events:
        for label in {QUIET, *BANDS_LEFT_OUT} & set(event["labels"]):
            key, why = event["track"], event["summary"]
            sure = {"sure": SURE[event["confidence"][0]], "why": why}
            if event["target"] == "source":
                if label == QUIET:
                    marks["solos"].append({"track": key, **sure})
                else:
                    out["solos"][key] = why
            elif label == QUIET:
                named = {"song": event["recording"], "track": data.stems[key]}
                marks["clean"].append({**named, **sure})
            elif data.stems[key] == BAND:
                out["bands"][BANDS_LEFT_OUT[label]].append(event["recording"])
            else:
                out["voices"][f"{event['recording']} {data.stems[key]}"] = why
    return marks


def never_clean(data: Dataset) -> list[dict]:
    return [
        {
            "known_as": event["recording"],
            "however_made": True,
            "why": event["summary"],
        }
        for event in data.events
        if "electrical_click" in event["labels"] and event["target"] == "aligned"
    ]


def moved(
    data: Dataset, songs: list[dict], stems: tuple[str, ...], pin: str
) -> list[dict]:
    listed = {
        song["stems"][stem]["sha256"]
        for song in songs
        for stem in stems
        if stem in song["stems"]
    }
    return [
        {
            "song": row["recording"],
            pin: row["sha256"],
            **(
                {
                    "places": [
                        [place["start_s"], place["shifts_s"]] for place in row["places"]
                    ]
                }
                if row["shift_allowed"]
                else {"stays": row["reason"]}
            ),
        }
        for row in data.repeats
        if row["sha256"] in listed
    ]


def bands_that_stay(data: Dataset) -> dict[str, str]:
    return {
        row["recording"]: row["reason"]
        for row in data.repeats
        if row["role"] == BAND and not row["shift_allowed"]
    }


def looked_at(data: Dataset, how: str) -> list[dict]:
    return [
        {
            "song": event["recording"],
            "track": data.stems[event["track"]],
            "from": event["start_s"],
            "to": event["end_s"],
            "kind": event["labels"][0],
            "seen": event["summary"],
        }
        for event in data.events
        if how in event["evidence_types"] and event["target"] == "aligned"
    ]


def pause_names(data: Dataset) -> dict:
    return {
        "by": "metadata/events.jsonl, evidence blind_pause_review",
        "pieces": looked_at(data, "blind_pause_review"),
    }


def pause_marks(data: Dataset) -> list[dict]:
    return looked_at(data, "pause_recheck")


def tops(data: Dataset) -> list[dict]:
    rows = []
    for key, track in data.tracks.items():
        told = (data.processing[key].get("manual_review") or {}).get("bandwidth")
        if told:
            rows.append(
                {
                    "song": track["recording"],
                    "stem": data.stems[key],
                    "of": track["sha256"],
                    "top_hz": told["top_hz"],
                    "once_compressed": told["prior_compression"],
                    "answer": told["bandwidth_status"],
                    "only_own_band": told["only_own_accompaniment"],
                }
            )
    return rows


def layer_of(data: Dataset, key: str) -> str:
    told = data.processing[key]["leakage"]
    if told["layer_match"] == "no_layer":
        return ""
    return f"less-headphones/{data.tracks[key]['recording']}/{data.stems[key]}"


def single_seconds(data: Dataset) -> tuple[list[dict], list[dict]]:
    voices, seconds = ([], [])
    for key, track in data.tracks.items():
        told = data.processing[key].get("leakage")
        if not told:
            continue
        voice, end = (data.voice(key), 0)
        voices.append(
            {
                "voice": voice,
                "song": track["recording"],
                "stem": data.stems[key],
                "group": told["group"],
                "headphones": told["headphones"],
                "of": track["sha256"],
                "layer": layer_of(data, key),
                "seconds": told["seconds"],
                "beat": told["beat"],
                "single_notes": told["single_notes"],
            }
        )
        for place in told["intervals"]:
            if place["start_s"] != end:
                raise ValueError(f"{voice}: a gap in its seconds at {end} s")
            end = place["end_s"]
            seconds.append(
                {
                    "voice": voice,
                    "from": place["start_s"],
                    "to": end,
                    "kind": place["kind"],
                }
            )
    return voices, seconds
