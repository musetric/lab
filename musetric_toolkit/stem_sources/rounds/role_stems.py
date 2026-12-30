# ruff: noqa: PLR2004
from __future__ import annotations

import argparse
import json
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import musetric_toolkit.stem_sources.rounds.split_roles as split
from musetric_toolkit.stem_sources.output import emit
from musetric_toolkit.stem_sources.rounds import copy_fit, equaliser

albumdb = split.albumdb
rebuild = split.rebuild
RATE = split.RATE
FRAME = split.FRAME
SCALE = 1 << split.STEM_BITS - 1
MIN_LEAD_SILENCE_FRAMES = 100
MIN_ALONE_FRAMES = split.MIN_TAIL_FRAMES
STEMS = (
    "dry_lead",
    "lead_fx",
    "fx",
    "double_harmony",
    "backing",
    "harmony_backing",
    "voices",
    "instrumental",
)
LEFT_OUT = "left_out"
ANSWER_STEMS = {
    "lead (dry)": "dry_lead",
    "double or harmony of the lead": "double_harmony",
    "backing": "backing",
    "drifts between harmony and backing": "harmony_backing",
    "not a voice": "instrumental",
    "effect alone": "fx",
    "instrumental without voice": "instrumental",
}
ONE_VOICE_STEMS = {"one dry voice": "dry_lead", "yes": "instrumental"}
ONE_VOICE_RULE = (
    "The stems of the answers of a page for songs with one "
    "voice, whose questions are under asked. The page "
    "answers are his literal words; reading says how the "
    "yes about the instrumental is read, and why."
)
VOICE_COUNT_STEMS = {
    "one dry voice": "dry_lead",
    "one voice with an effect": "lead_fx",
    "more than one voice": "voices",
}
VOICE_COUNT_RULE = {
    "stems": VOICE_COUNT_STEMS,
    "lead_fx": (
        "The lead vocal with its time effects in one: he hears "
        "one voice with an effect, and no take without it is "
        "published. It says what is voice and what is band, not "
        "what is dry."
    ),
    "rule": (
        "The stems of the answers of a page for songs with one "
        "voice, whose questions are under asked. The page "
        "answers are his literal words."
    ),
}
SOURCES = {
    "page answer": (
        "The stem of the role the listener chose for the track "
        "on the round's listening page (answer_stems)."
    ),
    "note": (
        "The owner's note on the track on the same page: the "
        "role and the passages it names, at the song times it "
        "gives."
    ),
    "sorting": (
        "The class of the song in docs/dataset.md, which "
        "follows from his labels: in class 3 the parts he could "
        "not tell apart go into harmony_backing, in class 4 "
        "every voice goes into voices."
    ),
    "small step": "The step docs/dataset.md names for a song of class 2.",
    "lead silence": (
        "A cut where the lead falls silent or returns, by the " "rule lead_silence."
    ),
}
LATER_SOURCES = {
    "split check": split.SOURCES["split check"],
    "reading": (
        "Our reading by the rule of split.md, not the "
        "listener's label: he has not named the role, or not "
        "there. It waits for his ear."
    ),
    "split result": (
        "The owner's answers on the page of "
        "rounds/split-result, where he heard the stems "
        "(verdicts.md there): he confirmed the role or "
        "corrected it."
    ),
    "passage answer": (
        "The owner's answers to the questions about passages on "
        "the round's page (passage_answers of the song)."
    ),
    "lead check": split.SOURCES["lead check"],
}
READ_PHRASES_RULE = (
    "Where a label has phrases, the track changes its role "
    "within the song, as its source says and split.md "
    "tells: each is a role with the start of its first and "
    "the end of its last phrase, and the track is cut "
    "between them at its quietest 10 ms frame, over a "
    "crossfade of that frame; 50 ms if that frame is within "
    "20 dB of the track's active level. With fades_in the "
    "passage before fades out and this one in over the span "
    "given, linearly and with equal gain: there a voice "
    "that leads for the silent main lead meets the main "
    "lead, which has preference "
    "(rounds/split-result/README.md)."
)
CAUTION_RULE = (
    "A passage that may be used for the stem named by for, "
    "but that is not a good example of it by the listener's "
    "word: a training may skip it or give it less weight. "
    "Weaker than unfit, which is not to be used for what it "
    "names."
)
SET_ASIDE_RULE = (
    "False for a song that is set aside, for the reason "
    "under set_aside: its labels, roles and stems are kept, "
    "but it does not enter the first training set."
)
KEPT = (
    "id",
    "class",
    "first_training_set",
    "set_aside",
    "clean_enough",
    "passage_answers",
    "split_check",
    "split_result",
    "lead_check",
    "effects_check",
    "fx",
    "end",
    "unfit",
    "caution",
)
STEM_TEXTS = {
    "dry_lead": "The lead vocal without time effects.",
    "fx": (
        "The wet return of the lead's time effects, delay and "
        "reverb, without the dry voice."
    ),
    "double_harmony": (
        "Doubles and harmonies: the lead's line repeated in "
        "full together with it, whoever sings it."
    ),
    "backing": "Backing: other material and short phrases.",
    "harmony_backing": (
        "Class 3 only: the parts in which harmony and backing "
        "are mixed and not told apart, summed."
    ),
    "voices": "Class 4 only: every voice of the song summed, the lead with them.",
    "instrumental": "Everything that is not a voice.",
}


@dataclass(frozen=True)
class Round:
    tools: rebuild.Tools
    recipe: rebuild.Recipe
    folder: Path

    def audio(self, clip: dict, track: dict, length: int) -> np.ndarray:
        level = 10 ** (clip["gain"]["db"] / 20)
        return (
            rebuild.song_track(self.tools, self.recipe, clip, track, self.folder)[
                :length
            ]
            * level
        )

    def source(self, clip: dict, source: dict) -> np.ndarray:
        samples = rebuild.song_source(
            self.tools, self.recipe, clip, source, self.folder
        )
        return rebuild.placed_source(samples, source, clip["samples"])

    def loudness(self, samples: np.ndarray) -> float:
        with tempfile.TemporaryDirectory() as stage:
            return rebuild.measured_float(
                self.tools, self.recipe, samples, Path(stage) / "track.wav"
            )["I"]


@dataclass
class Mixed:
    stems: dict[str, np.ndarray]
    total: np.ndarray
    inside: np.ndarray
    page: np.ndarray


def added_track(name: str, label: dict) -> dict:
    length = {"samples": label["samples"]} if "samples" in label else {}
    return {
        "name": name,
        "role": "vocal",
        "channels": "dual-mono",
        "sources": [
            {
                "path": label["file"],
                "channels": label["channels"],
                "gain": 1.0,
                **length,
            }
        ],
    }


def recipe_track(clip: dict, record: dict) -> dict:
    if "file" in record["label"]:
        return added_track(record["name"], record["label"])
    return next(track for track in clip["tracks"] if track["name"] == record["name"])


def track_audio(data: Round, clip: dict, record: dict, samples: int) -> np.ndarray:
    audio = data.audio(clip, recipe_track(clip, record), samples)
    if "equaliser" not in record:
        return audio
    heard = equaliser.applied(
        audio[:, 0], equaliser.read(record["equaliser"]["coefficients"])
    )
    return np.column_stack([heard, heard])


def copied_track(clip: dict, group: dict) -> dict:
    return recipe_track(
        clip, {"name": group["of"], "label": group.get("edited_in", {})}
    )


def copy_spans(group: dict) -> list:
    return [
        copy_fit.Span(
            round(split.seconds_of(start) * RATE),
            round(split.seconds_of(end) * RATE),
            late,
        )
        for start, end, late in group["spans"]
    ]


def held_copy(
    data: Round, clip: dict, group: dict, audio: np.ndarray
) -> tuple[np.ndarray, dict]:
    voice, spans = (
        data.audio(clip, copied_track(clip, group), len(audio)).mean(1),
        copy_spans(group),
    )
    inputs, copy, planted = (
        [copy_fit.delayed(voice, span) for span in spans],
        np.zeros_like(audio),
        [],
    )
    for channel in range(audio.shape[1]):
        pieces = [audio[span.start : span.end, channel] for span in spans]
        found = copy_fit.fitted(pieces, inputs)
        planted.append(copy_fit.planted_error(pieces, inputs, found))
        for span, piece in zip(spans, found, strict=False):
            copy[span.start : span.end, channel] += piece
    return (copy, copy_report(audio, voice, copy, spans, planted))


def copy_report(
    audio: np.ndarray,
    voice: np.ndarray,
    copy: np.ndarray,
    spans: list,
    planted: list[float],
) -> dict:
    own = sum(float(np.sum(copy[span.start : span.end] ** 2)) for span in spans)
    rest = sum(
        float(np.sum((audio - copy)[span.start : span.end] ** 2)) for span in spans
    )
    lead = sum(
        float(np.sum(voice[span.start - span.late : span.end - span.late] ** 2))
        for span in spans
    )
    return {
        "seconds": round(sum(span.end - span.start for span in spans) / RATE, 2),
        "against_the_voice_db": round(split.power_db(own / audio.shape[1] / lead), 1),
        "rest_against_it_db": round(split.power_db(rest / own), 1),
        "planted_and_left_db": round(split.power_db(float(np.mean(planted))), 1),
    }


def held_copies(
    data: Round, clip: dict, record: dict, audio: np.ndarray
) -> list[tuple[dict, np.ndarray, dict]]:
    return [
        (group, *held_copy(data, clip, group, audio))
        for group in record["label"].get("copies", [])
    ]


def summed(copies: list[tuple[dict, np.ndarray, dict]], like: np.ndarray) -> np.ndarray:
    return sum((copy for _, copy, _ in copies), np.zeros_like(like))


def check_label(song: str, name: str, label: dict) -> None:
    roles = [
        label["role"],
        *(
            passage["role"]
            for passage in label.get("stated", []) + label.get("phrases", [])
        ),
    ]
    roles += [label[key] for key in ("where_lead_silent", "also_in") if key in label]
    unknown = [role for role in roles if role not in (*STEMS, LEFT_OUT)]
    if unknown or label["source"] not in {**SOURCES, **LATER_SOURCES}:
        raise SystemExit(f"{song} {name}: unknown roles {unknown} or source in {label}")
    if (
        label["source"] == "page answer"
        and {**ANSWER_STEMS, **ONE_VOICE_STEMS, **VOICE_COUNT_STEMS}.get(
            label["page_answer"]
        )
        != label["role"]
    ):
        raise SystemExit(
            f"{song} {name}: {label['page_answer']!r} is not {label['role']}"
        )


def check_labels(labels: dict, clips: dict) -> None:
    named = [song["id"] for song in labels["songs"] + labels["not_built"]]
    if sorted(named) != sorted(clips):
        raise SystemExit(
            f"the labels name songs {sorted(named)}, the recipe {sorted(clips)}"
        )
    for song in labels["songs"]:
        tracks = {track["name"]: track["label"] for track in song["tracks"]}
        known = [name for name, label in tracks.items() if "file" not in label]
        if sorted(known) != sorted(
            track["name"] for track in clips[song["id"]]["tracks"]
        ):
            raise SystemExit(
                f"{song['id']}: the labels name {sorted(known)}, not the tracks of the recipe"  # noqa: E501
            )
        for name, label in tracks.items():
            check_label(song["id"], name, label)


def check_answers(labels: dict, path: Path) -> None:
    stored = split.read_json(path)
    wrong = []
    for song in labels["songs"]:
        for track in song["tracks"]:
            if "file" in track["label"]:
                continue
            answer = track["label"]["page_answer"]
            given = stored["answers"].get(f"set{song['id']}.{track['name']}.0")
            if given != answer:
                wrong.append(
                    f"{song['id']} {track['name']}: the labels say {answer!r}, the answers file {given!r}"  # noqa: E501
                )
    if wrong:
        raise SystemExit(
            "the labels differ from the answers file:\n" + "\n".join(wrong)
        )
    emit(
        f"every page answer of the labels is in {path}, revision {stored['revision']}",
        flush=True,
    )


def check_questions(asked: dict, path: Path) -> None:
    page = split.read_json(path)
    texts = {
        kind["question"] for kind in page["part_kinds"].values() if "question" in kind
    }
    texts |= {
        question["text"] for item in page["items"] for question in item["questions"]
    }
    unknown = [text for text in asked.values() if text not in texts]
    if unknown:
        raise SystemExit(f"{path} asks none of {unknown}")
    emit(f"every question under asked is in {path}", flush=True)


def lead_silences(power: np.ndarray, active: float) -> list[tuple[int, int]]:
    silent = split.levels_db(power) < active - split.LEAD_SILENT_BELOW_DB
    return [
        run
        for run in split.true_runs(silent)
        if run[1] - run[0] >= MIN_LEAD_SILENCE_FRAMES
    ]


def alone_runs(
    power: np.ndarray, active: float, silences: list[tuple[int, int]]
) -> list[tuple[int, int]]:
    sounding = split.bridged(
        split.levels_db(power) >= active - split.TRACK_SOUNDING_WITHIN_DB,
        split.BRIDGED_DIP_FRAMES,
    )
    return [
        (start + first, start + last)
        for start, end in silences
        for first, last in split.true_runs(sounding[start:end])
        if last - first >= MIN_ALONE_FRAMES
    ]


def lead_silent_passages(
    record: dict, power: np.ndarray, silences: list[tuple[int, int]]
) -> list[dict]:
    found = []
    for start, end in silences:
        if alone_runs(power, record["active_level_db"], [(start, end)]):
            found.append(
                {
                    "role": record["label"]["where_lead_silent"],
                    "from": split.clock(start * FRAME / RATE) if start else None,
                    "to": split.clock(end * FRAME / RATE) if end < len(power) else None,
                }
            )
    return found


def cut_record(
    record: dict, power: np.ndarray, silences: list[tuple[int, int]], samples: int
) -> None:
    label, source = (record["label"], "note")
    if "phrases" in label:
        record.update(
            split.phrase_plan(
                label["phrases"],
                label["source"],
                power,
                record["active_level_db"],
                samples,
            )
        )
        split.check_cuts(record["name"], record["cuts"], samples)
        return
    if "where_lead_silent" in label:
        label, source = (
            {**label, "stated": lead_silent_passages(record, power, silences)},
            "lead silence",
        )
    roles, boundaries = split.stated_plan(label, record["role"])
    record["cuts"] = [
        split.quiet_cut(power, record["active_level_db"], stated, about, source)
        for stated, about in boundaries
    ]
    split.check_cuts(record["name"], record["cuts"], samples)
    record["passages"] = split.passages_of(roles, record["cuts"], samples)


def fitted_equaliser(data: Round, clip: dict, record: dict, samples: int) -> dict:
    model = next(
        track
        for track in clip["tracks"]
        if track["name"] == record["label"]["equalised_to"]
    )
    wet = data.audio(clip, model, samples)
    dry = data.audio(clip, recipe_track(clip, record), samples)
    if not all(np.array_equal(audio[:, 0], audio[:, 1]) for audio in (wet, dry)):
        raise SystemExit(
            f"{clip['id']} {record['name']}: only a mono track is equalised"
        )
    text = equaliser.written(
        equaliser.fitted(
            dry[:, 0], wet[:, 0], equaliser.taps_of(equaliser.MILLISECONDS)
        )
    )
    heard = equaliser.applied(dry[:, 0], equaliser.read(text))
    loudness = {
        "of_the_model": data.loudness(wet),
        "raw": data.loudness(dry),
        "equalised": data.loudness(np.column_stack([heard, heard])),
    }
    return {
        "loudness_lufs": loudness,
        "equaliser": {
            "left_of_the_model_db": round(equaliser.left_db(wet[:, 0], heard), 1),
            "coefficients": text,
        },
    }


def harmony_alone(
    tracks: list[dict], powers: dict, silences: list[tuple[int, int]]
) -> list[dict]:
    found = []
    for record in tracks:
        if record["name"] not in powers:
            continue
        power, active = (powers[record["name"]], record["active_level_db"])
        for start, end in alone_runs(power, active, silences):
            if split.role_at(record, start * FRAME / RATE) == "double_harmony":
                found.append(
                    {
                        "track": record["name"],
                        "start_seconds": round(start * FRAME / RATE, 2),
                        "length_seconds": round((end - start) * FRAME / RATE, 2),
                        "against_active_db": round(
                            split.power_db(float(power[start:end].mean())) - active, 1
                        ),
                    }
                )
    return sorted(found, key=lambda run: (run["start_seconds"], run["track"]))


def song_samples(clip: dict, song_label: dict) -> int:
    return (
        round(split.seconds_of(song_label["end"]["at"]) * RATE)
        if "end" in song_label
        else clip["samples"]
    )


def track_record(data: Round, clip: dict, labelled: dict, samples: int) -> dict:
    record = {
        "name": labelled["name"],
        "label": labelled["label"],
        "role": labelled["label"]["role"],
    }
    if "equalised_to" in record["label"]:
        record.update(fitted_equaliser(data, clip, record, samples))
    return record


def measured_tracks(
    data: Round, clip: dict, song_label: dict, samples: int
) -> tuple[list[dict], dict, np.ndarray]:
    tracks, powers, lead = ([], {}, np.zeros((samples, 2)))
    for labelled in song_label["tracks"]:
        record = track_record(data, clip, labelled, samples)
        tracks.append(record)
        if record["role"] == "instrumental":
            continue
        audio = track_audio(data, clip, record, samples)
        copies = held_copies(data, clip, record, audio)
        if copies:
            record["copies_taken_out"] = [report for _, _, report in copies]
            audio = audio - summed(copies, audio)
        powers[record["name"]] = split.frame_power(audio)
        record["active_level_db"] = round(split.active_db(powers[record["name"]]), 2)
        if record["role"] == "dry_lead":
            lead += audio
    return (tracks, powers, split.frame_power(lead))


def song_record(data: Round, clip: dict, song_label: dict) -> dict:
    samples = song_samples(clip, song_label)
    tracks, powers, lead_power = measured_tracks(data, clip, song_label, samples)
    lead_active = round(split.active_db(lead_power), 2) if np.any(lead_power) else None
    silences = [] if lead_active is None else lead_silences(lead_power, lead_active)
    for record in tracks:
        cut_record(record, powers.get(record["name"]), silences, samples)
    if lead_active is not None:
        silences = lead_silences(
            split.lead_by_passage(lead_power, tracks, powers), lead_active
        )
    song = {key: song_label[key] for key in KEPT if key in song_label}
    return {
        **song,
        "song": clip["song"],
        "samples": samples,
        "lead_active_level_db": lead_active,
        "tracks": tracks,
        "harmony_alone": harmony_alone(tracks, powers, silences),
    }


def phrase_settings(labels: list[dict]) -> dict:
    checked = any(label["source"] == "split check" for label in labels)
    rules = {
        "rule": split.PHRASES_RULE if checked else READ_PHRASES_RULE,
        "harmony_alone": (
            "Measured with the voices that lead for the silent main "
            "lead counted as the lead."
        ),
    }
    if checked:
        rules["goes_with_the_voice"] = (
            "A copy marked so is not left out: it goes where the "
            "track it is a copy of goes, so that one recording is "
            "in one stem."
        )
    return {"phrases": rules}


def later_settings(songs: list[dict]) -> dict:
    labels = [track["label"] for song in songs for track in song["tracks"]]
    used = {
        name: text
        for name, text in LATER_SOURCES.items()
        if name in {label["source"] for label in labels}
    }
    found = {"sources": {**SOURCES, **used}} if used else {}
    if any("phrases" in label for label in labels):
        found.update(phrase_settings(labels))
    answered = {
        label["page_answer"]
        for label in labels
        if label["source"] in ("page answer", "note") and "page_answer" in label
    }
    if "yes" in answered:
        found["one_voice_answers"] = {"stems": ONE_VOICE_STEMS, "rule": ONE_VOICE_RULE}
    elif answered & VOICE_COUNT_STEMS.keys():
        found["one_voice_answers"] = VOICE_COUNT_RULE
    if any("caution" in song for song in songs):
        found["caution"] = CAUTION_RULE
    if any("first_training_set" in song for song in songs):
        found["first_training_set"] = SET_ASIDE_RULE
    if any("lead_check" in song for song in songs):
        found["lead_check"] = split.LEAD_CHECK_RULE
    if any("effects_check" in song for song in songs):
        found["effects_check"] = split.EFFECTS_CHECK_RULE
    if any("fx" in song for song in songs):
        found["fx"] = split.FX_RULE
    return found


def settings() -> dict:
    return {
        "stems": {
            "names": STEM_TEXTS,
            LEFT_OUT: (
                "What goes into no stem and is not written: a track or "
                "a passage the labels leave out."
            ),
            "also_in": (
                "A track with also_in goes whole into that stem too, so "
                "the stems of its passages are a part of it and are not "
                "to be added to it."
            ),
            "answer_stems": ANSWER_STEMS,
            "level": (
                "The level of the round's listening page: every track "
                "at the gains of its files in recipe.json and the one "
                "gain of its song there, gain.db, which brings the sum "
                "of all the song's tracks to -24 LUFS, or less where a "
                "true peak of -3 dBTP limits it. No other gain, so a "
                "song keeps the balance the listener heard."
            ),
            "format": {
                "codec": "flac",
                "compression_level": split.FLAC_LEVEL,
                "bits": split.STEM_BITS,
                "rate": RATE,
                "channels": 2,
            },
            "steps": (
                "Tracks are decoded and placed as recipe.json's "
                "song_steps say. A track adds to the stem of its role "
                "in each of its passages; at a cut the passage before "
                "fades out and the one after fades in, linearly and "
                "with equal gain. A stem is rounded to 24 bits without "
                "dither; one without any sound is not written, its "
                "target is zero."
            ),
        },
        "sources": SOURCES,
        "equaliser": {
            "milliseconds": equaliser.MILLISECONDS,
            "taps": equaliser.taps_of(equaliser.MILLISECONDS),
            "ridge": equaliser.RIDGE,
            "rule": (
                "A track of the label's file, not of the recipe, gets "
                "the equalisation and the level of the track named by "
                "equalised_to: one fixed filter over the whole song, "
                "the least squares fit of that track by the file, both "
                "at the level above, with ridge times the file's energy "
                "added to the diagonal. The filter looks only back and "
                "is too short to hold a reverb. Its coefficients are "
                "recorded with the track, and the stems are built with "
                "them as written."
            ),
        },
        "copies": {
            "filter_taps": copy_fit.BEFORE + copy_fit.AFTER,
            "gain_bands_hz": [round(edge) for edge in copy_fit.EDGES_HZ],
            "gain_course_seconds": round(
                (copy_fit.COURSE_FRAMES + 1) * copy_fit.HOP / RATE, 3
            ),
            "gain_looseness": copy_fit.LOOSENESS,
            "fade_seconds": copy_fit.FADE / RATE,
            "rule": (
                "Where a label has copies, the track holds the "
                "recording of the track named by of, found and timed by "
                "measurement (tools/rounds/copies.py and split.md), not "
                "by the listener's ear. Every span is its start, its "
                "end and how many samples the copy comes after the "
                "recording, before it if negative. With edited_in the "
                "recording was cut or stretched in that file first, and "
                "the copy is timed and fitted from there. Spans that "
                "follow each other overlap by the fade. The copy is "
                "fitted and taken out of the track's stem, and goes to "
                "left_out: one filter for the spans of a group, then in "
                "each band a gain that may move with time, held to 1 "
                "the more firmly the louder the rest of the track is. "
                "In copies_taken_out, against_the_voice_db is the "
                "copy's level against the recording, rest_against_it_db "
                "that of what stays in the track there, and "
                "planted_and_left_db what is left, with the harm done "
                "to the rest, when the same copy is put on that rest "
                "played backwards and taken out again."
            ),
        },
        "end": "A song with an end is cut there; nothing after it is in any stem.",
        "active_level": f"The RMS of a track over its 100 ms frames within {split.ACTIVE_WITHIN_DB:g} dB of its loudest, as in round 2.",  # noqa: E501
        "cutting": {
            "search_seconds": split.SEARCH_SECONDS,
            "crossfade_seconds": split.CROSSFADE / RATE,
            "loud_within_db": split.LOUD_WITHIN_DB,
            "loud_crossfade_seconds": split.LOUD_CROSSFADE / RATE,
            "rule": (
                "As in round 2: a track is cut at its quietest 10 ms "
                "frame within 0.75 s of the stated time, the nearest "
                "among equals, over a crossfade of that frame. If that "
                "frame is within 20 dB of the track's active level, the "
                "track is cut at the stated time over 50 ms and the cut "
                "is marked loud."
            ),
        },
        "lead_silence": {
            "lead": "The sum of the song's dry_lead tracks.",
            "lead_silent_below_db": split.LEAD_SILENT_BELOW_DB,
            "min_silence_seconds": MIN_LEAD_SILENCE_FRAMES * FRAME / RATE,
            "track_sounding_within_db": split.TRACK_SOUNDING_WITHIN_DB,
            "min_alone_seconds": MIN_ALONE_FRAMES * FRAME / RATE,
            "rule": (
                "In 10 ms frames, the lead is silent where it stays "
                "more than 35 dB below its active level for 1 s or "
                "longer; a shorter gap is a pause between words or "
                "lines. A track sounds alone where it stays within 30 "
                "dB of its own active level for 0.25 s or longer in "
                "such a silence, dips of up to 30 ms bridged. A track "
                "whose label says where_lead_silent takes that role "
                "over every silence of the lead in which it sounds "
                "alone, cut at the edges of the silence as the cutting "
                "rule says."
            ),
            "harmony_alone": (
                "Where a track that is double and harmony sounds alone, "
                "by the same rule: listed for the listener, not moved. "
                "The level is that of the passage against the track's "
                "active level."
            ),
        },
    }


def open_round(args: argparse.Namespace) -> tuple[Round, dict]:
    data = split.read_json(args.recipe)
    tools = albumdb.ffmpeg_tools(args.ffmpeg, data["ffmpeg"])
    return (
        Round(tools, rebuild.Recipe(data), args.round),
        {clip["id"]: clip for clip in data["clips"]},
    )


def used_tracks(clip: dict, song: dict) -> list[dict]:
    groups = [
        group for track in song["tracks"] for group in track["label"].get("copies", [])
    ]
    return [recipe_track(clip, track) for track in song["tracks"]] + [
        copied_track(clip, group) for group in groups
    ]


def check_files(songs: list[dict], clips: dict, args: argparse.Namespace) -> None:
    used = [
        {**clips[song["id"]], "tracks": used_tracks(clips[song["id"]], song)}
        for song in songs
    ]
    rebuild.check_inputs(used, split.read_json(args.sources), args.round)


def write_roles(args: argparse.Namespace) -> None:
    labels = split.read_json(args.labels)
    data, clips = open_round(args)
    check_labels(labels, clips)
    if args.answers:
        check_answers(labels, args.answers)
    if args.meta:
        check_questions(labels["asked"], args.meta)
    for key, path in (
        ("passage_answers", args.answers),
        ("clean_enough", args.answers),
        ("split_check", args.passage_answers),
        ("split_result", args.result_answers),
        ("lead_check", args.lead_answers),
        ("effects_check", args.effects_answers),
    ):
        if path:
            split.check_passage_answers(
                {song["id"]: song[key] for song in labels["songs"] if key in song}, path
            )
    check_files(labels["songs"], clips, args)
    songs = []
    for song_label in labels["songs"]:
        song = song_record(data, clips[song_label["id"]], song_label)
        cuts = [cut for track in song["tracks"] for cut in track["cuts"]]
        emit(
            f"{song['id']}: {len(cuts)} cuts, {sum(cut['loud'] for cut in cuts)} loud, {len(song['harmony_alone'])} passages of harmony alone",  # noqa: E501
            flush=True,
        )
        songs.append(song)
    roles = {
        key: labels[key]
        for key in ("round", "about", "recipe", "answers", "asked", "reading")
        if key in labels
    }
    roles.update(settings())
    roles.update(later_settings(songs))
    roles.update({"not_built": labels["not_built"], "songs": songs})
    albumdb.write_text(args.out, albumdb.compact(roles) + "\n")


def stays(group: dict) -> bool:
    return bool(group.get("goes_with_the_voice"))


def used_stems(song: dict) -> list[str]:
    roles = {
        passage["role"] for track in song["tracks"] for passage in track["passages"]
    }
    roles |= {
        track["label"]["also_in"]
        for track in song["tracks"]
        if "also_in" in track["label"]
    }
    roles |= {
        LEFT_OUT
        for track in song["tracks"]
        for group in track["label"].get("copies", [])
        if not stays(group)
    }
    return [name for name in (*STEMS, LEFT_OUT) if name in roles]


def inner_stems(song: dict) -> set[str]:
    return {
        passage["role"]
        for track in song["tracks"]
        if "also_in" in track["label"]
        for passage in track["passages"]
    }


def peak_db(samples: np.ndarray):
    return (
        split.rounded(albumdb.db(float(np.max(np.abs(samples)))), 2)
        if samples.size
        else "-inf"
    )


def rounded_stem(name: str, samples: np.ndarray) -> np.ndarray:
    ints = np.round(samples * SCALE)
    if ints.max() > SCALE - 1 or ints.min() < -SCALE:
        raise SystemExit(f"{name} peaks at {np.max(np.abs(samples)):.4f} of full scale")
    return ints.astype(np.int32)


def stem_report(data: Round, path: Path, ints: np.ndarray) -> dict:
    md5 = split.write_stem(data.tools, path, ints)
    dual = bool(np.array_equal(ints[:, 0], ints[:, 1]))
    return {
        "file": f"{path.parent.name}/{path.name}",
        "pcm_md5": md5,
        "channels": "dual-mono" if dual else "stereo",
        "peak_dbfs": peak_db(ints / SCALE),
    }


def difference(found: np.ndarray, wanted: np.ndarray) -> dict:
    error = found - wanted
    return {
        "error_db": split.rounded(split.relative_db(error, wanted), 1),
        "largest_error_dbfs": peak_db(error),
    }


def page_sum(data: Round, clip: dict, samples: int) -> np.ndarray:
    paths = [
        data.folder / clip["folder"] / f"{track['name']}.flac"
        for track in clip["tracks"]
    ]
    return sum(
        rebuild.decode(data.tools, data.recipe, path)[:samples] for path in paths
    )


def after_end(data: Round, clip: dict, samples: int) -> dict:
    if samples == clip["samples"]:
        return {}
    rest = sum(
        data.audio(clip, track, clip["samples"])[samples:] for track in clip["tracks"]
    )
    return {
        "after_end": {
            "seconds": round(len(rest) / RATE, 3),
            "peak_dbfs": peak_db(rest),
            "rms_dbfs": split.rounded(albumdb.db(albumdb.rms(rest)), 2),
        }
    }


def mixed(data: Round, clip: dict, song: dict) -> Mixed:
    mix = Mixed(
        {name: np.zeros((song["samples"], 2)) for name in used_stems(song)},
        *(np.zeros((song["samples"], 2)) for _ in range(3)),
    )
    for record in song["tracks"]:
        audio = track_audio(data, clip, record, song["samples"])
        copies = held_copies(data, clip, record, audio)
        for group, copy, _ in copies:
            if stays(group):
                split.add_track(
                    mix.stems,
                    copy,
                    next(
                        track
                        for track in song["tracks"]
                        if track["name"] == group["of"]
                    ),
                )
            else:
                mix.stems[LEFT_OUT] += copy
        split.add_track(mix.stems, audio - summed(copies, audio), record)
        mix.total += audio
        if "file" not in record["label"]:
            mix.page += audio
        if "also_in" in record["label"]:
            mix.stems[record["label"]["also_in"]] += audio
            mix.inside += audio
    return mix


def written_stems(
    data: Round, mix: Mixed, inner: set[str], folder: Path
) -> tuple[dict, np.ndarray, np.ndarray]:
    reports, decoded, decoded_inner = (
        {},
        np.zeros_like(mix.total),
        np.zeros_like(mix.total),
    )
    for name in list(mix.stems):
        ints = rounded_stem(f"{folder.name} {name}", mix.stems.pop(name))
        reports[name] = stem_report(data, folder / f"{name}.flac", ints)
        target = decoded_inner if name in inner else decoded
        target += ints / SCALE
    return (reports, decoded, decoded_inner)


def song_stems(data: Round, clip: dict, song: dict, out_dir: Path) -> dict:
    samples, inner = (song["samples"], inner_stems(song))
    mix = mixed(data, clip, song)
    left_out = mix.stems.pop(LEFT_OUT, np.zeros((samples, 2)))
    outer = sum((stem for name, stem in mix.stems.items() if name not in inner))
    float_error = float(np.max(np.abs(outer + left_out - mix.total)))
    stems, decoded, decoded_inner = written_stems(
        data, mix, inner, out_dir / song["id"]
    )
    report = {
        "id": song["id"],
        "class": song["class"],
        "gain_db": clip["gain"]["db"],
        "seconds": round(samples / RATE, 3),
        "stems": stems,
        "float_max_abs_error": float_error,
        "sum_check": difference(decoded, mix.total - left_out),
    }
    if inner:
        report["inner_check"] = {
            "stems": sorted(inner),
            **difference(decoded_inner, mix.inside),
        }
    report["stems"].update(
        split.copied_effects(data.tools, song, data.folder.parent, out_dir / song["id"])
    )
    report["page_check"] = difference(page_sum(data, clip, samples), mix.page)
    if np.any(left_out):
        report[LEFT_OUT] = {"peak_dbfs": peak_db(left_out)}
    return {**report, **after_end(data, clip, samples)}


def kept_reports(path: Path, only: list[str] | None) -> list[dict]:
    if not only or not path.exists():
        return []
    return [
        report for report in split.read_json(path)["songs"] if report["id"] not in only
    ]


def write_stems(args: argparse.Namespace) -> None:
    roles = split.read_json(args.roles)
    data, clips = open_round(args)
    songs = [
        song for song in roles["songs"] if not args.only or song["id"] in args.only
    ]
    if args.only and len(songs) != len(set(args.only)):
        raise SystemExit(
            f"no songs {sorted(set(args.only) - {song['id'] for song in songs})} in {args.roles}"  # noqa: E501
        )
    present = [
        str(args.out / song["id"]) for song in songs if (args.out / song["id"]).exists()
    ]
    if present:
        raise SystemExit(f"{present} already exist; nothing is overwritten")
    check_files(songs, clips, args)
    check_path = args.out / split.CHECK_NAME
    reports = kept_reports(check_path, args.only)
    for song in songs:
        report = song_stems(data, clips[song["id"]], song, args.out)
        check = report["sum_check"]
        emit(
            f"{song['id']}: {', '.join(report['stems'])}; sum within {check['error_db']} dB, before rounding {report['float_max_abs_error']:.1e}; the page within {report['page_check']['error_db']} dB",  # noqa: E501
            flush=True,
        )
        reports.append(report)
    reports.sort(key=lambda report: report["id"])
    albumdb.write_text(check_path, json.dumps({"songs": reports}, indent=1) + "\n")


def stem_rows(check: dict) -> list[str]:
    found = {name for song in check["songs"] for name in song["stems"]}
    names = sorted(found, key=lambda name: (STEMS.index(name.split("-")[0]), name))
    rows = [
        f"| Item | Class | Song gain, dB | Length, s | {' | '.join(names)} | Sum error, dB | Largest error, dBFS | Against the page, dB |",  # noqa: E501
        "| --- | ---: | ---: | ---: |" + " ---: |" * (len(names) + 3),
    ]
    for song in check["songs"]:
        peaks = [
            f"{song['stems'][name]['peak_dbfs']:.2f}" if name in song["stems"] else ""
            for name in names
        ]
        rows.append(
            f"| {song['id']} | {song['class']} | {song['gain_db']:+.2f} | {song['seconds']:.1f} | {' | '.join(peaks)} | {song['sum_check']['error_db']:.1f} | {song['sum_check']['largest_error_dbfs']:.1f} | {song['page_check']['error_db']:.1f} |"  # noqa: E501
        )
    return rows


def alone_rows(roles: dict) -> list[str]:
    rows = [
        "| Item | Track | Start | Length, s | Against its active level, dB |",
        "| --- | --- | --- | ---: | ---: |",
    ]
    for song in roles["songs"]:
        for run in song["harmony_alone"]:
            rows.append(
                f"| {song['id']} | `{run['track']}` | {split.clock(run['start_seconds'])} | {run['length_seconds']:.2f} | {run['against_active_db']:+.1f} |"  # noqa: E501
            )
    return rows


def md5_rows(check: dict) -> list[str]:
    rows = ["| File | Channels | PCM md5 |", "| --- | --- | --- |"]
    return rows + [
        f"| `{stem['file']}` | {stem['channels']} | `{stem['pcm_md5']}` |"
        for song in check["songs"]
        for stem in song["stems"].values()
    ]


def checked_tables(args: argparse.Namespace, tables: dict[str, list[str]]) -> None:
    tables = {name: rows for name, rows in tables.items() if len(rows) > 2}
    albumdb.write_text(
        args.out, "\n\n".join("\n".join(rows) for rows in tables.values()) + "\n"
    )
    if args.doc is None:
        return
    doc = args.doc.read_text(encoding="utf-8")
    missing = [name for name, rows in tables.items() if "\n".join(rows) not in doc]
    if missing:
        raise SystemExit(f"{missing} are not in {args.doc} as written")
    emit(f"all {len(tables)} tables are in {args.doc} as written")


def write_tables(args: argparse.Namespace) -> None:
    roles, check = (split.read_json(args.roles), split.read_json(args.check))
    checked_tables(
        args,
        {
            "the stems": stem_rows(check),
            "the cuts": split.cut_rows(roles),
            "the harmony alone": alone_rows(roles),
            "the stems' PCM md5": md5_rows(check),
        },
    )


def add_inputs(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--recipe", type=Path, required=True, help="the round's recipe.json"
    )
    parser.add_argument(
        "--sources",
        type=Path,
        required=True,
        help="the round's sources.json, to check the inputs",
    )
    parser.add_argument(
        "--round",
        type=Path,
        required=True,
        help="the round's data folder, with its files and clips",
    )
    parser.add_argument(
        "--ffmpeg",
        required=True,
        help="ffmpeg executable; ffprobe is taken from the same folder",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build the role stems of a round's labelled songs from "
            "the tracks of its recipe.json, at the level of its "
            "listening page, with the cutting of split_roles.py. "
            "Run roles, stems and tables in this order. Everything "
            "runs headless and nothing is played."
        )
    )
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")
    roles = commands.add_parser(
        "roles",
        help="find the cuts and write roles.json",
        description=(
            "Read the labels of --labels (each song's class, end, "
            "unfit passages and tracks, each track's label; "
            "everything else in it is ignored and written anew, so "
            "the committed roles.json must come out byte for byte "
            "the same), find the cuts, the equaliser of a track "
            "that is not in the recipe and the passages of harmony "
            "without the lead, and write roles.json."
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
        "--answers",
        type=Path,
        help="the round's answers file, to check the page answers against",
    )
    roles.add_argument(
        "--meta",
        type=Path,
        help=(
            "the round's listen-meta.json, to check that it asks "
            "the questions under asked"
        ),
    )
    roles.add_argument(
        "--passage-answers",
        type=Path,
        help="the answers file of rounds/split-check, to check against",
    )
    roles.add_argument(
        "--result-answers",
        type=Path,
        help="the answers file of rounds/split-result, to check against",
    )
    roles.add_argument(
        "--lead-answers",
        type=Path,
        help="the answers file of rounds/lead-check, to check against",
    )
    roles.add_argument(
        "--effects-answers",
        type=Path,
        help="the answers file of rounds/effects-check, to check against",
    )
    roles.add_argument(
        "--out", type=Path, required=True, help="the roles.json to write"
    )
    roles.set_defaults(run=write_roles)
    stems = commands.add_parser(
        "stems",
        help="write the stems of every song",
        description=(
            "Write <out>/<song>/<stem>.flac and check that each "
            "file decodes to what was written, that the stems of a "
            "song and what is left out sum to its tracks, and that "
            "its tracks sum to the clips of the listening page. The "
            "fx files a song names are copied beside them from the "
            "folder that holds the round's. The md5s, peaks and "
            "errors go to <out>/check.json. No song's folder is "
            "overwritten; to build one again, move it aside first "
            "and give --only."
        ),
    )
    stems.add_argument(
        "--roles", type=Path, required=True, help="the round's roles.json"
    )
    add_inputs(stems)
    stems.add_argument(
        "--out",
        type=Path,
        required=True,
        help="the folder of the stems, such as <round>/stems",
    )
    stems.add_argument(
        "--only",
        nargs="+",
        metavar="ID",
        help="only these songs; the others of check.json are kept",
    )
    stems.set_defaults(run=write_stems)
    tables = commands.add_parser(
        "tables",
        help="write the tables of split.md",
        description=(
            "Write split.md's tables as Markdown and, with --doc, "
            "check that each is in it as written."
        ),
    )
    tables.add_argument(
        "--roles", type=Path, required=True, help="the round's roles.json"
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
        "--doc", type=Path, help="the round's split.md to check the tables against"
    )
    tables.set_defaults(run=write_tables)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
