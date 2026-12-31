import json
import math

from musetric_toolkit.stem_review.listening.builder.forms import (
    frame,
    number,
    only,
    strings,
    text,
)
from musetric_toolkit.stem_review.listening.builder.media import MAX_DB

MIN_LOOP_SECONDS = 0.01


def check_time(timing: dict, bounds: dict) -> None:
    only(timing, "start end cursor view")
    start = frame(timing["start"])
    cursor = frame(timing["cursor"])
    end = timing["end"]
    if not bounds["start"] <= start < bounds["end"]:
        raise ValueError("Time outside the excerpt")
    if end is None:
        if cursor != start:
            raise ValueError("Point differs from the cursor")
    elif not start <= cursor < frame(end) <= bounds["end"]:
        raise ValueError("Invalid loop")
    elif end - start < min(
        bounds["end"] - bounds["start"],
        math.ceil(bounds["rate"] * MIN_LOOP_SECONDS),
    ):
        raise ValueError("Loop shorter than the player minimum")
    view = timing["view"]
    only(view, "start end low_hz high_hz")
    if not (
        bounds["start"] <= frame(view["start"]) < frame(view["end"]) <= bounds["end"]
        and 0 < number(view["low_hz"]) < number(view["high_hz"])
    ):
        raise ValueError("Invalid spectrogram view")


def check_mix(mix: dict, item: dict) -> None:
    only(mix, "mode version enabled solo layers loudness_db lift")
    if (
        mix["mode"] != item["mode"]
        or type(mix["lift"]) is not bool
        or frame(mix["loudness_db"]) > MAX_DB
    ):
        raise ValueError("Invalid listening settings")
    parts = {part["file"]: part for part in item["parts"]}
    for key in ("enabled", "solo", "layers"):
        ids = strings(mix[key])
        if len(set(ids)) != len(ids) or set(ids) - parts.keys():
            raise ValueError("Unknown or repeated layer")
    version = mix["version"]
    if mix["mode"] == "difference":
        candidate = parts[version]
        if candidate["layer"] != "candidate":
            raise ValueError("Invalid comparison version")
        shown = [k for k, v in parts.items() if v.get("way") == candidate["way"]]
    else:
        if version is not None:
            raise ValueError("Unexpected comparison version")
        shown = list(parts)
    layers = [k for k in shown if k in mix["solo"]] or [
        k for k in shown if k in mix["enabled"]
    ]
    if version and layers == shown:
        layers = [item["parts"][0]["file"]]
    if mix["layers"] != layers:
        raise ValueError("Inconsistent mix")


def check_marker(marker: dict, item: dict) -> None:
    only(marker, "time mix tab")
    if not item["parts"] or (marker["time"] is None and marker["mix"] is None):
        raise ValueError("Missing audio or marker")
    if marker["tab"] not in {q.get("tab") for q in item["questions"]}:
        raise ValueError("Unknown tab")
    if marker["time"] is not None:
        check_time(marker["time"], item["bounds"])
    if marker["mix"] is not None:
        check_mix(marker["mix"], item)


def decode_comments(raw: str, item: dict) -> list:
    notes = json.loads(raw)
    if not isinstance(notes, list):
        raise ValueError("Expected a list of comments")
    fields = {q["id"] for q in item["questions"]}
    ids = set()
    for note in notes:
        only(note, "id question text labels markers")
        uid = text(note["id"])
        if uid in ids:
            raise ValueError("Duplicate comment ID")
        ids.add(uid)
        if note["question"] is not None and note["question"] not in fields:
            raise ValueError("Unknown question")
        labels = strings(note["labels"])
        markers = note["markers"]
        if (
            not isinstance(note["text"], str)
            or not isinstance(markers, list)
            or len(set(labels)) != len(labels)
            or not (note["text"].strip() or markers or labels)
        ):
            raise ValueError("Bad comment")
        for marker in markers:
            check_marker(marker, item)
    return notes
