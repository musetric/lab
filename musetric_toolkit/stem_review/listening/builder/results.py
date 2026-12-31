import json
from collections.abc import Iterator
from pathlib import Path

from musetric_toolkit.stem_review.listening.builder.comments import decode_comments
from musetric_toolkit.stem_review.listening.builder.forms import (
    frame,
    number,
    only,
    strings,
)
from musetric_toolkit.stem_review.listening.builder.media import digest
from musetric_toolkit.stem_review.listening.builder.rounds import read, verify
from musetric_toolkit.stem_review.listening.main_cli import AnswerBook


def decode(field: dict, raw: str, item: dict) -> object:
    kind = field["kind"]
    if not raw.strip():
        return None
    if kind == "text":
        return raw
    if kind in ("choice", "multi"):
        values = raw.split(" + ") if kind == "multi" else [raw]
        if len(set(values)) != len(values) or not set(values) <= set(field["options"]):
            raise ValueError("Unknown or repeated choice")
        return values if kind == "multi" else raw
    if kind in ("number", "rating"):
        value = int(raw) if kind == "rating" else float(raw)
        if not field["min"] <= number(value) <= field["max"]:
            raise ValueError("Out of bounds")
        return value
    return decode_events(field, raw, item)


def decode_events(field: dict, raw: str, item: dict) -> list:
    bounds = item["bounds"]
    tracks = {p["file"] for p in item["parts"]}
    events = json.loads(raw)
    if not isinstance(events, list):
        raise ValueError("Expected a list of events")
    ids = set()
    for event in events:
        only(event, "id start end label note layers")
        if set(strings(event["layers"])) - tracks:
            raise ValueError("Unknown event layer")
        uid = event["id"]
        if not isinstance(uid, str) or not uid or uid in ids:
            raise ValueError("Bad event ID")
        ids.add(uid)
        start = frame(event["start"])
        end = event["end"]
        if not bounds["start"] <= start < bounds["end"] or (
            end is not None and not start < frame(end) <= bounds["end"]
        ):
            raise ValueError("Out of bounds")
        if event["label"] not in field["options"] or not isinstance(event["note"], str):
            raise ValueError("Bad event label or note")
    return events


def records(meta: dict, answers: dict) -> Iterator[dict]:
    unused = set(answers)
    for item in meta["items"]:
        lift = "set" + item["id"] + ".lift-silence"
        unused.discard(lift)
        comment_key = "comments:" + item["id"]
        unused.discard(comment_key)
        try:
            comments = decode_comments(answers.get(comment_key, "[]"), item)
        except (ValueError, TypeError, KeyError, OverflowError) as error:
            raise ValueError(f"Invalid comments for {item['id']}") from error
        labels = []
        required = []
        for q in item["questions"]:
            key = q["id"]
            unused.discard(key)
            note = key + ".note"
            if q.get("comment"):
                unused.discard(note)
            try:
                value = decode(q, answers.get(key, ""), item)
            except (ValueError, TypeError, KeyError, OverflowError) as error:
                raise ValueError(f"Invalid answer to {key}") from error
            if value is None and not q.get("optional"):
                required.append(key)
            labels.append(
                dict(
                    id=key,
                    field=q["field"],
                    label=q["label"],
                    kind=q["kind"],
                    track=q["track"],
                    value=value,
                    comment=answers.get(note),
                )
            )
        yield dict(
            id=item["id"],
            title=item["title"],
            window=item["bounds"],
            parts=item["parts"],
            images=item["images"],
            lift=answers.get(lift),
            complete=not required,
            missing=required,
            answers=labels,
            comments=comments,
        )
    if unused:
        raise ValueError(f"Unknown answer IDs: {sorted(unused)}")


class RoundBook(AnswerBook):
    def __init__(self, folder: Path, meta: dict) -> None:
        super().__init__(folder / "answers.json")
        self.session = digest(folder / "round.json")
        self.meta = meta
        if self.path.exists() and read(self.path).get("session") != self.session:
            raise ValueError("Answers belong to another round")
        self.validate(self.answers)

    def validate(self, answers: dict) -> None:
        for _ in records(self.meta, answers):
            pass

    def state(self) -> dict:
        return super().state() | {"session": self.session}

    def write(self, data: dict) -> None:
        super().write(data | {"session": self.session})

    def replace(
        self, revision: int, answers: dict[str, str]
    ) -> tuple[dict, dict | None]:
        self.validate(answers)
        return super().replace(revision, answers)


def export(folder: Path, output: Path) -> None:
    meta = verify(folder)
    book = RoundBook(folder, meta)
    bindings = read(folder / "sources.json")
    with output.open("x", encoding="utf-8", newline="\n") as stream:
        for record in records(meta, book.answers):
            record.update(
                session=book.session,
                revision=book.revision,
                sources=bindings[record["id"]],
            )
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
