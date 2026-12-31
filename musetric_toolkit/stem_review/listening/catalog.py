import argparse
import json
import re
import sys
from collections.abc import Iterator
from pathlib import Path

from musetric_toolkit.stem_review.listening.main_cli import AnswerBook

TIME = r"(?<![\d:])(\d{1,2}):([0-5]\d(?:[.,]\d+)?)(?![\d:])"


def seconds(minutes: str, fraction: str) -> float:
    return int(minutes) * 60 + float(fraction.replace(",", "."))


def mentions(text: str, separators: tuple[str, ...] = ()) -> Iterator[dict]:
    words = ["-", "\N{EN DASH}", "\N{EM DASH}", "to", *separators]
    join = "|".join(re.escape(word) for word in words if word.strip())
    pattern = re.compile(TIME + rf"(?:\s*(?:{join})\s*{TIME})?", re.IGNORECASE)
    for match in pattern.finditer(text):
        first, last = seconds(*match.group(1, 2)), None
        if match[3] is not None:
            last = seconds(*match.group(3, 4))
        yield {
            "text": match[0],
            "offset": match.start(),
            "start_s": first,
            "end_s": last,
        }


def track_fields(item: dict, meta: dict, result: dict) -> None:
    prefix = "set" + item["id"] + "."
    if item.get("type") == "set":
        result[prefix + "lift-silence"] = {
            "item": item["id"],
            "kind": "playback",
        }
    for track in item.get("parts", []):
        kind = meta.get("part_kinds", {}).get(track.get("kind"), {})
        if kind.get("question"):
            key = prefix + track["file"]
            prompts = [
                kind["question"],
                kind.get("note"),
                *[v.get("question") for v in kind.get("more", [])],
            ]
            for number, prompt in enumerate(prompts):
                result[f"{key}.{number}"] = {
                    "item": item["id"],
                    "question": key,
                    "track": track["file"],
                    "prompt": prompt,
                    "kind": "note" if number == 1 else "role",
                }
    if item.get("told"):
        told = item["told"]
        for number in range(2):
            result[f"{told['question']}.{number}"] = {
                "item": item["id"],
                "question": told["question"],
                "prompt": told.get("about"),
                "kind": "previous",
            }


def fields(meta: dict) -> dict:
    result = {}
    for item in meta["items"]:
        track_fields(item, meta, result)
        if "bounds" in item:
            result["comments:" + item["id"]] = dict(
                item=item["id"],
                question=None,
                kind="comments",
                prompt="Comments",
                starts_s=item["starts_s"],
            )
        for question in item.get("questions", []):
            if "field" in question:
                result[question["id"]] = {
                    "item": item["id"],
                    "question": question["field"],
                    "prompt": question["text"],
                    "kind": question["kind"],
                    "track": question["track"],
                    "starts_s": item["starts_s"],
                }
                continue
            for number, part in enumerate(question["parts"]):
                key = f"{question['id']}.{number}"
                if key in result:
                    raise ValueError(f"Duplicate answer field {key}")
                result[key] = {
                    "item": item["id"],
                    "question": question["id"],
                    "prompt": question.get("text"),
                    "kind": part["kind"],
                    "starts_s": item.get("starts_s"),
                }
    return result


def records(
    meta: dict, book: AnswerBook, separators: tuple[str, ...] = ()
) -> Iterator[dict]:
    index = fields(meta)
    snapshot = book.snapshot()
    for key, text in snapshot["answers"].items():
        yield {
            "type": "current",
            "revision": snapshot["revision"],
            "saved": snapshot["saved"],
            "field": key,
            "binding": index.get(key.removesuffix(".note")),
            "value": text,
            "mentions": list(mentions(text, separators)),
        }
    if book.log_path.exists():
        with book.log_path.open(encoding="utf-8") as stream:
            for number, line in enumerate(stream, 1):
                change = json.loads(line)
                yield {"type": "change", "line": number, "change": change}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export answers, time mentions and edit history as JSON Lines."
    )
    parser.add_argument("--meta", type=Path, required=True)
    parser.add_argument("--answers", type=Path, required=True)
    parser.add_argument("--separator", action="append", default=[])
    args = parser.parse_args()
    book = AnswerBook(args.answers)
    meta = json.loads(args.meta.read_text(encoding="utf-8"))
    for record in records(meta, book, tuple(args.separator)):
        sys.stdout.write(json.dumps(record) + "\n")


if __name__ == "__main__":
    main()
