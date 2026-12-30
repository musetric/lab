from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from musetric_toolkit.stem_training.manifest import CATALOG, DATA, PROJECT

ROUNDS = PROJECT / "rounds"
WORDS, ACCEPTED = (CATALOG / "reviews.json", CATALOG / "accepted_cuts.json")
LOOKED_AT = Path("first-training") / "cleaner" / "songs-1" / "looked-at.jsonl"
GOOD, LOOKERS = ("good", ("coordinator", "critic"))
ABOUT_NOISE = re.compile("\\b(noise|hum|hiss)\\b", re.IGNORECASE)
WITHOUT_NOISE = {
    "Is the recording clean?": "clean",
    "What do you hear in the cleaned tracks?": "all is well",
    "Is the noise of the room heard here?": "no",
    "Is noise still heard? Are the breath and the voice whole?": "all is well",
    (
        "Is hum, noise or sound from the headphones still "
        "heard? Is nothing missing from the sound itself?"
    ): "all is clean",
    "What is heard in the silence of the other microphone?": "quiet, all is well",
}
NAMED = ("page", "question", "answer")
ONLY_TESTS, WAITS = ("only tests", "waits for the ear")
NOT_HEARD = "not heard by the reviewer"
SYNTHESISED = "synthesised, by approved for synthesis"


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def sha_of_text(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def asked_there(meta: dict, name: str) -> tuple[str, list[str]] | None:
    def listed(options):
        return meta["options"][options] if isinstance(options, str) else options

    for item in meta["items"]:
        for question in item.get("questions", ()):
            if question["id"] == name:
                return (
                    question["text"],
                    next(
                        (
                            listed(part["options"])
                            for part in question["parts"]
                            if part["kind"] == "choice"
                        ),
                        [],
                    ),
                )
        for part in item.get("parts", ()):
            kind = meta.get("part_kinds", {}).get(part["kind"], {})
            if name == f"set{item['id']}.{part['file']}" and "question" in kind:
                return (kind["question"], listed(kind["options"]))
    return None


def fault_of_a_synthesiser(word: dict, data: Path) -> str:
    where, saved = (
        f"{word['page']}, {word['question']}",
        data / word["page"] / "answers.json",
    )
    if not word.get("shown_by"):
        return "nobody says what shows that it is a synthesiser"
    said = (
        read(saved)["answers"].get(word["question"], "").strip()
        if saved.exists()
        else ""
    )
    return (
        ""
        if said and sha_of_text(said) == word.get("beside_sha256")
        else f"{where}: the reviewer's rule on synthesisers does not stand there"
    )


def fault_of_one(word: dict, rounds: Path, data: Path) -> str:  # noqa: PLR0911
    if missing := [name for name in NAMED if not word.get(name)]:
        return f"no {', '.join(missing)}"
    if word["answer"] == SYNTHESISED:
        return fault_of_a_synthesiser(word, data)
    where = f"{word['page']}, {word['question']}"
    meta, saved = (
        rounds / word["page"] / "listen-meta.json",
        data / word["page"] / "answers.json",
    )
    if not meta.exists() or not saved.exists():
        return f"{where}: no such page with answers"
    asked = asked_there(read(meta), word["question"])
    if asked is None:
        return f"{where}: nothing of this name was asked"
    text, options = asked
    if not ABOUT_NOISE.search(" ".join((text, *options))):
        return f"{where}: the question did not ask about noise"
    if text not in WITHOUT_NOISE:
        return f"{where}: nobody has said which answer means without noise"
    answers = {
        name.removeprefix(word["question"] + "."): said.strip()
        for name, said in read(saved)["answers"].items()
        if name.startswith(word["question"] + ".") and said.strip()
    }
    ticked, beside = (
        answers.pop("0", ""),
        " ".join(answers[name] for name in sorted(answers)),
    )
    if ticked != word["answer"]:
        return f"{where}: the answer there is {ticked or 'none'}, not {word['answer']}"
    if ticked != WITHOUT_NOISE[text] and (
        not (
            word.get("for") == ONLY_TESTS
            and beside
            and (WITHOUT_NOISE[text] in ticked.split(" + "))
        )
    ):
        return f"{where}: answered {ticked}"
    if beside and sha_of_text(beside) != word.get("beside_sha256"):
        return (
            f"{where}: the reviewer wrote something beside it that "
            f"nobody has read for this list"
        )
    return ""


def version_of(commit: str, accepted: Path = ACCEPTED) -> dict | None:
    return (
        next(
            (
                version
                for version in read(accepted)["versions"]
                if commit and commit.startswith(version["commit"])
            ),
            None,
        )
        if accepted.exists()
        else None
    )


def word_of(row: dict, accepted: Path = ACCEPTED) -> str:
    if row.get("heard"):
        return "; ".join(
            (
                SYNTHESISED
                if word["answer"] == SYNTHESISED
                else f"the reviewer, {word['page']}, {word['question']}: {word['answer']}"  # noqa: E501
            )
            for word in row["heard"]
        )
    version = version_of(row.get("cut_by", ""), accepted)
    if version and NOT_HEARD in version:
        return f"cut by version {version['commit']}, looked at by the {' and the '.join(LOOKERS)}, not heard by the reviewer"  # noqa: E501
    return (
        f"cut by a version the reviewer accepted ({version['page']}, {version['answered']}), looked at by the {' and the '.join(LOOKERS)}"  # noqa: E501
        if version
        else ""
    )


def fault_of_version(commit: str, accepted: Path, data: Path) -> str:
    version = version_of(commit, accepted)
    if version is None:
        return f"cut by {commit or 'nobody knows what'}, a version that is not accepted"
    if version.get(NOT_HEARD):
        return ""
    saved = data / version["page"] / "answers.json"
    answers = read(saved)["answers"] if saved.exists() else {}
    unlike = [
        piece
        for piece in version["pieces"]
        if answers.get(f"{piece}.0", "").strip() != version["answer"]
    ]
    if unlike or not version["pieces"]:
        return (
            f"{version['page']}: {', '.join(unlike)} not answered {version['answer']}"
        )
    unread = [
        piece
        for piece in version["pieces"]
        if (beside := answers.get(f"{piece}.1", "").strip())
        and sha_of_text(beside) != version.get("beside_sha256", {}).get(piece)
    ]
    return (
        f"{version['page']}: the reviewer wrote something beside "
        f"{', '.join(unread)} that nobody has read"
        if unread
        else ""
    )


def fault_of_cut(commit: str, sound: str, accepted: Path, data: Path) -> str:
    if fault := fault_of_version(commit, accepted, data):
        return fault
    lines = (
        (data / LOOKED_AT).read_text(encoding="utf-8").splitlines()
        if (data / LOOKED_AT).exists()
        else []
    )
    looks = {
        look["by"]: look
        for look in map(json.loads, filter(str.strip, lines))
        if look["sound"] == sound
    }
    for looker in LOOKERS:
        if looker not in looks:
            return (
                f"cut by an accepted version, and the "
                f"{looker} has not looked at it ({sound[:12]})"
            )
        if looks[looker]["commit"] != commit:
            return f"the {looker} looked at a cut by {looks[looker]['commit']}, this one is by {commit}"  # noqa: E501
        if looks[looker]["verdict"] != GOOD:
            return f"the {looker} looked at it: {looks[looker]['verdict']}"
    return ""


def fault_of(  # noqa: PLR0913
    row: dict,
    sounds: list[str],
    teaches: bool,
    rounds: Path | None = None,
    data: Path | None = None,
    accepted: Path = ACCEPTED,
) -> str:
    words = {word.get("sound"): word for word in row.get("heard") or ()}
    if not words and "cut_by" not in row:
        return "no page, no question and no answer is named"
    for sound in sounds:
        if sound not in words and "cut_by" in row:
            if fault := fault_of_cut(row["cut_by"], sound, accepted, data or DATA):
                return fault
            continue
        if sound not in words:
            return f"the reviewer has not heard it as it is now ({sound[:12]})"
        if fault := fault_of_one(words[sound], rounds or ROUNDS, data or DATA):
            return fault
        if teaches and words[sound].get("for") == ONLY_TESTS:
            return (
                f"{words[sound]['page']}, {words[sound]['question']}: it may only test"
            )
    return ""
