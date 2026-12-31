import os
from pathlib import Path

from musetric_toolkit.stem_review.listening.builder.rounds import write

PAIR_SIZE = 2
TEMPLATES = {
    "noise": [
        dict(
            id="sounds",
            label="What do you hear and where?",
            kind="events",
            options=["Hiss", "Click", "Hum", "Headphone bleed", "Breath", "Other"],
            help="Keep separate occurrences. Use points or ranges.",
        ),
        dict(
            id="action",
            label="Next step",
            kind="choice",
            options=["Keep", "Clean", "Exclude", "Review"],
            comment=True,
        ),
    ],
    "roles": [
        dict(
            id="role",
            label="Role",
            kind="choice",
            track="*",
            options=[
                "Lead",
                "Backing",
                "Double",
                "Harmony",
                "Instrument",
                "Effects",
                "Mixed",
                "Unknown",
            ],
            comment=True,
        ),
    ],
    "quality": [
        dict(
            id="verdict",
            label="Is this cleaning safe?",
            kind="choice",
            options=["Keep", "Revise", "Reject", "Unsure"],
            track="*",
            comment=True,
            help="Listen for lost breaths or quiet notes in the removed layer.",
        ),
        dict(
            id="issues",
            label="What changed?",
            kind="multi",
            options=["Noise remains", "Music lost", "Voice lost", "New artifact"],
            optional=True,
        ),
    ],
    "compare": [
        dict(
            id="pick",
            label="Preferred version",
            kind="choice",
            options=["A", "B", "Tie", "Unsure"],
            comment=True,
            tab="Preference",
        ),
        dict(
            id="confidence",
            label="Confidence",
            kind="rating",
            min=1,
            max=5,
            tab="Preference",
        ),
        dict(
            id="timing",
            label="Offset in milliseconds",
            kind="number",
            min=-500,
            max=500,
            optional=True,
            tab="Timing",
        ),
        dict(
            id="notes",
            label="What needs another listen?",
            kind="text",
            lines=3,
            optional=True,
            tab="Timing",
        ),
    ],
    "cards": [
        dict(
            id="decision",
            label="Ready to use?",
            kind="choice",
            options=["Yes", "No", "Unsure"],
        ),
        dict(id="notes", label="Evidence", kind="text", lines=3),
    ],
}


def example(template: str, path: Path, inputs: list[Path]) -> None:
    item = dict(id="item-1", title="Example", forms=[template])
    if template == "cards":
        item["context"] = (
            "Replace this text with a transcript, description or instructions."
        )
        if inputs:
            item["images"] = [
                dict(path=str(p.resolve()), caption=p.stem) for p in inputs
            ]
    else:
        if not inputs:
            inputs = [
                path.parent / (k + ".flac")
                for k in {
                    "noise": ["stem"],
                    "quality": ["input", "cleaned"],
                    "compare": ["first", "second"],
                    "roles": ["part-1", "part-2"],
                }[template]
            ]
        if (template == "compare" and len(inputs) != PAIR_SIZE) or (
            template == "quality" and len(inputs) < PAIR_SIZE
        ):
            raise ValueError(
                "Supply two files, or an input and candidates for quality."
            )
        tracks = {}
        for n, source in enumerate(inputs):
            key = f"track-{n+1}"
            name = source.stem
            if template == "quality":
                name = "As it was" if n == 0 else f"Candidate {n} / {name}"
            if template == "compare":
                name = ("A", "B")[n]
            try:
                file = os.path.relpath(source, path.parent)
            except ValueError:
                file = str(source.resolve())
            tracks[key] = dict(name=name, path=file)
        item["tracks"] = tracks
        item["mode"] = {"roles": "mix", "quality": "difference"}.get(template, "switch")
    write(
        path,
        dict(
            title=template.capitalize() + " review",
            forms={template: TEMPLATES[template]},
            items=[item],
        ),
    )
