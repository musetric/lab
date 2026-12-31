import copy
import json
import re
from collections import Counter

DATA_FOLDERS = {21: "round-21-again", 30: "round-27"}
META_FOLDERS = {30: "round-30"}
COMPARED_ROUND = 21
CHOIR_ROUND = 16
PLAIN_ROUND = 24
AGAIN_ROUND = 30
SONG_ROUNDS = range(11, 16)
BESIDE_THE_VOICE = {
    "On the voice": ["reverb or echo", "distorted"],
    "Noise": [
        "steady hum or hiss",
        "noise from outside",
        "clicks, knocks, rustle",
        "breath hits the microphone",
    ],
    "Else": ["breath, mouth", "something else", "near silence", "don't know"],
}
IN_SONG = {
    "Sounds in it": ["lead", "harmony or double", "backing", "instrumental"],
    "Quiet behind it, as from headphones": [
        "quiet lead",
        "quiet harmony",
        "quiet backing",
        "quiet instrumental",
    ],
    **BESIDE_THE_VOICE,
}
ALONE = {
    "Sounds in it": [
        "one voice",
        "several voices",
        "speech",
        "an audience",
        "an instrument or a band",
    ],
    "Quiet behind it, as from headphones": ["quiet voice", "quiet instrumental"],
    **BESIDE_THE_VOICE,
}
ROLE = ["lead", "harmony or double", "backing", "don't know"]
HEARD = [
    "only voice",
    "voice with instrumental",
    "only instrumental",
    "something else",
    "don't know",
]
CLEAN = ["clean enough", "not clean enough", "don't know"]
VOICE_TRACK = {
    "question": "What is in this track?",
    "options": "in song",
    "note": "comment",
    "note_placeholder": "a second voice at 1:12, the hum is at 50 Hz…",
}
BAND_TRACK = {
    "question": "What is in this track?",
    "options": "in song",
    "note": "comment",
    "note_placeholder": "a voice, quietly at 0:40…",
}
BAND_KINDS = ("band", "instrumental", "instrument", "wind")
ANSWERED_ROUNDS = (21, 25)
IN_WORDS = {
    "in song": IN_SONG,
    "alone": ALONE,
    "role": ROLE,
    "time": ["in time", "out of time", "don't know"],
    "player": ["a real player", "a program", "don't know"],
    "clean": CLEAN,
}
ASKED_IN_WORDS = {
    "voice": "heard",
    "voice_inside": "heard",
    "heard": "heard",
    "person": "heard",
    "only": "heard",
    "piece": "role",
    "fit": "time",
    "played": "player",
    "clean": "clean",
}
OF_ONE_VOICE = ("one", "dry")
SHORT = {
    "voice": ("What do you hear?", ""),
    "only": ("What do you hear?", ""),
    "person": (
        "What do you hear?",
        "Singing, speech, an audience, and singing or growling into "
        "the instrument: all of it counts as voice.",
    ),
    "fit": ("First: are the parts in time?", ""),
    "front": (
        "Who is the front singer?",
        "The voice you follow when all of them sound together.",
    ),
    "belongs": ("Where does it belong in a song?", ""),
    "clean": ("Clean enough to learn from?", ""),
    "q": ("Clean enough to learn from?", ""),
}
SOUND_OF = re.compile(r"How do(?:es)? (?P<what>.+?) sound to you.*")
SET_BY_MEASURES = re.compile(r".*set by measures and not by ear: (?P<where>.+)")
CHANGES = re.compile(
    r"If .+ changes?: (?P<when>.+?)\. (?P<rest>.*)What is (?P<asked>.+) there\?"
)
RESTS = re.compile(
    r"(?P<lead>.+) rests? at (?P<when>.+), and (?P<asked>.+) sounds?\. "
    r"Who leads there, and what is .+\?"
)
ROLE_TABS = {"Another role here?": "Another role", "Who leads here?": "Who leads"}
MOST_CHOICES_OF_A_TAB = 6
LABELS = {"played by a person": "played by", "like somebody singing": "like singing"}
VOICE_KINDS = ("vocal", "single", "choir", "solo")
KNOWN_BEFORE = {"the lead)": "lead", "harmony)": "harmony or double"}
PLAIN_TRACKS = {"voice": VOICE_TRACK, "other": VOICE_TRACK, "band": BAND_TRACK}


def data_folder(number: int) -> str:
    return DATA_FOLDERS.get(number, f"round-{number}")


def split_name(name: str) -> tuple[int, str]:
    number, _, item = name.partition("/")
    return int(number), item


def new_ids(names: list[str]) -> dict[str, str]:
    seen = Counter(
        split_name(name)[1] for name in names if split_name(name)[0] != AGAIN_ROUND
    )
    found = {}
    for name in names:
        number, item = split_name(name)
        if number == AGAIN_ROUND:
            found[name] = f"{item}-2"
        else:
            found[name] = item if seen[item] == 1 else f"{item}-r{number}"
    return found


def usual_kind(number: int, key: str, kind: dict) -> dict:
    if key == "known" and number in SONG_ROUNDS:
        return {**VOICE_TRACK, "optional": True}
    if key in VOICE_KINDS:
        return {**kind, **VOICE_TRACK}
    if key in BAND_KINDS and "options" in kind:
        return {
            **kind,
            "question": BAND_TRACK["question"],
            "options": BAND_TRACK["options"],
        }
    return (
        {**kind, "options": f"{number} {kind['options']}"}
        if "options" in kind
        else kind
    )


def clean_and_notes(item_id: str) -> list[dict]:
    return [
        {
            "id": f"{item_id}.clean",
            "text": SHORT["clean"][0],
            "parts": [
                {"kind": "radio", "options": "clean"},
                {
                    "kind": "text",
                    "label": "what is wrong, and when",
                    "placeholder": "",
                    "optional": True,
                },
            ],
        },
        notes(item_id),
    ]


def notes(item_id: str) -> dict:
    return {
        "id": f"{item_id}.notes",
        "text": "Notes",
        "optional": True,
        "parts": [{"kind": "notes"}],
    }


def on_its_tracks(moved: dict) -> None:
    for question in moved["questions"]:
        for time in question.get("at") or []:
            moved["cuts"].append(
                f"The other voice sings at {int(time) // 60}:{int(time) % 60:02d}."
            )
    moved["questions"] = [
        question
        for question in moved["questions"]
        if question["id"].rpartition(".")[2] not in PLAIN_TRACKS
    ]
    for part in moved["parts"]:
        part["kind"] = f"{part['file']} r{PLAIN_ROUND}"


def plain_question(question: dict) -> dict:
    plain = {
        key: value for key, value in question.items() if key not in ("purpose", "opens")
    }
    if any(part["kind"] == "places" for part in question["parts"]):
        plain["parts"] = [
            question["parts"][0],
            {
                "kind": "text",
                "label": "what it is, and when",
                "placeholder": "0:12.3\N{EN DASH}0:15.0",
                "optional": True,
            },
        ]
        plain["marks"] = True
    if question.get("purpose"):
        plain["text"] = f"{question['text']} {question['purpose']}"
    return plain


def short_prompt(question: dict, kind: str, text: str) -> None:
    if kind in SHORT:
        question["text"], question["more"] = SHORT[kind]
        where = SET_BY_MEASURES.fullmatch(text)
        if where:
            question["more"] = f"Listen at the times: {where['where']}"
        elif "no fault" in text:
            question["more"] = "A room or a church around it is no fault."
    sound = SOUND_OF.fullmatch(text)
    if sound:
        titles = {
            "played": f"Who plays {sound['what']}?",
            "singing": "Like singing?",
            "sounds": text.replace(" to you", ""),
        }
        question["text"] = titles[kind]
        if kind == "singing":
            question["more"] = f"How often you could take {sound['what']} for a singer."


def in_words(question: dict) -> None:
    name = question["id"].rpartition(".")[2]
    kind = name.rstrip("0123456789")
    text = question["text"]
    short_prompt(question, kind, text)
    changed, rests = CHANGES.fullmatch(text), RESTS.fullmatch(text)
    if changed:
        question["text"], question["more"] = (
            "Another role here?",
            f"{changed['when']}. {changed['rest']}Only "
            "if it differs from the role in Tracks.",
        )
    if rests:
        question["text"], question["more"] = (
            "Who leads here?",
            f"{rests['when']}. {rests['lead']} rests.",
        )
    found = changed or rests
    if found and "label" not in question["parts"][0]:
        question["parts"][0]["label"] = found["asked"]
    for part in question["parts"]:
        if isinstance(part.get("options"), str):
            asked = part["options"].partition(" ")[2]
            part["options"] = ASKED_IN_WORDS.get(
                name if asked == "yn" else asked, part["options"]
            )
        if part.get("label") in LABELS:
            part["label"] = LABELS[part["label"]]


def said_by_the_tracks(question: dict) -> bool:
    return any(
        str(part.get("options")).endswith(" whole") for part in question["parts"]
    )


def of_one_voice(item: dict) -> None:
    asked = [
        question
        for question in item["questions"]
        if question["id"].rpartition(".")[2] in OF_ONE_VOICE
    ]
    if not asked:
        return
    place = item["questions"].index(asked[0])
    item["questions"] = [
        question for question in item["questions"] if question not in asked
    ]
    item["questions"].insert(
        place,
        {
            "id": f"{item['id']}.heard",
            "text": "What do you hear?",
            "more": "A double or a choir counts as several voices.",
            "parts": [
                {"kind": "radio", "options": "heard"},
                {
                    "kind": "text",
                    "label": "comment",
                    "placeholder": "",
                    "optional": True,
                },
            ],
        },
    )


def a_comment_for_each_choice(item: dict) -> None:
    heard = "in song" if item["type"] == "set" else "alone"
    for question in item["questions"]:
        choices = [part for part in question["parts"] if part["kind"] == "radio"]
        for part in choices:
            if part["options"] == "heard":
                part["options"] = heard
        if len(choices) > 1 or any(
            part.get("alone") or part.get("label") for part in choices
        ):
            question["parts"] = [{**part, "note": True} for part in choices]


def band_place_by_place(item: dict) -> None:
    asked = [
        question
        for question in item["questions"]
        if question["parts"][0].get("options") == "heard"
        and len(question.get("alone", [])) == 1
    ]
    if not asked:
        return
    parts = [
        {"kind": "radio", "options": "heard", "alone": question["alone"][0]}
        for question in asked
    ]
    joined = {
        "id": f"{item['id']}.band",
        "tab": "Band alone",
        "text": "Band alone: what do you hear?",
        "more": "Each button plays the instrumental alone.",
        "each": True,
        "parts": [*parts, asked[0]["parts"][1]],
    }
    place = item["questions"].index(asked[0])
    item["questions"] = [
        question for question in item["questions"] if question not in asked
    ]
    item["questions"].insert(place, joined)


def into_tabs(questions: list[dict]) -> None:
    choices, numbers = Counter(), Counter()
    for question in questions:
        tab = ROLE_TABS.get(question["text"])
        if not tab:
            question.setdefault("tab", "Whole song")
            continue
        asked = sum(part["kind"] == "radio" for part in question["parts"])
        if choices[tab] + asked > MOST_CHOICES_OF_A_TAB or not numbers[tab]:
            numbers[tab] += 1
            choices[tab] = 0
        choices[tab] += asked
        question["tab"] = tab if numbers[tab] == 1 else f"{tab} {numbers[tab]}"


def set_tracks(moved: dict, item: dict, number: int, kinds: dict[str, str]) -> None:
    for part in moved.get("parts", []):
        if part["kind"] == "known" and number in SONG_ROUNDS:
            part["now"] = KNOWN_BEFORE[part["name"].rpartition(": ")[2]]
        part["kind"] = kinds[part["kind"]]
    if number == COMPARED_ROUND:
        for part in moved["parts"][1:]:
            part["off"] = True
        moved["questions"][0]["at"] = item["moments"]
        moved["questions"][0]["optional"] = True


def moved_item(
    item: dict, name: str, new_id: str, group: dict, kinds: dict[str, str]
) -> dict:
    number, old_id = split_name(name)
    moved = copy.deepcopy(item)
    moved["id"] = new_id
    moved["from"] = name
    moved["label"] = item.get("label") or group["label"]
    moved["role"] = item.get("role") or ""
    moved["gains"] = item.get("gains") or "none"
    moved["questions"] = [plain_question(question) for question in moved["questions"]]
    for question in moved["questions"]:
        question["id"] = new_id + question["id"][len(old_id) :]
        for part in question["parts"]:
            if isinstance(part.get("options"), str):
                part["options"] = f"{number} {part['options']}"
    if number not in (*ANSWERED_ROUNDS, AGAIN_ROUND):
        moved["questions"] = [
            question
            for question in moved["questions"]
            if not said_by_the_tracks(question)
        ]
        for question in moved["questions"]:
            in_words(question)
        band_place_by_place(moved)
        of_one_voice(moved)
        a_comment_for_each_choice(moved)
    set_tracks(moved, item, number, kinds)
    top = [*([group["about"]] if group.get("about") else []), *item.get("hear", [])]
    moved["notes"] = item.get("notes") or []
    if item["type"] == "set":
        moved["cuts"] = top + (item.get("cuts") or [])
    else:
        moved["notes"] = top + moved["notes"]
    if number == PLAIN_ROUND and item["type"] == "set":
        on_its_tracks(moved)
    if number == CHOIR_ROUND:
        moved["questions"] += (
            clean_and_notes(new_id) if item["type"] == "set" else [notes(new_id)]
        )
    into_tabs(moved["questions"])
    return moved


def in_piece(item: dict, name: str, new_id: str, before: float, label: str) -> dict:
    return {
        "id": new_id,
        "from": name,
        "label": label,
        "type": "clip",
        "file": item["file"],
        "role": "the same passage inside its piece",
        "artist": item["artist"],
        "title": item["title"],
        "url": item["url"],
        "license": item["license"],
        "notes": [f"Nothing is asked here. The passage begins at 0:{before:02.0f}."],
        "questions": [],
    }


def merge(
    queue: dict, metas: dict[int, dict], manifests: dict[int, dict]
) -> tuple[dict, dict]:
    if (
        not manifests
        or len(
            {json.dumps(m["spectrogram"], sort_keys=True) for m in manifests.values()}
        )
        != 1
    ):
        raise ValueError("Expected a common spectrogram scale")
    names = [name for group in queue["groups"] for name in group["items"]]
    if len(set(names)) != len(names):
        raise ValueError("an item stands in the queue twice")
    ids = new_ids(names)
    options, renamed = dict(IN_WORDS), {}
    part_kinds = {f"{key} r{PLAIN_ROUND}": kind for key, kind in PLAIN_TRACKS.items()}
    for number, meta in metas.items():
        options.update(
            {f"{number} {key}": value for key, value in meta["options"].items()}
        )
        for key, value in meta["part_kinds"].items():
            renamed[number, key] = f"{key} r{number}"
            part_kinds[f"{key} r{number}"] = usual_kind(number, key, value)
    items, built = [], {}
    for group in queue["groups"]:
        for name in group["items"]:
            number, old_id = split_name(name)
            by_id = {item["id"]: item for item in metas[number]["items"]}
            kinds = {key: renamed[number, key] for key in metas[number]["part_kinds"]}
            items.append(moved_item(by_id[old_id], name, ids[name], group, kinds))
            built[ids[name]] = moved_tracks(
                manifests[number]["items"][old_id], number, old_id, ids[name]
            )
            around = by_id[old_id].get("around")
            if around:
                long_id = f"{ids[name]}-long"
                items.append(
                    in_piece(
                        {**by_id[old_id], "file": around},
                        f"{number}/{around}",
                        long_id,
                        by_id[old_id]["before"],
                        group["label"],
                    )
                )
                built[long_id] = moved_tracks(
                    manifests[number]["items"][around], number, around, long_id
                )
    first = manifests[next(iter(manifests))]
    meta = {
        "title": "Everything to label",
        "summary_title": "Everything to label: answers",
        "options": options,
        "part_kinds": part_kinds,
        "items": items,
    }
    return meta, {
        "format": first["format"],
        "generated": first["generated"],
        "spectrogram": first["spectrogram"],
        "items": built,
    }


def moved_tracks(built: dict, number: int, old_id: str, new_id: str) -> dict:
    moved = copy.deepcopy(built)
    moved["spectrogram"]["src"] = f"r{number}/{built['spectrogram']['src']}"
    for track in moved["tracks"]:
        track["src"] = f"r{number}/{track['src']}"
    return moved
