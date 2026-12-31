from __future__ import annotations

import argparse
import hashlib
import json
import time
import zlib
from collections import Counter
from collections.abc import Iterator, Mapping
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from musetric_toolkit.stem_training.card import free_gib
from musetric_toolkit.stem_training.diagnostics.label_audit import (
    AGREE,
    HALF,
    IN_BAND,
    PLAYS,
    SILENT,
    SWAPPED,
    TURNS,
    VOICES,
    WET,
    in_turns,
    labelled_dry,
    laid_places,
    level,
    likeness,
    moved_places,
    number_among,
    places_of,
    power,
    products,
    wet_row,
)
from musetric_toolkit.stem_training.examples import (
    Examples,
    Recipe,
    decibels,
    read_pinned,
    reverb,
    seconds,
    smooth_size,
)
from musetric_toolkit.stem_training.kinds import kinds
from musetric_toolkit.stem_training.manifest import (
    CATALOG,
    ROUNDS,
    checked_file,
    say,
    setting,
)
from musetric_toolkit.stem_training.recorded_rooms import rooms_for
from musetric_toolkit.stem_training.separate import DATA, SONGS, learned_songs
from musetric_toolkit.stem_training.shapes import built
from musetric_toolkit.stem_training.song_unet import (
    RATE,
    SongNetwork,
    lowest_to_the_band,
)
from musetric_toolkit.stem_training.voice_levels import read, run_idle

RUNS = DATA / "first-training"
OUT = RUNS / "label-audit"
VOICELESS = 4
ALL_STEMS, WHO_LEADS = "every stem", "who leads"
TRACKS = {
    IN_BAND: ("instrumental", ALL_STEMS),
    SWAPPED: ("dry_lead", "double_harmony", "backing", ALL_STEMS),
    WET: ("dry_lead",),
    "lead": ("dry_lead", ALL_STEMS),
    "harmony": ("double_harmony", ALL_STEMS),
    "backing": ("backing", ALL_STEMS),
    "voices": ("voices", ALL_STEMS),
}
JUDGED, LEADS, HEARD_WHOLE, NOBODY = (
    "this place was judged by ear",
    "who leads in this song was told by ear",
    "the whole track was heard",
    "nobody since the first labelling",
)
FIRST = (30, 60, 100)
SLOWEST_STEP, LEAST_FREE = 1.2, 1.0
PLANT_HALVES, PLANT_APART, PLANTS_A_SONG = 8, 20, 6
PLANT_DB = (-15, -5, -20, -15, -10, -25)
ROOM_DB = -15


def young() -> list[str]:
    return setting(
        "label_looks",
        "young",
        "early weights that judge, as paths under the folder of the runs",
    )


def late() -> str:
    return setting(
        "label_looks",
        "late",
        "weights that have learned their labels by heart and judge only songs they do"
        " not know",
    )


def singers_to_lay() -> list[str]:
    return setting(
        "label_looks",
        "singers",
        "songs whose clean leads are laid into bands of others",
    )


def rows_beside(path: Path, what: str) -> dict | list:
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    say(f"no {path.name}: {what}")
    return []


def model_of(path: Path, device: torch.device) -> SongNetwork:
    state = torch.load(path, map_location=device, weights_only=True)
    model = built({**state["config"], "voiceless": VOICELESS}).to(device)
    model.load_state_dict(state["weights"])
    return model.eval()


def named(weights: str) -> str:
    path = Path(weights)
    return f"{path.parent.name}-{int(path.stem.removeprefix('weights-'))}"


def explained(row: dict, asked: list[dict]) -> str | None:
    for place in asked:
        same = place["song"] == row["song"] and row["kind"] in place["kinds"]
        if (
            same
            and min(row["to"], seconds(place["to"]))
            - max(row["from"], seconds(place["from"]))
            >= (row["to"] - row["from"]) / 2
        ):
            return place["why"]
    return None


def said_in(answer: dict) -> str:
    return (
        answer.get("answer")
        or answer.get("words")
        or " + ".join(answer.get("heard", ()))
        or "nothing ticked"
    )


def overlap(one: dict, other: dict) -> float:
    return min(one["to"], other["to"]) - max(one["from"], other["from"])


def by_ear(row: dict, tables: list[dict], first: list[dict]) -> tuple[str, str, str]:
    asks_who = row["kind"] == SWAPPED
    tracks = (
        *TRACKS[row.get("voice", row["kind"])],
        *((WHO_LEADS,) if asks_who else ()),
    )
    answers = [
        answer
        for table in tables
        for answer in (*table.get("places", ()), *table["heard"])
        if answer["song"] == row["song"] and answer["track"] in tracks
    ]
    for answer in answers:
        if (
            "from" in answer
            and said_in(answer) != "don't know"
            and overlap(row, answer) >= (row["to"] - row["from"]) / 2
        ):
            return JUDGED, said_in(answer), answer["source"]
    whole = [answer for answer in answers if answer.get("where") == "whole track"]
    for how, of_track in ((LEADS, (WHO_LEADS,)), (HEARD_WHOLE, tracks)):
        if some := [answer for answer in whole if answer["track"] in of_track]:
            return how, said_in(some[-1]), some[-1]["source"]
    label = next(
        (
            label
            for label in first
            if row["kind"] == IN_BAND and row["song"] in label["songs"]
        ),
        None,
    )
    return NOBODY, *((label["words"], label["source"]) if label else ("", ""))


def answers_read() -> tuple[list[dict], list[dict]]:
    earlier = rows_beside(
        CATALOG / "earlier_answers.json",
        "the answers before the rounds are not told beside the places",
    )
    tables = [earlier] if earlier else []
    for path in sorted(ROUNDS.glob("round-*/heard.json")):
        table, source = json.loads(
            path.read_text(encoding="utf-8")
        ), path.parent.name.replace("-", " ")
        tables.append(
            {
                part: [{**answer, "source": source} for answer in table.get(part, ())]
                for part in ("places", "heard")
            }
        )
    if not tables:
        say(f"no heard.json in the rounds of {ROUNDS}: nothing is known by ear")
    return tables, earlier["first"] if earlier else []


def said_time(moment: float) -> str:
    return f"{int(moment // 60)}:{moment % 60:04.1f}"


class Bench:
    def __init__(self, weights: list[str], strangers: bool, newest: str) -> None:
        self.weights, self.strangers = weights, strangers
        self.late = named(newest) if newest in weights else None
        self.learned = {named(one): set(learned_songs(RUNS / one)) for one in weights}
        self.newest = self.learned.get(self.late) or set().union(*self.learned.values())

    def looks(self, folder: Path, song: str) -> dict[str, np.ndarray]:
        files = {name: folder / name / f"{song}.npz" for name in self.learned}
        return {
            name: np.load(path)["look"] for name, path in files.items() if path.exists()
        }

    def judges(self, song: str) -> list[str]:
        return [
            name
            for name, learned in self.learned.items()
            if song not in learned or (not self.strangers and name != self.late)
        ]

    def apart(self, looks: dict[str, np.ndarray], judges: list[str]) -> str | None:
        return self.late if self.late in looks and self.late not in judges else None

    def sitting(
        self, folder: Path, song: str
    ) -> tuple[dict[str, np.ndarray], list[str]]:
        looks = self.looks(folder, song)
        judges = [name for name in self.judges(song) if name in looks]
        return (looks if judges else {}), judges


def loudness(wave: torch.Tensor) -> torch.Tensor:
    return wave.square().mean(0).unfold(0, HALF, HALF).mean(1)


def phrase(wave: torch.Tensor, draw: np.random.Generator) -> tuple[int, torch.Tensor]:
    loud = loudness(wave)
    sings = (loud > loud.quantile(0.95) * decibels(-20) ** 2).float()
    starts = torch.nonzero(
        sings.unfold(0, PLANT_HALVES, 1).sum(1) >= PLANT_HALVES - 2
    ).flatten()
    start = int(starts[int(draw.integers(len(starts)))])
    return start, wave[:, start * HALF : (start + PLANT_HALVES) * HALF]


def leads_of(
    names: list[str], listed: dict[str, dict], root: Path = DATA
) -> dict[str, torch.Tensor]:
    if missing := [name for name in names if name not in listed]:
        raise SystemExit(f"no songs of the list: {', '.join(missing)}")
    read = Examples(
        [listed[name] for name in names], root, Recipe(), torch.device("cpu")
    )
    return {name: read.stem(index, "dry_lead") for index, name in enumerate(names)}


class Solos(Mapping):
    def __init__(self) -> None:
        table = kinds()
        sings = {kind["kind"] for kind in table["instruments"] if kind["sings"]}
        learned = {
            song["song"] for song in json.loads(SONGS.read_text(encoding="utf-8"))
        }
        self.files = {
            solo["name"]: solo
            for solo in table["solos"]
            if solo["kind"] in sings
            and solo.get("song", solo["name"]) not in learned
            and solo["sounds"] >= PLANT_HALVES
        }
        self.read = lru_cache(4)(self.pinned)

    def pinned(self, name: str) -> torch.Tensor:
        solo = self.files[name]
        path = checked_file(DATA, solo)
        if hashlib.sha256(path.read_bytes()).hexdigest() != solo["sha256"]:
            raise SystemExit(f"not the pinned file: {solo['file']}")
        return read(path)

    def __iter__(self) -> Iterator[str]:
        return iter(self.files)

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, name: str) -> torch.Tensor:
        return self.read(name)


def with_voices(
    name: str,
    stems: torch.Tensor,
    singers: Mapping[str, torch.Tensor],
    levels: tuple[int, ...] = PLANT_DB,
    most: int = PLANTS_A_SONG,
) -> tuple[torch.Tensor | None, list[dict]]:
    seed = zlib.crc32(name.encode())
    draw, plants, stems = np.random.default_rng(seed), [], stems.clone()
    whole, voice, band = (
        loudness(wave) for wave in (stems.sum(0), stems[:4].sum(0), stems[4])
    )
    heard = whole[whole > 0].mean()
    alone = ((voice < SILENT * heard) & (band > PLAYS * heard)).float()
    if len(alone) < PLANT_HALVES + 2:
        return None, plants
    free = [
        int(at) + 1
        for at in torch.nonzero(
            alone.unfold(0, PLANT_HALVES + 2, 1).sum(1) == PLANT_HALVES + 2
        ).flatten()
    ]
    names = sorted(singer for singer in singers if singer != name)
    while free and len(plants) < most:
        at = free[int(draw.integers(len(free)))]
        singer, under = (
            names[int(draw.integers(len(names)))],
            levels[(seed + len(plants)) % len(levels)],
        )
        source, sung = phrase(singers[singer], draw)
        place = slice(at * HALF, (at + PLANT_HALVES) * HALF)
        sung = (
            sung.to(stems.device)
            * torch.linspace(0, 100, sung.shape[1], device=stems.device).clamp(max=1)
            * torch.linspace(100, 0, sung.shape[1], device=stems.device).clamp(max=1)
        )
        gain = (
            stems[4][:, place].square().mean() / sung.square().mean()
        ).sqrt() * decibels(under)
        stems[4][:, place] += sung * gain
        plants.append(
            {
                "song": name,
                "from": at / 2,
                "to": (at + PLANT_HALVES) / 2,
                "db": under,
                "voice_of": singer,
                "voice_from": source / 2,
            }
        )
        free = [other for other in free if abs(other - at) >= PLANT_APART]
    return stems if plants else None, plants


def with_a_room(name: str, stems: torch.Tensor) -> tuple[torch.Tensor, dict]:
    stems = stems.clone()
    room, notes = reverb(
        np.random.default_rng(zlib.crc32(name.encode())),
        rooms_for("testing"),
        stems.device,
    )
    lead, size = stems[0], 1 << (stems.shape[2] + room.shape[1] - 1).bit_length()
    wet = torch.fft.irfft(
        torch.fft.rfft(lead, size) * torch.fft.rfft(room, size), size
    )[:, : lead.shape[1]]
    stems[0] = lead + wet * (
        lead.square().sum() / wet.square().sum()
    ).sqrt() * decibels(ROOM_DB)
    return stems, {"song": name, "db": ROOM_DB, "room": notes}


class Watch:
    def __init__(self, run: Path | None, minutes: float) -> None:
        self.run, self.until = run, time.monotonic() + 60 * minutes

    def why_stop(self) -> str | None:
        if time.monotonic() > self.until:
            return "the time is up"
        if (free := free_gib()) < LEAST_FREE:
            return f"{free:.1f} GiB of the card are free"
        if self.run:
            step = json.loads(
                (self.run / "log.jsonl").read_text(encoding="utf-8").splitlines()[-1]
            )
            if step["step_seconds"] > SLOWEST_STEP:
                return f"a step of the run takes {step['step_seconds']} s"
        return None


def write(path: Path, **held) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path.with_suffix(".part"), "wb") as file:
        np.savez_compressed(file, **held)
    path.with_suffix(".part").replace(path)


def played_higher(mix: torch.Tensor, semitones: float, separate) -> torch.Tensor:
    if not semitones:
        return separate(mix)
    before = smooth_size(mix.shape[1] + RATE)
    after = smooth_size(int(before / 2 ** (semitones / 12)))
    kept = min(before, after) // 2 + 1
    higher = torch.fft.irfft(
        torch.fft.rfft(mix, n=before)[:, :kept] * (after / before), n=after
    )
    found = torch.fft.rfft(separate(higher), n=after)[..., :kept] * (before / after)
    return torch.fft.irfft(found, n=before)[..., : mix.shape[1]]


def look_at(  # noqa: PLR0913
    jobs: list[tuple[Path, str, object]],
    weights: list[str],
    watch: Watch,
    device: torch.device,
    batch: int,
    alike: bool = False,
    higher: float = 0.0,
) -> None:
    models = {named(one): model_of(RUNS / one, device) for one in weights}
    begun, count = time.monotonic(), 0
    for folder, name, make in jobs:
        left = [
            judge for judge in models if not (folder / judge / f"{name}.npz").exists()
        ]
        beside = folder / "alike" / f"{name}.npz"
        if alike and not (
            beside.exists() and set(models) <= set(np.load(beside)["judges"].tolist())
        ):
            left = list(models)
        if not left or (
            (folder / f"{name}.json").exists()
            and json.loads((folder / f"{name}.json").read_text(encoding="utf-8")) == []
        ):
            continue
        if why := watch.why_stop():
            say(f"stopped before {folder.name} {name}: {why}", flush=True)
            raise SystemExit(3)
        with torch.inference_mode():
            stems, notes = make()
            if notes is not None:
                folder.mkdir(parents=True, exist_ok=True)
                (folder / f"{name}.json").write_text(
                    json.dumps(notes, indent=1) + "\n", encoding="utf-8", newline="\n"
                )
            if stems is None:
                continue
            stems = lowest_to_the_band(stems, VOICELESS)
            strange, voices = [], stems[list(VOICES)].sum(0)
            for judge in left:
                found = played_higher(
                    stems.sum(0),
                    higher,
                    lambda mix, judge=judge: models[judge].separate(mix, batch=batch),
                )
                write(folder / judge / f"{name}.npz", look=products(stems, found))
                if alike:
                    strange.append((found[list(VOICES)].sum(0) - voices).half())
            if alike:
                write(beside, alike=likeness(strange), judges=np.array(left))
        torch.cuda.empty_cache()
        count += 1
        say(
            f"{folder.name} {name} {stems.shape[2] / RATE:.0f} s, {len(left)} weights,"
            f" {(time.monotonic() - begun) / 60:.1f} min",
            flush=True,
        )
    say(f"done, {count} looked at", flush=True)


def row_of_folder(folder: Path) -> dict:
    files = {
        path.stem: {"file": path.relative_to(DATA).as_posix()}
        for path in sorted(folder.glob("*.flac"))
    }
    for pinned in files.values():
        pinned["sha256"] = read_pinned(DATA, pinned)[1]
    wet = files.pop("lead_fx", None)
    rooms = [files.pop(name) for name in list(files) if name.startswith("fx")]
    stems = {"dry_lead": wet} | files if wet else files
    return {
        "song": folder.name,
        "singer": folder.name,
        "stems": stems,
        "dry": wet is None,
        **({"rooms": rooms} if rooms else {}),
    }


def songs_to_audit(stems: Path | None, listed: Path = SONGS) -> list[dict]:
    if stems:
        return [
            row_of_folder(folder)
            for folder in sorted((DATA / stems).iterdir())
            if any(folder.glob("*.flac"))
        ]
    return json.loads(listed.read_text(encoding="utf-8"))


def jobs_of(  # noqa: PLR0913
    part: str,
    songs: list[dict],
    bench: Bench,
    kept: Path,
    out: Path,
    device: torch.device,
) -> list[tuple[Path, str, object]]:
    unseen_first = sorted(songs, key=lambda song: song["song"] in bench.newest)
    listed = {song["song"]: song for song in unseen_first}

    def plain(name: str) -> torch.Tensor:
        return Examples([listed[name]], DATA, Recipe(), device).plain(0).stems

    if part == "songs":
        return [(kept, name, lambda name=name: (plain(name), None)) for name in listed]
    if part == "voices":
        singers = leads_of(singers_to_lay(), listed)
        return [
            (
                out / "voices",
                name,
                lambda name=name: with_voices(name, plain(name), singers),
            )
            for name, song in listed.items()
            if "instrumental" in song["stems"]
        ]
    if part == "solos":
        solos = Solos()
        return [
            (
                out / "solos",
                name,
                lambda name=name: with_voices(name, plain(name), solos),
            )
            for name, song in listed.items()
            if "instrumental" in song["stems"]
        ]
    return [
        (out / "rooms", name, lambda name=name: with_a_room(name, plain(name)))
        for name, song in listed.items()
        if labelled_dry(song)
    ]


def the_list(
    songs: list[dict], bench: Bench, kept: Path
) -> tuple[list[dict], list[dict]]:
    asked = rows_beside(
        CATALOG / "asked_places.json", "no place is taken away as explained"
    )
    rows, away = [], []
    for song in songs:
        looks, judges = bench.sitting(kept, song["song"])
        for row in (
            places_of(song, looks, judges, bench.apart(looks, judges)) if looks else ()
        ):
            why = explained(row, asked)
            (away if why else rows).append({**row, "why": why} if why else row)
    return in_turns(rows), away


def tell_list(
    songs: list[dict], bench: Bench, kept: Path, first: int, to: Path
) -> None:
    listed, away = the_list(songs, bench, kept)
    tables, first_answers = answers_read()
    for row in listed:
        row["heard"], row["answer"], row["said_in"] = by_ear(row, tables, first_answers)
    counts = {
        kind: sum(row["kind"] == kind for row in listed)
        for kind in dict.fromkeys(TURNS)
    }
    say(
        f"{len(listed)} places in {len({row['song'] for row in listed})} songs:"
        f" {counts}; {len(away)} explained and taken away; by ear:"
        f" {dict(Counter(row['heard'] for row in listed))}"
    )
    for place, row in enumerate(listed[:first], 1):
        by = " ".join(f"{name} {db}" for name, db in row["by_weights"].items())
        marks = [
            mark
            for mark, holds in (
                ("fades", row["fades"]),
                ("new to the weights", row["song"] not in bench.newest),
            )
            if holds
        ]
        voice = f" ({row['voice']})" if "voice" in row else ""
        say(
            f"{place:>4} {row['song']:<8} {said_time(row['from'])} to"
            f" {said_time(row['to'])}  {row['kind']}{voice}, {row['strong_db']} dB,"
            f" {row['against']} of"
            f" {row['judges']}{''.join(f', {mark}' for mark in marks)} | {by} |"
            f" {row['heard']}{f', {row['said_in']}: {row['answer'][:80]}' if row['answer'] else ''}"  # noqa: E501
        )
    to.write_text(
        json.dumps({"places": listed, "explained": away}, indent=1) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def tell_moved(  # noqa: PLR0913
    songs: list[dict], bench: Bench, kept: Path, moved: Path, first: int, to: Path
) -> None:
    rows, whole = [], Counter()
    for song in songs:
        looks, higher = bench.looks(kept, song["song"]), bench.looks(
            moved, song["song"]
        ).get(bench.late)
        young = [look for name, look in looks.items() if name != bench.late]
        if (
            higher is None
            or not young
            or bench.late not in looks
            or song["song"] not in bench.newest
        ):
            continue
        found, counts = moved_places(looks[bench.late], higher, np.stack(young))
        rows += [{"song": song["song"], **row, "judges": len(young)} for row in found]
        whole.update(counts, songs=1)
    rows.sort(key=lambda row: -row["score"])
    alone = max(whole["band_alone"], 1)
    say(
        f"{whole['songs']} learned songs, {alone / 2:.0f} s of band alone: a voice is"
        f" heard at the taught speed in {100 * whole['heard_as_taught'] / alone:.2f}%,"
        f" only higher in {100 * whole['rises'] / alone:.2f}%, only at the taught speed"
        f" in {100 * whole['falls'] / alone:.2f}%; {len(rows)} places"
    )
    for place, row in enumerate(rows[:first], 1):
        say(
            f"{place:>4} {row['song']:<8} {said_time(row['from'])} to"
            f" {said_time(row['to'])}  {row['taught_db']:>6} dB as taught,"
            f" {row['higher_db']:>6} higher, heard by {row['judges_that_hear']} of"
            f" {row['judges']} judges"
        )
    to.write_text(
        json.dumps({"counts": whole, "places": rows}, indent=1) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def tell_laid(bench: Bench, kept: Path, plants: list[dict], to: Path) -> None:
    rows = []
    for name in dict.fromkeys(plant["song"] for plant in plants):
        theirs = [plant for plant in plants if plant["song"] == name]
        for judge, look in bench.looks(kept, name).items():
            learned = bench.learned[judge]
            heard, false, clean = laid_places(look.astype(np.float64), theirs)
            rows += [
                {
                    "judge": judge,
                    "song": name,
                    "whose": (
                        "learned"
                        if name in learned
                        else "singer known" if plant["voice_of"] in learned else "new"
                    ),
                    "db": plant["db"],
                    "from": plant["from"],
                    "heard": share,
                    "false": false,
                    "clean": clean,
                }
                for plant, share in zip(theirs, heard, strict=True)
            ]
    say(f"{'':<34}{'laid':>6}{'heard':>8}{'clean band heard as a voice':>30}")
    for judge in bench.learned:
        for whose in ("new", "learned"):
            some = [
                row for row in rows if row["judge"] == judge and row["whose"] == whose
            ]
            if some:
                songs = {row["song"]: row for row in some}.values()
                say(
                    f"{f'{judge}, {whose}':<34}{len(some):>6}{100 * np.mean([row['heard'] >= AGREE for row in some]):>7.0f}%{100 * sum(row['false'] for row in songs) / max(sum(row['clean'] for row in songs), 1):>29.1f}%"  # noqa: E501
                )
    to.write_text(json.dumps(rows, indent=1) + "\n", encoding="utf-8", newline="\n")


def is_on(plant: dict, row: dict) -> bool:
    here = row["song"] == plant["song"] and row["kind"] == IN_BAND
    return here and overlap(row, plant) >= 1


def tell_share(  # noqa: C901, PLR0912
    songs: list[dict], bench: Bench, kept: Path, to: Path
) -> None:  # noqa: C901, PLR0912, RUF100
    listed, _ = the_list(songs, bench, kept)
    by_name, found, known = {song["song"]: song for song in songs}, [], 0

    def noted(
        part: str, name: str, db: float, row: dict | None, among: list[dict], **more
    ) -> None:
        found.append(
            {
                "part": part,
                "song": name,
                "db": db,
                "learned": name in bench.newest,
                "place": number_among(row, among) if row else None,
                "strong_db": row and row["strong_db"],
                **more,
            }
        )

    for path in sorted((OUT / "voices").glob("*.json")):
        name, plants = path.stem, json.loads(path.read_text(encoding="utf-8"))
        if name not in by_name:
            say(f"{name} stands no longer in the list, its laid voices are left out")
            continue
        looks, judges = bench.sitting(OUT / "voices", name)
        rows = (
            [
                row
                for row in places_of(
                    by_name[name], looks, judges, bench.apart(looks, judges)
                )
                if row["kind"] == IN_BAND
            ]
            if looks
            else []
        )
        for plant in plants if looks else ():
            if any(plant["voice_of"] in bench.learned[judge] for judge in judges):
                known += 1
                continue
            if any(is_on(plant, row) for row in listed):
                say(
                    f"{name} {said_time(plant['from'])} was on the list before a voice"
                    " was laid there, left out"
                )
                continue
            best = max(
                (row for row in rows if is_on(plant, row)),
                key=lambda row: row["score"],
                default=None,
            )
            noted(
                "voice",
                name,
                plant["db"],
                best,
                listed,
                **{key: plant[key] for key in ("from", "voice_of")},
            )
    for part, folder in (("made room", OUT / "rooms"), ("its own effect", kept)):
        for song in songs:
            name = song["song"]
            wanted = part == "made room" or (
                song.get("rooms") and "dry_lead" in song["stems"]
            )
            looks, judges = bench.sitting(folder, name) if wanted else ({}, [])
            if looks:
                look = np.stack(list(looks.values())).astype(np.float64)
                row = next(
                    iter(
                        wet_row(look, list(looks), judges, bench.apart(looks, judges))
                    ),
                    None,
                )
                own = power(look[0], (1,)).sum() / power(look[0], (0,)).sum()
                noted(
                    part,
                    name,
                    ROOM_DB if part == "made room" else 0,
                    row,
                    [
                        other
                        for other in listed
                        if (other["song"], other["kind"]) != (name, WET)
                    ],
                    true_db=round(float(level(own)), 1),
                )
    if known:
        say(f"{known} voices left out, since a judge has learned from them")
    say(
        f"{'':<32}{'count':>6}{'listed':>8}"
        + "".join(f"{f'first {first}':>11}" for first in FIRST)
    )
    for part in dict.fromkeys(row["part"] for row in found):
        for under in sorted(
            {row["db"] for row in found if row["part"] == part}, reverse=True
        ):
            for whose, title in ((None, ""), (True, ", learned"), (False, ", new")):
                some = [
                    row
                    for row in found
                    if row["part"] == part
                    and row["db"] == under
                    and whose in (None, row["learned"])
                ]
                if some:
                    within = [
                        np.mean(
                            [
                                row["place"] is not None and row["place"] <= first
                                for row in some
                            ]
                        )
                        for first in (10**9, *FIRST)
                    ]
                    say(
                        f"{f'{part}, {under} dB{title}':<32}{len(some):>6}{100 * within[0]:>7.0f}%"  # noqa: E501
                        + "".join(f"{100 * share:>10.0f}%" for share in within[1:])
                    )
    to.write_text(json.dumps(found, indent=1) + "\n", encoding="utf-8", newline="\n")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Where do the weights disagree with the labels of the songs? Four kinds of"
            " places: a voice where the label says band alone, a labelled voice that"
            " goes to the band, a lead and a second voice that change places, and an"
            " effect on a lead labelled dry. Young weights judge, since later ones"
            " learn a wrong label by heart; the late weights judge only songs that they"
            " have not learned from, and for the others show which disagreement fades."
            " It only names places; no label changes without an ear."
        )
    )
    parser.add_argument(
        "what",
        choices=("songs", "voices", "solos", "rooms", "list", "share", "moved", "laid"),
        help=(
            "songs, voices, solos and rooms compute and keep what the weights say: of"
            " the songs as they are, with foreign voices laid into band alone, with"
            " solos of instruments that sing laid into the same places, with a made"
            " room on a dry lead. list and share read what was kept, and moved what the"
            " late weights hear in the band of a learned song only when it is played"
            " higher"
        ),
    )
    parser.add_argument(
        "--stems",
        type=Path,
        help=(
            "a round's folder of <song>/<stem>.flac under the data folder, such as"
            " round-9/stems, in place of songs.json: for new songs before they are"
            " learned from"
        ),
    )
    parser.add_argument(
        "--list",
        type=Path,
        default=SONGS,
        help=(
            "another list of songs in place of songs.json; what is kept goes into a"
            " folder of its name"
        ),
    )
    parser.add_argument(
        "--laid",
        type=Path,
        help=(
            "with laid: the laid.json of withheld.py, voices that the networks learned"
            " as band"
        ),
    )
    parser.add_argument(
        "--weights",
        type=lambda told: told.split(","),
        help=(
            "the judges, by commas, as paths under the folder of the runs, in place of"
            " those of label_looks.settings.json"
        ),
    )
    parser.add_argument(
        "--strangers",
        action="store_true",
        help="let a judge speak only of songs that it has not learned from",
    )
    parser.add_argument(
        "--only", type=lambda told: told.split(","), help="songs, by commas"
    )
    parser.add_argument(
        "--minutes",
        type=float,
        default=30.0,
        help="stop before the next song after so long",
    )
    parser.add_argument(
        "--beside",
        type=Path,
        help=(
            f"a run that trains meanwhile: stop when its step takes over {SLOWEST_STEP}"
            f" s or under {LEAST_FREE:g} GiB of the card are free"
        ),
    )
    parser.add_argument("--batch", type=int, default=4, help="windows at once")
    parser.add_argument(
        "--alike",
        action="store_true",
        help=(
            "also keep how alike the sounds are that the judges take for voice and the"
            " label does not"
        ),
    )
    parser.add_argument(
        "--first", type=int, default=100, help="places that list prints"
    )
    parser.add_argument(
        "--higher",
        type=float,
        default=0.0,
        help=(
            "play the song so many semitones higher and faster, where nobody drilled"
            " it, and turn what was found back. What is kept goes into a folder of"
            " its own"
        ),
    )
    args = parser.parse_args(argv)
    newest = late()
    bench = Bench(args.weights or [*young(), newest], args.strangers, newest)
    out = OUT / f"higher-{args.higher:g}" if args.higher else OUT
    kept = out / (
        "-".join(args.stems.parts)
        if args.stems
        else (
            "songs"
            if args.list == SONGS
            else f"{args.list.parent.name}-{args.list.stem}"
        )
    )
    named_so = "-".join(
        filter(
            None,
            (
                kept.name,
                "strangers" if args.strangers else "",
                "some" if args.only else "",
            ),
        )
    )
    songs = [
        song
        for song in songs_to_audit(args.stems, args.list)
        if not args.only or song["song"] in args.only
    ]
    OUT.mkdir(parents=True, exist_ok=True)
    if args.what == "list":
        tell_list(songs, bench, kept, args.first, OUT / f"places-{named_so}.json")
        return
    if args.what == "moved":
        tell_moved(
            songs,
            bench,
            OUT / kept.name,
            kept,
            args.first,
            out / f"places-{named_so}.json",
        )
        return
    if args.what == "laid":
        tell_laid(
            bench,
            kept,
            json.loads(args.laid.read_text(encoding="utf-8")),
            OUT / f"laid-{named_so}.json",
        )
        return
    if args.what == "share":
        tell_share(songs, bench, kept, OUT / f"share-{named_so}.json")
        return
    run_idle()
    torch.cuda.set_per_process_memory_fraction(0.5)
    torch.backends.cuda.cufft_plan_cache.max_size = 4
    device = torch.device("cuda")
    weights = [one for one in bench.weights if args.what == "songs" or one != newest]
    look_at(
        jobs_of(args.what, songs, bench, kept, out, device),
        weights,
        Watch(args.beside, args.minutes),
        device,
        args.batch,
        args.alike,
        args.higher,
    )


if __name__ == "__main__":
    main()
