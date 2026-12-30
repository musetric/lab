# ruff: noqa: PLR0913, PLR2004
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from musetric_toolkit.stem_sources.clean.beside import give_way
from musetric_toolkit.stem_sources.clean.sounds import (
    cut_tail,
    echo_between,
    foretold,
    read,
    without_depth,
)
from musetric_toolkit.stem_sources.fetch import authors
from musetric_toolkit.stem_sources.locations import STEM_ASSETS, STEM_PROJECT, catalog
from musetric_toolkit.stem_sources.output import emit
from musetric_toolkit.stem_sources.rounds import noise_bank
from musetric_toolkit.stem_training.kept_back import kept_back
from musetric_toolkit.stem_training.separate import DATA, SONGS
from musetric_toolkit.stem_training.song_unet import RATE
from musetric_toolkit.stem_training.voice_levels import run_idle
from musetric_toolkit.stem_training.voice_noise import (
    by_bands,
    loudness,
    moments,
    pauses,
    told,
)

SETTINGS = catalog("clean", "bank")
ROOT = STEM_PROJECT
if __name__ == "__main__":
    give_way()
HERE = STEM_PROJECT / "tools" / "clean"
ASSETS = STEM_ASSETS
BANK, LISTED = (DATA / "first-training" / "cleaner" / "bank", HERE / "bank.json")
OPERA, VOCALSET, METAL = (
    ASSETS / "zenodo.org" / f"records-{number}"
    for number in (3628247, 1442513, 17813678)
)
LEARNING, TESTING = ("learning", "testing")
DRY_BY_EAR = {
    LEARNING: (
        SETTINGS.get("dry_by_ear_1", "unconfigured-dry_by_ear_1"),
        SETTINGS.get("dry_by_ear_2", "unconfigured-dry_by_ear_2"),
        SETTINGS.get("dry_by_ear_3", "unconfigured-dry_by_ear_3"),
        SETTINGS.get("dry_by_ear_4", "unconfigured-dry_by_ear_4"),
        SETTINGS.get("dry_by_ear_5", "unconfigured-dry_by_ear_5"),
        SETTINGS.get("dry_by_ear_6", "unconfigured-dry_by_ear_6"),
        SETTINGS.get("dry_by_ear_7", "unconfigured-dry_by_ear_7"),
        SETTINGS.get("dry_by_ear_8", "unconfigured-dry_by_ear_8"),
    ),
    TESTING: (
        SETTINGS.get("dry_by_ear_9", "unconfigured-dry_by_ear_9"),
        SETTINGS.get("dry_by_ear_10", "unconfigured-dry_by_ear_10"),
        SETTINGS.get("dry_by_ear_11", "unconfigured-dry_by_ear_11"),
        SETTINGS.get("dry_by_ear_12", "unconfigured-dry_by_ear_12"),
    ),
}
QUIET_BY_MEASURE = {
    LEARNING: (
        SETTINGS.get("quiet_by_measure_13", "unconfigured-quiet_by_measure_13"),
        SETTINGS.get("quiet_by_measure_14", "unconfigured-quiet_by_measure_14"),
        SETTINGS.get("quiet_by_measure_15", "unconfigured-quiet_by_measure_15"),
        SETTINGS.get("quiet_by_measure_16", "unconfigured-quiet_by_measure_16"),
        SETTINGS.get("quiet_by_measure_17", "unconfigured-quiet_by_measure_17"),
        SETTINGS.get("quiet_by_measure_18", "unconfigured-quiet_by_measure_18"),
        SETTINGS.get("quiet_by_measure_19", "unconfigured-quiet_by_measure_19"),
        SETTINGS.get("quiet_by_measure_20", "unconfigured-quiet_by_measure_20"),
        SETTINGS.get("quiet_by_measure_21", "unconfigured-quiet_by_measure_21"),
        SETTINGS.get("quiet_by_measure_22", "unconfigured-quiet_by_measure_22"),
        SETTINGS.get("quiet_by_measure_23", "unconfigured-quiet_by_measure_23"),
        SETTINGS.get("quiet_by_measure_24", "unconfigured-quiet_by_measure_24"),
        SETTINGS.get("quiet_by_measure_25", "unconfigured-quiet_by_measure_25"),
        SETTINGS.get("quiet_by_measure_26", "unconfigured-quiet_by_measure_26"),
        SETTINGS.get("quiet_by_measure_27", "unconfigured-quiet_by_measure_27"),
        SETTINGS.get("quiet_by_measure_28", "unconfigured-quiet_by_measure_28"),
        "071",
    ),
    TESTING: (
        SETTINGS.get("quiet_by_measure_29", "unconfigured-quiet_by_measure_29"),
        SETTINGS.get("quiet_by_measure_30", "unconfigured-quiet_by_measure_30"),
        SETTINGS.get("quiet_by_measure_31", "unconfigured-quiet_by_measure_31"),
    ),
}
MORE_VOICES = {
    (
        SETTINGS.get("more_voices_32", "unconfigured-more_voices_32"),
        "double_harmony",
    ): -68.5,
    (SETTINGS.get("more_voices_33", "unconfigured-more_voices_33"), "backing"): -70.3,
    (SETTINGS.get("more_voices_34", "unconfigured-more_voices_34"), "voices"): -69.7,
}
WHAT_IT_HOLDS = {
    "tone": "a lone tone",
    "band": "the band, faintly",
    "not asked": "nobody could ask for the band",
}
MOTOR_SOUNDS = tuple(SETTINGS.get("motor_sounds", []))
STEADY_BY_EAR = tuple(SETTINGS.get("steady_by_ear", []))
REVERB_KEPT = tuple(SETTINGS.get("reverb_kept", []))
TESTING_OPERA = (
    "TENORE",
    "SOPRANO COLORITURA_",
    "CORO_03_DONNA",
    "CORO_12_DONNA",
    "CORO_22_UOMO",
    "CORO_25_UOMO",
)
TESTING_VOCALSET = ("female3", "female8", "male4", "male9")
TESTING_METAL = ("7", "11", "16", "19", "20")
ONLY_TO_HEAR = tuple(SETTINGS.get("only_to_hear", []))
WORDS_OF_OTHERS = ("4", "12", "18")
OPERA_LOWEST = 70.0
LOUD_DB = -20.0
SILENT_DB, HELD_BESIDE = (45.0, 25)
MOST_OF_A_METAL_SINGER = 8
LEAST_SECONDS = 1.5
QUIETEST_DB, NEAREST_DB = (-88.0, -20.0)
STILL_SPAN, STILL_WITHIN_DB, STILL_DB = (10, 30.0, 2.5)
LEAK_DB = -55.0
WAITING = ("vocal", "single", "voice", "choir")
ONE_IN = 5
EXPLAINED = 0.9
ECHO_SECONDS = 3.3
GATHERED = DATA / "cleaner"
SINGLE, NO_NOISE = (("single", "rustle"), "music or voice, leave out")
WHISPERS, MOST_WHISPERS = (
    ASSETS
    / "huggingface.co"
    / "datasets-Thorsten-Voice-TV-44kHz-Full"
    / "TV-2021.06-Emotional"
    / "whisper",
    150,
)
LEAST_RECORDED, LONGEST_RECORDED, MOST_OF_A_RECORDING = (3.0, 60.0, 3)
CAPSULES, DIRECT_SECONDS = ({6: (0, 3), 7: (0, 3)}, (0.0015, 0.001))
OWN, UNHEARD = (
    ROOT / "tools" / "rounds" / f"{name}.json"
    for name in ("noise_bank", "noise_bank_waiting")
)
HELD_NOISES = (
    SETTINGS.get("held_noises_39", "unconfigured-held_noises_39"),
    SETTINGS.get("held_noises_40", "unconfigured-held_noises_40"),
    "071",
    SETTINGS.get("held_noises_41", "unconfigured-held_noises_41"),
    SETTINGS.get("held_noises_42", "unconfigured-held_noises_42"),
    SETTINGS.get("held_noises_43", "unconfigured-held_noises_43"),
    SETTINGS.get("held_noises_44", "unconfigured-held_noises_44"),
    SETTINGS.get("held_noises_45", "unconfigured-held_noises_45"),
    SETTINGS.get("held_noises_46", "unconfigured-held_noises_46"),
    SETTINGS.get("held_noises_47", "unconfigured-held_noises_47"),
    SETTINGS.get("held_noises_48", "unconfigured-held_noises_48"),
    SETTINGS.get("held_noises_49", "unconfigured-held_noises_49"),
    SETTINGS.get("held_noises_50", "unconfigured-held_noises_50"),
    SETTINGS.get("held_noises_51", "unconfigured-held_noises_51"),
    SETTINGS.get("held_noises_52", "unconfigured-held_noises_52"),
    SETTINGS.get("held_noises_53", "unconfigured-held_noises_53"),
    SETTINGS.get("held_noises_54", "unconfigured-held_noises_54"),
    SETTINGS.get("held_noises_55", "unconfigured-held_noises_55"),
    SETTINGS.get("held_noises_56", "unconfigured-held_noises_56"),
    SETTINGS.get("held_noises_57", "unconfigured-held_noises_57"),
    SETTINGS.get("held_noises_58", "unconfigured-held_noises_58"),
    SETTINGS.get("held_noises_59", "unconfigured-held_noises_59"),
    SETTINGS.get("held_noises_60", "unconfigured-held_noises_60"),
    *ONLY_TO_HEAR,
)
PAUSES, SEEN = (DATA / "eyes" / "pauses", DATA / "eyes" / "noises")
NEW_TO_THE_NETWORKS = tuple(SETTINGS.get("new_to_the_networks", []))
NOT_SURELY_NOISE = SETTINGS.get("not_surely_noise", {})
UNDER_THE_SINGING = tuple(SETTINGS.get("under_the_singing", []))
LEAST_OVER_A_LEAK_DB, SURE_STEADY, LEAST_STEADY = (10.0, 0.55, 1.0)
LOUDEST_OWN_DB, LOUDEST_LEAK_DB = (-55.0, -72.0)
LEAST_MARKED = 1.5
MOST_STROKES_OF_A_SONG, STROKE_STEP = (5, RATE // 500)
BEFORE_STROKE, AFTER_STROKE, REST_BESIDE, OUT_OF_THE_QUIET_DB = (0.03, 0.25, 0.03, 4.0)
KINDS_OF_BANDS = {"low": slice(0, 2), "middle": slice(2, 6), "high": slice(6, 9)}


def told_db(power: float) -> float:
    return 10 * math.log10(max(power, 1e-14))


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def near_silence(wave: np.ndarray) -> float:
    level = moments(wave)
    level = level[level > -110]
    return float(np.percentile(level, 2)) if len(level) > 25 else -110.0


def stored(name: str, wave: np.ndarray) -> dict:
    loud = loudness(moments(wave))
    gain = min(
        10 ** ((LOUD_DB - loud) / 20), 0.98 / max(1e-09, float(np.abs(wave).max()))
    )
    BANK.mkdir(parents=True, exist_ok=True)
    np.save(BANK / f"{name}.npy", (wave * gain * 32767).round().astype(np.int16))
    return {
        "name": name,
        "seconds": round(wave.shape[1] / RATE, 1),
        "loud_db": round(loud + told_db(gain**2), 1),
        "own_db": round(near_silence(wave) - loud, 1),
        "file_loud_db": round(loud, 1),
    }


def one_side(wave: torch.Tensor) -> torch.Tensor:
    return (
        wave.mean(0, keepdim=True)
        if len(wave) == 1 or float((wave[0] - wave[1]).abs().max()) < 0.0001
        else wave
    )


def without_long_silence(wave: np.ndarray) -> np.ndarray:
    level, size, beside = (moments(wave), RATE // 50, 2 * HELD_BESIDE + 1)
    sounds = (
        np.convolve(level > loudness(level) - SILENT_DB, np.ones(beside), "same") > 0
    )
    return wave[:, : len(level) * size][:, np.repeat(sounds, size)]


def voice_of(row: dict) -> dict:
    wave = read(Path(row["path"]))
    if row.get("lowest"):
        wave = without_depth(wave, row["lowest"])
    wave = one_side(wave).numpy()
    if row["source"] == "opera":
        wave = without_long_silence(wave)
    for begin, end in row.get("skip", ()):
        wave[:, int(begin * RATE) : int(end * RATE)] = 0
    return {
        **{
            name: value
            for name, value in row.items()
            if name not in ("path", "skip", "lowest")
        },
        **stored(row["name"], wave),
    }


def seconds(time: str) -> float:
    minutes, rest = time.split(":")
    return 60 * int(minutes) + float(rest)


def leads(songs: dict[str, dict]) -> list[dict]:
    rows = []
    for dry, groups, by in (
        (True, DRY_BY_EAR, "the listener's ear in headphones, rounds 27, 30 and 31"),
        (False, QUIET_BY_MEASURE, "our measure of the quietest moments, noise alone"),
    ):
        for half, names in groups.items():
            for name in names:
                stem = songs[name]["stems"]["dry_lead"]
                skip = [
                    [seconds(part) for part in place]
                    for place in songs[name].get("skip", ())
                ] + ([[44.0, 46.0]] if name == "d13" else [])
                rows.append(
                    {
                        "name": f"lead-{name}",
                        "source": "our leads",
                        "singer": songs[name]["singer"],
                        "half": half,
                        "dry": dry,
                        "by": by,
                        "file": f"data/{stem['file']}",
                        "sha256": stem["sha256"],
                        "path": str(DATA / stem["file"]),
                        "skip": skip,
                    }
                )
    return rows


def more_voices(songs: dict[str, dict], held: list[dict]) -> list[dict]:
    known, rows = ({row["name"] for row in held}, [])
    for song, stem in MORE_VOICES:
        if (name := f"lead-{song}-{stem}") not in known:
            pinned, skip = (
                songs[song]["stems"][stem],
                [
                    [seconds(part) for part in place]
                    for place in songs[song].get("skip", ())
                ],
            )
            rows.append(
                voice_of(
                    {
                        "name": name,
                        "source": "our leads",
                        "singer": songs[song]["singer"],
                        "half": LEARNING,
                        "dry": False,
                        "by": (
                            "the map of the pauses: four fifths of the rest under "
                            "-60 dB, no leak found"
                        ),
                        "file": f"data/{pinned['file']}",
                        "sha256": pinned["sha256"],
                        "path": str(DATA / pinned["file"]),
                        "skip": skip,
                    }
                )
            )
    return rows


def dry_sets() -> list[dict]:  # noqa: C901
    rows = []

    def add(
        source: str, singer: str, testing: bool, path: Path, by: str, **more
    ) -> None:
        name = f"{source}-{path.parent.name}-{path.stem}".replace(" ", "-")
        rows.append(
            {
                "name": name,
                "source": source,
                "singer": f"{source} {singer}",
                "half": TESTING if testing else LEARNING,
                "dry": True,
                "by": by,
                "file": f"assets/{path.relative_to(ASSETS).as_posix()}",
                "path": str(path),
                **more,
            }
        )

    for path in sorted(
        [*OPERA.rglob("CANTO_SOLO*/**/*.wav"), *OPERA.rglob("Verdi_Soprano*/*.wav")]
    ):
        singer = path.parent.name
        add(
            "opera",
            "SOPRANO_LIRICO" if "irico" in singer.lower() else singer,
            singer in TESTING_OPERA,
            path,
            "recorded in an anechoic room",
            lowest=OPERA_LOWEST,
        )
    for path in sorted(VOCALSET.rglob("excerpts/**/*.wav")):
        singer = path.relative_to(VOCALSET).parts[2]
        if (of := re.match("[fm]\\d+(?=_)", path.stem)) and of[0] != singer[
            0
        ] + re.search("\\d+", singer)[0]:
            continue
        add(
            "vocalset",
            singer,
            singer in TESTING_VOCALSET,
            path,
            "a studio, close, by its paper; nobody has listened",
        )
    for path in sorted(
        WHISPERS.rglob("*.wav"),
        key=lambda path: hashlib.sha256(path.name.encode()).hexdigest(),
    )[:MOST_WHISPERS]:
        add(
            "whisper",
            "Thorsten M\u00fcller",
            False,
            path,
            "a recording chamber, by its page; nobody has listened",
        )
    by_singer = {}
    for path in sorted(
        METAL.rglob("Singer*.wav"),
        key=lambda path: hashlib.sha256(path.name.encode()).hexdigest(),
    ):
        singer, manner = path.stem.removeprefix("Singer").split("_", 1)
        if singer in WORDS_OF_OTHERS and "lyrics" in manner:
            continue
        kind = "clear" if manner.startswith("ClearVoice") else "scream"
        held = by_singer.setdefault((singer, kind), [])
        lyrics = [one for one in held if "lyrics" in one.stem]
        if len(held) < MOST_OF_A_METAL_SINGER and (
            "lyrics" in manner or len(held) - len(lyrics) < MOST_OF_A_METAL_SINGER // 2
        ):
            held.append(path)
    for (singer, kind), paths in sorted(by_singer.items()):
        for path in paths:
            add(
                "metal",
                singer,
                singer in TESTING_METAL,
                path,
                "a microphone at 1 to 10 cm, without effects, by its page",
                manner=kind,
            )
    return rows


def own_noise_by_singer(rows: list[dict]) -> None:
    for source in ("vocalset", "metal", "whisper"):
        for singer in {row["singer"] for row in rows if row["source"] == source}:
            files = [row for row in rows if row["singer"] == singer]
            floor = float(
                np.percentile(
                    [row["file_loud_db"] + row["own_db"] for row in files], 25
                )
            )
            for row in files:
                row["own_db"] = round(
                    min(row["own_db"], floor - row["file_loud_db"]), 1
                )


def stands_still(bands: np.ndarray) -> bool:
    smooth = told(
        np.stack(
            [
                np.convolve(band, np.ones(STILL_SPAN) / STILL_SPAN, "valid")
                for band in bands.T
            ],
            1,
        )
    )
    middle = np.median(smooth, 0)
    heard = middle > middle.max() - STILL_WITHIN_DB
    return bool((smooth[:, heard].std(0) < STILL_DB).all())


def noises_of(job: tuple[str, str, str, str]) -> list[dict]:
    name, stem, half, path = job
    wave = read(Path(path)).numpy()
    bands = by_bands(wave)
    level, (_, places) = (moments(wave), pauses(bands))
    if not places:
        return []
    loud, pieces = (loudness(level), [])
    for start, end in places:
        middle = float(np.median(level[start:end]))
        if (
            (end - start) * 0.02 >= LEAST_SECONDS
            and QUIETEST_DB < middle < loud + NEAREST_DB
            and (level[start:end].max() < middle + 6)
            and stands_still(bands[start:end])
        ):
            pieces.append((start, end, middle))
    if not pieces:
        return []
    start, end, middle = max(pieces, key=lambda piece: piece[1] - piece[0])
    alike = [piece for piece in pieces if abs(piece[2] - middle) < 3]
    size, found = (RATE // 50, [])
    for index, (start, end, _) in enumerate(
        sorted(alike, key=lambda piece: piece[0] - piece[1])[:4]
    ):
        cut = wave[:, start * size : end * size]
        power = bands[start:end].mean(0)
        shares = {
            kind: float(power[where].sum() / power.sum())
            for kind, where in KINDS_OF_BANDS.items()
        }
        row = stored(f"noise-{name}-{stem}-{index}", cut)
        found.append(
            {
                **row,
                "song": name,
                "stem": stem,
                "half": half,
                "kind": max(shares, key=shares.get),
                "at": [round(start * 0.02, 2), round(end * 0.02, 2)],
                "under_voice_db": round(middle - loud, 1),
            }
        )
    return found


def steady_noises(
    songs: dict[str, dict],
    leaks: set[tuple[str, str]],
    named: set[tuple[str, str]],
    jobs: int,
) -> list[dict]:
    apart = {
        name
        for names in (*DRY_BY_EAR.values(), *QUIET_BY_MEASURE.values())
        for name in names
    }
    tasks = []
    for name, song in songs.items():
        for stem, pinned in song["stems"].items():
            if stem == "instrumental":
                continue
            by_ear = name in STEADY_BY_EAR and stem == "dry_lead"
            if by_ear or (
                name not in apart
                and name not in STEADY_BY_EAR
                and ((name, stem) not in leaks | named)
            ):
                tasks.append(
                    (
                        name,
                        stem,
                        TESTING if by_ear else LEARNING,
                        str(DATA / pinned["file"]),
                    )
                )
    tasks += waiting()
    with ProcessPoolExecutor(jobs, initializer=run_idle) as pool:
        return [row for rows in pool.map(noises_of, tasks) for row in rows]


def echo_of(job: tuple[str, int, str, str]) -> dict | None:
    name, index, dry_path, wet_path = job
    torch.set_num_threads(2)
    dry, wet = (read(Path(dry_path)).mean(0).double(), read(Path(wet_path)).double())
    length = min(dry.shape[0], wet.shape[1])
    dry, wet, half = (dry[:length], wet[:, :length], length // 2)
    explained = foretold(
        echo_between(dry[:half], wet[:, :half], ECHO_SECONDS), dry[half:], wet[:, half:]
    )
    row = {
        "name": f"room-{name}-{index}",
        "song": name,
        "half": TESTING if name in REVERB_KEPT else LEARNING,
        "explained": round(explained, 2),
    }
    if explained < EXPLAINED:
        return row
    echo, long = cut_tail(echo_between(dry, wet, ECHO_SECONDS))
    np.save(BANK / f"{row['name']}.npy", echo.float().numpy())
    return {
        **row,
        "seconds": round(long, 2),
        "wet_db": round(told_db(float(wet.square().mean() / dry.square().mean())), 1),
    }


def true_echoes(songs: dict[str, dict], jobs: int) -> list[dict]:
    tasks = [
        (
            name,
            index,
            str(DATA / song["stems"]["dry_lead"]["file"]),
            str(DATA / room["file"]),
        )
        for name, song in songs.items()
        if "dry_lead" in song["stems"]
        for index, room in enumerate(song.get("rooms", ()))
    ]
    with ProcessPoolExecutor(jobs, initializer=run_idle) as pool:
        return list(pool.map(echo_of, tasks))


def free_of_voices(row: dict) -> list[tuple[float, float]]:
    places, begin = ([], 0.0)
    for place in [*sorted(row["voice_like"]), [row["seconds"], row["seconds"]]]:
        if place[0] - begin >= LEAST_RECORDED:
            places.append((begin, place[0]))
        begin = max(begin, place[1])
    return sorted(places, key=lambda place: place[0] - place[1])[:MOST_OF_A_RECORDING]


def recorded_noises(held: list[dict]) -> list[dict]:
    if held:
        return held
    found = []
    for row in json.loads((GATHERED / "noises.json").read_text(encoding="utf-8")):
        single = row["kind"] in SINGLE
        if (
            row["half"] != TESTING
            or row["people"] != "no sign"
            or row["kind"] == NO_NOISE
        ):
            continue
        wave = read(ASSETS / row["file"]).numpy()[:2]
        for index, (begin, end) in enumerate(
            [(0.0, row["seconds"])] if single else free_of_voices(row)
        ):
            cut = wave[
                :, int(begin * RATE) : int(min(end, begin + LONGEST_RECORDED) * RATE)
            ]
            name = f"recorded-{hashlib.sha256(row['file'].encode()).hexdigest()[:10]}-{index}"  # noqa: E501
            about = {
                key: row[key]
                for key in (
                    "set",
                    "thing",
                    "recorder",
                    "half",
                    "file",
                    "page",
                    "author",
                    "licence",
                )
            }
            found.append(
                {
                    **stored(name, cut),
                    **about,
                    "of": row["kind"],
                    "kind": "event" if single else "steady",
                    "group": f"{row['thing']}, {row['recorder']}",
                    "at": [round(begin, 1), round(begin + cut.shape[1] / RATE, 1)],
                }
            )
    return found


def own_noises(
    path: Path, held: list[dict], marked: list[dict]
) -> tuple[list[dict], list[dict]]:
    pieces = [
        row
        for row in json.loads(path.read_text(encoding="utf-8"))["pieces"]
        if row["sure"]
    ]
    if wrong := sorted(
        {
            row["song"]
            for row in pieces
            if row["half"] == LEARNING
            and row["song"].removeprefix("page-") in HELD_NOISES
        }
    ):
        raise SystemExit(
            f"held for the test, but listed to learn from: {', '.join(wrong)}"
        )
    tracks = {}
    for row in pieces:
        tracks.setdefault((row["song"], row["track"]), []).append(row)
    found, marks = (
        [row for row in held if row["half"] == TESTING],
        [row for row in marked if row["half"] == TESTING],
    )
    kept = {(row["song"], row["stem"]) for row in marks}
    for (song, track), rows in sorted(tracks.items()):
        first = rows[0]
        if sha(DATA / first["file"]) != first["sha256"]:
            raise SystemExit(
                f"{first['file']} has changed since its pauses were marked"
            )
        if first["half"] == LEARNING:
            wave = read(DATA / first["file"]).numpy()
            for index, row in enumerate(rows):
                cut = wave[:, int(row["from"] * RATE) : int(row["to"] * RATE)]
                found.append(
                    {
                        **stored(f"own-{song}-{track}-{index}", cut),
                        **{
                            key: row[key]
                            for key in (
                                "song",
                                "half",
                                "what",
                                "kind",
                                "steady",
                                "by",
                                "under_voice_db",
                            )
                        },
                        "stem": track,
                        "at": [row["from"], row["to"]],
                    }
                )
        if (song, track) not in kept and (
            places := [
                [row["from"], row["to"]]
                for row in rows
                if row["steady"] and row["what"] == "voice"
            ]
        ):
            marks.append(
                {
                    "song": song,
                    "stem": track,
                    "singer": first["singer"],
                    "half": first["half"],
                    "file": first["file"],
                    "sha256": first["sha256"],
                    "places": places,
                }
            )
    return (found, marks)


def unheard_marks(path: Path, marks: list[dict]) -> list[dict]:
    kept, tracks = ({(row["song"], row["stem"]) for row in marks}, {})
    for row in json.loads(path.read_text(encoding="utf-8"))["pieces"]:
        if (
            row["steady"]
            and row["what"] == "voice"
            and ((row["song"], row["track"]) not in kept)
        ):
            tracks.setdefault((row["song"], row["track"]), []).append(row)
    if any(row["half"] != TESTING for rows in tracks.values() for row in rows):
        raise SystemExit("a song he has not heard is for the test alone")
    return [
        {
            "song": song,
            "stem": track,
            "singer": rows[0]["singer"],
            "half": TESTING,
            "file": rows[0]["file"],
            "sha256": rows[0]["sha256"],
            "places": [[row["from"], row["to"]] for row in rows],
        }
        for (song, track), rows in sorted(tracks.items())
    ]


def leak_levels() -> dict[tuple[str, str], float]:
    levels = {}
    for row in json.loads((DATA / "queue" / "bleed.json").read_text(encoding="utf-8")):
        if row["found"]:
            level = 0.0 if row.get("db") is None else row["db"]
            levels[row["song"], row["track"]] = max(
                level, levels.get((row["song"], row["track"]), level)
            )
    return levels


def held_authors(songs: dict[str, dict]) -> set[str]:
    return {
        authors.plain(who)
        for song in (*HELD_NOISES, *NEW_TO_THE_NETWORKS)
        if song in songs
        for who in songs[song]["heard"]["voices"]
    }


def half_of_noise(song: str, songs: dict[str, dict], held: set[str]) -> str:
    tested = {
        *HELD_NOISES,
        *NEW_TO_THE_NETWORKS,
        *DRY_BY_EAR[TESTING],
        *QUIET_BY_MEASURE[TESTING],
    }
    return (
        TESTING
        if song in tested
        or song not in songs
        or {authors.plain(who) for who in songs[song]["heard"]["voices"]} & held
        else LEARNING
    )


def without_a_voice(path: Path) -> dict[tuple[str, str], list[dict]]:
    found = {}
    for row in noise_bank.pieces_of(path):
        found.setdefault((row["song"], row["track"]), []).append(row)
    return found


def calm_tracks(path: Path, no_voice: Path) -> dict[tuple[str, str], list[dict]]:
    tracks, leaks, passed = ({}, leak_levels(), without_a_voice(no_voice))
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        at = (row["from"] + row["to"]) / 2
        for piece in passed.get((row["song"], row["track"]), ()):
            if piece["from"] <= at <= piece["to"]:
                row = {
                    **row,
                    **(
                        {"with": WHAT_IT_HOLDS[piece["holds"][-1]]}
                        if piece["holds"][-1] in WHAT_IT_HOLDS
                        else {}
                    ),
                }
                tracks.setdefault((row["song"], row["track"]), []).append(row)
                break
    for key, rows in tracks.items():
        if key[0] in NOT_SURELY_NOISE:
            with_it = NOT_SURELY_NOISE[key[0]]
        elif (
            np.median([row["db"] for row in rows])
            < leaks.get(key, -200.0) + LEAST_OVER_A_LEAK_DB
        ):
            with_it = (
                f"a leak at {leaks[key]} dB"
                if leaks[key] < 0
                else "a leak, its level is not measured"
            )
        else:
            continue
        for row in rows:
            row["with"] = with_it
    return tracks


def calm_noises(
    path: Path,
    no_voice: Path,
    songs: dict[str, dict],
    shut: set[str],
    found: list[dict],
    marks: list[dict],
) -> tuple[list[dict], list[dict], list[dict]]:
    held, marked, noises, more = (
        held_authors(songs),
        {(row["song"], row["stem"]) for row in marks},
        [],
        [],
    )
    for (song, track), rows in sorted(calm_tracks(path, no_voice).items()):
        if song in shut:
            continue
        half, wave = (
            half_of_noise(song, songs, held),
            read(DATA / rows[0]["file"]).numpy(),
        )
        taken = [
            row["at"]
            for row in found
            if row["half"] == LEARNING and (row["song"], row["stem"]) == (song, track)
        ]
        rows = [  # noqa: PLW2901
            row
            for row in rows
            if not any(
                (row["from"] < end and begin < row["to"] for begin, end in taken)
            )
        ]
        if not rows:
            continue
        cuts = [
            wave[:, int(row["from"] * RATE) : int(row["to"] * RATE)] for row in rows
        ]
        kind = noise_bank.told(
            noise_bank.joined([cut.T for cut in cuts], RATE), RATE, 0.0
        )["kind"]
        for index, (row, cut) in enumerate(zip(rows, cuts, strict=False)):
            noises.append(
                {
                    **stored(f"calm-{song}-{track}-{index:03d}", cut),
                    "song": song,
                    "stem": track,
                    "half": half,
                    "what": "voice",
                    "kind": kind,
                    "steady": True,
                    "by": "the map of the pauses",
                    "under_voice_db": round(row["db"], 1),
                    **({"with": row["with"]} if "with" in row else {}),
                    "at": [round(row["from"], 2), round(row["to"], 2)],
                }
            )
        only_a_voice = song in {*DRY_BY_EAR[TESTING], *QUIET_BY_MEASURE[TESTING]} - {
            *NEW_TO_THE_NETWORKS
        }
        if (
            not only_a_voice
            and (song, track) not in marked
            and (sum(row["to"] - row["from"] for row in rows) >= LEAST_MARKED)
        ):
            more.append(
                {
                    "song": song,
                    "stem": track,
                    "singer": songs.get(song, {}).get("singer"),
                    "half": half,
                    "file": rows[0]["file"],
                    "sha256": sha(DATA / rows[0]["file"]),
                    "places": [
                        [round(row["from"], 2), round(row["to"], 2)] for row in rows
                    ],
                }
            )
    learned = [*found, *(row for row in noises if row["half"] == LEARNING)]
    singers = {
        authors.plain(who)
        for row in learned
        if row["half"] == LEARNING and row["song"] in songs
        for who in songs[row["song"]]["heard"]["voices"]
    }
    apart = [
        row
        for row in noises
        if row["half"] == TESTING
        and (
            not (
                row["song"] in songs
                and {
                    authors.plain(who) for who in songs[row["song"]]["heard"]["voices"]
                }
                & singers
            )
        )
    ]
    return (learned, apart, more)


def swing_of(wave: np.ndarray, at: float, away: float) -> tuple[float, float]:
    middle, around = (int(at * RATE), RATE // 2)
    first = max(0, middle - around)
    near = wave[:, first : middle + around].mean(0)
    near = near - near.mean()
    count = len(near) // STROKE_STEP
    level = 10 * np.log10(
        np.convolve(
            np.square(near[: count * STROKE_STEP]).reshape(count, STROKE_STEP).mean(1),
            np.ones(3) / 3,
            "same",
        )
        + 1e-14
    )
    quiet, peak = (
        float(np.median(level)) + OUT_OF_THE_QUIET_DB,
        (middle - first) // STROKE_STEP,
    )
    before, after = (
        int(min(limit, away) * RATE / STROKE_STEP)
        for limit in (BEFORE_STROKE, AFTER_STROKE)
    )
    begin = end = peak
    while (
        begin > max(0, peak - before)
        and level[max(0, begin - 3) : begin].max(initial=-200.0) > quiet
    ):
        begin -= 1
    while (
        end < min(count - 1, peak + after)
        and level[end + 1 : end + 6].max(initial=-200.0) > quiet
    ):
        end += 1
    rest = min(REST_BESIDE, away)
    return (
        max(0.0, (first + begin * STROKE_STEP) / RATE - rest),
        (first + (end + 1) * STROKE_STEP) / RATE + rest,
    )


def strokes_of(
    path: Path, songs: dict[str, dict], shut: set[str], found: list[dict]
) -> list[dict]:
    held, by_song = (held_authors(songs), {})
    for row in sorted(
        json.loads(path.read_text(encoding="utf-8")),
        key=lambda row: (-row["sure"], -row["db"]),
    ):
        if row["song"] not in shut and row["song"] not in NOT_SURELY_NOISE:
            by_song.setdefault(row["song"], []).append(row)
    files, rows = (
        {
            (row["song"], row["track"]): row["file"]
            for row in map(
                json.loads,
                (PAUSES / "map.jsonl").read_text(encoding="utf-8").splitlines(),
            )
        },
        [],
    )
    for song, places in sorted(by_song.items()):
        half = half_of_noise(song, songs, held)
        for index, place in enumerate(
            places if half == TESTING else places[:MOST_STROKES_OF_A_SONG]
        ):
            wave = read(DATA / files[song, place["track"]]).numpy()
            begin, end = swing_of(wave, place["at"], place["away"])
            if any(
                (row["song"], row["stem"]) == (song, place["track"])
                and row["at"][0] < end
                and (begin < row["at"][1])
                for row in found
                if not row.get("steady", True)
            ):
                continue
            rows.append(
                {
                    **stored(
                        f"stroke-{song}-{place['track']}-{index}",
                        wave[:, int(begin * RATE) : int(end * RATE)],
                    ),
                    "song": song,
                    "stem": place["track"],
                    "half": half,
                    "what": "voice",
                    "kind": place["kind"],
                    "steady": False,
                    "by": "two pairs of eyes",
                    "sure_of_two": place["sure"],
                    "with": "the steady noise of its recording under it",
                    "at": [round(begin, 3), round(end, 3)],
                }
            )
    return rows


def sounds_of_lips(folder: Path) -> list[dict]:
    key = {
        row["tile"]: row
        for row in json.loads((folder / "key-strokes.json").read_text(encoding="utf-8"))
    }
    said = [
        {
            row["tile"]: row["answer"]
            for path in sorted((folder / "judged").glob(f"{who}-*.jsonl"))
            for row in map(json.loads, path.read_text(encoding="utf-8").splitlines())
        }
        for who in ("first", "second")
    ]
    return [
        {
            "song": key[tile]["song"],
            "track": key[tile]["track"],
            "from": round(key[tile]["from"], 3),
            "to": round(key[tile]["to"], 3),
            "kind": "lips",
            "half": TESTING,
        }
        for tile in sorted(key)
        if all(answers.get(tile) == "lips" for answers in said)
    ]


def one_in_six(learned: list[dict], held: list[dict]) -> str:
    songs = {}
    for half, rows in ((LEARNING, learned), (TESTING, held)):
        for row in rows:
            if row["half"] == half and row.get("steady", True):
                songs.setdefault(row["kind"], {LEARNING: set(), TESTING: set()})[
                    half
                ].add(row["song"])
    if short := [
        kind
        for kind, halves in songs.items()
        if len(halves[TESTING]) < (len(halves[LEARNING]) + len(halves[TESTING])) // 6
    ]:
        raise SystemExit(
            f"fewer than one song in six is held back of: {', '.join(short)}"
        )
    return ", ".join(
        (
            f"{kind}: {len(halves[LEARNING])} songs to learn from, {len(halves[TESTING])} held"  # noqa: E501
            for kind, halves in sorted(songs.items())
        )
    )


def own_by_the_map(rows: list[dict], calm: Path) -> None:  # noqa: C901, PLR0912
    levels, leaks, named = ({}, leak_levels(), named_leaks())
    for path, least in ((calm, 0.0), (calm.with_name("map.jsonl"), SURE_STEADY)):
        found = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if (
                row["kind"] == "steady"
                and row["sure"] >= least
                and (row["track"] == "dry_lead")
            ):
                found.setdefault(row["song"], []).append(
                    (row["db"], row["to"] - row["from"])
                )
        for song, pieces in found.items():
            passed = np.cumsum([seconds for _, seconds in sorted(pieces)])
            if passed[-1] >= LEAST_STEADY:
                levels.setdefault(
                    song,
                    sorted(pieces)[int(np.searchsorted(passed, passed[-1] / 2))][0],
                )
    for row in rows:
        if row["source"] != "our leads":
            continue
        song, stem = [*row["name"].removeprefix("lead-").split("-"), "dry_lead"][:2]
        row.pop("own_by_the_map", None)
        if (song, stem) in MORE_VOICES:
            row["own_by_the_map"] = MORE_VOICES[song, stem]
        elif song in levels and stem == "dry_lead":
            row["own_by_the_map"] = round(max(levels[song], row["own_db"]), 1)
        if row["half"] == LEARNING:
            row.pop("left_out", None)
            if song in NEW_TO_THE_NETWORKS or song in HELD_NOISES:
                row["left_out"] = "held whole for the test of the noise"
            elif song in NOT_SURELY_NOISE:
                row["left_out"] = NOT_SURELY_NOISE[song]
            elif song in MOTOR_SOUNDS:
                row["left_out"] = "sounds of a motor"
            elif (
                song in UNDER_THE_SINGING
                or (song, stem) in named
                or leaks.get((song, stem), -200.0) > LOUDEST_LEAK_DB
            ):
                row["left_out"] = (
                    f"a leak of the band, {leaks.get((song, stem), 'heard by the listener')}"  # noqa: E501
                )
            elif (
                not row["dry"]
                and row.get("own_by_the_map", row["own_db"]) > LOUDEST_OWN_DB
            ):
                row["left_out"] = (
                    f"its own noise lies at {row.get('own_by_the_map', row['own_db'])} dB"  # noqa: E501
                )


def recorded_rooms(held: list[dict]) -> list[dict]:
    found = list(held)
    for row in json.loads((GATHERED / "rooms.json").read_text(encoding="utf-8")):
        if held and row["half"] == TESTING:
            continue
        wave = read(ASSETS / row["file"])
        wave = wave[list(CAPSULES.get(len(wave), (0,)))]
        start = int(wave.abs().sum(0).argmax())
        echo = wave[:, start:].clone()
        gone, rise = (int(seconds * RATE) for seconds in DIRECT_SECONDS)
        echo[:, :gone] = 0
        echo[:, gone : gone + rise] *= torch.linspace(0, 1, rise)
        name = f"measured-{hashlib.sha256(row['file'].encode()).hexdigest()[:10]}"
        np.save(BANK / f"{name}.npy", echo.numpy())
        found.append(
            {
                "name": name,
                "seconds": round(echo.shape[1] / RATE, 2),
                **{
                    key: row[key]
                    for key in (
                        "place",
                        "half",
                        "rt_s",
                        "file",
                        "page",
                        "author",
                        "licence",
                    )
                },
            }
        )
    return found


def of_the_page(src: str) -> Path:
    number, rest = re.fullmatch("r(\\d+)/(.+)", src).groups()
    return (
        DATA
        / {21: "round-21-again", 30: "round-27"}.get(int(number), f"round-{number}")
        / rest
    )


def waiting() -> list[tuple[str, str, str, str]]:
    page = json.loads((DATA / "queue" / "listen-meta.json").read_text(encoding="utf-8"))
    made = json.loads(
        (DATA / "queue" / "clips" / "manifest.json").read_text(encoding="utf-8")
    )["items"]
    shut = [
        authors.plain(entry["author"])
        for entry in authors.load(ROOT / "tools" / "fetch" / "authors.json")
        if entry["state"] in authors.SHUT
    ]
    tasks = []
    for item in page["items"]:
        if any(name in authors.plain(item["artist"]) for name in shut):
            continue
        half = (
            TESTING
            if int(hashlib.sha256(item["id"].encode()).hexdigest(), 16) % ONE_IN == 0
            else LEARNING
        )
        kinds = {part["file"]: part["kind"] for part in item.get("parts", ())}
        for track in made[item["id"]]["tracks"]:
            if kinds.get(track["key"], "").startswith(WAITING) and (
                not kinds[track["key"]].endswith("r32")
            ):
                tasks.append(
                    (
                        f"page-{item['id']}",
                        track["key"],
                        half,
                        str(of_the_page(track["src"])),
                    )
                )
    return tasks


def leaking() -> set[tuple[str, str]]:
    return {
        (row["song"], row["track"])
        for row in json.loads(
            (DATA / "queue" / "bleed.json").read_text(encoding="utf-8")
        )
        if row["found"] and (row.get("db") is None or row["db"] > LEAK_DB)
    }


def named_leaks() -> set[tuple[str, str]]:
    found = set()
    for number in (27, 30, 31):
        table = json.loads(
            (ROOT / "rounds" / f"round-{number}" / "heard.json").read_text(
                encoding="utf-8"
            )
        )
        for row in [*table["heard"], *table["places"]]:
            if any(
                "quiet " in str(sound) or "with instrumental" in str(sound)
                for sound in row.get("heard", [row.get("answer")])
            ):
                found.add((row["song"], row["track"]))
    return found


def shut_songs(songs: list[dict]) -> set[str]:
    known = authors.entries(authors.load(ROOT / "tools" / "fetch" / "authors.json"))
    return {
        song["song"]
        for song in songs
        for who in song["heard"]["voices"]
        if known[authors.plain(who)]["state"] in authors.SHUT
    }


def allowed(songs: list[dict]) -> dict[str, dict]:
    shut = shut_songs(songs)
    emit("not learned from:", *sorted(shut))
    if theirs := kept_back(songs):
        raise SystemExit(f"kept back for the second guard: {', '.join(theirs)}")
    return {
        song["song"]: song
        for song in songs
        if song["song"] not in {*shut, *ONLY_TO_HEAR}
    }


def written(listed: dict[str, list[dict]]) -> str:
    return (
        "{\n"
        + ",\n".join(
            (
                f' "{part}": [\n'
                + ",\n".join(
                    ("  " + json.dumps(row, ensure_ascii=False) for row in rows)
                )
                + "\n ]"
                for part, rows in listed.items()
            )
        )
        + "\n}\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Gather what the cleaner learns from and is tested "
            "with: voices whose answer is known, steady noise from "
            "the pauses of our stems, the effects of our songs. "
            "Writes the sounds beside the data and their list "
            "beside this file."
        )
    )
    parser.add_argument(
        "parts", nargs="+", choices=("voices", "noises", "own", "rooms", "recorded")
    )
    parser.add_argument(
        "--own",
        type=Path,
        default=OWN,
        help=(
            "the pauses of our own stems in which only noise "
            "sounds, as tools/rounds/noise_bank.py lists them"
        ),
    )
    parser.add_argument(
        "--calm",
        type=Path,
        default=PAUSES / "calm.jsonl",
        help=(
            "the calm pieces of the pauses of our voices, as "
            "tools/eyes/pause_calm.py lists them, with the map they "
            "were cut from beside them"
        ),
    )
    parser.add_argument(
        "--no-voice",
        type=Path,
        default=ROOT / "tools" / "rounds" / "noise_bank_no_voice.json",
        help=(
            "the calm pieces in which no breath, consonant or tail "
            "was found; no other is taken"
        ),
    )
    parser.add_argument(
        "--strokes",
        type=Path,
        default=SEEN / "strokes-seen-by-two.json",
        help=(
            "the clicks, knocks and rustles that two pairs of eyes "
            "called noise, with their judgements beside them"
        ),
    )
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    run_idle()
    given = json.loads(SONGS.read_text(encoding="utf-8"))
    songs = allowed(given)
    listed = json.loads(LISTED.read_text(encoding="utf-8")) if LISTED.exists() else {}
    if "voices" in args.parts:
        with ProcessPoolExecutor(args.jobs, initializer=run_idle) as pool:
            rows = list(pool.map(voice_of, [*leads(songs), *dry_sets()], chunksize=4))
        own_noise_by_singer(rows)
        listed["voices"] = rows
    if "noises" in args.parts:
        listed["noises"] = steady_noises(songs, leaking(), named_leaks(), args.jobs)
    if "own" in args.parts:
        listed["noises"], marks = own_noises(
            args.own,
            listed["noises"],
            [row for row in listed.get("marks", []) if not row.get("new")],
        )
        listed["noises"], listed["held noises"], more = calm_noises(
            args.calm,
            args.no_voice,
            songs,
            {*shut_songs(given), *ONLY_TO_HEAR},
            listed["noises"],
            marks,
        )
        listed["marks"] = [*marks, *({**row, "new": True} for row in more)]
        strokes = strokes_of(
            args.strokes, songs, {*shut_songs(given), *ONLY_TO_HEAR}, listed["noises"]
        )
        listed["noises"] += [row for row in strokes if row["half"] == LEARNING]
        listed["held strokes"], listed["lips"] = (
            [row for row in strokes if row["half"] == TESTING],
            sounds_of_lips(args.strokes.parent),
        )
        for row in listed["marks"]:
            if row["half"] == LEARNING:
                row["places"] = sorted(
                    [
                        *row["places"],
                        *(
                            stroke["at"]
                            for stroke in strokes
                            if (stroke["song"], stroke["stem"])
                            == (row["song"], row["stem"])
                        ),
                    ]
                )
        emit(one_in_six(listed["noises"], listed["held noises"]))
        for part in ("noises", "held strokes"):
            of = [row for row in listed[part] if not row.get("steady", True)]
            emit(
                part,
                "strokes:",
                len(of),
                "in",
                len({row["song"] for row in of}),
                "songs, middle length",
                round(float(np.median([row["at"][1] - row["at"][0] for row in of])), 3),
                "s",
            )
        emit(
            "sounds of the lips, for the test alone:",
            len(listed["lips"]),
            "in",
            len({row["song"] for row in listed["lips"]}),
            "songs",
        )
        listed["voices"] += more_voices(songs, listed["voices"])
        own_by_the_map(listed["voices"], args.calm)
        listed["marks"] = sorted(
            [*listed["marks"], *unheard_marks(UNHEARD, listed["marks"])],
            key=lambda row: (row["half"], row["song"], row["stem"]),
        )
    if "rooms" in args.parts:
        listed["rooms"] = true_echoes(songs, args.jobs)
    if "recorded" in args.parts:
        listed["recorded noises"], listed["recorded rooms"] = (
            made([row for row in listed.get(part, ()) if row["half"] == TESTING])
            for part, made in (
                ("recorded noises", recorded_noises),
                ("recorded rooms", recorded_rooms),
            )
        )
    for part, rows in listed.items():
        emit(
            part,
            len(rows),
            {
                half: (
                    sum(row["half"] == half for row in rows),
                    round(
                        sum(
                            row.get("seconds", 0) for row in rows if row["half"] == half
                        )
                        / 60,
                        1,
                    ),
                )
                for half in (LEARNING, TESTING)
            },
        )
    LISTED.write_text(written(listed), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
