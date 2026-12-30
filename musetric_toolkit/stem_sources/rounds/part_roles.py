from __future__ import annotations

import argparse
import itertools
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np

from musetric_toolkit.stem_sources.output import emit
from musetric_toolkit.stem_sources.rounds import screen

signal = screen.signal
FRAMES = signal.RATE // signal.HOP
SOUNDING_DB = 25.0
LEVEL_FRAMES = 5
PAUSE = 20
SHORTEST = 30
LEAST = 100
LONGEST = 400
LEAD_WIDENING = 30
LEAD_REST = 100
AFTER_REST = 50
MOVE_FRAMES = 25
MOVE_SEMITONES = 1.0
MOVE_ALIKE = 0.5
LEAST_MOVES = 15
LOUD_PERCENTILE = 99.5
ALONE = 0.5
ALONE_LEANING = -100.0
HARMONY, BACKING, UNSURE = ("harmony", "backing", "unsure")
ROLE_OF = {"double_harmony": HARMONY, "backing": BACKING}
CHANGE_REACH = 1.0
HARMONY_LIMIT = 0.9
BACKING_LIMIT = 0.85
UNSURE_LIMIT = 0.15
CHANGES_LIMIT = 0.75
FLOOR = 0.7
SONGS_LIMIT = 6
USABLE_LIMIT = 0.95
SETTLED_RIGHT = (
    "harmony_right",
    "backing_right",
    "called_harmony_his",
    "called_backing_his",
)
SLOPES = (6.0, 8.0, 10.0, 12.0, 16.0)
MIDDLES = tuple(np.round(np.arange(0.16, 0.41, 0.02), 2).tolist())
COSTS = (0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0)
MARGINS = (0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0)
MADE_UP = 400
STRETCH_SECONDS = (4, 30)
MADE_UP_SECONDS = 150
SEED = 20261222
UNSURE_WEIGHT = 0.25


@dataclass(frozen=True)
class Sound:
    words: np.ndarray
    on: np.ndarray
    tones: np.ndarray


@dataclass(frozen=True)
class Piece:
    start: int
    end: int
    seconds: float
    overlap: float
    words: float
    lag_ms: int
    moves: float | None


@dataclass(frozen=True)
class Tuned:
    slope: float
    middle: float
    cost: float
    margin: float


@dataclass(frozen=True)
class Reading:
    words: Tuned
    melody: Tuned | None = None


def power_of(samples: np.ndarray) -> np.ndarray:
    levels = 10 ** (signal.span_levels(samples, signal.HOP) / 10)
    return np.convolve(levels, np.ones(LEVEL_FRAMES) / LEVEL_FRAMES, "same")


def active_level(samples: np.ndarray) -> float:
    levels = signal.span_levels(samples)
    return float(
        signal.decibels(np.mean(10 ** (levels[signal.active_spans(levels)] / 10)))
    )


def tones_of(samples: np.ndarray) -> np.ndarray:
    pitch = signal.pitch_of(samples)
    return np.where(pitch.voiced, 12 * np.log2(np.maximum(pitch.hz, 1)), np.nan)


def kept_tones(samples: np.ndarray, path: Path | None) -> np.ndarray:
    if path is None:
        return np.full(len(samples) // signal.HOP + 1, np.nan)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, tones_of(samples))
    return np.load(path)


def sound_of(samples: np.ndarray, tones: Path | None = None) -> Sound:
    on = signal.decibels(power_of(samples)) > active_level(samples) - SOUNDING_DB
    return Sound(signal.Voice(samples).words, on, kept_tones(samples, tones))


def bridged(on: np.ndarray, gap: int) -> list[tuple[int, int]]:
    joined: list[tuple[int, int]] = []
    for start, end in signal.runs(on).tolist():
        if joined and start - joined[-1][1] < gap:
            joined[-1] = (joined[-1][0], end)
        else:
            joined.append((start, end))
    return joined


def rest_edges(lead_on: np.ndarray) -> list[int]:
    ends = [
        0,
        *(edge for run in bridged(lead_on, LEAD_REST) for edge in run),
        len(lead_on),
    ]
    return [
        edge
        for rest in zip(ends[::2], ends[1::2], strict=False)
        if rest[1] - rest[0] >= LEAD_REST
        for edge in rest
    ]


def cut_at(stretch: tuple[int, int], edges: list[int]) -> list[tuple[int, int]]:
    start, end = stretch
    inside = [edge for edge in edges if start + AFTER_REST <= edge <= end - AFTER_REST]
    places = [start, *inside, end]
    return list(itertools.pairwise(places))


def cut_long(power: np.ndarray, start: int, end: int) -> list[tuple[int, int]]:
    if end - start <= LONGEST:
        return [(start, end)]
    middle = start + LEAST + int(np.argmin(power[start + LEAST : end - LEAST]))
    return cut_long(power, start, middle) + cut_long(power, middle, end)


def stretches(
    power: np.ndarray, on: np.ndarray, lead_on: np.ndarray
) -> list[tuple[int, int]]:
    edges = rest_edges(lead_on)
    sung = [run for run in bridged(on, PAUSE) if run[1] - run[0] >= SHORTEST]
    return [
        piece
        for run in sung
        for part in cut_at(run, edges)
        for piece in cut_long(power, *part)
    ]


def moves_of(tones: np.ndarray, start: int, end: int) -> np.ndarray:
    places = np.arange(start, end - MOVE_FRAMES)
    inside = (places >= 0) & (places + MOVE_FRAMES < len(tones))
    found = np.full(len(places), np.nan)
    found[inside] = tones[places[inside] + MOVE_FRAMES] - tones[places[inside]]
    return found


def moves_together(
    lead: np.ndarray, voice: np.ndarray, start: int, end: int, lag: int
) -> float | None:
    one, other = (moves_of(lead, start + lag, end + lag), moves_of(voice, start, end))
    larger = np.maximum(np.abs(one), np.abs(other))
    moving = larger >= MOVE_SEMITONES
    if moving.sum() < LEAST_MOVES:
        return None
    alike = np.abs(one - other)[moving] <= np.maximum(
        MOVE_SEMITONES, MOVE_ALIKE * larger[moving]
    )
    return float(alike.mean())


def piece_of(
    lead: Sound, voice: Sound, wide: np.ndarray, start: int, end: int
) -> Piece:
    on = voice.on[start:end]
    overlap = float((on & wide[start:end]).sum() / max(on.sum(), 1))
    words, _, lag = screen.words_together(lead.words, voice.words, start, end)
    moves = moves_together(lead.tones, voice.tones, start, end, lag * FRAMES // 1000)
    return Piece(start, end, float(on.sum() / FRAMES), overlap, words, lag, moves)


def pieces_of(lead: Sound, voice: Sound, power: np.ndarray) -> list[Piece]:
    wide = np.convolve(lead.on, np.ones(2 * LEAD_WIDENING + 1), "same") > 0
    return [
        piece_of(lead, voice, wide, start, end)
        for start, end in stretches(power, voice.on, lead.on)
    ]


def leaning(piece: Piece, value: float | None, tuned: Tuned) -> float:
    if piece.overlap < ALONE and piece.seconds >= AFTER_REST / FRAMES:
        return ALONE_LEANING
    return (
        0.0 if value is None else piece.seconds * tuned.slope * (value - tuned.middle)
    )


def best_before(values: np.ndarray, cost: float) -> np.ndarray:
    found = np.zeros((len(values) + 1, 2))
    for index, value in enumerate(values):
        reached = found[index] + np.array([value, -value])
        found[index + 1] = np.maximum(reached, reached[::-1] - cost)
    return found


def preferences(pieces: list[Piece], cue: str, tuned: Tuned) -> np.ndarray:
    values = np.array(
        [leaning(piece, getattr(piece, cue), tuned) / 2 for piece in pieces]
    )
    before = best_before(values, tuned.cost)[:-1]
    after = best_before(values[::-1], tuned.cost)[:-1][::-1]
    both = before + after + np.stack([values, -values], 1)
    return both[:, 0] - both[:, 1]


def cue_roles(pieces: list[Piece], cue: str, tuned: Tuned) -> list[str]:
    return [
        UNSURE if abs(value) < tuned.margin else HARMONY if value > 0 else BACKING
        for value in preferences(pieces, cue, tuned)
    ]


def roles_of(pieces: list[Piece], reading: Reading) -> list[str]:
    if not pieces:
        return []
    words = cue_roles(pieces, "words", reading.words)
    if reading.melody is None:
        return words
    melody = cue_roles(pieces, "moves", reading.melody)
    return [
        one if one == other else UNSURE
        for one, other in zip(words, melody, strict=False)
    ]


def fitted_line(pieces: list[tuple[Piece, str]], cue: str) -> tuple[float, float]:
    known = [(piece, role) for piece, role in pieces if getattr(piece, cue) is not None]
    seconds = np.array([piece.seconds for piece, _ in known])
    values = np.array([getattr(piece, cue) for piece, _ in known])
    harmony = np.array([role == HARMONY for _, role in known])
    weights = np.where(
        harmony, seconds / seconds[harmony].sum(), seconds / seconds[~harmony].sum()
    )
    signs = np.where(harmony, 1.0, -1.0)

    def loss(line: tuple[float, float]) -> float:
        return float(
            (weights * np.logaddexp(0, -signs * line[0] * (values - line[1]))).sum()
        )

    return min(((slope, middle) for slope in SLOPES for middle in MIDDLES), key=loss)


def made_up(
    parts: dict[str, list[list[Piece]]], random: np.random.Generator
) -> tuple[list[Piece], list[str]]:
    pieces, roles, role = ([], [], str(random.choice([HARMONY, BACKING])))
    while sum(piece.seconds for piece in pieces) < MADE_UP_SECONDS:
        part = parts[role][random.integers(len(parts[role]))]
        start, wanted, taken = (
            int(random.integers(len(part))),
            random.uniform(*STRETCH_SECONDS),
            0.0,
        )
        for piece in part[start:]:
            if taken >= wanted:
                break
            pieces.append(piece)
            roles.append(role)
            taken += piece.seconds
        role = BACKING if role == HARMONY else HARMONY
    return (pieces, roles)


def counted(pieces: list[Piece], wanted: list[str], read: list[str]) -> np.ndarray:
    table = np.zeros((2, 3))
    for piece, role, found in zip(pieces, wanted, read, strict=False):
        table[
            (HARMONY, BACKING).index(role), (HARMONY, BACKING, UNSURE).index(found)
        ] += piece.seconds
    return table


def error_and_unsure(table: np.ndarray) -> tuple[float, float]:
    decided = table[:, :2]
    wrong = 1 - np.diag(decided) / np.maximum(decided.sum(1), 1e-09)
    return (float(wrong.mean()), float((table[:, 2] / table.sum(1)).mean()))


def fitted_costs(
    songs: list[tuple[list[Piece], list[str]]], slope: float, middle: float
) -> tuple[Tuned, list[dict]]:
    rows = []
    for cost in COSTS:
        for margin in MARGINS:
            tuned = Tuned(slope, middle, cost, margin)
            table = sum(
                (
                    counted(pieces, roles, roles_of(pieces, Reading(tuned)))
                    for pieces, roles in songs
                )
            )
            wrong, unsure = error_and_unsure(table)
            rows.append(
                {
                    "cost": cost,
                    "margin": margin,
                    "wrong": round(wrong, 4),
                    "unsure": round(unsure, 4),
                }
            )
    best = min(rows, key=lambda row: row["wrong"] + UNSURE_WEIGHT * row["unsure"])
    return (Tuned(slope, middle, best["cost"], best["margin"]), rows)


@dataclass(frozen=True)
class Song:
    id: str
    folder: str
    ffmpeg: str
    lead: tuple[str, ...]
    parts: tuple[str, ...]
    tones: str | None
    evened_at: float | None


@dataclass(frozen=True)
class Part:
    on: np.ndarray
    pieces: list[Piece]


def mono(song: Song, names: tuple[str, ...]) -> np.ndarray:
    tracks = [
        signal.decoded(song.ffmpeg, Path(song.folder) / f"{name}.flac")[:, 0]
        for name in names
    ]
    length = max(map(len, tracks))
    return np.sum([np.pad(track, (0, length - len(track))) for track in tracks], axis=0)


def fitted_to(values: np.ndarray, length: int) -> np.ndarray:
    return np.pad(values, (0, max(0, length - len(values))))[:length]


def tones_path(song: Song, name: str) -> Path | None:
    return Path(song.tones) / song.id / f"{name}.npy" if song.tones else None


def measured_part(song: Song, lead: Sound, name: str) -> Part:
    samples = mono(song, (name,))
    voice = sound_of(samples, tones_path(song, name))
    length = min(len(lead.words), len(voice.words))
    level = fitted_to(power_of(samples), length)
    lead_cut, cut = (
        Sound(sound.words[:length], fitted_to(sound.on, length), sound.tones)
        for sound in (lead, voice)
    )
    return Part(cut.on, pieces_of(lead_cut, cut, level))


def evened(samples: np.ndarray, seconds: float | None) -> np.ndarray:
    if seconds is None:
        return samples
    place = round(seconds * signal.RATE)
    before, after = (
        np.percentile(np.abs(half), LOUD_PERCENTILE)
        for half in (samples[:place], samples[place:])
    )
    return np.concatenate([samples[:place] * after / before, samples[place:]])


def measured(song: Song) -> dict[str, Part]:
    lead = sound_of(
        evened(mono(song, song.lead), song.evened_at), tones_path(song, "the lead")
    )
    return {name: measured_part(song, lead, name) for name in song.parts}


def nearest_piece(pieces: list[Piece], length: int) -> np.ndarray:
    between = [(one.end + other.start) / 2 for one, other in itertools.pairwise(pieces)]
    return np.searchsorted(np.array(between), np.arange(length), "right")


def read_frames(part: Part, reading: Reading) -> np.ndarray:
    return np.array(roles_of(part.pieces, reading))[
        nearest_piece(part.pieces, len(part.on))
    ]


def label_frames(passages: list[dict], length: int) -> np.ndarray:
    labels = np.full(length, "", dtype="<U8")
    for passage in passages:
        first, last = (
            round(passage[edge] * FRAMES) for edge in ("from_seconds", "to_seconds")
        )
        labels[first:last] = ROLE_OF[passage["role"]]
    return labels


def changes_of(roles: np.ndarray) -> list[tuple[int, int, str]]:
    decided = np.flatnonzero(roles != UNSURE)
    before, after = (decided[:-1], decided[1:])
    turned = roles[before] != roles[after]
    return [
        (int(one) + 1, int(other), str(roles[other]))
        for one, other in zip(before[turned], after[turned], strict=False)
    ]


def distance(place: int, change: tuple[int, int, str]) -> float:
    return max(abs(place - change[0]), abs(place - change[1])) / FRAMES


def change_report(
    labels: np.ndarray, read: np.ndarray, places: np.ndarray
) -> list[dict]:
    found = []
    for _, place, role in changes_of(labels):
        near = [
            distance(place, change) for change in changes_of(read) if change[2] == role
        ]
        found.append(
            {
                "at_seconds": float(places[place] / FRAMES),
                "to": role,
                "off_seconds": min(near, default=None),
            }
        )
    return found


def seconds_table(labels: np.ndarray, read: np.ndarray) -> dict:
    return {
        wanted: {
            found: float(((labels == wanted) & (read == found)).sum() / FRAMES)
            for found in (HARMONY, BACKING, UNSURE)
        }
        for wanted in (HARMONY, BACKING)
    }


def settled_passages(labels: np.ndarray, read: np.ndarray) -> list[dict]:
    edges = [0, *(np.flatnonzero(read[1:] != read[:-1]) + 1).tolist(), len(read)]
    return [
        {
            "role": str(read[start]),
            "seconds": (end - start) / FRAMES,
            "wrong_seconds": float((labels[start:end] != read[start]).sum() / FRAMES),
        }
        for start, end in itertools.pairwise(edges)
        if end > start and read[start] != UNSURE
    ]


def scored(
    part: Part,
    read: np.ndarray,
    passages: list[dict],
    left_out: tuple[float, float] | None,
) -> dict:
    labels = label_frames(passages, len(part.on))
    kept = part.on & (labels != "")
    if left_out:
        kept[round(left_out[0] * FRAMES) : round(left_out[1] * FRAMES)] = False
    places = np.flatnonzero(kept)
    changes = [] if left_out else change_report(labels[places], read[places], places)
    return {
        "seconds": seconds_table(labels[places], read[places]),
        "changes": changes,
        "read_changes": len(changes_of(read[places])),
        "passages": settled_passages(labels[places], read[places]),
    }


def by_silence(part: Part) -> np.ndarray:
    roles = np.array(
        [BACKING if piece.overlap < ALONE else HARMONY for piece in part.pieces]
    )
    return roles[nearest_piece(part.pieces, len(part.on))]


def share(table: dict, role: str) -> float | None:
    decided = table[role][HARMONY] + table[role][BACKING]
    return table[role][role] / decided if decided else None


def share_his(table: dict, role: str) -> float | None:
    called = table[HARMONY][role] + table[BACKING][role]
    return table[role][role] / called if called else None


def added(tables: list[dict]) -> dict:
    return {
        wanted: {
            found: sum(table[wanted][found] for table in tables)
            for found in (HARMONY, BACKING, UNSURE)
        }
        for wanted in (HARMONY, BACKING)
    }


def song_score(parts: list[dict]) -> dict:
    table = added([part["seconds"] for part in parts])
    total = sum(sum(row.values()) for row in table.values())
    changes = [change for part in parts for change in part["changes"]]
    passages = [passage for part in parts for passage in part["passages"]]
    return {
        "seconds": table,
        "harmony_right": share(table, HARMONY),
        "backing_right": share(table, BACKING),
        "called_harmony_his": share_his(table, HARMONY),
        "called_backing_his": share_his(table, BACKING),
        "settled_passages": len(passages),
        "wrong_passages": sum(
            passage["wrong_seconds"] > passage["seconds"] / 2 for passage in passages
        ),
        "unsure": sum(row[UNSURE] for row in table.values()) / total,
        "changes": len(changes),
        "changes_found": sum(
            change["off_seconds"] is not None and change["off_seconds"] <= CHANGE_REACH
            for change in changes
        ),
        "read_changes": sum(part["read_changes"] for part in parts),
    }


def mean_of(scores: list[dict], name: str) -> float:
    return float(np.mean([score[name] for score in scores if score[name] is not None]))


def verdict(scores: list[dict]) -> dict:
    found = {name: mean_of(scores, name) for name in (*SETTLED_RIGHT, "unsure")}
    found["changes_found"] = sum(score["changes_found"] for score in scores) / sum(
        score["changes"] for score in scores
    )
    found["songs_over_the_floor"] = sum(
        min(
            score[name] if score[name] is not None else 1.0
            for name in ("harmony_right", "backing_right")
        )
        >= FLOOR
        for score in scores
    )
    found["passes"] = (
        found["harmony_right"] >= HARMONY_LIMIT
        and found["backing_right"] >= BACKING_LIMIT
        and (found["unsure"] <= UNSURE_LIMIT)
        and (found["changes_found"] >= CHANGES_LIMIT)
        and (found["songs_over_the_floor"] >= SONGS_LIMIT)
    )
    found["usable_with_questions"] = all(
        found[name] >= USABLE_LIMIT for name in SETTLED_RIGHT
    )
    return found


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=1) + "\n", encoding="utf-8", newline="\n")


def songs_of(args: argparse.Namespace, use: str) -> dict[str, dict]:
    return {
        name: record
        for name, record in read_json(args.songs).items()
        if record["use"] == use
    }


def song_job(args: argparse.Namespace, name: str, record: dict) -> Song:
    folder = args.data / f"round-{record['round']}" / "clips" / name
    return Song(
        name,
        str(folder),
        args.ffmpeg,
        tuple(record["lead"]),
        tuple(record["parts"]),
        str(args.tones) if args.tones else None,
        record.get("evened_at"),
    )


def all_measured(
    args: argparse.Namespace, songs: dict[str, dict]
) -> dict[str, dict[str, Part]]:
    jobs = [song_job(args, name, record) for name, record in songs.items()]
    with ProcessPoolExecutor(args.jobs) as pool:
        return {
            job.id: found
            for job, found in zip(jobs, pool.map(measured, jobs), strict=False)
        }


def whole_parts(args: argparse.Namespace) -> tuple[dict, list[tuple[Piece, str]], dict]:
    songs = songs_of(args, "tuning")
    found = all_measured(args, songs)
    parts = {
        role: [
            part.pieces
            for name, record in songs.items()
            for title, part in found[name].items()
            if record["parts"][title] == role and part.pieces
        ]
        for role in (HARMONY, BACKING)
    }
    labelled = [
        (piece, role)
        for role, group in parts.items()
        for pieces in group
        for piece in pieces
        if piece.overlap >= ALONE
    ]
    source = {
        "songs": sorted(songs),
        "parts": {role: len(group) for role, group in parts.items()},
        "seconds": {
            role: round(sum(piece.seconds for pieces in group for piece in pieces), 1)
            for role, group in parts.items()
        },
    }
    return (parts, labelled, source)


def tune(args: argparse.Namespace) -> None:
    parts, labelled, source = whole_parts(args)
    slope, middle = fitted_line(labelled, "words")
    random = np.random.default_rng(SEED)
    tuned, rows = fitted_costs(
        [made_up(parts, random) for _ in range(MADE_UP)], slope, middle
    )
    write_json(args.out, {**vars(tuned), "from": source, "tried": rows})
    emit(json.dumps(vars(tuned)), source["seconds"])


def made_up_table(parts: dict, reading: Reading) -> dict:
    random = np.random.default_rng(SEED)
    table = sum(
        (
            counted(pieces, roles, roles_of(pieces, reading))
            for pieces, roles in (made_up(parts, random) for _ in range(MADE_UP))
        )
    )
    return {
        role: {
            found: round(float(value / row.sum()), 4)
            for found, value in zip((HARMONY, BACKING, UNSURE), row, strict=False)
        }
        for role, row in zip((HARMONY, BACKING), table, strict=False)
    }


def tune_melody(args: argparse.Namespace) -> None:
    parts, labelled, source = whole_parts(args)
    words = tuned_from(args.tuned)
    melody = Tuned(*fitted_line(labelled, "moves"), words.cost, words.margin)
    moving = {
        role: round(
            sum(
                (
                    piece.seconds
                    for piece, of in labelled
                    if of == role and piece.moves is not None
                )
            ),
            1,
        )
        for role in (HARMONY, BACKING)
    }
    write_json(
        args.out,
        {
            **vars(melody),
            "from": {**source, "moving_seconds": moving},
            "made_up_parts": made_up_table(parts, Reading(words, melody)),
        },
    )
    emit(args.out.read_text(encoding="utf-8"))


def tuned_from(path: Path) -> Tuned:
    record = read_json(path)
    return Tuned(*(record[name] for name in ("slope", "middle", "cost", "margin")))


def labelled_passages(path: Path, song: str) -> dict[str, list[dict]]:
    clip = next(clip for clip in read_json(path)["songs"] if clip["id"] == song)
    return {track["name"]: track["passages"] for track in clip["tracks"]}


def now_read(
    part: Part,
    first: np.ndarray,
    second: np.ndarray,
    passages: list[dict],
    left_out: tuple | None,
) -> dict:
    labels = label_frames(passages, len(part.on))
    wrong = part.on & (labels != "") & (first != UNSURE) & (first != labels)
    if left_out:
        wrong[round(left_out[0] * FRAMES) : round(left_out[1] * FRAMES)] = False
    return {
        "unsure": float((wrong & (second == UNSURE)).sum() / FRAMES),
        "wrong": float((wrong & (second == first)).sum() / FRAMES),
        "right": float((wrong & (second == labels)).sum() / FRAMES),
    }


def readings_of(args: argparse.Namespace) -> dict:
    words = tuned_from(args.tuned)
    found = {
        "words": partial(read_frames, reading=Reading(words)),
        "silence": by_silence,
    }
    if args.melody:
        found["both"] = partial(
            read_frames, reading=Reading(words, tuned_from(args.melody))
        )
    return found


def test(args: argparse.Namespace) -> None:
    songs, ways, report, first_errors = (
        songs_of(args, "test"),
        readings_of(args),
        {},
        {},
    )
    found = all_measured(args, songs)
    for name, record in songs.items():
        passages, left_out = (
            labelled_passages(
                args.rounds / f"round-{record['round']:02d}" / "roles.json", name
            ),
            record.get("left_out"),
        )
        report[name] = {
            way: {
                title: scored(part, read(part), passages[title], left_out)
                for title, part in found[name].items()
            }
            for way, read in ways.items()
        }
        if "both" in ways:
            first_errors[name] = {
                title: now_read(
                    part,
                    ways["words"](part),
                    ways["both"](part),
                    passages[title],
                    left_out,
                )
                for title, part in found[name].items()
            }
    scores = {
        way: {
            name: song_score(list(parts[way].values()))
            for name, parts in report.items()
        }
        for way in ways
    }
    counted_songs = [
        name for name, record in songs.items() if record.get("counts", True)
    ]
    results = {
        way: verdict([scores[way][name] for name in counted_songs]) for way in ways
    }
    write_json(
        args.out,
        {
            "verdict": results,
            "songs": scores,
            "first_errors_now": first_errors,
            "parts": report,
        },
    )
    emit(json.dumps(results, indent=1))


def rounded(value: float | None) -> float | None:
    return None if value is None else round(value, 2)


def phrases_read(part: Part, reading: Reading) -> list[dict]:
    words, melody = (
        cue_roles(part.pieces, "words", reading.words),
        cue_roles(part.pieces, "moves", reading.melody),
    )
    return [
        {
            "from_seconds": piece.start / FRAMES,
            "to_seconds": piece.end / FRAMES,
            "role": role,
            "with_lead": rounded(piece.overlap),
            "words": rounded(piece.words),
            "moves": rounded(piece.moves),
            "by_words": one,
            "by_melody": other,
            "late_ms": piece.lag_ms,
        }
        for piece, role, one, other in zip(
            part.pieces, roles_of(part.pieces, reading), words, melody, strict=False
        )
    ]


def read(args: argparse.Namespace) -> None:
    songs, reading = (
        songs_of(args, "split"),
        Reading(tuned_from(args.tuned), tuned_from(args.melody)),
    )
    found = all_measured(args, songs)
    write_json(
        args.out,
        {
            name: {title: phrases_read(part, reading) for title, part in parts.items()}
            for name, parts in found.items()
        },
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Read where a vocal part changes between harmony and "
            "backing, by whether it sings the lead's words and "
            "moves with its melody. No trained network is used and "
            "nothing is played. rounds/split-check/README.md says "
            "what is tested and how it is tuned."
        )
    )
    parser.add_argument("command", choices=("tune", "tune-melody", "test", "read"))
    parser.add_argument(
        "--songs",
        type=Path,
        required=True,
        help="the JSON of the songs, their leads and what each is used for",
    )
    parser.add_argument(
        "--data",
        type=Path,
        required=True,
        help="the folder that holds round-2 to round-5 with their clips",
    )
    parser.add_argument(
        "--rounds",
        type=Path,
        help="the repository's rounds folder, for the listener's times",
    )
    parser.add_argument("--tuned", type=Path, help="the constants that tune wrote")
    parser.add_argument(
        "--melody",
        type=Path,
        help=(
            "the constants that tune-melody wrote; with them words "
            "and melody must agree"
        ),
    )
    parser.add_argument(
        "--tones",
        type=Path,
        help=(
            "a folder that keeps the sung pitches; without it the "
            "melody is not measured"
        ),
    )
    parser.add_argument("--ffmpeg", required=True)
    parser.add_argument("--jobs", type=int, default=6, help="songs measured at once")
    parser.add_argument("--out", type=Path, required=True, help="the JSON to write")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    {"tune": tune, "tune-melody": tune_melody, "test": test, "read": read}[
        args.command
    ](args)


if __name__ == "__main__":
    main()
