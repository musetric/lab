# ruff: noqa: PLR0913, PLR2004
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path

import numpy as np
from scipy.fft import dct
from scipy.signal import lfilter

import musetric_toolkit.stem_sources.rounds.split_roles as split
import musetric_toolkit.stem_sources.rounds.voice_signal as signal
from musetric_toolkit.stem_sources.output import emit

FRAMES = split.RATE // split.FRAME
ROUNDS = {"a": "02", "b": "03", "c": "04", "d": "05", "e": "06", "f": "07"}
NEW_SONGS = "effects-check"
LEADS = "dry_lead"
OTHERS = ("double_harmony", "backing", "harmony_backing")
SOUNDS_WITHIN_DB = 25
PAUSE_FRAMES = 40
SHORTEST_PHRASE = 50
LONGEST_PHRASE = 600
LEAST_PIECE = 150
QUIET_FRAMES = 5
TOGETHER_FRAMES = 50
TOGETHER_SHARE = 0.5
LOUDER_DB = 3.0
SAME_NOTE_CENTS = 70
UNISON_SHARE = 0.6
SHAPE_SIZE = 13
STRIDE = 2
SHORTEST_REPEAT = 120
SAME_WORDS = 0.5
MOST_REPEATS = 8
TUNE_SHIFTS = range(-8, 9)
LEAST_VOICED = 25
LEAST_VOICED_SHARE = 0.5
ON_TUNE = 0.5
TUNE_LEAD = 0.25
KNOWN_TUNE = 0.7
LOOSE_FRAMES = 3
AROUND_FRAMES = 10 * FRAMES
NEARER_SEMITONES = 2.0
EDGE_FRAMES = 50
BRIGHT_HZ = 2000
STRETCH_FRAMES = 16 * FRAMES
MADE_UP_STEPS = (-4, -3, -2, 2, 3, 4)
SCALE_NOTES = 7
STRONG, LOUD, TUNE, NONE = ("strong", "weak: louder", "weak: tune", "")
SHELF = (
    (1.53512485958697, -2.69169618940638, 1.19839281085285),
    (1.0, -1.69065929318241, 0.73248077421585),
)
HIGHPASS = ((1.0, -2.0, 1.0), (1.0, -1.99004745483398, 0.99007225036621))
METER_RATE = 48000
METER_HOP = METER_RATE // FRAMES


@dataclass(frozen=True)
class Voice:
    power: np.ndarray
    side: np.ndarray
    left: np.ndarray
    bright: np.ndarray
    sounds: np.ndarray
    cents: np.ndarray
    shape: np.ndarray


@dataclass(frozen=True)
class Song:
    lead: Voice
    leading: np.ndarray
    lead_names: list[str]
    others: dict[str, Voice]


FIELDS = tuple(Voice.__dataclass_fields__)


def mean_power(samples: np.ndarray, count: int) -> np.ndarray:
    return np.mean(
        np.square(samples[: count * METER_HOP].reshape(count, METER_HOP, -1)), axis=1
    )


def bright_share(mono: np.ndarray, count: int) -> np.ndarray:
    spectrum = np.fft.rfft(mono)
    spectrum[np.fft.rfftfreq(len(mono), 1 / METER_RATE) < BRIGHT_HZ] = 0
    return mean_power(np.fft.irfft(spectrum, len(mono))[:, None], count)[:, 0]


def weighted(stereo: np.ndarray) -> np.ndarray:
    return lfilter(*HIGHPASS, lfilter(*SHELF, stereo, axis=0), axis=0)


def heard(ffmpeg: str, path: Path) -> Voice:
    stereo = weighted(signal.decoded(ffmpeg, path, METER_RATE, 2))
    count = len(stereo) // METER_HOP
    channels = mean_power(stereo, count)
    power = channels.sum(1)
    side = mean_power((stereo[:, :1] - stereo[:, 1:]) / np.sqrt(2), count)[:, 0]
    sounds = signal.decibels(power) > split.active_db(power) - SOUNDS_WITHIN_DB
    sung = signal.Voice(signal.decoded(ffmpeg, path)[:, 0])
    pitch, words = (sung.pitch, sung.words)
    kept = min(count, len(pitch.hz), len(words))
    cents = np.full(count, np.nan)
    voiced = pitch.voiced[:kept] & sounds[:kept]
    cents[:kept][voiced] = 1200 * np.log2(pitch.hz[:kept][voiced] / 440)
    shape = np.zeros((count, SHAPE_SIZE - 1))
    shape[:kept] = dct(words[:kept], norm="ortho", axis=1)[:, 1:SHAPE_SIZE]
    shape[~sounds] = 0
    shape /= shape[sounds].std(0) + 1e-09
    return Voice(
        power,
        side,
        channels[:, 0],
        bright_share(stereo.sum(1) / np.sqrt(2), count),
        sounds,
        cents,
        shape,
    )


def kept_voice(ffmpeg: str, path: Path, cache: Path) -> Voice:
    if not cache.exists():
        cache.parent.mkdir(parents=True, exist_ok=True)
        voice = heard(ffmpeg, path)
        np.savez(cache, **{field: getattr(voice, field) for field in FIELDS})
    with np.load(cache) as stored:
        return Voice(**{field: stored[field] for field in FIELDS})


def song_record(rounds: Path, song: str) -> dict:
    folder = f"round-{ROUNDS[song[0]]}" if song[0] in ROUNDS else NEW_SONGS
    roles = split.read_json(rounds / folder / "roles.json")
    return next(record for record in roles["songs"] if record["id"] == song)


def role_mask(track: dict, roles: tuple[str, ...], count: int) -> np.ndarray:
    mask = np.zeros(count, bool)
    for passage in track["passages"]:
        if passage["role"] in roles:
            mask[
                round(passage["from_seconds"] * FRAMES) : round(
                    passage["to_seconds"] * FRAMES
                )
                + 1
            ] = True
    return mask


def gated(voice: Voice, mask: np.ndarray) -> Voice:
    count = len(mask)
    parts = {field: getattr(voice, field)[:count].copy() for field in FIELDS}
    for field in ("power", "side", "left", "bright", "shape"):
        parts[field][~mask] = 0
    parts["cents"][~mask] = np.nan
    parts["sounds"] &= mask
    return Voice(**parts)


def composed(leads: list[Voice]) -> tuple[Voice, np.ndarray]:
    smooth = np.array(
        [np.convolve(lead.power, np.ones(11) / 11, "same") for lead in leads]
    )
    chosen = smooth.argmax(0)
    rows = np.arange(len(chosen))
    parts = {
        field: np.stack([getattr(lead, field) for lead in leads])[chosen, rows]
        for field in FIELDS
    }
    return (Voice(**parts), chosen)


def song_of(args: argparse.Namespace, song: str) -> Song:
    record = song_record(args.rounds, song)
    data = (
        args.data
        / (f"round-{int(ROUNDS[song[0]])}" if song[0] in ROUNDS else NEW_SONGS)
        / "clips"
        / song
    )
    tracks = [
        track
        for track in record["tracks"]
        if track["role"] != "instrumental" and (data / f"{track['name']}.flac").exists()
    ]
    voices = {
        track["name"]: kept_voice(
            args.ffmpeg,
            data / f"{track['name']}.flac",
            args.cache / f"{song}-{track['name']}.npz",
        )
        for track in tracks
    }
    count = min(len(voice.power) for voice in voices.values())
    masks = {
        role: {track["name"]: role_mask(track, roles, count) for track in tracks}
        for role, roles in (("lead", (LEADS,)), ("other", OTHERS))
    }
    names = [name for name, mask in masks["lead"].items() if mask.any()]
    lead, leading = composed(
        [gated(voices[name], masks["lead"][name]) for name in names]
    )
    others = {
        name: gated(voices[name], mask)
        for name, mask in masks["other"].items()
        if mask.any()
    }
    return Song(lead, leading, names, others)


def quietest_cut(power: np.ndarray, start: int, end: int) -> list[tuple[int, int]]:
    if end - start <= LONGEST_PHRASE:
        return [(start, end)]
    smooth = np.convolve(power[start:end], np.ones(QUIET_FRAMES), "same")
    middle = (
        start
        + LEAST_PIECE
        + int(np.argmin(smooth[LEAST_PIECE : end - start - LEAST_PIECE]))
    )
    return quietest_cut(power, start, middle) + quietest_cut(power, middle, end)


def phrases_of(lead: Voice) -> list[tuple[int, int]]:
    sung = [
        run
        for run in split.true_runs(split.bridged(lead.sounds, PAUSE_FRAMES))
        if run[1] - run[0] >= SHORTEST_PHRASE
    ]
    return [piece for run in sung for piece in quietest_cut(lead.power, *run)]


def likeness(query: np.ndarray, target: np.ndarray) -> np.ndarray:

    def unit(rows: np.ndarray) -> np.ndarray:
        return rows / np.maximum(np.linalg.norm(rows, axis=1, keepdims=True), 1e-06)

    return (unit(query) @ unit(target).T).astype(np.float32)


def warped(cells: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    rows, columns = cells.shape
    total = np.full((rows, columns), -1000000.0, np.float32)
    origin = np.zeros((rows, columns), np.int8)
    total[0] = cells[0]
    for row in range(1, rows):
        found = np.full((3, columns), -1000000.0, np.float32)
        found[0, 1:] = total[row - 1, :-1]
        found[1, 2:] = total[row - 1, :-2]
        if row > 1:
            found[2, 1:] = total[row - 2, :-1] + cells[row - 1, 1:]
        origin[row] = found.argmax(0)
        total[row] = found.max(0) + cells[row]
    return (total, origin)


def path_to(origin: np.ndarray, column: int) -> np.ndarray:
    path = np.empty(len(origin), int)
    row = len(origin) - 1
    while row >= 0:
        path[row] = column
        step = origin[row, column] if row else 0
        if step == 2:
            path[row - 1] = column
        row, column = (row - (2 if step == 2 else 1), column - (2 if step == 1 else 1))
    return path


def repeats(
    shape: np.ndarray, lead: Voice, start: int, end: int, least: float
) -> list[tuple[float, np.ndarray]]:
    if end - start < SHORTEST_REPEAT:
        return []
    cells = likeness(shape[start:end:STRIDE], lead.shape[::STRIDE])
    first, last = (start // STRIDE, end // STRIDE)
    cells[:, max(0, first - (last - first) // 2) : last + (last - first) // 2] = -1
    total, origin = warped(cells)
    ends, found = (total[-1] / len(cells), [])
    while len(found) < MOST_REPEATS:
        column = int(ends.argmax())
        if ends[column] < least:
            break
        path = path_to(origin, column)
        found.append((float(ends[column]), path))
        ends[max(0, path[0] - len(cells) // 4) : column + len(cells) * 3 // 4] = -1
    return found


def joined(*found: list[tuple[float, np.ndarray]]) -> list[tuple[float, np.ndarray]]:
    kept: list[tuple[float, np.ndarray]] = []
    for words, path in sorted(
        (place for places in found for place in places), key=lambda place: -place[0]
    ):
        if all(
            (
                min(path[-1], other[-1]) - max(path[0], other[0]) < len(path) / 2
                for _, other in kept
            )
        ):
            kept.append((words, path))
    return kept


def tune_share(voice: Voice, lead: Voice, start: int, path: np.ndarray) -> float:
    own = voice.cents[start + STRIDE * np.arange(len(path))]
    line, best = (lead.cents[::STRIDE], 0.0)
    needed = max(LEAST_VOICED, LEAST_VOICED_SHARE * np.count_nonzero(~np.isnan(own)))
    for shift in TUNE_SHIFTS:
        places = path + shift
        inside = (places >= 0) & (places < len(line))
        apart = own[inside] - line[places[inside]]
        apart = apart[~np.isnan(apart)]
        if len(apart) >= needed:
            best = max(best, float(np.mean(np.abs(apart) < SAME_NOTE_CENTS)))
    return best


def known_tune(voice: Voice, lead: Voice, start: int, end: int) -> tuple[float, float]:
    own = voice.cents[start:end:STRIDE]
    places = np.flatnonzero(~np.isnan(own))
    line = lead.cents[::STRIDE].copy()
    first, last = (start // STRIDE, end // STRIDE)
    line[max(0, first - (last - first) // 2) : last + (last - first) // 2] = np.nan
    lags = np.arange(-first, len(line) - last)
    if len(places) < LEAST_VOICED or len(lags) < 1:
        return (0.0, 0.0)
    padded = np.concatenate(
        [np.full(LOOSE_FRAMES, np.nan), line, np.full(LOOSE_FRAMES, np.nan)]
    )
    count = np.zeros(len(lags), int)
    for place in places:
        at = first + place + lags + LOOSE_FRAMES
        near = np.zeros(len(lags), bool)
        for loose in range(-LOOSE_FRAMES, LOOSE_FRAMES + 1):
            near |= np.abs(padded[at + loose] - own[place]) < SAME_NOTE_CENTS
        count += near
    best = int(count.argmax())
    return (
        float(count[best] / len(places)),
        float((first + lags[best]) * STRIDE / FRAMES),
    )


def middle(cents: np.ndarray) -> float:
    known = cents[~np.isnan(cents)]
    return float(np.median(known)) / 100 if len(known) >= LEAST_VOICED else float("nan")


def goes_on(voice: Voice, lead: Voice, start: int, end: int) -> bool:
    around = [
        middle(lead.cents[max(0, start - AROUND_FRAMES) : start]),
        middle(lead.cents[end : end + AROUND_FRAMES]),
    ]
    own, led = (middle(voice.cents[start:end]), middle(lead.cents[start:end]))
    known = [abs(led - side) - abs(own - side) for side in around if not np.isnan(side)]
    return bool(known) and all(nearer >= NEARER_SEMITONES for nearer in known)


def tune_of(voice: Voice, lead: Voice, places: list, start: int, end: int) -> dict:
    shares = [
        (tune_share(lead, lead, start, path), tune_share(voice, lead, start, path))
        for _, path in places
    ]
    votes = [
        sum(
            (
                better >= ON_TUNE and better - other >= TUNE_LEAD
                for better, other in pairs
            )
        )
        for pairs in (shares, [pair[::-1] for pair in shares])
    ]
    record = {
        "repeats": [
            {
                "at": round(float(path[0]) * STRIDE / FRAMES, 2),
                "words": round(words, 2),
                "lead": round(ours, 2),
                "voice": round(theirs, 2),
            }
            for (words, path), (ours, theirs) in zip(places, shares, strict=False)
        ],
        "votes": votes,
    }
    sings = votes[1] > votes[0]
    if votes[0] == votes[1] == 0:
        ours, theirs = (known_tune(sung, lead, start, end) for sung in (lead, voice))
        record["elsewhere"] = {
            "lead": [round(value, 2) for value in ours],
            "voice": [round(value, 2) for value in theirs],
        }
        sings = theirs[0] >= KNOWN_TUNE and theirs[0] - ours[0] >= TUNE_LEAD
    return {**record, "sings_the_tune": bool(sings)}


def grade_of(margin: float, sings: bool) -> str:
    louder = margin <= -LOUDER_DB
    return STRONG if louder and sings else LOUD if louder else TUNE if sings else NONE


def level(power: np.ndarray) -> float:
    return float(signal.decibels(np.mean(power)))


def edge(sounds: np.ndarray, start: int, end: int, last: bool) -> float:
    first = max(0, start - EDGE_FRAMES)
    places = np.flatnonzero(sounds[first : end + EDGE_FRAMES])
    return float(first + places[-1 if last else 0]) / FRAMES


def character(voice: Voice, frames: np.ndarray) -> dict:
    power, side = (voice.power[frames].sum(), voice.side[frames].sum())
    left = voice.left[frames].sum()
    return {
        "side_share": round(float(side / power), 2),
        "left_over_right_db": round(
            float(signal.decibels(left) - signal.decibels(power - left)), 1
        ),
        "bright_db": round(
            float(signal.decibels(voice.bright[frames].sum()) - signal.decibels(power)),
            1,
        ),
    }


def compared(song: Song, name: str, start: int, end: int) -> dict | None:
    lead, voice = (song.lead, song.others[name])
    both = start + np.flatnonzero(lead.sounds[start:end] & voice.sounds[start:end])
    if len(both) < max(TOGETHER_FRAMES, TOGETHER_SHARE * lead.sounds[start:end].sum()):
        return None
    places = joined(
        *(repeats(sung.shape, lead, start, end, SAME_WORDS) for sung in (lead, voice))
    )
    margin = level(lead.power[both]) - level(voice.power[both])
    apart = voice.cents[both] - lead.cents[both]
    apart = apart[~np.isnan(apart)]
    tune = tune_of(voice, lead, places, start, end)
    unison = float(np.mean(np.abs(apart) < SAME_NOTE_CENTS)) if len(apart) else 0.0
    return {
        "voice": name,
        "grade": grade_of(margin, tune["sings_the_tune"]),
        "margin_db": round(margin, 1),
        "lead_db": round(level(lead.power[both]), 1),
        "voice_db": round(level(voice.power[both]), 1),
        "seconds": round(len(both) / FRAMES, 2),
        "semitones": round(float(np.median(apart)) / 100, 1) if len(apart) else None,
        "unison": round(unison, 2),
        **tune,
        "goes_on_from_the_lead": goes_on(voice, lead, start, end),
        "starts_later": round(
            edge(voice.sounds, start, end, False)
            - edge(lead.sounds, start, end, False),
            2,
        ),
        "ends_later": round(
            edge(voice.sounds, start, end, True) - edge(lead.sounds, start, end, True),
            2,
        ),
        "lead_character": character(lead, both),
        "voice_character": character(voice, both),
    }


def against_all(song: Song, start: int, end: int) -> float | None:
    total = np.sum([voice.power[start:end] for voice in song.others.values()], axis=0)
    any_sounds = np.any(
        [voice.sounds[start:end] for voice in song.others.values()], axis=0
    )
    both = song.lead.sounds[start:end] & any_sounds
    if both.sum() < TOGETHER_FRAMES:
        return None
    return round(level(song.lead.power[start:end][both]) - level(total[both]), 1)


def audited(song: Song, start: int, end: int) -> dict:
    voices = [row for name in song.others if (row := compared(song, name, start, end))]
    leader = song.lead_names[
        int(np.bincount(song.leading[start:end][song.lead.sounds[start:end]]).argmax())
    ]
    return {
        "from": split.clock(start / FRAMES),
        "to": split.clock(end / FRAMES),
        "frames": [start, end],
        "lead": leader,
        "lead_over_all_others_db": against_all(song, start, end),
        "voices": voices,
    }


def swapped(
    song: Song, name: str, spans: list[tuple[int, int]], keep_levels: bool
) -> Song:
    lead = {field: getattr(song.lead, field).copy() for field in FIELDS}
    other = {field: getattr(song.others[name], field).copy() for field in FIELDS}
    for start, end in spans:
        gains = levelled(lead, other, start, end) if keep_levels else (1.0, 1.0)
        for field in FIELDS:
            held = lead[field][start:end].copy()
            lead[field][start:end], other[field][start:end] = (
                other[field][start:end],
                held,
            )
        for field in ("power", "side", "left", "bright"):
            lead[field][start:end] *= gains[0]
            other[field][start:end] *= gains[1]
    return replace(
        song, lead=Voice(**lead), others={**song.others, name: Voice(**other)}
    )


def levelled(lead: dict, other: dict, start: int, end: int) -> tuple[float, float]:
    both = lead["sounds"][start:end] & other["sounds"][start:end]
    ratio = (
        lead["power"][start:end][both].mean() / other["power"][start:end][both].mean()
    )
    return (ratio, 1 / ratio)


def measured(args: argparse.Namespace, name: str) -> dict:
    song = song_of(args, name)
    rows = [audited(song, start, end) for start, end in phrases_of(song.lead)]
    return {
        "id": name,
        "song": song_record(args.rounds, name)["song"],
        "leads": song.lead_names,
        "others": list(song.others),
        "phrases": rows,
    }


def loudest_harmony(args: argparse.Namespace, name: str, row: dict) -> dict | None:
    harmonies = {
        track["name"]
        for track in song_record(args.rounds, name)["tracks"]
        if track["role"] == "double_harmony"
    }
    voices = [voice for voice in row["voices"] if voice["voice"] in harmonies]
    return min(voices, key=lambda voice: voice["margin_db"], default=None)


def found_grade(song: Song, voice: str, start: int, end: int) -> str:
    row = compared(song, voice, start, end)
    return row["grade"] if row else "not compared"


def planted_row(
    song: Song, voice: dict, spans: list, start: int, end: int, kind: str
) -> dict:
    grades = {
        way: found_grade(
            swapped(song, voice["voice"], spans, keep), voice["voice"], start, end
        )
        for way, keep in (("as it is", False), ("at the lead's level", True))
    }
    return {
        "kind": kind,
        "frames": [start, end],
        "voice": voice["voice"],
        "margin_db": voice["margin_db"],
        "unison": voice["unison"],
        "semitones": voice["semitones"],
        "before": voice["grade"],
        "found": grades,
    }


def stretches(rows: list[tuple[dict, dict]]) -> list[list[tuple[dict, dict]]]:
    found = []
    for pair in rows:
        joins = found and pair[1]["voice"] == found[-1][0][1]["voice"]
        if (
            joins
            and pair[0]["frames"][1] - found[-1][0][0]["frames"][0] <= STRETCH_FRAMES
        ):
            found[-1].append(pair)
        else:
            found.append([pair])
    return [stretch for stretch in found if len(stretch) > 1]


def planted(args: argparse.Namespace, name: str) -> dict:
    song, rows = (song_of(args, name), [])
    kept = [
        (row, voice)
        for row in measured(args, name)["phrases"]
        if (voice := loudest_harmony(args, name, row))
    ]
    for row, voice in kept:
        rows.append(planted_row(song, voice, [row["frames"]], *row["frames"], "phrase"))
    for number, stretch in enumerate(stretches(kept)):
        spans = [(stretch[0][0]["frames"][0], stretch[-1][0]["frames"][1])]
        rows += [
            {
                **planted_row(song, voice, spans, *row["frames"], "stretch"),
                "stretch": number,
            }
            for row, voice in stretch
        ]
    return {"id": name, "planted": rows}


def made_up(lead: Voice, steps: int) -> Voice:
    notes = np.round(lead.cents / 100)
    sung = ~np.isnan(notes)
    classes = np.bincount(notes[sung].astype(int) % 12, minlength=12)
    scale = np.flatnonzero(classes >= np.sort(classes)[-SCALE_NOTES])[:SCALE_NOTES]
    ladder = np.concatenate([scale + 12 * octave for octave in range(-6, 7)])
    near = np.abs(ladder[None] - notes[sung][:, None]).argmin(1)
    cents = lead.cents.copy()
    cents[sung] += 100.0 * (ladder[near + steps] - ladder[near])
    return replace(lead, cents=cents)


def tried(args: argparse.Namespace, name: str) -> dict:
    song, rows = (song_of(args, name), [])
    generator = np.random.default_rng(20261224)
    for start, end in phrases_of(song.lead):
        steps = int(generator.choice(MADE_UP_STEPS))
        fake = replace(song, others={"made up": made_up(song.lead, steps)})
        places = repeats(song.lead.shape, song.lead, start, end, 0.0)
        shares = [
            {
                "words": round(words, 3),
                "lead": round(tune_share(song.lead, song.lead, start, path), 2),
                "made_up": round(
                    tune_share(fake.others["made up"], song.lead, start, path), 2
                ),
            }
            for words, path in places
        ]
        rows.append(
            {
                "frames": [start, end],
                "steps": steps,
                "repeats": shares,
                "elsewhere": known_tune(song.lead, song.lead, start, end)[0],
                "made_up_elsewhere": known_tune(
                    fake.others["made up"], song.lead, start, end
                )[0],
                "before": found_grade(fake, "made up", start, end),
                "after": found_grade(
                    swapped(fake, "made up", [(start, end)], False),
                    "made up",
                    start,
                    end,
                ),
            }
        )
    return {"id": name, "phrases": rows}


def run(args: argparse.Namespace) -> None:
    work = partial(
        {"measure": measured, "plant": planted, "try": tried}[args.command], args
    )
    with ProcessPoolExecutor(args.workers) as pool:
        found = list(pool.map(work, args.songs))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(found, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    emit(f"{len(found)} songs written to {args.out}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Set every other voice against the lead, phrase by "
            "phrase, and mark the phrases where another voice could "
            "be the lead, by the rule of "
            "rounds/lead-audit/README.md. Plays nothing."
        )
    )
    parser.add_argument(
        "command",
        choices=["measure", "plant", "try"],
        help=(
            "measure the songs; or swap the lead and its loudest "
            "harmony phrase by phrase and count what is found; or "
            "try the constants on songs with a lead alone, against "
            "made-up harmonies"
        ),
    )
    parser.add_argument(
        "--rounds",
        type=Path,
        required=True,
        help="the repository's rounds folder, with roles.json",
    )
    parser.add_argument(
        "--data",
        type=Path,
        required=True,
        help="the folder that holds round-2 to round-7 and effects-check",
    )
    parser.add_argument(
        "--cache",
        type=Path,
        required=True,
        help="where the measured voices are kept between runs",
    )
    parser.add_argument("--ffmpeg", required=True, help="ffmpeg executable")
    parser.add_argument("--songs", nargs="+", required=True, metavar="ID")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument(
        "--out", type=Path, required=True, help="the JSON file to write"
    )
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
