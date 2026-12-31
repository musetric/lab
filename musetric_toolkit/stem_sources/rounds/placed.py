from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np

from musetric_toolkit.stem_sources.output import emit
from musetric_toolkit.stem_sources.rounds import ccmixter, voice_level

albumdb = ccmixter.albumdb
rebuild = ccmixter.rebuild
RATE = ccmixter.RATE
LAG_LIMIT = 30 * RATE
AGREEMENT = RATE // 1000
PLACED_PROMINENCE = 1.5
WINDOW = 10 * RATE
WINDOW_REACH = 5 * RATE
WINDOW_FLOOR_DBFS = -50
SEGMENT = 2 * RATE
SEGMENT_REACH = 3 * RATE
SEGMENT_SMOOTHING = 2 * (RATE // 100) + 1
RAMP = RATE // 100
WHITENING_BINS = 257
GAIN_DIGITS = 6
TAG_SIZE = 128
BAND_FLOOR = 1e-05
WHOLE_SONG = "whole song"
WRITTEN_FACTS = ("path", "entries", "used_by", "note")
OFF_DB = 2
SETTLED_DB = 1
LEAST_WINDOWS = 5


@dataclass(frozen=True)
class Group:
    track: dict
    data: dict

    @property
    def name(self) -> str:
        return self.data["name"]

    @property
    def gain_db(self) -> float:
        return self.data["gain_db"]

    @property
    def corrected_db(self) -> float:
        return self.data.get("corrected_db", 0.0)

    @property
    def fitted_to(self) -> str | None:
        return self.data.get("fitted_to")

    @property
    def fitted_as(self) -> str:
        return self.data.get("fitted_with", self.name)


@dataclass(frozen=True)
class Song:
    data: dict

    @property
    def item(self) -> str:
        return self.data["item"]

    @property
    def title(self) -> str:
        return self.data["title"]

    @property
    def samples(self) -> int:
        return self.data["samples"]

    @property
    def tracks(self) -> list[dict]:
        return self.data["tracks"]

    @property
    def mixes(self) -> list[dict]:
        return self.data["mixes"]

    @cached_property
    def groups(self) -> list[Group]:
        return [
            Group(track, group) for track in self.tracks for group in track["groups"]
        ]

    @cached_property
    def references(self) -> list[Group]:
        return [
            Group({"name": "not played"}, group)
            for group in self.data.get("references", [])
        ]

    def group(self, name: str) -> Group:
        return next(
            group for group in self.groups + self.references if group.name == name
        )

    def held_by(self, mix: dict) -> list[Group]:
        return (
            [self.group(name) for name in mix["holds"]]
            if "holds" in mix
            else self.groups
        )


def songs_of(path: Path, only: list[str] | None = None) -> list[Song]:
    songs = [Song(data) for data in ccmixter.read_json(path)["songs"]]
    unknown = set(only or []) - {song.item for song in songs}
    if unknown:
        raise SystemExit(f"no songs {sorted(unknown)} in {path}")
    return [song for song in songs if only is None or song.item in only]


def amplitude(value_db: float) -> float:
    return 10 ** (value_db / 20)


def rounded(value: float) -> float:
    return round(value, GAIN_DIGITS)


def panned(gain: float, pan_db: float | None) -> float | list[float]:
    if pan_db is None:
        return rounded(gain)
    ratio = amplitude(pan_db)
    share = (2 / (1 + ratio * ratio)) ** 0.5
    return [rounded(gain * ratio * share), rounded(gain * share)]


def source_gain(source: dict, gain_db: float) -> float | list[float]:
    sign = -1 if source.get("inverted") else 1
    return panned(
        sign * amplitude(gain_db + source.get("trim_db", 0)), source.get("pan_db")
    )


def pieces_of(source: dict) -> list[dict]:
    return [{**piece, "ramp_samples": RAMP} for piece in source["pieces"]]


def recipe_source(
    source: dict, gain_db: float, samples: np.ndarray, length: int
) -> dict:
    found = {"path": source["path"], "channels": albumdb.channel_mode(samples)}
    found.update(
        {key: source[key] for key in ("read_as_rate", "side") if key in source}
    )
    if len(samples) != length:
        found["samples"] = len(samples)
    if "pieces" in source:
        found["pieces"] = pieces_of(source)
    elif source.get("offset_samples"):
        found["offset_samples"] = source["offset_samples"]
    found["gain"] = source_gain(source, gain_db)
    return found


class Loader:

    def __init__(self, ffmpeg: str, recipe_data: dict, round_dir: Path):
        self.tools, self.recipe = ccmixter.recipe_tools(ffmpeg, recipe_data)
        self.round_dir = round_dir

    def samples(self, source: dict) -> np.ndarray:
        return rebuild.decode(
            self.tools,
            self.recipe,
            self.round_dir / source["path"],
            source.get("read_as_rate"),
            source.get("side"),
        )

    def mix(self, mix: dict, length: int) -> np.ndarray:
        return rebuild.cut(
            albumdb.stereo(self.samples(mix)), mix.get("offset_samples", 0), length
        )

    def group(self, group: Group, length: int, gain_db: float = 0.0) -> np.ndarray:
        total = np.zeros((length, 2))
        for source in group.data["sources"]:
            samples = self.samples(source)
            placed = recipe_source(source, gain_db, samples, length)
            total += rebuild.placed_source(albumdb.stereo(samples), placed, length)
        return total


def spec_paths(song: Song) -> dict[str, list[str]]:
    used: dict[str, list[str]] = {}
    for track in song.tracks:
        for group in track["groups"]:
            for source in group["sources"]:
                used.setdefault(source["path"], []).append(
                    f"{song.item}/{track['name']}"
                )
    return used


def md5_of(path: Path) -> str:
    digest = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as stream:
        while chunk := stream.read(ccmixter.CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def ends_with_tag(path: Path) -> bool:
    with path.open("rb") as stream:
        stream.seek(-TAG_SIZE, 2)
        return stream.read(3) == b"TAG"


def expected_size(file: dict, path: Path) -> int:
    if "served" not in file:
        return file["size"]
    if file["served"]["size"] != file["size"] + TAG_SIZE or not ends_with_tag(path):
        raise SystemExit(
            f"{file['path']}: served is for a file longer than published by one ID3v1 tag"  # noqa: E501
        )
    return file["served"]["size"]


def checked_file(file: dict, round_dir: Path) -> dict:
    path = round_dir / file["path"]
    size, sha1, sha256 = ccmixter.file_hashes(path)
    published = {
        "size": expected_size(file, path),
        "sha1_base32": file.get("sha1_base32"),
        "md5": file.get("md5"),
        "sha256": file.get("sha256"),
    }
    measured = {
        "size": size,
        "sha1_base32": sha1,
        "md5": md5_of(path) if "md5" in file else None,
        "sha256": sha256,
    }
    wrong = [
        key
        for key, value in published.items()
        if value is not None and value != measured[key]
    ]
    if wrong:
        raise SystemExit(
            f"{file['path']}: {wrong} differ: {measured}, the base has {published}"
        )
    emit(f"{file['path']}: {size} bytes, sha256 {sha256}", flush=True)
    published_facts = {
        key: value for key, value in file.items() if key not in WRITTEN_FACTS
    }
    return {**published_facts, "sha256": sha256, "path": file["path"]}


def entry_records(
    path: Path, folder: str, name: str, used: dict[str, list[str]]
) -> list[dict]:
    entries = ccmixter.zip_entries(path, folder, name, {})
    return [{**entry, "used_by": used.get(entry["path"], [])} for entry in entries]


def file_record(
    file: dict, round_dir: Path, used: dict[str, list[str]], notes: dict[str, str]
) -> dict:
    record = checked_file(file, round_dir)
    if file["path"].lower().endswith(".zip"):
        place = Path(file["path"])
        record["entries"] = entry_records(
            round_dir / place, place.parent.as_posix(), place.name, used
        )
    else:
        record["used_by"] = used.get(file["path"], [])
    if file["path"] in notes:
        record["note"] = notes[file["path"]]
    return record


def aside_record(
    file: dict, round_dir: Path, used: dict[str, list[str]], notes: dict[str, str]
) -> dict:
    if "sha256" not in file or (round_dir / file["path"]).exists():
        return file_record(file, round_dir, used, notes)
    emit(f"{file['path']}: set aside and not here, its record is kept", flush=True)
    return file


def write_sources(args: argparse.Namespace) -> None:
    base, spec = (ccmixter.read_json(args.base), ccmixter.read_json(args.songs))
    used: dict[str, list[str]] = {}
    for song in songs_of(args.songs):
        for path, tracks in spec_paths(song).items():
            used.setdefault(path, []).extend(tracks)
    for group in base["uploads"] + base["records"]:
        group["files"] = [
            file_record(file, args.round, used, spec["file_notes"])
            for file in group["files"]
        ]
    for group in base.get("set_aside", []):
        group["files"] = [
            aside_record(file, args.round, used, spec["file_notes"])
            for file in group["files"]
        ]
    known = rebuild.known_hashes(base)
    needed = (
        set(used)
        | {mix["path"] for song in songs_of(args.songs) for mix in song.mixes}
        | set(spec["file_notes"])
    )
    if needed - set(known):
        raise SystemExit(
            f"the songs use files the base does not list: {sorted(needed - set(known))}"
        )
    ccmixter.write_json(args.out, base)


def song_tracks(loader: Loader, song: Song) -> tuple[list[dict], dict[str, np.ndarray]]:
    tracks, sums = ([], {})
    for track in song.tracks:
        total, sources = (np.zeros((song.samples, 2)), [])
        for group in track["groups"]:
            for source in group["sources"]:
                samples = loader.samples(source)
                sources.append(
                    recipe_source(source, group["gain_db"], samples, song.samples)
                )
                total += rebuild.placed_source(
                    albumdb.stereo(samples), sources[-1], song.samples
                )
        tracks.append(
            {
                "name": track["name"],
                "role": track["kind"],
                "sources": sources,
                "channels": albumdb.channel_mode(total),
            }
        )
        sums[track["name"]] = total
    return (tracks, sums)


def song_clip(loader: Loader, song: Song, clips_dir: Path, stage: Path) -> dict:
    tracks, sums = song_tracks(loader, song)
    levels = rebuild.song_levels(loader.tools, loader.recipe, song.item, sums, stage)
    del sums
    for track in tracks:
        track["before"] = levels.before[track["name"]]
        track["pcm_md5"] = None
    clip = {
        "id": song.item,
        "kind": "song",
        "status": "on_page",
        "song": song.title,
        "folder": f"clips/{song.item}",
        "samples": song.samples,
        "tracks": tracks,
        "gain": levels.gain,
    }
    built = rebuild.build_song(
        loader.tools, loader.recipe, clip, loader.round_dir, clips_dir, stage
    )
    for track, outcome in zip(tracks, built, strict=False):
        track["pcm_md5"] = outcome.actual
    return clip


def write_recipe(args: argparse.Namespace) -> None:
    base = ccmixter.read_json(args.base)
    loader = Loader(args.ffmpeg, base, args.round)
    songs = songs_of(args.songs, args.only)
    present = [
        f"clips/{song.item}"
        for song in songs
        if (args.clips / "clips" / song.item).exists()
    ]
    if present:
        raise SystemExit(
            f"{args.clips} already holds {present}; nothing is overwritten"
        )
    args.clips.mkdir(parents=True, exist_ok=True)
    clips = {clip["id"]: clip for clip in base["clips"]}
    with tempfile.TemporaryDirectory(dir=args.clips, prefix=".stage-") as stage_name:
        for song in songs:
            clips[song.item] = song_clip(loader, song, args.clips, Path(stage_name))
            emit(f"{song.item}  gain {clips[song.item]['gain']}", flush=True)
    base["clips"] = [
        clips[song.item] for song in songs_of(args.songs) if song.item in clips
    ]
    ccmixter.write_json(args.out, base)


def active_windows(samples: np.ndarray) -> list[int]:
    size = ccmixter.BALANCE_WINDOW
    return [
        start
        for start in range(0, len(samples) - size + 1, size)
        if albumdb.db(albumdb.rms(samples[start : start + size]))
        >= ccmixter.BALANCE_ACTIVE_DBFS
    ]


def fitted_parts(
    loader: Loader, song: Song, groups: list[Group]
) -> dict[str, np.ndarray]:
    placed: dict[str, np.ndarray] = {}
    for group in groups:
        samples = loader.group(group, song.samples)
        placed[group.fitted_as] = (
            placed[group.fitted_as] + samples if group.fitted_as in placed else samples
        )
    return placed


def mix_level(song: Song, mix: dict) -> float:
    return (
        song.group(mix["level_of"]).gain_db
        if "level_of" in mix
        else mix.get("level_db", 0.0)
    )


def fitted_level(found: dict, wanted: str | None) -> tuple[str, float]:
    method = wanted or ccmixter.balance_choice(found["waveform"], found["envelope"])
    if method in (None, WHOLE_SONG) or found[method]["median_db"] is None:
        return (WHOLE_SONG, found["envelope"]["gain_db"])
    return (method, found[method]["median_db"])


def mix_balance(loader: Loader, song: Song, mix: dict) -> dict:
    groups = song.held_by(mix)
    level = mix_level(song, mix)
    target = loader.mix(mix, song.samples)
    placed = fitted_parts(loader, song, groups)
    active = {name: active_windows(samples) for name, samples in placed.items()}
    waveform = ccmixter.waveform_balance(target, placed, active)
    envelope = ccmixter.envelope_balance(
        target,
        placed,
        active,
        {group.fitted_as: group.gain_db - level for group in groups},
        BAND_FLOOR,
    )
    stems = {}
    for group in groups:
        found = {
            "waveform": waveform["stems"][group.fitted_as],
            "envelope": envelope["stems"][group.fitted_as],
        }
        method, fitted = fitted_level(found, mix.get("method"))
        stems[group.name] = {
            **found,
            "method": method,
            "level_db": level,
            "fitted_db": fitted + level,
        }
    return {
        "mix": mix["name"],
        "waveform_residual_db": waveform["residual_db"],
        "envelope_residual_db": envelope["residual_db"],
        "page_envelope_residual_db": envelope["page_residual_db"],
        "stems": stems,
    }


def moving_mean(values: np.ndarray, width: int) -> np.ndarray:
    sums = np.cumsum(
        np.concatenate([np.zeros(width // 2 + 1), values, np.zeros(width // 2)])
    )
    return (sums[width:] - sums[:-width]) / width


def whitened(samples: np.ndarray, size: int) -> np.ndarray:
    spectrum = np.fft.rfft(samples, size)
    level = moving_mean(np.abs(spectrum), WHITENING_BINS)
    return spectrum / (level + 0.01 * level.mean() + np.finfo(float).tiny)


def window_correlations(mix: np.ndarray, placed: np.ndarray, window: int, reach: int):
    reference, voice = (np.pad(ccmixter.mono(mix), reach), ccmixter.mono(placed))
    size = 1 << int(np.ceil(np.log2(2 * window + 2 * reach)))
    for start in range(0, len(voice) - window + 1, window):
        piece = voice[start : start + window]
        if albumdb.db(albumdb.rms(piece)) < WINDOW_FLOOR_DBFS:
            continue
        around = reference[start : start + window + 2 * reach]
        cross = np.fft.irfft(
            whitened(around, size) * np.conj(whitened(piece, size)), size
        )
        yield np.abs(cross[: 2 * reach + 1])


def window_agreement(mix: np.ndarray, placed: np.ndarray) -> dict:
    best = [
        int(np.argmax(values)) - WINDOW_REACH
        for values in window_correlations(mix, placed, WINDOW, WINDOW_REACH)
    ]
    return {
        "agreeing": sum(abs(lag) <= AGREEMENT for lag in best),
        "windows": len(best),
    }


def segment_sum(mix: np.ndarray, placed: np.ndarray) -> dict:
    total, count = (np.zeros(2 * SEGMENT_REACH + 1), 0)
    for values in window_correlations(mix, placed, SEGMENT, SEGMENT_REACH):
        power = moving_mean(values * values, SEGMENT_SMOOTHING)
        total += power / np.median(power)
        count += 1
    if count == 0:
        return {"lag_samples": 0, "prominence": None, "segments": 0}
    total -= np.median(total)
    best = int(np.argmax(total))
    guard = ccmixter.PROMINENCE_GUARD
    others = np.concatenate([total[: max(0, best - guard)], total[best + guard + 1 :]])
    return {
        "lag_samples": best - SEGMENT_REACH,
        "prominence": float(total[best] / others.max()),
        "segments": count,
    }


def placement(mix: np.ndarray, samples: np.ndarray, source: dict, length: int) -> dict:
    placed = rebuild.placed_source(samples, source, length)
    values = ccmixter.correlation(ccmixter.mono(mix), ccmixter.mono(placed))
    plain = ccmixter.peak_of(values, LAG_LIMIT)
    differences = ccmixter.peak_of(
        2 * values - np.roll(values, 1) - np.roll(values, -1), LAG_LIMIT
    )
    return {
        "plain": plain,
        "differences": differences,
        **window_agreement(mix, placed),
        "segments": segment_sum(mix, placed),
    }


def single_piece(source: dict, piece: dict) -> dict:
    return {
        **{key: value for key, value in source.items() if key != "pieces"},
        "pieces": [piece],
    }


def placements(loader: Loader, song: Song, mix: dict) -> list[dict]:
    target = loader.mix(mix, song.samples)
    mix_samples = len(loader.samples(mix))
    rows = []
    for group in song.held_by(mix):
        for source in group.data["sources"]:
            samples = loader.samples(source)
            entry = recipe_source(source, 0.0, samples, song.samples)
            parts = (
                [single_piece(entry, piece) for piece in entry["pieces"]]
                if "pieces" in entry
                else [entry]
            )
            for part in parts:
                rows.append(
                    {
                        "track": group.track["name"],
                        "group": group.name,
                        "path": source["path"],
                        "piece": part["pieces"][0] if "pieces" in part else None,
                        "offset_samples": part.get("offset_samples", 0),
                        "samples": len(samples),
                        "mix_samples": mix_samples,
                        **placement(
                            target, albumdb.stereo(samples), part, song.samples
                        ),
                    }
                )
    return rows


def passes_alone(row: dict) -> str | None:
    for name in ("plain", "differences"):
        if (
            abs(row[name]["lag_samples"]) <= AGREEMENT
            and (row[name]["prominence"] or 0) >= PLACED_PROMINENCE
        ):
            return name
    return (
        "windows" if row["windows"] and 2 * row["agreeing"] >= row["windows"] else None
    )


def same_session(row: dict, rows: list[dict]) -> bool:
    if row["piece"]:
        return False
    if row["offset_samples"] == 0 and row["samples"] == row["mix_samples"]:
        return True
    return any(
        other["samples"] == row["samples"]
        and other["offset_samples"] == row["offset_samples"]
        and (not other["piece"])
        and passes_alone(other)
        for other in rows
    )


def passes(row: dict, rows: list[dict]) -> str | None:
    if alone := passes_alone(row):
        return alone
    if same_session(row, rows):
        return "session"
    found = row["segments"]
    near = abs(found["lag_samples"]) <= SEGMENT_SMOOTHING // 2
    return (
        "segments" if near and (found["prominence"] or 0) >= PLACED_PROMINENCE else None
    )


def mix_comparison(loader: Loader, song: Song, mix: dict) -> dict:
    total = np.zeros((song.samples, 2))
    for group in song.held_by(mix):
        total += loader.group(group, song.samples, group.gain_db)
    return ccmixter.compare_at(loader.mix(mix, song.samples), total)


def voice_excess(tracks: dict[str, np.ndarray], mix: np.ndarray, name: str) -> dict:
    rest = np.sum(
        [samples for other, samples in tracks.items() if other != name], axis=0
    )
    return voice_level.excess(rest, tracks[name], mix)


def voices_against(loader: Loader, song: Song, mix: dict) -> dict:
    held = song.held_by(mix)
    samples = loader.mix(mix, song.samples)
    silence = np.zeros((song.samples, 2))
    page = {
        group.name: silence + loader.group(group, song.samples, group.gain_db)
        for group in held
    }
    fitted = {
        group.name: page[group.name] * amplitude(-group.corrected_db) for group in held
    }
    corrected = any(group.corrected_db for group in held)
    found = {}
    for group in held:
        if group.track["kind"] != "vocal" or group.fitted_to != mix["name"]:
            continue
        found[group.name] = {
            "mix": mix["name"],
            "fitted": voice_excess(fitted, samples, group.name),
        }
        if corrected:
            found[group.name]["page"] = voice_excess(page, samples, group.name)
    return found


def voice_checks(loader: Loader, song: Song) -> dict:
    found = {}
    for mix in song.mixes:
        found.update(voices_against(loader, song, mix))
    return found


def pair_checks(loader: Loader, song: Song) -> dict:
    tracks = {
        track["name"]: np.sum(
            [
                loader.group(Group(track, group), song.samples, group["gain_db"])
                for group in track["groups"]
            ],
            axis=0,
        )
        for track in song.tracks
    }
    spectra = ccmixter.Spectra(song.samples)
    names = list(tracks)
    return {
        first: {
            second: ccmixter.pair_check(
                spectra, first, tracks[first], second, tracks[second]
            )
            for second in names[index + 1 :]
        }
        for index, first in enumerate(names)
    }


def file_reports(loader: Loader, song: Song) -> dict:
    reports = {}
    for path in [*spec_paths(song), *(mix["path"] for mix in song.mixes)]:
        samples = loader.samples({"path": path})
        reports[path] = ccmixter.file_facts(
            loader.tools,
            loader.round_dir / path,
            samples,
            albumdb.channel_mode(samples),
        )
    return reports


def song_report(loader: Loader, song: Song) -> dict:
    report = {
        "item": song.item,
        "samples": song.samples,
        "files": file_reports(loader, song),
        "balance": [mix_balance(loader, song, mix) for mix in song.mixes],
        "placements": [placements(loader, song, mix) for mix in song.mixes],
        "against_mixes": {
            mix["name"]: mix_comparison(loader, song, mix) for mix in song.mixes
        },
        "voices": voice_checks(loader, song),
        "pairs": pair_checks(loader, song),
    }
    emit(f"{song.item} measured", flush=True)
    return report


def fitted_gains(reports: dict, song: Song) -> dict[str, float | None]:
    fits = {fit["mix"]: fit["stems"] for fit in reports["songs"][song.item]["balance"]}
    return {
        group.name: fits[group.fitted_to][group.name]["fitted_db"]
        for group in song.groups + song.references
        if group.fitted_to
    }


def page_gain(group: Group, fitted: float) -> float:
    return round(round(fitted, 1) + group.corrected_db, 1) + 0.0


def write_measured(args: argparse.Namespace) -> None:
    data = ccmixter.read_json(args.recipe)
    loader = Loader(args.ffmpeg, data, args.round)
    songs = songs_of(args.songs, args.only)
    with ThreadPoolExecutor(args.jobs) as pool:
        reports = dict(
            zip(
                [song.item for song in songs],
                pool.map(lambda song: song_report(loader, song), songs),
                strict=False,
            )
        )
    results = {"songs": reports}
    if args.clips:
        with tempfile.TemporaryDirectory(
            dir=args.out.parent, prefix=".stage-"
        ) as stage_name:
            results["clips"] = {
                clip["id"]: albumdb.clip_report(
                    loader.tools, loader.recipe, args.clips, clip, Path(stage_name)
                )
                for clip in data["clips"]
                if clip["id"] in reports
            }
    if args.keep and args.out.exists():
        earlier = ccmixter.read_json(args.out)
        results = {
            key: {**earlier.get(key, {}), **value} for key, value in results.items()
        }
    albumdb.write_text(args.out, json.dumps(albumdb.finite(results), indent=1) + "\n")


def write_gains(args: argparse.Namespace) -> None:
    spec, reports = (ccmixter.read_json(args.songs), ccmixter.read_json(args.measured))
    for data in spec["songs"]:
        if data["item"] not in reports["songs"]:
            continue
        song = Song(data)
        fitted = fitted_gains(reports, song)
        for group in song.groups:
            if group.fitted_to:
                emit(
                    f"{song.item}  {group.name}: {group.gain_db} dB, fitted {fitted[group.name]:.2f} dB"  # noqa: E501
                )
                group.data["gain_db"] = page_gain(group, fitted[group.name])
    ccmixter.write_json(args.songs, spec)


def check_gains(reports: dict, song: Song) -> None:
    for name, fitted in fitted_gains(reports, song).items():
        group = song.group(name)
        if group.gain_db != page_gain(group, fitted):
            raise SystemExit(
                f"{song.item} {name}: fitted {fitted:.2f} dB and corrected by {group.corrected_db} dB, the songs' file has {group.gain_db} dB"  # noqa: E501
            )


def wanted_correction(found: dict) -> float:
    measures = [found["coherence"], found["power"]]
    if min(measure["windows"] for measure in measures) < LEAST_WINDOWS:
        return 0.0
    levels = [measure["median_db"] for measure in measures]
    if min(levels) > OFF_DB or max(levels) < -OFF_DB:
        return round(-found["power"]["median_db"], 1)
    return 0.0


def check_settled(song: Song, name: str, found: dict, measure: str) -> None:
    left = found.get("page", found["fitted"])[measure]
    if left["windows"] < LEAST_WINDOWS or abs(left["median_db"]) > SETTLED_DB:
        raise SystemExit(
            f"{song.item} {name}: by {measure} it is still {left['median_db']} dB off in {left['windows']} windows"  # noqa: E501
        )


def check_corrections(reports: dict, song: Song) -> None:
    corrected_by = {
        mix["name"]: mix["corrected_by"] for mix in song.mixes if "corrected_by" in mix
    }
    for name, found in reports["songs"][song.item]["voices"].items():
        if found["mix"] in corrected_by:
            check_settled(song, name, found, corrected_by[found["mix"]])
            continue
        wanted, recorded = (
            wanted_correction(found["fitted"]),
            song.group(name).corrected_db,
        )
        if wanted != recorded:
            raise SystemExit(
                f"{song.item} {name}: the check against the mix asks for {wanted} dB, the songs' file has {recorded} dB"  # noqa: E501
            )


def signed_db(value: float) -> str:
    return f"{albumdb.page_signed(value, 1)} dB"


def moved_text(source: dict) -> str:
    texts = []
    if "pieces" in source:
        texts.append(
            f"cut into {len(source['pieces'])} pieces, each moved to its place"
        )
    elif source.get("offset_samples"):
        shift = -source["offset_samples"] / RATE
        texts.append(
            f"moved {abs(shift):.3f} s {('earlier' if shift < 0 else 'later')}"
        )
    if "read_as_rate" in source:
        texts.append(f"played {100 * (1 - source['read_as_rate'] / RATE):.2f}% slower")
    if "side" in source:
        texts.append(f"its {source['side']} side alone")
    return ", ".join(texts)


def group_about(group: dict) -> str:
    sources = group["sources"]
    if len(sources) > 1:
        name = f"{group['name']} ({len(sources)} files)"
    else:
        name = f"`{ccmixter.source_name(sources[0]['path'])}`"
    moved = {text for text in map(moved_text, sources) if text}
    return f"{name} at {signed_db(group['gain_db'])}" + "".join(
        f", {text}" for text in sorted(moved)
    )


def part_of(track: dict, measured: dict) -> dict:
    files = sum(len(group["sources"]) for group in track["groups"])
    about = "; ".join(group_about(group) for group in track["groups"])
    instrumental = track["kind"] == "instrumental"
    return {
        "file": track["name"],
        "name": track["label"],
        "kind": track["kind"],
        "sub": albumdb.part_sub(measured)
        + (f" · {files} file{('s' if files > 1 else '')}" if instrumental else ""),
        "about": f"the sum of {about}" if instrumental and files > 1 else about,
    }


def licence_short(licence: dict) -> str:
    return licence.get("short") or ccmixter.short_licence(licence["name"])


def credit_lines(sources: dict, item: str) -> list[str]:
    uploads = [upload for upload in sources["uploads"] if upload["item"] == item]
    records = [record for record in sources["records"] if record["item"] == item]
    lines = [
        f"{licence_short(upload['licence'])}: {upload['licence']['line']}"
        for upload in uploads
    ]
    return lines + [
        f"{licence_short(record['licence'])}: {record['credit']}" for record in records
    ]


def page_of(sources: dict, item: str) -> str:
    uploads = [
        upload["page"] for upload in sources["uploads"] if upload["item"] == item
    ]
    return (
        uploads
        + [record["record"] for record in sources["records"] if record["item"] == item]
    )[0]


def page_questions(item: str, asked: list[dict] | None, own: list[dict]) -> list[dict]:
    if asked:
        return [
            {**question, "id": f"{item}.{question['id']}"}
            for question in [*own, *asked]
        ]
    first, reference, purpose, notes = ccmixter.page_questions(item)
    singers = {
        "id": f"{item}.q2",
        "text": "Do you hear more than one singer?",
        "parts": [
            {"kind": "radio", "options": "yn"},
            {
                "kind": "text",
                "label": "on which tracks",
                "placeholder": "the lead and the choir",
                "optional": True,
            },
        ],
    }
    return [
        first,
        singers,
        {**reference, "id": f"{item}.q3"},
        {**purpose, "id": f"{item}.q4"},
        notes,
    ]


def page_item(
    song: Song, clip: dict, measured: dict, sources: dict, asked: list[dict] | None
) -> dict:
    own = [track for track in song.tracks if track["kind"] != "instrumental"]
    limit = (
        " (lowered to keep every track and the sum at or below -3 dBTP)"
        if clip["gain"]["limited_by_true_peak"]
        else ""
    )
    reached = measured["reached"]
    words = albumdb.NUMBER_WORDS
    return {
        "id": song.item,
        "type": "set",
        "dir": song.item,
        "role": f"song: {words[len(own)]} vocal track{('s' if len(own) > 1 else '')} and the instrumental",  # noqa: E501
        "artist": song.data["artist"],
        "title": f"“{song.title}”",
        "url": page_of(sources, song.item),
        "license": "; ".join(credit_lines(sources, song.item)),
        "window": f"the whole song, {albumdb.minutes(clip['samples'] / RATE)}",
        "gains": f"each file at the gain its part names, then every track {albumdb.page_signed(clip['gain']['db'], 2)} dB (one number for all {words[len(song.tracks)]}){limit}; all tracks together reach {albumdb.page_signed(reached['I'], 1)} LUFS, true peak {albumdb.page_signed(reached['TP'], 1)} dBTP",  # noqa: E501
        "notes": song.data["notes"],
        "parts": [
            part_of(track, measured["tracks"][track["name"]]) for track in song.tracks
        ],
        "questions": page_questions(
            song.item, asked, song.data.get("passage_questions", [])
        ),
    }


def write_meta(args: argparse.Namespace) -> None:
    recipe, measured, sources = (
        ccmixter.read_json(path) for path in (args.recipe, args.measured, args.sources)
    )
    songs = {song.item: song for song in songs_of(args.songs)}
    spec = ccmixter.read_json(args.songs)
    meta = {
        **spec["page"],
        "items": [
            page_item(
                songs[clip["id"]],
                clip,
                measured["clips"][clip["id"]],
                sources,
                spec.get("questions"),
            )
            for clip in recipe["clips"]
        ],
    }
    text = albumdb.render_meta(meta)
    if json.loads(text) != meta:
        raise SystemExit("rendering changed the data")
    albumdb.write_text(args.out, text)


def file_rows(songs: list[Song], reports: dict) -> list[str]:
    rows = [
        "| Item | Played files | Format | Length, s | Mixes measured against, s |",
        "| --- | ---: | --- | --- | --- |",
    ]
    for song in songs:
        files = reports[song.item]["files"]
        played = [files[path] for path in spec_paths(song)]
        counts: dict[str, int] = {}
        for facts in played:
            counts[ccmixter.format_of(facts)] = (
                counts.get(ccmixter.format_of(facts), 0) + 1
            )
        mixes = ", ".join(
            f"{mix['name']} {files[mix['path']]['seconds']:.3f}" for mix in song.mixes
        )
        rows.append(
            f"| {song.item} | {len(played)} | {'; '.join((f'{count} {name}' for name, count in counts.items()))} | {ccmixter.seconds_range([facts['seconds'] for facts in played])} | {mixes} |"  # noqa: E501
        )
    return rows


CRITERIA = {
    "plain": "the peak",
    "differences": "the peak of first differences",
    "windows": "the windows",
    "session": "the session's length",
    "segments": "the sum of segments",
    None: "none",
}


def peak_text(found: dict) -> str:
    if found["prominence"] is None:
        return "none"
    return f"{found['prominence']:.2f} at {albumdb.readme_signed(1000 * found['lag_samples'] / RATE, 1)}"  # noqa: E501


def moment(value: float) -> str:
    return f"{int(value // 60)}:{value % 60:05.2f}"


def placed_rows(songs: list[Song], reports: dict) -> list[str]:
    rows = [
        (
            "| Item | Track | Against | From | The file's sample "
            "there | Peak, at ms | Of first differences, at ms | "
            "Windows | Sum of segments, at ms | Passes by |"
        ),
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for song in songs:
        kinds = {track["name"]: track["kind"] for track in song.tracks}
        for mix, found in zip(
            song.mixes, reports[song.item]["placements"], strict=False
        ):
            for row in found:
                if (
                    kinds[row["track"]] == "instrumental"
                    or song.group(row["group"]).fitted_to != mix["name"]
                ):
                    continue
                piece = row["piece"] or {"offset_samples": row["offset_samples"]}
                start = piece.get("from_sample", 0)
                rows.append(
                    f"| {song.item} | {row['track']} | {mix['name']} | {moment(start / RATE)} | {start + piece['offset_samples']:,} | {peak_text(row['plain'])} | {peak_text(row['differences'])} | {row['agreeing']} of {row['windows']} | {peak_text(row['segments'])} | {CRITERIA[passes(row, found)]} |"  # noqa: E501
                )
    return rows


def instrument_rows(songs: list[Song], reports: dict) -> list[str]:
    shown = {
        "a peak": ("plain", "differences"),
        "the windows": ("windows",),
        "the session's length": ("session",),
        "the sum of segments": ("segments",),
    }
    rows = [
        f"| Item | Files and pieces | {' | '.join(f'By {name}' for name in shown)} | By none |",  # noqa: E501
        "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for song in songs:
        kinds = {track["name"]: track["kind"] for track in song.tracks}
        by = [
            (row, passes(row, group))
            for group in reports[song.item]["placements"]
            for row in group
            if kinds[row["track"]] == "instrumental"
        ]
        counts = [
            str(sum((name in names for _, name in by))) for names in shown.values()
        ]
        neither = sorted(
            {ccmixter.source_name(row["path"]) for row, name in by if name is None}
        )
        rows.append(
            f"| {song.item} | {len(by)} | {' | '.join(counts)} | {', '.join(f'`{name}`' for name in neither) or 'none'} |"  # noqa: E501
        )
    return rows


METHOD_NAMES = {
    "waveform": "waveform",
    "envelope": "band power",
    WHOLE_SONG: "band power, whole song",
}


def balance_rows(songs: list[Song], reports: dict) -> list[str]:
    rows = [
        (
            "| Item | Track | Files | By the waveform, dB | Spread, "
            "dB | By band power, dB | Spread, dB | Whole song, dB | "
            "Taken from | Gain, dB |"
        ),
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |",
    ]
    for song in songs:
        check_gains({"songs": reports}, song)
        fits = {fit["mix"]: fit["stems"] for fit in reports[song.item]["balance"]}
        for group in song.groups:
            if group.fitted_to is None:
                continue
            stem = fits[group.fitted_to][group.name]
            waveform, envelope = (stem["waveform"], stem["envelope"])
            added = [value for value in (stem["level_db"], group.corrected_db) if value]
            level = "".join(f" and {ccmixter.decibels(value)}" for value in added)
            rows.append(
                f"| {song.item} | {group.track['name']} | {group.name} | {ccmixter.decibels(waveform['median_db'])} | {ccmixter.spread_text(waveform['spread_db'])} | {ccmixter.decibels(envelope['median_db'])} | {ccmixter.spread_text(envelope['spread_db'])} | {ccmixter.decibels(envelope['gain_db'])} | {METHOD_NAMES[stem['method']]}{level} | {ccmixter.decibels(group.gain_db)} |"  # noqa: E501
            )
    return rows


def residual_rows(songs: list[Song], reports: dict) -> list[str]:
    rows = [
        (
            "| Item | Mix | Waveform fit, dB | Band power fit, dB | "
            "Band power at the page's gains, dB | Sum against the "
            "mix, r | Difference, dB |"
        ),
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for song in songs:
        for fit in reports[song.item]["balance"]:
            sums = reports[song.item]["against_mixes"][fit["mix"]]
            rows.append(
                f"| {song.item} | {fit['mix']} | {ccmixter.decibels(fit['waveform_residual_db'])} | {ccmixter.decibels(fit['envelope_residual_db'])} | {ccmixter.decibels(fit['page_envelope_residual_db'])} | {sums['r']:.3f} | {ccmixter.decibels(sums['difference_db'])} |"  # noqa: E501
            )
    return rows


def excess_text(found: dict) -> str:
    if not found["windows"]:
        return "none"
    low, high = (ccmixter.decibels(value) for value in found["quartiles_db"])
    return (
        f"{ccmixter.decibels(found['median_db'])} ({low} to {high}), {found['windows']}"
    )


def excess_rows(songs: list[Song], reports: dict) -> list[str]:
    rows = [
        (
            "| Item | Voice | By coherence, dB | By power, dB | "
            "Corrected by, dB | By coherence after, dB | By power "
            "after, dB |"
        ),
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for song in songs:
        check_corrections({"songs": reports}, song)
        for name, found in reports[song.item]["voices"].items():
            corrected = song.group(name).corrected_db
            after = (
                [excess_text(found["page"][way]) for way in ("coherence", "power")]
                if "page" in found
                else ["", ""]
            )
            rows.append(
                f"| {song.item} | {name} | {excess_text(found['fitted']['coherence'])} | {excess_text(found['fitted']['power'])} | {(ccmixter.decibels(corrected) if corrected else '')} | {after[0]} | {after[1]} |"  # noqa: E501
            )
    return rows


def pair_rows(songs: list[Song], reports: dict) -> list[str]:
    rows = [
        "| Item | Tracks | Correlation peak | Lag, ms |",
        "| --- | --- | ---: | ---: |",
    ]
    for song in songs:
        found = [
            (abs(pair["normalised_peak"] or 0), first, second, pair)
            for first, others in reports[song.item]["pairs"].items()
            for second, pair in others.items()
        ]
        for _size, first, second, pair in sorted(found, key=lambda row: -row[0])[:2]:
            rows.append(
                f"| {song.item} | {first} and {second} | {pair['normalised_peak']:+.3f} | {1000 * pair['lag_samples'] / RATE:+.1f} |"  # noqa: E501
            )
    return rows


def track_rows(songs: list[Song], recipe: dict, clips: dict) -> list[str]:
    rows = [
        "| Item | Track | Channels | Loudness, LUFS | Active | True peak, dBTP |",
        "| --- | --- | --- | ---: | ---: | ---: |",
    ]
    by_item = {clip["id"]: clip for clip in recipe["clips"]}
    for song in songs:
        clip, measured = (by_item[song.item], clips[song.item])
        for track in clip["tracks"]:
            values = measured["tracks"][track["name"]]
            rows.append(
                f"| {song.item} | {track['name']} | {track['channels']} | {values['I']:.1f} | {round(100 * values['active_share'])}% | {values['TP']:.1f} |"  # noqa: E501
            )
        limited = clip["gain"]["limited_by"]
        note = (
            f", limited by the true peak of {('the sum' if limited == 'sum' else limited)}"  # noqa: E501
            if limited
            else ""
        )
        rows.append(
            f"| {song.item} | all tracks, gain {albumdb.readme_signed(clip['gain']['db'], 2)} dB{note} | | {measured['reached']['I']:.1f} | | {measured['reached']['TP']:.1f} |"  # noqa: E501
        )
    return rows


def write_tables(args: argparse.Namespace) -> None:
    songs, measured = (
        songs_of(args.songs, args.only),
        ccmixter.read_json(args.measured),
    )
    reports, recipe = (measured["songs"], ccmixter.read_json(args.recipe))
    tables = {
        "the files": file_rows(songs, reports),
        "the places of the voices": placed_rows(songs, reports),
        "the places of the instruments": instrument_rows(songs, reports),
        "the balance": balance_rows(songs, reports),
        "the residuals": residual_rows(songs, reports),
        "the voices against the rest": excess_rows(songs, reports),
        "the pairs": pair_rows(songs, reports),
        "the tracks": track_rows(songs, recipe, measured["clips"]),
    }
    albumdb.write_text(
        args.out, "\n\n".join("\n".join(rows) for rows in tables.values()) + "\n"
    )
    if args.readme is None:
        return
    readme = args.readme.read_text(encoding="utf-8")
    missing = [name for name, rows in tables.items() if "\n".join(rows) not in readme]
    for name in tables:
        emit(f"{('MISSING' if name in missing else 'found'):7}  {name}")
    if missing:
        raise SystemExit(
            f"{len(missing)} of {len(tables)} tables are not in {args.readme} as written"  # noqa: E501
        )


def command(
    commands, name: str, run, summary: str, description: str, *options: str
) -> None:
    parser = commands.add_parser(name, help=summary, description=description)
    described = {
        "songs": dict(
            type=Path,
            required=True,
            help="the round's songs.json: songs, tracks, files, places and gains",
        ),
        "base": dict(
            type=Path, required=True, help="the file to take everything else from"
        ),
        "sources": dict(type=Path, required=True, help="the round's sources.json"),
        "recipe": dict(
            type=Path,
            required=True,
            help="the round's recipe.json, or another round's for its settings",
        ),
        "measured": dict(
            type=Path, required=True, help="the JSON of the measure subcommand"
        ),
        "round": dict(
            type=Path,
            required=True,
            help="the round's data folder, with the zips unpacked",
        ),
        "clips": dict(
            type=Path,
            required=name == "recipe",
            help="the folder that holds the clips at the recipe's paths",
        ),
        "ffmpeg": dict(
            required=True,
            help="ffmpeg executable; ffprobe is taken from the same folder",
        ),
        "out": dict(type=Path, required=True, help="the file to write"),
        "only": dict(nargs="+", metavar="ITEM", help="only these songs, such as a01"),
        "keep": dict(
            action="store_true",
            help="keep the other songs' measurements that --out already holds",
        ),
        "jobs": dict(type=int, default=3, help="songs measured at once"),
        "readme": dict(
            type=Path, help="the round's README.md to check the tables against"
        ),
    }
    for option in options:
        parser.add_argument(f"--{option}", **described[option])
    parser.set_defaults(run=run)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Write the records of a round whose songs are put "
            "together from several uploads, each file placed and "
            "levelled by measurement against a mix that holds it, "
            "as round 4 is. What becomes which track, the places, "
            "the gains and the notes are data, in the round's "
            "songs.json. Run the subcommands in this order; each "
            "has --help. Everything runs headless and nothing is "
            "played."
        )
    )
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")
    command(
        commands,
        "sources",
        write_sources,
        "write sources.json from the fetched files",
        (
            "Check every fetched file against the size and hashes "
            "the base records, add its SHA-256, the entries of "
            "every zip with theirs, and the tracks that use each "
            "file. A file that its site serves longer than it "
            "publishes by one ID3v1 tag has a field served, and is "
            "checked by it."
        ),
        "songs",
        "base",
        "round",
        "out",
    )
    command(
        commands,
        "measure",
        write_measured,
        "measure the files, their places, the balance and the clips",
        (
            "Measure the format, length and level of every file; "
            "the gain of every group of files in the mix it is "
            "fitted to, by least squares on the waveforms and by "
            "non-negative least squares on the power of 1/3-octave "
            "bands, over the song and in 5 s windows; the place of "
            "every file and of every piece of one against that mix: "
            "the lag left after placing it, the prominence of its "
            "correlation peak, plain and of first differences, over "
            "everything farther than 50 ms within 30 s, how many 10 "
            "s windows find the same place within 1 ms, and the "
            "peak of the correlations of 2 s segments summed over "
            "the song; the sum against the mix; how much louder or "
            "quieter each voice stands against the rest of the page "
            "than against the rest of the mix, by coherence and by "
            "power; every pair of tracks within 100 ms; and, with "
            "--clips, the loudness, true peak and active share of "
            "every built track."
        ),
        "songs",
        "recipe",
        "round",
        "clips",
        "ffmpeg",
        "only",
        "keep",
        "jobs",
        "out",
    )
    command(
        commands,
        "gains",
        write_gains,
        "write the fitted gains into songs.json",
        (
            "Write into songs.json the gain measured for every "
            "group of files, rounded to 0.1 dB, and the correction "
            "the group has in corrected_db, which is written by "
            "hand from the measured voices."
        ),
        "songs",
        "measured",
    )
    command(
        commands,
        "recipe",
        write_recipe,
        "write recipe.json and build its clips",
        (
            "Write recipe.json with one song clip per song and "
            "build it with rebuild.py's own code. The settings, the "
            "steps and the clips of songs left out by --only come "
            "from the base. Clips are never overwritten."
        ),
        "songs",
        "base",
        "round",
        "clips",
        "ffmpeg",
        "only",
        "out",
    )
    command(
        commands,
        "meta",
        write_meta,
        "write listen-meta.json for the listening page",
        (
            "Write the items of the listening page: tracks, files, "
            "gains, credits, notes and questions."
        ),
        "songs",
        "recipe",
        "sources",
        "measured",
        "out",
    )
    command(
        commands,
        "tables",
        write_tables,
        "write the measurement tables of the README",
        (
            "Write the README's tables and check that the gains of "
            "songs.json are the measured ones. With --readme, check "
            "that each table is in the README as written."
        ),
        "songs",
        "recipe",
        "measured",
        "only",
        "out",
        "readme",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
