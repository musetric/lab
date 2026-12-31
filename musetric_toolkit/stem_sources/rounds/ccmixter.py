# ruff: noqa: PLR2004
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import subprocess
import tempfile
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np

from musetric_toolkit.stem_sources.locations import catalog
from musetric_toolkit.stem_sources.output import emit
from musetric_toolkit.stem_sources.rounds import albumdb

SETTINGS = catalog(
    "rounds",
    "ccmixter",
    "the songs of the ccMixter round with their parts, notes and balance references",
)
rebuild = albumdb.rebuild
RATE = 44100
LAG_LIMIT_SECONDS = 30
QUIET_DBFS = -60
DIFFERING_DB = -6
CHUNK = 1 << 20
AUDIO_SUFFIXES = (".wav", ".flac", ".mp3", ".aif", ".aiff")
PAIR_LAG_LIMIT = RATE // 10
PROMINENCE_GUARD = RATE // 20
BALANCE_WINDOW = 5 * RATE
BALANCE_ACTIVE_DBFS = -45
BALANCE_MARGIN_DB = 3
BAND_FRAME = RATE // 10
BAND_HOP = RATE // 20
BAND_CENTRES = 50 * 2 ** (np.arange(26) / 3)


@dataclass(frozen=True)
class Ref:
    file: str
    entry: str | None = None

    @property
    def name(self) -> str:
        return Path(self.entry or self.file).name


@dataclass(frozen=True)
class Part:
    name: str
    label: str
    role: str
    sources: tuple[Ref, ...]


@dataclass(frozen=True)
class Song:
    item: str
    title: str
    parts: tuple[Part, ...]
    mixes: tuple[tuple[str, Ref], ...]
    kept: tuple[tuple[str, Ref], ...]
    offsets: tuple[tuple[Ref, int, str], ...] = ()
    checks: tuple[tuple[str, Ref, Ref], ...] = ()
    gains: tuple[tuple[Ref, float], ...] = ()
    gain_of: tuple[tuple[Ref, Ref], ...] = ()

    def offset(self, ref: Ref) -> int:
        return {source: value for source, value, _ in self.offsets}.get(ref, 0)

    def gain_db(self, ref: Ref) -> float | None:
        return dict(self.gains).get(dict(self.gain_of).get(ref, ref))

    def gain(self, ref: Ref) -> float:
        value = self.gain_db(ref)
        return 1.0 if value is None else 10 ** (value / 20)

    def played(self) -> list[Ref]:
        return [ref for part in self.parts for ref in part.sources]

    def every_ref(self) -> list[Ref]:
        return (
            self.played()
            + [ref for _, ref in self.mixes]
            + [ref for _, ref in self.kept]
        )


def part(name: str, label: str, role: str, *sources: Ref) -> Part:
    return Part(name, label, role, sources)


def entries(file: str, *names: str) -> list[Ref]:
    return [Ref(file, name) for name in names]


def configured_song(row: dict) -> Song:
    return Song(
        row["item"],
        row["title"],
        tuple(
            Part(
                p["name"],
                p["label"],
                p["role"],
                tuple(Ref(**ref) for ref in p["sources"]),
            )
            for p in row["parts"]
        ),
        tuple((label, Ref(**ref)) for label, ref in row["mixes"]),
        tuple((label, Ref(**ref)) for label, ref in row["kept"]),
        tuple((Ref(**ref), value, why) for ref, value, why in row.get("offsets", [])),
        tuple((label, Ref(**a), Ref(**b)) for label, a, b in row.get("checks", [])),
        tuple((Ref(**ref), value) for ref, value in row.get("gains", [])),
        tuple((Ref(**ref), Ref(**basis)) for ref, basis in row.get("gain_of", [])),
    )


@cache
def songs() -> tuple[Song, ...]:
    return tuple(configured_song(row) for row in SETTINGS["songs"])


@cache
def file_notes() -> dict[Ref, str]:
    return {Ref(**ref): note for ref, note in SETTINGS["file_notes"]}


@cache
def entry_notes() -> dict[Ref, str]:
    return {Ref(**ref): note for ref, note in SETTINGS["entry_notes"]}


@cache
def balance() -> dict[str, tuple[str, tuple[Ref, ...]]]:
    return {
        item: (mix, tuple(Ref(**ref) for ref in refs))
        for item, (mix, refs) in SETTINGS["balance"].items()
    }


def song_of(item: str) -> Song:
    found = [song for song in songs() if song.item == item]
    if len(found) != 1:
        raise SystemExit(f"no song {item}")
    return found[0]


def read_json(path: Path) -> dict | list:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data: dict | list) -> None:
    albumdb.write_text(path, json.dumps(data, indent=2, ensure_ascii=False) + "\n")


def file_hashes(path: Path) -> tuple[int, str, str]:
    sha1, sha256, size = hashlib.sha1(usedforsecurity=False), hashlib.sha256(), 0
    with path.open("rb") as stream:
        while chunk := stream.read(CHUNK):
            sha1.update(chunk)
            sha256.update(chunk)
            size += len(chunk)
    return size, base64.b32encode(sha1.digest()).decode(), sha256.hexdigest()


def uses() -> dict[Ref, list[str]]:
    found: dict[Ref, list[str]] = {}
    for song in songs():
        for track in song.parts:
            for ref in track.sources:
                found.setdefault(ref, []).append(f"{song.item}/{track.name}")
    return found


def is_audio(name: str) -> bool:
    base = name.rsplit("/", 1)[-1]
    return base.lower().endswith(AUDIO_SUFFIXES) and not base.startswith("._")


def zip_entries(
    path: Path, folder: str, file_name: str, used: dict[Ref, list[str]]
) -> list[dict]:
    found = []
    with zipfile.ZipFile(path) as opened:
        for info in opened.infolist():
            if info.is_dir():
                continue
            digest, size = hashlib.sha256(), 0
            with opened.open(info) as source:
                while chunk := source.read(CHUNK):
                    digest.update(chunk)
                    size += len(chunk)
            if size != info.file_size:
                raise SystemExit(
                    f"{info.filename}: read {size} bytes, the zip says {info.file_size}"
                )
            ref = Ref(file_name, info.filename)
            entry = {
                "name": info.filename,
                "size": size,
                "sha256": digest.hexdigest(),
                "path": (
                    f"{folder}/{Path(file_name).stem}/{info.filename}"
                    if is_audio(info.filename)
                    else None
                ),
                "used_by": used.get(ref, []),
            }
            if ref in entry_notes():
                entry["note"] = entry_notes()[ref]
            found.append(entry)
    return found


def file_record(file: dict, round_dir: Path, used: dict[Ref, list[str]]) -> dict:
    size, sha1, sha256 = file_hashes(round_dir / file["path"])
    if size != file["size"] or sha1 != file["sha1_base32"]:
        raise SystemExit(
            f"{file['path']}: size {size} and SHA-1 {sha1}; ccMixter publishes"
            f" {file['size']} and {file['sha1_base32']}"
        )
    if file.get("sha256") not in (None, sha256):
        raise SystemExit(
            f"{file['path']}: SHA-256 {sha256}, the base has {file['sha256']}"
        )
    record = {key: file[key] for key in ("file_name", "label", "size", "sha1_base32")}
    record["sha256"] = sha256
    record["path"] = file["path"]
    ref = Ref(file["file_name"])
    if file["file_name"].lower().endswith(".zip"):
        record["entries"] = zip_entries(
            round_dir / file["path"],
            str(Path(file["path"]).parent.as_posix()),
            file["file_name"],
            used,
        )
    else:
        record["used_by"] = used.get(ref, [])
    if ref in file_notes():
        record["note"] = file_notes()[ref]
    emit(f"{file['path']}: {size} bytes, sha256 {sha256}", flush=True)
    return record


def write_sources(args: argparse.Namespace) -> None:
    base = read_json(args.base)
    used = uses()
    for upload in base["uploads"]:
        upload["files"] = [
            file_record(file, args.round, used) for file in upload["files"]
        ]
    listed = {
        Ref(file["file_name"], entry["name"] if entry else None)
        for upload in base["uploads"]
        for file in upload["files"]
        for entry in [None, *file.get("entries", [])]
    }
    missing = [ref for song in songs() for ref in song.every_ref() if ref not in listed]
    if missing:
        raise SystemExit(f"the songs use files the base does not list: {missing}")
    out = {
        "round": base["round"],
        "data_folder": base["data_folder"],
        "fetched_on": args.fetched_on or base["fetched_on"],
        "download_page": base["download_page"],
        "published_data": base["published_data"],
        "fields": SETTINGS["fields"],
        "uploads": base["uploads"],
    }
    write_json(args.out, out)


def path_index(sources: dict) -> dict[Ref, str]:
    index = {}
    for upload in sources["uploads"]:
        for file in upload["files"]:
            index[Ref(file["file_name"])] = file["path"]
            for entry in file.get("entries", []):
                if entry["path"] is not None:
                    index[Ref(file["file_name"], entry["name"])] = entry["path"]
    return index


def recipe_tools(ffmpeg: str, data: dict) -> tuple[rebuild.Tools, rebuild.Recipe]:
    return albumdb.ffmpeg_tools(ffmpeg, data["ffmpeg"]), rebuild.Recipe(data)


def decoded(
    tools: rebuild.Tools, recipe: rebuild.Recipe, path: Path
) -> tuple[np.ndarray, str]:
    samples = rebuild.decode(tools, recipe, path)
    return samples, albumdb.channel_mode(samples)


def song_clip(  # noqa: PLR0913
    tools: rebuild.Tools,
    recipe: rebuild.Recipe,
    song: Song,
    paths: dict[Ref, str],
    round_dir: Path,
    clips_dir: Path,
    stage: Path,
) -> dict:
    loaded = {
        ref: decoded(tools, recipe, round_dir / paths[ref]) for ref in song.played()
    }
    length = max(
        len(samples) - song.offset(ref) for ref, (samples, _) in loaded.items()
    )
    tracks, sums = [], {}
    for track in song.parts:
        total, sources = None, []
        for ref in track.sources:
            samples, mode = loaded.pop(ref)
            source = {"path": paths[ref], "channels": mode}
            if len(samples) != length:
                source["samples"] = len(samples)
            if song.offset(ref):
                source["offset_samples"] = song.offset(ref)
            placed = rebuild.cut(albumdb.stereo(samples), song.offset(ref), length)
            if song.gain_db(ref) is not None:
                source["gain"] = song.gain(ref)
                placed = placed * source["gain"]
            sources.append(source)
            total = placed if total is None else total + placed
        tracks.append(
            {
                "name": track.name,
                "role": track.role,
                "sources": sources,
                "channels": albumdb.channel_mode(total),
            }
        )
        sums[track.name] = total
    levels = rebuild.song_levels(tools, recipe, song.item, sums, stage)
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
        "samples": length,
        "tracks": tracks,
        "gain": levels.gain,
    }
    for track, outcome in zip(
        tracks,
        rebuild.build_song(tools, recipe, clip, round_dir, clips_dir, stage),
        strict=True,
    ):
        track["pcm_md5"] = outcome.actual
    return clip


def write_recipe(args: argparse.Namespace) -> None:
    base = read_json(args.base)
    tools, recipe = recipe_tools(args.ffmpeg, base)
    paths = path_index(read_json(args.sources))
    present = [
        f"clips/{song.item}"
        for song in songs()
        if (args.clips / "clips" / song.item).exists()
    ]
    if present:
        raise SystemExit(
            f"{args.clips} already holds {present}; nothing is overwritten"
        )
    args.clips.mkdir(parents=True, exist_ok=True)
    clips = []
    with tempfile.TemporaryDirectory(dir=args.clips, prefix=".stage-") as stage_name:
        for song in songs():
            clip = song_clip(
                tools, recipe, song, paths, args.round, args.clips, Path(stage_name)
            )
            emit(
                f"{clip['id']}  {clip['samples']} samples  gain"
                f" {clip['gain']['db']:+.2f} dB  limited by"
                f" {clip['gain']['limited_by']} "
                f" {[track['channels'] for track in clip['tracks']]}",
                flush=True,
            )
            clips.append(clip)
    base["clips"] = clips
    write_json(args.out, base)


def probe(tools: rebuild.Tools, path: Path) -> dict:
    out = subprocess.run(  # noqa: S603
        [
            tools.ffprobe,
            "-v",
            "error",
            "-select_streams",
            "a:0",
            "-show_entries",
            (
                "stream=codec_name,sample_rate,channels,bits_per_sample,bits_per_raw_sample,bit_rate,duration"
                ":format=bit_rate,duration"
            ),
            "-of",
            "json",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    data = json.loads(out)
    stream, container = data["streams"][0], data["format"]
    bit_rate = stream.get("bit_rate") or container.get("bit_rate")
    bits = (
        int(stream.get("bits_per_raw_sample") or 0)
        or int(stream.get("bits_per_sample") or 0)
        or None
    )
    if stream["codec_name"] == "mp3":
        bits = None
    return {
        "codec": stream["codec_name"],
        "rate": int(stream["sample_rate"]),
        "channels": int(stream["channels"]),
        "bits": bits,
        "bit_rate": int(bit_rate) if bit_rate else None,
        "duration": float(stream.get("duration") or container["duration"]),
    }


def mono(samples: np.ndarray) -> np.ndarray:
    return samples.mean(axis=1)


def correlation(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    size = 1 << int(np.ceil(np.log2(len(a) + len(b))))
    return np.fft.irfft(np.fft.rfft(a, size) * np.conj(np.fft.rfft(b, size)), size)


class Spectra:
    def __init__(self, longest: int) -> None:
        self.size = 1 << int(np.ceil(np.log2(2 * longest)))
        self.cache: dict[str, np.ndarray] = {}

    def of(self, key: str, samples: np.ndarray) -> np.ndarray:
        if key not in self.cache:
            self.cache[key] = np.fft.rfft(mono(samples), self.size)
        return self.cache[key]

    def lag(
        self,
        reference_key: str,
        reference: np.ndarray,
        other_key: str,
        other: np.ndarray,
        limit: int,
    ) -> dict:
        cross = self.of(reference_key, reference) * np.conj(self.of(other_key, other))
        found = lag_found(np.fft.irfft(cross, self.size), reference, other, limit)
        weight = 2 - 2 * np.cos(2 * np.pi * np.arange(len(cross)) / self.size)
        differences = np.fft.irfft(cross * weight, self.size)
        found["differences"] = peak_of(differences, limit)
        return found


def peak_of(values: np.ndarray, limit: int) -> dict:
    lags = np.concatenate([np.arange(0, limit + 1), np.arange(-limit, 0)])
    window = np.concatenate([values[: limit + 1], values[-limit:]])
    best = int(np.argmax(np.abs(window)))
    lag = int(lags[best])
    far = np.abs(window[np.abs(lags - lag) > PROMINENCE_GUARD])
    return {
        "lag_samples": lag,
        "sign": int(np.sign(window[best])),
        "prominence": (
            float(abs(window[best]) / far.max()) if far.size and far.max() > 0 else None
        ),
    }


def compare_at(mix: np.ndarray, summed: np.ndarray) -> dict:
    m, s = albumdb.aligned(mix, summed, 0)
    difference = m - s
    gain = float(np.sum(m * s) / np.sum(s * s))
    result = {
        "lag_samples": 0,
        "r": albumdb.pearson(m, s),
        "difference_db": (
            albumdb.db(albumdb.rms(difference)) - albumdb.db(albumdb.rms(m))
        ),
        "fit_gain_db": albumdb.db(gain),
        "fit_residual_db": (
            albumdb.db(albumdb.rms(m - gain * s)) - albumdb.db(albumdb.rms(m))
        ),
        "mix_peak_dbfs": albumdb.db(float(np.max(np.abs(m)))),
        "sum_peak_dbfs": albumdb.db(float(np.max(np.abs(s)))),
    }
    for name, (start, length, level) in albumdb.passages(m).items():
        piece_m, piece_d = m[start : start + length], difference[start : start + length]
        result[name] = {
            "start_seconds": start / RATE,
            "mix_dbfs_rms": level,
            "difference_db": (
                albumdb.db(albumdb.rms(piece_d)) - albumdb.db(albumdb.rms(piece_m))
            ),
        }
    return result


def clearer_lag(found: dict) -> int:
    differences = found["differences"]
    if (differences["prominence"] or 0) > (found["prominence"] or 0):
        return differences["lag_samples"]
    return found["lag_samples"]


def lag_search(reference: np.ndarray, other: np.ndarray, limit: int) -> dict:
    return lag_found(correlation(mono(reference), mono(other)), reference, other, limit)


def lag_found(
    values: np.ndarray, reference: np.ndarray, other: np.ndarray, limit: int
) -> dict:
    a, b = mono(reference), mono(other)
    lags = np.concatenate([np.arange(0, limit + 1), np.arange(-limit, 0)])
    window = np.abs(np.concatenate([values[: limit + 1], values[-limit:]]))
    best = int(np.argmax(window))
    lag = int(lags[best])
    far = window[np.abs(lags - lag) > PROMINENCE_GUARD]
    x, y = albumdb.aligned(albumdb.stereo(reference), albumdb.stereo(other), lag)
    energy = np.sqrt(np.sum(a * a) * np.sum(b * b))
    return {
        "lag_samples": lag,
        "r": albumdb.pearson(x, y) if len(x) > 1 else None,
        "normalised_peak": (
            float(values[lags[best] % len(values)] / energy) if energy else None
        ),
        "prominence": (
            float(window[best] / far.max()) if far.size and far.max() > 0 else None
        ),
    }


def file_facts(
    tools: rebuild.Tools, path: Path, samples: np.ndarray, mode: str
) -> dict:
    facts = probe(tools, path)
    facts.update(
        {
            "samples_44100": len(samples),
            "seconds": len(samples) / RATE,
            "mode": mode,
            "peak_dbfs": (
                albumdb.db(float(np.max(np.abs(samples)))) if samples.size else None
            ),
            "rms_dbfs": albumdb.db(albumdb.rms(samples)),
            "active_share": albumdb.active_share(samples),
        }
    )
    return facts


def placed_track(
    song: Song, track: Part, loaded: dict[Ref, np.ndarray], length: int, gained: bool
) -> np.ndarray:
    total = None
    for ref in track.sources:
        window = rebuild.cut(albumdb.stereo(loaded[ref]), song.offset(ref), length)
        if gained and song.gain_db(ref) is not None:
            window = window * song.gain(ref)
        total = window if total is None else total + window
    return total


def track_sums(tracks: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    sums = {
        "all tracks": np.sum(list(tracks.values()), axis=0),
        "the instrumental": tracks["instrumental"],
    }
    sums.update(
        {
            holds: np.sum([tracks[name] for name in names], axis=0)
            for holds, names in SETTINGS["tracks_held"].items()
            if all(name in tracks for name in names)
        }
    )
    return sums


def pair_check(
    spectra: Spectra, a_key: str, a: np.ndarray, b_key: str, b: np.ndarray
) -> dict:
    found = spectra.lag(a_key, a, b_key, b, PAIR_LAG_LIMIT)
    return {
        "lag_samples": found["lag_samples"],
        "normalised_peak": found["normalised_peak"],
    }


def fit(reference: np.ndarray, parts: dict[str, np.ndarray]) -> dict:
    names = list(parts)
    matrix = np.stack([parts[name].reshape(-1) for name in names], axis=1)
    target = reference.reshape(-1)
    coefficients, *_ = np.linalg.lstsq(matrix, target, rcond=None)
    residual = target - matrix @ coefficients
    return {
        "gains": {
            name: float(value) for name, value in zip(names, coefficients, strict=True)
        },
        "residual_db": (
            albumdb.db(albumdb.rms(residual)) - albumdb.db(albumdb.rms(target))
        ),
    }


def song_report(
    tools: rebuild.Tools,
    recipe: rebuild.Recipe,
    song: Song,
    paths: dict[Ref, str],
    round_dir: Path,
) -> dict:
    loaded, files = {}, {}
    for ref in song.every_ref():
        path = round_dir / paths[ref]
        samples, mode = decoded(tools, recipe, path)
        loaded[ref] = samples
        files[paths[ref]] = file_facts(tools, path, samples, mode)
    length = max(len(loaded[ref]) - song.offset(ref) for ref in song.played())
    report = {
        "item": song.item,
        "samples": length,
        "files": files,
        "against_mixes": {},
        "pairs": {},
    }
    limit = LAG_LIMIT_SECONDS * RATE
    spectra = Spectra(max([length] + [len(samples) for samples in loaded.values()]))
    files = {
        track.name: placed_track(song, track, loaded, length, False)
        for track in song.parts
    }
    sums = track_sums(files)
    tracks = files
    played = sums
    if song.gains:
        tracks = {
            track.name: placed_track(song, track, loaded, length, True)
            for track in song.parts
        }
        played = track_sums(tracks)
    for name, ref in song.mixes:
        mix = loaded[ref]
        lags = {
            paths[other]: spectra.lag(
                f"file:{paths[ref]}", mix, f"file:{paths[other]}", loaded[other], limit
            )
            for other in song.played() + [kept for _, kept in song.kept]
        }
        holds = SETTINGS["mix_holds"].get(name, "all tracks")
        whole = spectra.lag(
            f"file:{paths[ref]}", mix, f"sum:{holds}", sums[holds], limit
        )
        chosen = clearer_lag(whole)
        view = rebuild.cut(albumdb.stereo(mix), chosen, length)
        report["against_mixes"][name] = {
            "path": paths[ref],
            "holds": holds,
            "sources": lags,
            "sum": whole,
            "lag_samples": chosen,
            "compare": compare_at(view, played[holds]),
        }
    vocal = [track for track in song.parts if track.role != "instrumental"]
    instrumental = next(track for track in song.parts if track.role == "instrumental")
    for track in vocal:
        voice = tracks[track.name]
        report["pairs"][track.name] = {
            "instrumental": pair_check(
                spectra,
                f"track:{track.name}",
                voice,
                "track:instrumental",
                tracks["instrumental"],
            ),
            "stems": {
                paths[ref]: pair_check(
                    spectra,
                    f"track:{track.name}",
                    voice,
                    f"placed:{paths[ref]}",
                    rebuild.cut(albumdb.stereo(loaded[ref]), song.offset(ref), length),
                )
                for ref in instrumental.sources
            },
        }
    report["checks"] = {
        label: spectra.lag(
            f"file:{paths[a]}", loaded[a], f"file:{paths[b]}", loaded[b], RATE
        )
        for label, a, b in song.checks
    }
    if song.item == SETTINGS["harmony_test"]:
        demo_lag = report["against_mixes"]["the demo mix"]["sum"]["differences"][
            "lag_samples"
        ]
        report["fits"] = harmony_fits(song, loaded, paths, length, demo_lag)
    if song.item in balance():
        report["balance"] = balance_fit(
            song,
            loaded,
            paths,
            length,
            report["against_mixes"][balance()[song.item][0]],
        )
    return report


def power_db(value: float) -> float:
    return float(10 * np.log10(value)) if value > 0 else float("-inf")


def amplitude_db(gains: np.ndarray) -> float:
    return power_db(float(np.mean(np.square(gains))))


def band_power(samples: np.ndarray) -> np.ndarray:
    bins = np.fft.rfftfreq(BAND_FRAME, 1 / RATE)
    edges = np.searchsorted(
        bins, np.append(BAND_CENTRES * 2 ** (-1 / 6), BAND_CENTRES[-1] * 2 ** (1 / 6))
    )
    window = np.hanning(BAND_FRAME)
    count = (len(samples) - BAND_FRAME) // BAND_HOP + 1
    power = np.zeros((count, len(BAND_CENTRES)))
    for channel in samples.T:
        frames = np.lib.stride_tricks.sliding_window_view(channel, BAND_FRAME)[
            ::BAND_HOP
        ]
        for start in range(0, count, 1024):
            spectrum = (
                np.abs(np.fft.rfft(frames[start : start + 1024] * window, axis=1)) ** 2
            )
            power[start : start + 1024] += np.add.reduceat(
                spectrum[:, edges[0] : edges[-1]], edges[:-1] - edges[0], axis=1
            )
    return power


def window_estimate(gain_db: float, local: list[float]) -> dict:
    spread = None
    if len(local) >= 3:
        low, high = np.percentile(local, [25, 75])
        spread = float(high - low)
    return {
        "gain_db": gain_db,
        "windows": len(local),
        "median_db": float(np.median(local)) if local else None,
        "spread_db": spread,
    }


def nonnegative(gram: np.ndarray, target: np.ndarray) -> np.ndarray:
    found = np.zeros(len(target))
    free = np.zeros(len(target), dtype=bool)
    for _ in range(4 * len(target)):
        gradient = np.where(free, -np.inf, target - gram @ found)
        if gradient.max() <= 1e-12 * np.abs(target).max():
            break
        free[int(np.argmax(gradient))] = True
        while True:
            trial = np.zeros(len(target))
            trial[free] = np.linalg.lstsq(
                gram[np.ix_(free, free)], target[free], rcond=None
            )[0]
            if (trial[free] > 0).all():
                found = trial
                break
            blocked = free & (trial <= 0)
            ratios = np.where(
                blocked, found / np.where(blocked, found - trial, 1), np.inf
            )
            index = int(np.argmin(ratios))
            found = found + ratios[index] * (trial - found)
            found[index] = 0
            free &= found > 0
            found[~free] = 0
    return found


def waveform_balance(
    mix: np.ndarray, placed: dict[str, np.ndarray], active: dict[str, list[int]]
) -> dict:
    names = list(placed)
    gains = np.zeros((2, len(names)))
    for channel in range(2):
        columns = [placed[name][:, channel] for name in names]
        gram = np.array([[np.dot(a, b) for b in columns] for a in columns])
        gains[channel] = np.linalg.lstsq(
            gram, np.array([np.dot(a, mix[:, channel]) for a in columns]), rcond=None
        )[0]
    residual = mix.copy()
    for index, name in enumerate(names):
        residual -= placed[name] * gains[:, index]
    stems = {}
    for index, name in enumerate(names):
        local = []
        for start in active[name]:
            piece = placed[name][start : start + BALANCE_WINDOW]
            rest = residual[start : start + BALANCE_WINDOW] + piece * gains[:, index]
            energy = np.sum(piece * piece, axis=0)
            local.append(
                amplitude_db(
                    np.sum(piece * rest, axis=0) / np.where(energy > 0, energy, 1)
                )
            )
        stems[name] = {
            "left": float(gains[0, index]),
            "right": float(gains[1, index]),
            **window_estimate(amplitude_db(gains[:, index]), local),
        }
    return {
        "residual_db": power_db(float(np.sum(residual * residual) / np.sum(mix * mix))),
        "stems": stems,
    }


def envelope_balance(
    mix: np.ndarray,
    placed: dict[str, np.ndarray],
    active: dict[str, list[int]],
    page_db: dict[str, float],
    floor: float = 0.0,
) -> dict:
    target = band_power(mix)
    powers = {name: band_power(samples) for name, samples in placed.items()}
    levels = target.mean(axis=0)
    weights = 1 / np.maximum(levels, max(floor * levels.max(), np.finfo(float).tiny))

    def wanted_of(rows: np.ndarray) -> np.ndarray:
        return (target[rows] * weights).reshape(-1)

    def matrix_of(rows: np.ndarray, names: list[str]) -> np.ndarray:
        return np.stack(
            [(powers[name][rows] * weights).reshape(-1) for name in names], axis=1
        )

    def residual_db(wanted: np.ndarray, model: np.ndarray) -> float:
        return power_db(float(np.sum((wanted - model) ** 2) / np.sum(wanted * wanted)))

    every = np.arange(len(target))
    names = list(placed)
    matrix, wanted = matrix_of(every, names), wanted_of(every)
    found = nonnegative(matrix.T @ matrix, matrix.T @ wanted)
    page = matrix @ np.array([10 ** (page_db[name] / 10) for name in names])
    local = {name: [] for name in names}
    for start in range(0, len(mix) - BALANCE_WINDOW + 1, BALANCE_WINDOW):
        chosen = [name for name in names if start in active[name]]
        rows = every[start // BAND_HOP : (start + BALANCE_WINDOW) // BAND_HOP]
        if not chosen:
            continue
        part = matrix_of(rows, chosen)
        for name, value in zip(
            chosen, nonnegative(part.T @ part, part.T @ wanted_of(rows)), strict=True
        ):
            local[name].append(power_db(value))
    return {
        "residual_db": residual_db(wanted, matrix @ found),
        "page_residual_db": residual_db(wanted, page),
        "stems": {
            name: window_estimate(power_db(value), local[name])
            for name, value in zip(names, found, strict=True)
        },
    }


def balance_choice(waveform: dict, envelope: dict) -> str | None:
    def steady(estimate: dict) -> bool:
        return (
            estimate["spread_db"] is not None
            and estimate["spread_db"] <= BALANCE_MARGIN_DB
        )

    if steady(waveform) and not (
        steady(envelope)
        and envelope["median_db"] - waveform["median_db"] > BALANCE_MARGIN_DB
    ):
        return "waveform"
    return "envelope" if steady(envelope) else None


def balance_fit(
    song: Song,
    loaded: dict[Ref, np.ndarray],
    paths: dict[Ref, str],
    length: int,
    against: dict,
) -> dict:
    mix_name, own_lag = balance()[song.item]
    lag = against["lag_samples"]
    mix = rebuild.cut(albumdb.stereo(loaded[dict(song.mixes)[mix_name]]), lag, length)
    shifts = {
        ref: clearer_lag(against["sources"][paths[ref]]) - lag if ref in own_lag else 0
        for ref in song.played()
    }
    placed = {
        paths[ref]: rebuild.cut(
            albumdb.stereo(loaded[ref]), song.offset(ref) - shifts[ref], length
        )
        for ref in song.played()
    }
    starts = range(0, length - BALANCE_WINDOW + 1, BALANCE_WINDOW)
    active = {
        path: [
            start
            for start in starts
            if albumdb.db(albumdb.rms(samples[start : start + BALANCE_WINDOW]))
            >= BALANCE_ACTIVE_DBFS
        ]
        for path, samples in placed.items()
    }
    waveform = waveform_balance(mix, placed, active)
    envelope = envelope_balance(
        mix,
        placed,
        active,
        {paths[ref]: song.gain_db(ref) or 0.0 for ref in song.played()},
    )
    stems = {}
    for ref in song.played():
        path = paths[ref]
        method = balance_choice(waveform["stems"][path], envelope["stems"][path])
        chosen = (
            {"waveform": waveform, "envelope": envelope}[method]["stems"][path][
                "median_db"
            ]
            if method
            else None
        )
        stems[path] = {
            "shift_samples": shifts[ref],
            "waveform": waveform["stems"][path],
            "envelope": envelope["stems"][path],
            "method": method,
            "fitted_db": chosen,
        }
    return {
        "mix": mix_name,
        "lag_samples": lag,
        "window_seconds": BALANCE_WINDOW / RATE,
        "active_dbfs": BALANCE_ACTIVE_DBFS,
        "margin_db": BALANCE_MARGIN_DB,
        "waveform_residual_db": waveform["residual_db"],
        "envelope_residual_db": envelope["residual_db"],
        "page_envelope_residual_db": envelope["page_residual_db"],
        "stems": stems,
    }


def harmony_fits(
    song: Song,
    loaded: dict[Ref, np.ndarray],
    paths: dict[Ref, str],
    length: int,
    demo_lag: int,
) -> dict:
    voices = {
        track.name: placed_track(song, track, loaded, length, False)
        for track in song.parts
        if track.role != "instrumental"
    }
    instrumental = next(
        placed_track(song, track, loaded, length, False)
        for track in song.parts
        if track.role == "instrumental"
    )
    earlier_ref = dict(song.kept)["the earlier vox harmony"]
    earlier = rebuild.cut(
        albumdb.stereo(loaded[earlier_ref]), song.offset(earlier_ref), length
    )
    mix_ref = dict(song.mixes)["the dry vocal mix"]
    found = lag_search(
        loaded[mix_ref], np.sum(list(voices.values()), axis=0), LAG_LIMIT_SECONDS * RATE
    )
    mix = rebuild.cut(albumdb.stereo(loaded[mix_ref]), found["lag_samples"], length)
    others = {
        name: samples
        for name, samples in voices.items()
        if name != SETTINGS["harmony_take"]
    }
    differences = window_differences(voices[SETTINGS["harmony_take"]], earlier)
    mask = np.zeros(length, dtype=bool)
    for row in differences["differing"]:
        first = int(row["start_seconds"] * RATE)
        mask[first : first + RATE] = True
    demo = rebuild.cut(
        albumdb.stereo(loaded[dict(song.mixes)["the demo mix"]]), demo_lag, length
    )[mask]
    rest = {
        **{name: samples[mask] for name, samples in others.items()},
        "instrumental": instrumental[mask],
    }
    return {
        "lag_samples": found["lag_samples"],
        "with vox2 re-do": fit(mix, voices),
        "with the earlier vox harmony": fit(
            mix, {**others, "earlier vox harmony": earlier}
        ),
        "with both": fit(mix, {**voices, "earlier vox harmony": earlier}),
        "re-do against earlier by window": differences,
        "demo mix where they differ": {
            "lag_samples": demo_lag,
            "seconds": float(mask.sum() / RATE),
            "with vox2 re-do": fit(
                demo,
                {
                    **rest,
                    SETTINGS["harmony_take"]: voices[SETTINGS["harmony_take"]][mask],
                },
            ),
            "with the earlier vox harmony": fit(
                demo, {**rest, "earlier vox harmony": earlier[mask]}
            ),
        },
    }


def window_differences(a: np.ndarray, b: np.ndarray) -> dict:
    gain = float(np.sum(a * b) / np.sum(b * b))
    rows = []
    for start in range(0, min(len(a), len(b)) - RATE + 1, RATE // 2):
        piece_a, piece_b = a[start : start + RATE], gain * b[start : start + RATE]
        level = max(albumdb.rms(piece_a), albumdb.rms(piece_b))
        if level < 10 ** (QUIET_DBFS / 20):
            continue
        rows.append(
            {
                "start_seconds": start / RATE,
                "difference_db": (
                    albumdb.db(albumdb.rms(piece_a - piece_b)) - albumdb.db(level)
                ),
                "a_dbfs": albumdb.db(albumdb.rms(piece_a)),
                "b_dbfs": albumdb.db(albumdb.rms(piece_b)),
            }
        )
    return {
        "gain_db": albumdb.db(gain),
        "window_seconds": 1,
        "hop_seconds": 0.5,
        "floor_dbfs": QUIET_DBFS,
        "median_difference_db": float(
            np.median([row["difference_db"] for row in rows])
        ),
        "differing_above_db": DIFFERING_DB,
        "differing": [row for row in rows if row["difference_db"] > DIFFERING_DB],
    }


def write_measured(args: argparse.Namespace) -> None:
    data = read_json(args.recipe) if args.recipe else read_json(args.base)
    tools, recipe = recipe_tools(args.ffmpeg, data)
    paths = path_index(read_json(args.sources))
    items = args.only or [song.item for song in songs()]

    def measured_song(item: str) -> dict:
        report = song_report(tools, recipe, song_of(item), paths, args.round)
        emit(f"{item} measured", flush=True)
        return report

    with ThreadPoolExecutor(4) as pool:
        results = {
            "songs": dict(zip(items, pool.map(measured_song, items), strict=True))
        }
    if args.recipe and args.clips:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(
            dir=args.out.parent, prefix=".stage-"
        ) as stage_name:
            results["clips"] = {
                clip["id"]: albumdb.clip_report(
                    tools, recipe, args.clips, clip, Path(stage_name)
                )
                for clip in data["clips"]
                if clip["id"] in items
            }
        emit("clips measured", flush=True)
    albumdb.write_text(args.out, json.dumps(albumdb.finite(results), indent=1) + "\n")


NUMBER_WORDS = albumdb.NUMBER_WORDS


def short_licence(name: str) -> str:
    version = name.rsplit("(", 1)[-1].rstrip(")") if "(" in name else ""
    if (
        not name.startswith("Creative Commons Attribution")
        or "Noncommercial" in name
        or "Share" in name
    ):
        raise SystemExit(f"licence {name} is not CC BY")
    return f"CC BY {version}".strip()


def uploads_of(sources: dict, item: str) -> list[dict]:
    return [upload for upload in sources["uploads"] if upload["item"] == item]


def artist_line(uploads: list[dict]) -> str:
    first = uploads[0]
    featuring = first.get("featuring", "").removeprefix("Feat. ")
    return (
        f"{first['artist']} featuring {featuring}"
        if featuring and first["item"] != SETTINGS["skip_featured_artist"]
        else first["artist"]
    )


def licence_line(uploads: list[dict]) -> str:
    return "; ".join(
        f"{short_licence(upload['licence']['name'])}: {upload['licence']['line']}"
        for upload in uploads
    )


def source_name(path: str) -> str:
    return path.rsplit("/", 1)[-1]


def part_about(  # noqa: C901
    track: dict, sources: dict, balanced: bool, anchors: dict[str, str]
) -> str:
    labels = {}
    for upload in sources["uploads"]:
        for file in upload["files"]:
            labels[file["path"]] = f"the file “{file['label']}”"
            for entry in file.get("entries", []):
                if entry["path"]:
                    labels[entry["path"]] = f"the zip “{file['label']}”"
    pieces = []
    for source in track["sources"]:
        text = f"`{source_name(source['path'])}`"
        where = labels[source["path"]]
        if where.startswith("the zip"):
            text += f" from {where}"
        if source.get("offset_samples"):
            shift = -source["offset_samples"]
            text += (
                f" (moved {abs(shift):,} samples, {1000 * abs(shift) / RATE:.1f} ms, "
                f"{'earlier' if shift < 0 else 'later'})"
            )
        if "gain" in source and source["path"] in anchors:
            text += (
                f" at {albumdb.page_signed(albumdb.db(source['gain']), 1)} dB, the gain"
                f" of `{source_name(anchors[source['path']])}`, since its own could not"
                " be fitted"
            )
        elif "gain" in source:
            text += f" at {albumdb.page_signed(albumdb.db(source['gain']), 1)} dB"
        elif balanced:
            text += " at the file's level, its gain not fitted"
        pieces.append(text)
    return ", ".join(pieces)


def page_questions(identifier: str) -> list[dict]:
    questions = albumdb.page_questions(identifier)
    questions[0]["text"] = (
        "Does any track other than the instrumental hold something other than its own"
        " voice: an instrument, another voice, noise?"
    )
    questions[0]["parts"][1]["placeholder"] = "a guitar in the lead at 1:12"
    return questions


def page_item(song: Song, clip: dict, measured: dict, sources: dict) -> dict:
    uploads = uploads_of(sources, song.item)
    labels = {track.name: track.label for track in song.parts}
    own = [track for track in clip["tracks"] if track["role"] != "instrumental"]
    instrumental = next(
        track for track in clip["tracks"] if track["role"] == "instrumental"
    )
    tracks = measured["tracks"]
    balanced = song.item in balance()
    paths = path_index(sources)
    anchors = {paths[ref]: paths[anchor] for ref, anchor in song.gain_of}
    parts = [
        {
            "file": track["name"],
            "name": labels[track["name"]],
            "kind": "vocal",
            "sub": albumdb.part_sub(tracks[track["name"]]),
            "about": part_about(track, sources, balanced, anchors),
        }
        for track in own
    ]
    count_summed = len(instrumental["sources"])
    parts.append(
        {
            "file": "instrumental",
            "name": "instrumental",
            "kind": "instrumental",
            "sub": (
                f"{albumdb.part_sub(tracks['instrumental'])} · {count_summed} "
                f"track{'s' if count_summed > 1 else ''}"
            ),
            "about": (
                "the sum of " + part_about(instrumental, sources, balanced, anchors)
            ),
        }
    )
    count = len(clip["tracks"])
    limit = (
        " (lowered to keep every track and the sum at or below \u22123 dBTP)"
        if clip["gain"]["limited_by_true_peak"]
        else ""
    )
    together = (
        "one number for both"
        if count == 2
        else f"one number for all {NUMBER_WORDS[count]}"
    )
    fitted = (
        f"each file at the gain its part names, fitted to {balance()[song.item][0]},"
        " then "
        if balanced
        else ""
    )
    gains = (
        f"{fitted}every track {albumdb.page_signed(clip['gain']['db'], 2)} dB"
        f" ({together}){limit}; all tracks together reach"
        f" {albumdb.page_signed(measured['reached']['I'], 1)} LUFS, true peak"
        f" {albumdb.page_signed(measured['reached']['TP'], 1)} dBTP"
    )
    role = (
        f"song: {NUMBER_WORDS[len(own)]} track{'s' if len(own) > 1 else ''} of"
        f" {'their' if len(own) > 1 else 'its'} own and the instrumental of"
        f" {count_summed} track{'s' if count_summed > 1 else ''}"
    )
    return {
        "id": song.item,
        "type": "set",
        "dir": song.item,
        "role": role,
        "artist": artist_line(uploads),
        "title": f"“{song.title}”",
        "url": uploads[0]["page"],
        "license": licence_line(uploads),
        "window": f"the whole song, {albumdb.minutes(clip['samples'] / RATE)}",
        "gains": gains,
        "notes": SETTINGS["page_notes"][song.item],
        "parts": parts,
        "questions": page_questions(song.item),
    }


def write_meta(args: argparse.Namespace) -> None:
    recipe = read_json(args.recipe)
    measured = read_json(args.measured)
    sources = read_json(args.sources)
    earlier = read_json(args.part_kinds)
    meta = {
        "title": "Round 3: eleven singers, one song each",
        "summary_title": "Round 3: answers to the listening sheet",
        "options": earlier["options"],
        "part_kinds": earlier["part_kinds"],
        "items": [
            page_item(song_of(clip["id"]), clip, measured["clips"][clip["id"]], sources)
            for clip in recipe["clips"]
        ],
    }
    text = albumdb.render_meta(meta)
    if json.loads(text) != meta:
        raise SystemExit("rendering changed the data")
    albumdb.write_text(args.out, text)


CODEC_NAMES = {
    "pcm_s16le": "WAV",
    "pcm_s24le": "WAV",
    "pcm_f32le": "WAV",
    "pcm_s16be": "AIFF",
    "pcm_s24be": "AIFF",
    "flac": "FLAC",
    "mp3": "MP3",
}


def format_of(facts: dict) -> str:
    codec = CODEC_NAMES.get(facts["codec"], facts["codec"])
    rate = f"{facts['rate'] / 1000:g} kHz"
    layout = "mono" if facts["channels"] == 1 else "stereo"
    if codec == "MP3":
        return f"MP3 {rate} {layout}"
    return f"{codec} {facts['bits']}-bit {rate} {layout}"


def item_formats(song: Song, report: dict, paths: dict[Ref, str]) -> str:
    counts: dict[str, int] = {}
    for ref in song.played():
        name = format_of(report["files"][paths[ref]])
        counts[name] = counts.get(name, 0) + 1
    return "; ".join(f"{count} {name}" for name, count in counts.items())


def seconds_range(values: list[float]) -> str:
    low, high = min(values), max(values)
    return (
        f"{low:.3f}" if round(low, 3) == round(high, 3) else f"{low:.3f} to {high:.3f}"
    )


def file_rows(measured: dict, paths: dict[Ref, str]) -> list[str]:
    rows = [
        "| Item | Played files | Format | Length, s | Mixes, s |",
        "| --- | ---: | --- | --- | --- |",
    ]
    for song in songs():
        report = measured["songs"][song.item]
        played = [report["files"][paths[ref]]["seconds"] for ref in song.played()]
        mixes = (
            ", ".join(
                f"{name} {report['files'][paths[ref]]['seconds']:.3f}"
                for name, ref in song.mixes
            )
            or "none"
        )
        rows.append(
            f"| {song.item} | {len(played)} | {item_formats(song, report, paths)} |"
            f" {seconds_range(played)} | {mixes} |"
        )
    return rows


def held_refs(song: Song, holds: str) -> list[Ref]:
    if holds == "all tracks":
        return song.played()
    if holds == "the instrumental":
        return [
            ref
            for track in song.parts
            if track.role == "instrumental"
            for ref in track.sources
        ]
    return [
        ref
        for track in song.parts
        if track.name in SETTINGS["tracks_held"][holds]
        for ref in track.sources
    ]


def mix_rows(measured: dict, paths: dict[Ref, str]) -> list[str]:
    rows = [
        (
            "| Item | Mix | Against | Lag, samples | Files within 1 ms of it | r |"
            " Difference, dB | Quiet passage, dB | Loud passage, dB |"
        ),
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for song in songs():
        report = measured["songs"][song.item]
        for name, _ref in song.mixes:
            against = report["against_mixes"][name]
            result = against["compare"]
            lag = against["lag_samples"] + result["lag_samples"]
            held = held_refs(song, against["holds"])
            near = [
                other
                for other in held
                if file_lags_near(
                    against["sources"][paths[other]], song.offset(other), lag
                )
            ]
            rows.append(
                f"| {song.item} | {name} | {against['holds']} | {lag} | {len(near)} of"
                f" {len(held)} | {result['r']:.4f} | {result['difference_db']:.1f} |"
                f" {result['quiet']['difference_db']:.1f} |"
                f" {result['loud']['difference_db']:.1f} |"
            )
    return rows


def file_lags_near(found: dict, offset: int, lag: int) -> bool:
    candidates = (found["lag_samples"], found["differences"]["lag_samples"])
    return any(
        abs(candidate + offset - lag) <= RATE // 1000 for candidate in candidates
    )


def offset_rows(measured: dict, paths: dict[Ref, str]) -> list[str]:
    rows = [
        "| Item | File | Measured as | Lag, samples | r | Shift, samples | Shift, ms |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for song in songs():
        report = measured["songs"][song.item]
        for ref, offset, basis in song.offsets:
            check = report["checks"][basis]
            rows.append(
                f"| {song.item} | `{ref.name}` | {basis} | {check['lag_samples']} |"
                f" {check['r']:.4f} | {-offset:+d} | {-1000 * offset / RATE:+.1f} |"
            )
    return rows


def decibels(value: float | None) -> str:
    return (
        albumdb.readme_signed(value, 1)
        if isinstance(value, float) and np.isfinite(value)
        else "none"
    )


def spread_text(value: float | None) -> str:
    return f"{value:.1f}" if isinstance(value, float) and np.isfinite(value) else "none"


def page_gains(recipe: dict, item: str) -> dict[str, float]:
    clip = next(clip for clip in recipe["clips"] if clip["id"] == item)
    return {
        source["path"]: source["gain"]
        for track in clip["tracks"]
        for source in track["sources"]
        if "gain" in source
    }


METHOD_NAMES = {"waveform": "waveform", "envelope": "band power"}


def balance_rows(recipe: dict, measured: dict, paths: dict[Ref, str]) -> list[str]:
    rows = [
        (
            "| Item | File | Fitted at, samples | By the waveform, dB | Spread, dB | By"
            " band power, dB | Spread, dB | Fitted by | Gain on the page, dB |"
        ),
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |",
    ]
    for song in songs():
        if song.item not in balance():
            continue
        fit = measured["songs"][song.item]["balance"]
        gains = page_gains(recipe, song.item)
        for ref in song.played():
            stem = fit["stems"][paths[ref]]
            anchor = dict(song.gain_of).get(ref)
            expected = (
                None if stem["fitted_db"] is None else round(stem["fitted_db"], 1)
            )
            if anchor is not None and expected is None:
                expected = song.gain_db(anchor)
            elif anchor is not None:
                raise SystemExit(
                    f"{song.item} {ref.name} is fitted; it takes no other file's gain"
                )
            recorded = None if expected is None else song.gain(ref)
            if song.gain_db(ref) != expected or gains.get(paths[ref]) != recorded:
                raise SystemExit(
                    f"{song.item} {ref.name}: fitted {expected} dB, this file gives"
                    f" {song.gain_db(ref)} dB, the recipe {gains.get(paths[ref])}"
                )
            waveform, envelope = stem["waveform"], stem["envelope"]
            page = "none" if expected is None else decibels(expected)
            if anchor is not None:
                page += f", that of `{anchor.name}`"
            rows.append(
                f"| {song.item} | `{ref.name}` |"
                f" {fit['lag_samples'] + stem['shift_samples']} |"
                f" {decibels(waveform['median_db'])} |"
                f" {spread_text(waveform['spread_db'])} |"
                f" {decibels(envelope['median_db'])} |"
                f" {spread_text(envelope['spread_db'])} |"
                f" {METHOD_NAMES.get(stem['method'], 'neither')} | {page} |"
            )
    return rows


def balance_residual_rows(measured: dict) -> list[str]:
    rows = [
        (
            "| Item | Mix | Waveform fit, dB | Band power fit, dB | Band power at the"
            " page's gains, dB |"
        ),
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for song in songs():
        if song.item in balance():
            fit = measured["songs"][song.item]["balance"]
            rows.append(
                f"| {song.item} | {fit['mix']} |"
                f" {decibels(fit['waveform_residual_db'])} |"
                f" {decibels(fit['envelope_residual_db'])} |"
                f" {decibels(fit['page_envelope_residual_db'])} |"
            )
    return rows


def track_rows(recipe: dict, clips: dict) -> list[str]:
    lines = []
    for clip in recipe["clips"]:
        song = song_of(clip["id"])
        labels = {track.name: track.label for track in song.parts}
        measured = clips[clip["id"]]
        gain = clip["gain"]
        limited = ""
        if gain["limited_by_true_peak"]:
            peak = (
                "the sum" if gain["limited_by"] == "sum" else f"`{gain['limited_by']}`"
            )
            limited = f", lowered so that the true peak of {peak} stays at -3 dBTP"
        lines += [
            (
                f"{clip['id']}, {song.title}: gain"
                f" {albumdb.readme_signed(gain['db'], 2)} dB{limited}."
            ),
            "",
            "| Track | Channels | Loudness, LUFS | Active | True peak, dBTP |",
            "| --- | --- | ---: | ---: | ---: |",
        ]
        for track in clip["tracks"]:
            values = measured["tracks"][track["name"]]
            count = len(track["sources"])
            name = (
                f"`{labels[track['name']]}`"
                if track["role"] != "instrumental"
                else f"instrumental, {count} track{'s' if count > 1 else ''}"
            )
            lines.append(
                f"| {name} | {track['channels']} | {values['I']:.1f} |"
                f" {round(100 * values['active_share'])}% | {values['TP']:.1f} |"
            )
        reached = measured["reached"]
        lines += [f"| all tracks | | {reached['I']:.1f} | | {reached['TP']:.1f} |", ""]
    return lines


def write_tables(args: argparse.Namespace) -> None:
    recipe = read_json(args.recipe)
    measured = read_json(args.measured)
    paths = path_index(read_json(args.sources))
    tables = {
        "the files": "\n".join(file_rows(measured, paths)),
        "the sums against the mixes": "\n".join(mix_rows(measured, paths)),
        "the shifts": "\n".join(offset_rows(measured, paths)),
        "the balance fits": "\n".join(balance_rows(recipe, measured, paths)),
        "the balance residuals": "\n".join(balance_residual_rows(measured)),
        "the tracks of the page": (
            "\n".join(track_rows(recipe, measured["clips"])).strip("\n")
        ),
    }
    albumdb.write_text(args.out, "\n\n".join(tables.values()) + "\n")
    if args.readme is None:
        return
    readme = args.readme.read_text(encoding="utf-8")
    missing = [name for name, table in tables.items() if table not in readme]
    for name in tables:
        emit(f"{'MISSING' if name in missing else 'found':7}  {name}")
    if missing:
        raise SystemExit(
            f"{len(missing)} of {len(tables)} tables are not in {args.readme} as"
            " written"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build sources, clips, measurements and listening metadata from the"
            " configured ccMixter round. Run the subcommands in order."
        ),
    )
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    sources = commands.add_parser(
        "sources",
        help="write sources.json from the fetched files",
        description=(
            "Hash every fetched file in the data folder, check its size and SHA-1"
            " against those ccMixter publishes, as the base records them, and write"
            " sources.json: each file's SHA-256, and for a zip each entry's name, size,"
            " SHA-256 and the path unpack.py extracts it to (audio only; null for other"
            " entries), with the tracks that use each file. Fetch the files with"
            " tools/fetch/ccmixter.py first: it checks them against the size and SHA-1"
            " that ccMixter published."
        ),
    )
    sources.add_argument(
        "--base",
        type=Path,
        required=True,
        help=(
            "a sources.json to take the uploads and their files from: the one the fetch"
            " used, or the committed one"
        ),
    )
    sources.add_argument(
        "--round",
        type=Path,
        required=True,
        help="the round's data folder, which holds originals/",
    )
    sources.add_argument(
        "--fetched-on", help="the date of the fetch, if the base has none"
    )
    sources.add_argument(
        "--out", type=Path, required=True, help="the sources.json to write"
    )
    sources.set_defaults(run=write_sources)

    recipe = commands.add_parser(
        "recipe",
        help="write recipe.json and build its clips",
        description=(
            "Write recipe.json and the clips using the measured offsets and gains in"
            " the project catalog."
        ),
    )
    recipe.add_argument(
        "--base",
        type=Path,
        required=True,
        help=(
            "a recipe.json to take the round's settings and steps from: everything is"
            " kept but its clips"
        ),
    )
    recipe.add_argument(
        "--sources", type=Path, required=True, help="the round's sources.json"
    )
    recipe.add_argument(
        "--round",
        type=Path,
        required=True,
        help="the round's data folder, with the extracted entries",
    )
    recipe.add_argument(
        "--clips",
        type=Path,
        required=True,
        help="Empty destination for the clips at the paths specified by the recipe.",
    )
    recipe.add_argument(
        "--ffmpeg",
        required=True,
        help="ffmpeg executable; ffprobe is taken from the same folder",
    )
    recipe.add_argument(
        "--out", type=Path, required=True, help="the recipe.json to write"
    )
    recipe.set_defaults(run=write_recipe)

    measure = commands.add_parser(
        "measure",
        help="measure the files, the mixes and the clips",
        description=(
            "Measure the clips, mix alignment, fitted gains and alternative harmony"
            " takes."
        ),
    )
    measure.add_argument(
        "--sources", type=Path, required=True, help="the round's sources.json"
    )
    measure.add_argument(
        "--recipe",
        type=Path,
        help="the round's recipe.json; without it, --base gives the settings",
    )
    measure.add_argument(
        "--base",
        type=Path,
        help="a recipe.json to take the settings from when there is no recipe yet",
    )
    measure.add_argument(
        "--round",
        type=Path,
        required=True,
        help="the round's data folder, with the extracted entries",
    )
    measure.add_argument(
        "--clips",
        type=Path,
        help="the folder that holds the clips at the recipe's paths; only read",
    )
    measure.add_argument(
        "--ffmpeg",
        required=True,
        help="ffmpeg executable; ffprobe is taken from the same folder",
    )
    measure.add_argument(
        "--only", nargs="+", metavar="ITEM", help="Measure only these items."
    )
    measure.add_argument(
        "--out",
        type=Path,
        required=True,
        help="the JSON to write, outside git; a temporary folder is made next to it",
    )
    measure.set_defaults(run=write_measured)

    meta = commands.add_parser(
        "meta",
        help="write listen-meta.json for the listening page",
        description=(
            "Write listen-meta.json: one item per clip of the recipe with its tracks,"
            " their loudness and active share, the files each is made of and any shift,"
            " the song's gain and the loudness reached, the upload's page, artist and"
            " licence line, the notes of the round and the questions of its README."
        ),
    )
    meta.add_argument(
        "--recipe", type=Path, required=True, help="the round's recipe.json"
    )
    meta.add_argument(
        "--sources", type=Path, required=True, help="the round's sources.json"
    )
    meta.add_argument(
        "--measured",
        type=Path,
        required=True,
        help="the JSON of the measure subcommand, with clips",
    )
    meta.add_argument(
        "--part-kinds",
        type=Path,
        required=True,
        help=(
            "a listen-meta.json whose options and part_kinds the round keeps: round 2's"
        ),
    )
    meta.add_argument(
        "--out", type=Path, required=True, help="the listen-meta.json to write"
    )
    meta.set_defaults(run=write_meta)

    tables = commands.add_parser(
        "tables",
        help="write the measurement tables of the README",
        description=(
            "Generate Markdown measurement tables including alignment, gains and"
            " residuals."
        ),
    )
    tables.add_argument(
        "--recipe", type=Path, required=True, help="the round's recipe.json"
    )
    tables.add_argument(
        "--sources", type=Path, required=True, help="the round's sources.json"
    )
    tables.add_argument(
        "--measured",
        type=Path,
        required=True,
        help="the JSON of the measure subcommand",
    )
    tables.add_argument(
        "--out", type=Path, required=True, help="the Markdown file to write"
    )
    tables.add_argument(
        "--readme", type=Path, help="the round's README.md to check the tables against"
    )
    tables.set_defaults(run=write_tables)

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    SETTINGS.check()
    args.run(args)


if __name__ == "__main__":
    main()
