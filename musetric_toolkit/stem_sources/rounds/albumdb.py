# ruff: noqa: PLR0913, PLR2004
from __future__ import annotations

import argparse
import hashlib
import json
import struct
import tempfile
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from musetric_toolkit.stem_sources.locations import catalog, probe_for
from musetric_toolkit.stem_sources.output import emit
from musetric_toolkit.stem_sources.rounds import rebuild

SETTINGS = catalog(
    "rounds",
    "albumdb",
    "the address of the AlbumDB record and the notes on its songs",
)
MASTERS = "masters_stereo.zip"
MIXED_DRY = "stems_mixed_dry.zip"
MIXED = "stems_mixed.zip"
RAW = "stems_raw.zip"
CHUNK = 1 << 20
RATE = 44100


def clip_id(song: str) -> str:
    return f"a{int(song.split(' ', maxsplit=1)[0]):02d}"


def clip_folder(song: str) -> str:
    return f"clips/{clip_id(song)}"


def song_title(song: str) -> str:
    return song.split(" ", 1)[1]


def song_entries(sources: dict, key: str) -> dict[str, dict[str, dict]]:
    songs = defaultdict(dict)
    for record in sources["records"]:
        for file in record["files"]:
            if file["key"] != key:
                continue
            for entry in file["entries"]:
                parts = entry["name"].split("/")
                songs[parts[1] if len(parts) > 2 else parts[-1]][parts[-1]] = entry
    return songs


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")


def ffmpeg_tools(ffmpeg: str, recorded_version: str) -> rebuild.Tools:
    path = Path(ffmpeg)
    tools = rebuild.Tools(str(path), probe_for(path))
    version = tools.version()
    emit(version, flush=True)
    if f"version {recorded_version}" not in version:
        emit(
            f"the recipe was built with ffmpeg {recorded_version}; another version may give other values",  # noqa: E501
            flush=True,
        )
    return tools


USES = {
    MASTERS: (
        (
            "The stereo masters, one per song. Extracted; the sum "
            "of each song's Mixed tracks is compared with its "
            "master before listening."
        ),
        True,
    ),
    MIXED_DRY: (
        (
            "The Mixed-Dry tracks: the authors' level, panning, EQ "
            "and compression without reverb and delay. Extracted; "
            "every clip of recipe.json is built from them."
        ),
        True,
    ),
    MIXED: (
        (
            "The Mixed tracks: as Mixed-Dry, with reverb, delay and "
            "the rest of the mix processing; the record says the "
            "stereo masters were made from them. Extracted; summed "
            "per song and compared with the masters before "
            "listening, and kept for the effect round."
        ),
        True,
    ),
    RAW: (
        (
            "The Raw tracks, as recorded. Not extracted: read "
            "inside the zip only to check their channels before "
            "listening; kept for later rounds."
        ),
        False,
    ),
}


def is_track(name: str) -> bool:
    base = name.rsplit("/", 1)[-1]
    return base.lower().endswith(".wav") and (not base.startswith("._"))


def file_hashes(path: Path) -> tuple[int, str, str]:
    md5, sha256, size = (hashlib.md5(usedforsecurity=False), hashlib.sha256(), 0)
    with path.open("rb") as stream:
        while chunk := stream.read(CHUNK):
            md5.update(chunk)
            sha256.update(chunk)
            size += len(chunk)
    return (size, md5.hexdigest(), sha256.hexdigest())


def zip_tracks(path: Path) -> tuple[list[dict], list[str]]:
    tracks, skipped = ([], [])
    with zipfile.ZipFile(path) as opened:
        for info in sorted(opened.infolist(), key=lambda item: item.filename):
            if info.is_dir():
                continue
            if not is_track(info.filename):
                skipped.append(info.filename)
                continue
            digest, size = (hashlib.sha256(), 0)
            with opened.open(info) as source:
                while chunk := source.read(CHUNK):
                    digest.update(chunk)
                    size += len(chunk)
            if size != info.file_size:
                raise SystemExit(
                    f"{info.filename}: read {size} bytes, the zip says {info.file_size}"
                )
            tracks.append(
                {"name": info.filename, "size": size, "sha256": digest.hexdigest()}
            )
    return (tracks, skipped)


def recipe_track_of(entry_name: str) -> str:
    song, file = entry_name.split("/")[1:3]
    stem = Path(file).stem
    return f"{clip_id(song)}/{(stem if stem.startswith('vox_') else 'instrumental')}"


def archive_record(round_dir: Path, key: str) -> dict:
    use, extracted = USES[key]
    path = f"originals/{key}"
    size, md5, sha256 = file_hashes(round_dir / path)
    tracks, skipped = zip_tracks(round_dir / path)
    entries = []
    for track in tracks:
        entry = {**track, "path": f"originals/{track['name']}" if extracted else None}
        if key == MIXED_DRY:
            entry["used_by"] = [recipe_track_of(track["name"])]
        entries.append(entry)
    emit(
        f"{key}: {size} bytes, sha256 {sha256}, {len(entries)} tracks, {len(skipped)} skipped",  # noqa: E501
        flush=True,
    )
    return {
        "key": key,
        "size": size,
        "md5": md5,
        "sha256": sha256,
        "path": path,
        "use": use,
        "entries": entries,
        "skipped": skipped,
    }


def flat(value) -> bool:
    if isinstance(value, list):
        return all(not isinstance(item, (dict, list)) for item in value)
    return not isinstance(value, dict)


def compact(value, indent: int = 0) -> str:  # noqa: PLR0911
    pad = "  " * indent
    inner = "  " * (indent + 1)
    if isinstance(value, dict):
        if not value:
            return "{}"
        if all(flat(item) for item in value.values()) and indent >= 4:
            return json.dumps(value, ensure_ascii=False)
        items = [
            f"{inner}{json.dumps(key)}: {compact(item, indent + 1)}"
            for key, item in value.items()
        ]
        return "{\n" + ",\n".join(items) + "\n" + pad + "}"
    if isinstance(value, list):
        if not value:
            return "[]"
        if (
            all(not isinstance(item, (dict, list)) for item in value)
            and len(json.dumps(value)) < 100
        ):
            return json.dumps(value, ensure_ascii=False)
        items = [f"{inner}{compact(item, indent + 1)}" for item in value]
        return "[\n" + ",\n".join(items) + "\n" + pad + "]"
    return json.dumps(value, ensure_ascii=False)


def write_sources(args: argparse.Namespace) -> None:
    base = read_json(args.base)
    if len(base["records"]) != 1:
        raise SystemExit(
            f"{args.base} holds {len(base['records'])} records; this tool writes the one AlbumDB record"  # noqa: E501
        )
    record = base["records"][0]
    keys = [file["key"] for file in record["files"]]
    unknown = set(keys) - set(USES)
    if unknown:
        raise SystemExit(
            f"{args.base} lists files {sorted(unknown)} that are not AlbumDB archives this round uses"  # noqa: E501
        )
    with ThreadPoolExecutor(len(keys)) as pool:
        record["files"] = list(
            pool.map(lambda key: archive_record(args.round, key), keys)
        )
    write_text(args.out, compact(base) + "\n")


def channel_mode(samples: np.ndarray) -> str:
    if samples.shape[1] == 1:
        return "mono"
    return "dual-mono" if np.array_equal(samples[:, 0], samples[:, 1]) else "stereo"


def vocal_order(name: str) -> tuple:
    return (0 if name.startswith("vox_lead") else 1, name)


def summed_sources(
    tools: rebuild.Tools, recipe: rebuild.Recipe, paths: list[Path]
) -> tuple[np.ndarray, list[str]]:
    total, modes = (None, [])
    for path in paths:
        samples = rebuild.decode(tools, recipe, path)
        modes.append(channel_mode(samples))
        if samples.shape[1] == 1:
            samples = np.repeat(samples, 2, axis=1)
        if total is not None and len(samples) != len(total):
            raise SystemExit(
                f"{path}: {len(samples)} samples, the other sources of its track {len(total)}"  # noqa: E501
            )
        total = samples if total is None else total + samples
    return (total, modes)


def song_tracks(
    tools: rebuild.Tools,
    recipe: rebuild.Recipe,
    entries: dict[str, dict],
    round_dir: Path,
) -> tuple[list[dict], dict[str, np.ndarray]]:
    paths = {Path(name).stem: entry["path"] for name, entry in entries.items()}
    vocals = sorted(
        (name for name in paths if name.startswith("vox_")), key=vocal_order
    )
    others = sorted(name for name in paths if not name.startswith("vox_"))
    groups = [(name, "vocal", [name]) for name in vocals] + [
        ("instrumental", "instrumental", others)
    ]
    tracks, sums = ([], {})
    for name, role, members in groups:
        total, modes = summed_sources(
            tools, recipe, [round_dir / paths[member] for member in members]
        )
        tracks.append(
            {
                "name": name,
                "role": role,
                "sources": [
                    {"path": paths[member], "channels": mode}
                    for member, mode in zip(members, modes, strict=False)
                ],
                "channels": channel_mode(total),
            }
        )
        sums[name] = total
    return (tracks, sums)


def song_clip(
    tools: rebuild.Tools,
    recipe: rebuild.Recipe,
    song: str,
    entries: dict[str, dict],
    round_dir: Path,
    clips_dir: Path,
    stage: Path,
) -> dict:
    tracks, sums = song_tracks(tools, recipe, entries, round_dir)
    lengths = {len(samples) for samples in sums.values()}
    if len(lengths) != 1:
        raise SystemExit(f"{song}: tracks differ in length {sorted(lengths)}")
    levels = rebuild.song_levels(tools, recipe, clip_id(song), sums, stage)
    del sums
    for track in tracks:
        track["before"] = levels.before[track["name"]]
        track["pcm_md5"] = None
    clip = {
        "id": clip_id(song),
        "kind": "song",
        "status": "on_page",
        "song": song,
        "folder": clip_folder(song),
        "samples": lengths.pop(),
        "tracks": tracks,
        "gain": levels.gain,
    }
    for track, outcome in zip(
        tracks,
        rebuild.build_song(tools, recipe, clip, round_dir, clips_dir, stage),
        strict=False,
    ):
        track["pcm_md5"] = outcome.actual
    return clip


def write_recipe(args: argparse.Namespace) -> None:
    base = read_json(args.base)
    recipe = rebuild.Recipe(base)
    tools = ffmpeg_tools(args.ffmpeg, base["ffmpeg"])
    songs = dict(sorted(song_entries(read_json(args.sources), MIXED_DRY).items()))
    present = [
        clip_folder(song) for song in songs if (args.clips / clip_folder(song)).exists()
    ]
    if present:
        raise SystemExit(
            f"{args.clips} already holds {present}; nothing is overwritten"
        )
    args.clips.mkdir(parents=True, exist_ok=True)
    clips = []
    with tempfile.TemporaryDirectory(dir=args.clips, prefix=".stage-") as stage_name:
        for song, entries in songs.items():
            clip = song_clip(
                tools, recipe, song, entries, args.round, args.clips, Path(stage_name)
            )
            emit(
                f"{clip['id']}  gain {clip['gain']['db']:+.2f} dB  limited by {clip['gain']['limited_by']}  {[track['channels'] for track in clip['tracks']]}",  # noqa: E501
                flush=True,
            )
            clips.append(clip)
    base["clips"] = clips
    write_text(args.out, json.dumps(base, indent=2, ensure_ascii=False) + "\n")


FRAME = RATE // 10
PASSAGE_SECONDS = 5
PASSAGE_HOP_SECONDS = 1
QUIET_FLOOR_DB = 20.0
ACTIVE_DB = 24.0
PAIR_LAG_LIMIT = RATE // 10


def db(value: float) -> float:
    return float(20 * np.log10(value)) if value > 0 else float("-inf")


def rms(samples: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(samples)))) if samples.size else 0.0


def wav_samples(data: bytes) -> tuple[np.ndarray, dict]:  # noqa: C901
    if data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise SystemExit("not a WAV")
    position, fmt, payload, chunks = (12, None, None, [])
    while position + 8 <= len(data):
        chunk, size = (
            data[position : position + 4],
            struct.unpack("<I", data[position + 4 : position + 8])[0],
        )
        chunks.append([chunk.decode("latin-1"), size])
        body = data[position + 8 : position + 8 + size]
        if chunk == b"fmt ":
            tag, channels, rate, _, align, bits = struct.unpack("<HHIIHH", body[:16])
            if tag == 65534:
                tag = struct.unpack("<H", body[24:26])[0]
            fmt = {
                "tag": tag,
                "channels": channels,
                "rate": rate,
                "bits": bits,
                "align": align,
            }
        elif chunk == b"data":
            payload = body
        position += 8 + size + (size & 1)
    if fmt is None or payload is None:
        raise SystemExit("no fmt or data chunk")
    fmt["chunks"] = chunks
    channels, bits = (fmt["channels"], fmt["bits"])
    if fmt["tag"] == 1 and bits == 16:
        values = np.frombuffer(payload, dtype="<i2").astype(np.float64) / 32768
    elif fmt["tag"] == 1 and bits == 24:
        raw = np.frombuffer(payload, dtype=np.uint8).reshape(-1, 3)
        values = (
            raw[:, 0].astype(np.int32)
            | raw[:, 1].astype(np.int32) << 8
            | raw[:, 2].astype(np.int8).astype(np.int32) << 16
        ).astype(np.float64) / 8388608
    elif fmt["tag"] == 1 and bits == 32:
        values = np.frombuffer(payload, dtype="<i4").astype(np.float64) / 2147483648
    elif fmt["tag"] == 3 and bits == 32:
        values = np.frombuffer(payload, dtype="<f4").astype(np.float64)
    else:
        raise SystemExit(f"unsupported WAV format {fmt}")
    return (values.reshape(-1, channels), fmt)


def read_wav(path: Path) -> tuple[np.ndarray, dict]:
    return wav_samples(path.read_bytes())


def stereo(samples: np.ndarray) -> np.ndarray:
    return np.repeat(samples, 2, axis=1) if samples.shape[1] == 1 else samples


def best_lag(reference: np.ndarray, other: np.ndarray, limit: int) -> int:
    a = reference.mean(axis=1)
    b = other.mean(axis=1)
    size = 1 << int(np.ceil(np.log2(len(a) + len(b))))
    spectrum = np.fft.rfft(a, size) * np.conj(np.fft.rfft(b, size))
    correlation = np.fft.irfft(spectrum, size)
    lags = np.concatenate([np.arange(0, limit + 1), np.arange(-limit, 0)])
    values = np.concatenate([correlation[: limit + 1], correlation[-limit:]])
    return int(lags[np.argmax(values)])


def aligned(
    reference: np.ndarray, other: np.ndarray, lag: int
) -> tuple[np.ndarray, np.ndarray]:
    if lag >= 0:
        length = min(len(reference) - lag, len(other))
        return (reference[lag : lag + length], other[:length])
    length = min(len(reference), len(other) + lag)
    return (reference[:length], other[-lag : -lag + length])


def passages(master: np.ndarray) -> dict:
    window, hop = (PASSAGE_SECONDS * RATE, PASSAGE_HOP_SECONDS * RATE)
    starts = list(range(0, len(master) - window + 1, hop))
    levels = np.array([db(rms(master[start : start + window])) for start in starts])
    loud = int(np.argmax(levels))
    eligible = np.flatnonzero(levels >= levels[loud] - QUIET_FLOOR_DB)
    quiet = int(eligible[np.argmin(levels[eligible])])
    return {
        "loud": (starts[loud], window, float(levels[loud])),
        "quiet": (starts[quiet], window, float(levels[quiet])),
    }


def pearson(m: np.ndarray, s: np.ndarray) -> float:
    mc, sc = (m - m.mean(), s - s.mean())
    return float(np.sum(mc * sc) / np.sqrt(np.sum(mc * mc) * np.sum(sc * sc)))


def window_gains(m: np.ndarray, s: np.ndarray) -> dict:
    rows = []
    length, hop = (PASSAGE_SECONDS * RATE, PASSAGE_HOP_SECONDS * RATE)
    for start in range(0, len(m) - length + 1, hop):
        piece_m, piece_s = (m[start : start + length], s[start : start + length])
        energy = float(np.sum(piece_s * piece_s))
        if energy == 0:
            continue
        rows.append(
            (db(rms(piece_s)), db(abs(float(np.sum(piece_m * piece_s)) / energy)))
        )
    rows.sort()
    tenth = max(1, len(rows) // 10)
    loudest = rows[-1][0]
    quiet = [gain for level, gain in rows if level >= loudest - QUIET_FLOOR_DB][:tenth]
    return {
        "windows": len(rows),
        "quietest_tenth_db": float(np.median(quiet)),
        "loudest_tenth_db": float(np.median([gain for _, gain in rows[-tenth:]])),
    }


def compare(master: np.ndarray, summed: np.ndarray) -> dict:
    lag = best_lag(master, summed, 2 * RATE)
    m0, s0 = aligned(master, summed, 0)
    at_zero = {"r": pearson(m0, s0), "difference_db": db(rms(m0 - s0)) - db(rms(m0))}
    del m0, s0
    m, s = aligned(master, summed, lag)
    r = pearson(m, s)
    difference = m - s
    gain = float(np.sum(m * s) / np.sum(s * s))
    residual = m - gain * s
    result = {
        "samples_master": len(master),
        "samples_sum": len(summed),
        "lag_samples": lag,
        "r": r,
        "at_lag_0": at_zero,
        "difference_db": db(rms(difference)) - db(rms(m)),
        "fit_gain_db": db(gain),
        "fit_residual_db": db(rms(residual)) - db(rms(m)),
        "master_peak_dbfs": db(float(np.max(np.abs(master)))),
        "sum_peak_dbfs": db(float(np.max(np.abs(summed)))),
        "window_gain": window_gains(m, s),
    }
    for name, (start, length, level) in passages(m).items():
        piece_m, piece_d = (
            m[start : start + length],
            difference[start : start + length],
        )
        result[name] = {
            "start_seconds": start / RATE,
            "master_dbfs_rms": level,
            "difference_db": db(rms(piece_d)) - db(rms(piece_m)),
        }
    return result


def active_share(samples: np.ndarray) -> float:
    count = len(samples) // FRAME
    frames = samples[: count * FRAME].reshape(count, FRAME, samples.shape[1])
    power = np.mean(np.square(frames), axis=(1, 2))
    with np.errstate(divide="ignore"):
        levels = 10 * np.log10(power)
    if not np.isfinite(levels.max()):
        return 0.0
    return float(np.mean(levels >= levels.max() - ACTIVE_DB))


def master_of(masters: dict[str, dict[str, dict]], song: str) -> dict:
    number = song.split(" ", maxsplit=1)[0]
    found = [
        entries for name, entries in masters.items() if name.startswith(number + " - ")
    ]
    if len(found) != 1:
        raise SystemExit(f"no single master for {song}")
    return next(iter(found[0].values()))


def summed_version(
    round_dir: Path, entries: dict[str, dict]
) -> tuple[np.ndarray, dict]:
    total, facts = (None, {})
    for name, entry in sorted(entries.items()):
        samples, fmt = read_wav(round_dir / entry["path"])
        facts[name] = {
            "channels": fmt["channels"],
            "bits": fmt["bits"],
            "tag": fmt["tag"],
            "rate": fmt["rate"],
            "chunks": fmt["chunks"],
            "samples": len(samples),
            "peak_dbfs": db(float(np.max(np.abs(samples)))),
            "rms_dbfs": db(rms(samples)),
            "active_share": active_share(samples),
            "dual_mono": bool(
                samples.shape[1] == 2 and np.array_equal(samples[:, 0], samples[:, 1])
            ),
        }
        samples = stereo(samples)
        if total is not None and len(samples) != len(total):
            raise SystemExit(
                f"{entry['name']}: {len(samples)} samples, other tracks {len(total)}"
            )
        total = samples if total is None else total + samples
    return (total, facts)


def track_pairs(round_dir: Path, mixed: dict, dry: dict) -> dict:
    pairs = {}
    for name in sorted(set(mixed) | set(dry)):
        if name not in mixed or name not in dry:
            pairs[name] = {"in_mixed": name in mixed, "in_mixed_dry": name in dry}
            continue
        wet, _ = read_wav(round_dir / mixed[name]["path"])
        plain, _ = read_wav(round_dir / dry[name]["path"])
        wet, plain = (stereo(wet), stereo(plain))
        if not np.any(wet) or not np.any(plain):
            pairs[name] = {"silent": True}
            continue
        lag = best_lag(plain, wet, PAIR_LAG_LIMIT)
        zero = pearson(plain, wet) if len(plain) == len(wet) else None
        x, y = aligned(plain, wet, lag)
        pairs[name] = {
            "lag_samples": lag,
            "r": pearson(x, y),
            "r_at_lag_0": zero,
            "level_db": db(rms(wet)) - db(rms(plain)),
        }
    return pairs


def song_report(
    round_dir: Path, song: str, mixed: dict, dry: dict, master_entry: dict
) -> dict:
    master, master_fmt = read_wav(round_dir / master_entry["path"])
    report = {"song": song, "master": master_entry["name"], "master_format": master_fmt}
    for version, entries in (("mixed", mixed), ("mixed_dry", dry)):
        total, facts = summed_version(round_dir, entries)
        report[version] = compare(master, total)
        report[version + "_tracks"] = facts
        del total
    report["pairs"] = track_pairs(round_dir, mixed, dry)
    return report


def raw_report(zip_path: Path, entries: list[dict]) -> list[dict]:
    found = []
    with zipfile.ZipFile(zip_path) as opened:
        for entry in entries:
            samples, fmt = wav_samples(opened.read(entry["name"]))
            item = {
                "name": entry["name"],
                "channels": fmt["channels"],
                "bits": fmt["bits"],
                "tag": fmt["tag"],
                "chunks": fmt["chunks"],
                "rate": fmt["rate"],
                "samples": len(samples),
                "peak_dbfs": db(float(np.max(np.abs(samples)))),
            }
            if fmt["channels"] == 2:
                left, right = (samples[:, 0], samples[:, 1])
                item["identical"] = bool(np.array_equal(left, right))
                if not item["identical"]:
                    difference = rms(left - right)
                    item["difference_db"] = db(difference) - db(
                        max(rms(left), rms(right))
                    )
                    item["silent_channel"] = bool(
                        np.max(np.abs(left)) == 0 or np.max(np.abs(right)) == 0
                    )
            found.append(item)
    return found


def clip_report(
    tools: rebuild.Tools,
    recipe: rebuild.Recipe,
    clips_dir: Path,
    clip: dict,
    stage: Path,
) -> dict:
    tracks = {}
    total = None
    for track in clip["tracks"]:
        path = clips_dir / clip["folder"] / f"{track['name']}.flac"
        raw = tools.run(
            [
                "-nostdin",
                "-hide_banner",
                "-v",
                "error",
                "-i",
                str(path),
                "-map",
                "0:a:0",
                "-f",
                "s16le",
                "-c:a",
                "pcm_s16le",
                "pipe:1",
            ]
        ).stdout
        samples = (
            np.frombuffer(raw, dtype="<i2").reshape(-1, 2).astype(np.float64) / 32768
        )
        measured = rebuild.loudness(tools, path)
        tracks[track["name"]] = {
            "I": measured["I"],
            "TP": measured["TP"],
            "active_share": active_share(samples),
            "peak_dbfs": db(float(np.max(np.abs(samples)))),
            "side_db": db(rms(samples[:, 0] - samples[:, 1]))
            - db(rms(samples[:, 0] + samples[:, 1])),
            "lr_db": db(rms(samples[:, 0])) - db(rms(samples[:, 1])),
        }
        total = samples if total is None else total + samples
    staged = stage / f"{clip['id']}.reached.wav"
    rebuild.write_float(tools, recipe, staged, total)
    reached = rebuild.loudness(tools, staged)
    staged.unlink()
    return {
        "id": clip["id"],
        "gain_db": clip["gain"]["db"],
        "limited_by_true_peak": clip["gain"]["limited_by_true_peak"],
        "limited_by": clip["gain"].get("limited_by"),
        "reached": {"I": reached["I"], "TP": reached["TP"]},
        "tracks": tracks,
    }


def finite(value):
    if isinstance(value, float) and (not np.isfinite(value)):
        return str(value)
    if isinstance(value, dict):
        return {key: finite(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite(item) for item in value]
    return value


def write_measured(args: argparse.Namespace) -> None:
    sources = read_json(args.sources)
    data = read_json(args.recipe)
    recipe = rebuild.Recipe(data)
    tools = ffmpeg_tools(args.ffmpeg, data["ffmpeg"])
    mixed = song_entries(sources, MIXED)
    dry = song_entries(sources, MIXED_DRY)
    masters = song_entries(sources, MASTERS)
    with ThreadPoolExecutor(3) as pool:
        reports = list(
            pool.map(
                lambda song: song_report(
                    args.round, song, mixed[song], dry[song], master_of(masters, song)
                ),
                sorted(dry),
            )
        )
    results = {"songs": {report["song"]: report for report in reports}}
    emit("songs measured", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with (
        tempfile.TemporaryDirectory(
            dir=args.out.parent, prefix=".stage-"
        ) as stage_name,
        ThreadPoolExecutor(4) as pool,
    ):
        results["clips"] = {
            report["id"]: report
            for report in pool.map(
                lambda clip: clip_report(
                    tools, recipe, args.clips, clip, Path(stage_name)
                ),
                data["clips"],
            )
        }
    emit("clips measured", flush=True)
    raw = next(
        file
        for record in sources["records"]
        for file in record["files"]
        if file["key"] == RAW
    )
    results["raw"] = raw_report(args.round / raw["path"], raw["entries"])
    emit("raw tracks measured", flush=True)
    write_text(args.out, json.dumps(finite(results), indent=1) + "\n")


LICENCE = "CC BY 4.0: AlbumDB v1.0 by Thomas McKenzie, Eloi Moliner and Alec Wright"
WORDS = {
    "hi": "high",
    "lo": "low",
    "low": "low",
    "back": "backing",
    "c": "C",
    "l": "L",
    "r": "R",
}
NUMBER_WORDS = {
    1: "one",
    2: "two",
    3: "three",
    4: "four",
    5: "five",
    6: "six",
    7: "seven",
    8: "eight",
    9: "nine",
    10: "ten",
    11: "eleven",
    12: "twelve",
    13: "thirteen",
}


def record_url() -> str:
    return SETTINGS["record_url_1"]


def readable(name: str) -> str:
    return " ".join(
        WORDS.get(word, word) for word in name.removeprefix("vox_").split("_")
    )


def page_signed(value: float, digits: int) -> str:
    text = f"{value:.{digits}f}"
    return (
        text.replace("-", "\u2212") if value < 0 else "+" + text if value > 0 else text
    )


def page_options() -> dict:
    return {
        "yn": ["yes", "no", "don't know"],
        "purpose": ["training", "not to be used", "don't know"],
        "in_song": [
            "lead (dry)",
            "lead with an effect",
            "double or harmony of the lead",
            "backing",
            "effect alone",
            "noise",
            "not a voice",
            "near silence",
            "don't know",
        ],
        "instrumental": [
            "instrumental without voice",
            "a voice is heard",
            "noise is heard",
            "near silence",
            "don't know",
        ],
    }


def page_questions(identifier: str) -> list[dict]:
    return [
        {
            "id": f"{identifier}.q1",
            "text": (
                "Does any vocal track hold something other than its own "
                "voice: an instrument, another voice, noise?"
            ),
            "parts": [
                {"kind": "radio", "options": "yn"},
                {
                    "kind": "text",
                    "label": "where: which track, at which seconds",
                    "placeholder": "a guitar in backing L at 1:12",
                    "optional": True,
                },
            ],
        },
        {
            "id": f"{identifier}.q2",
            "text": "Is the song a good reference to start with?",
            "parts": [{"kind": "radio", "options": "yn"}],
        },
        {
            "id": f"{identifier}.q3",
            "text": "What is it for?",
            "parts": [{"kind": "radio", "options": "purpose"}],
        },
        {
            "id": f"{identifier}.notes",
            "text": "Notes",
            "optional": True,
            "parts": [{"kind": "notes"}],
        },
    ]


def part_sub(track: dict) -> str:
    return f"{page_signed(track['I'], 1)} LUFS · active {round(100 * track['active_share'])}%"  # noqa: E501


def song_note(clip: dict, song_report: dict) -> str:
    vocal = [track for track in clip["tracks"] if track["role"] == "vocal"]
    instrumental = next(
        track for track in clip["tracks"] if track["role"] == "instrumental"
    )
    total = len(vocal) + len(instrumental["sources"])
    mixed = song_report["mixed"]
    return f"The whole song from its {total} Mixed-Dry tracks, without reverb and delay: {NUMBER_WORDS.get(len(vocal), str(len(vocal)))} vocal track{('s' if len(vocal) > 1 else '')} on {('their' if len(vocal) > 1 else 'its')} own and {len(instrumental['sources'])} tracks summed into the instrumental. The sum of the song's {total} Mixed tracks against its stereo master: lag {mixed['lag_samples']} samples, r = {mixed['r']:.3f}, difference {page_signed(mixed['difference_db'], 1)} dB."  # noqa: E501


def page_item(clip: dict, measured: dict, song_report: dict) -> dict:
    vocal = [track for track in clip["tracks"] if track["role"] == "vocal"]
    instrumental = next(
        track for track in clip["tracks"] if track["role"] == "instrumental"
    )
    summed = [Path(source["path"]).name for source in instrumental["sources"]]
    tracks = measured["tracks"]
    parts = [
        {
            "file": track["name"],
            "name": readable(track["name"]),
            "kind": "vocal",
            "sub": part_sub(tracks[track["name"]]),
            "about": f"`{Path(track['sources'][0]['path']).name}` from Mixed-Dry",
        }
        for track in vocal
    ]
    parts.append(
        {
            "file": "instrumental",
            "name": "instrumental",
            "kind": "instrumental",
            "sub": f"{part_sub(tracks['instrumental'])} · {len(summed)} tracks",
            "about": "the sum of "
            + ", ".join(f"`{name}`" for name in summed)
            + " from Mixed-Dry",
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
    gains = f"vocal track{('s' if count > 2 else '')} and instrumental {page_signed(clip['gain']['db'], 2)} dB ({together}){limit}; all tracks together reach {page_signed(measured['reached']['I'], 1)} LUFS, true peak {page_signed(measured['reached']['TP'], 1)} dBTP"  # noqa: E501
    role = f"song: {NUMBER_WORDS[len(vocal)]} vocal track{('s' if len(vocal) > 1 else '')} and the instrumental of {len(summed)} tracks"  # noqa: E501
    return {
        "id": clip["id"],
        "type": "set",
        "dir": clip["id"],
        "role": role,
        "artist": "Tom McKenzie",
        "title": f"“{song_title(clip['song'])}”",
        "url": record_url(),
        "license": LICENCE,
        "window": "the whole song",
        "gains": gains,
        "notes": [song_note(clip, song_report), *SETTINGS["notes"].get(clip["id"], [])],
        "parts": parts,
        "questions": page_questions(clip["id"]),
    }


def render_meta(meta: dict) -> str:
    head = [
        f"""  "title": {json.dumps(meta['title'])}""",
        f"""  "summary_title": {json.dumps(meta['summary_title'])}""",
    ]
    option_lines = ",\n".join(
        (
            f"    {json.dumps(key)}: {json.dumps(value, ensure_ascii=False)}"
            for key, value in meta["options"].items()
        )
    )
    kinds = json.dumps(meta["part_kinds"], indent=2, ensure_ascii=False).replace(
        "\n", "\n  "
    )
    blocks = head + [  # noqa: RUF005
        '  "options": {\n' + option_lines + "\n  }",
        f'  "part_kinds": {kinds}',
    ]
    items = []
    for entry in meta["items"]:
        fields = []
        for key, value in entry.items():
            if key in ("parts", "questions", "notes"):
                rows = ",\n".join(
                    "        " + json.dumps(row, ensure_ascii=False) for row in value
                )
                fields.append(f'      "{key}": [\n{rows}\n      ]')
            else:
                fields.append(
                    f"      {json.dumps(key)}: {json.dumps(value, ensure_ascii=False)}"
                )
        items.append("    {\n" + ",\n".join(fields) + "\n    }")
    blocks.append('  "items": [\n' + ",\n".join(items) + "\n  ]")
    return "{\n" + ",\n".join(blocks) + "\n}\n"


def write_meta(args: argparse.Namespace) -> None:
    recipe = read_json(args.recipe)
    measured = read_json(args.measured)
    earlier = read_json(args.part_kinds)
    meta = {
        "title": "Round 2: AlbumDB multitracks",
        "summary_title": "Round 2: answers to the listening sheet",
        "options": page_options(),
        "part_kinds": earlier["part_kinds"],
        "items": [
            page_item(
                clip, measured["clips"][clip["id"]], measured["songs"][clip["song"]]
            )
            for clip in recipe["clips"]
        ],
    }
    for name in ("instrumental",):
        if meta["options"][name] != earlier["options"][name]:
            raise SystemExit(f"option list {name} differs from {args.part_kinds}")
    text = render_meta(meta)
    if json.loads(text) != meta:
        raise SystemExit("rendering changed the data")
    write_text(args.out, text)


def readme_signed(value: float, digits: int) -> str:
    return f"{value:+.{digits}f}" if value != 0 else f"{0:.{digits}f}"


def minutes(value: float) -> str:
    whole, rest = divmod(int(round(value)), 60)  # noqa: RUF046
    return f"{whole}:{rest:02d}"


def song_rows(songs: dict, version: str) -> list[str]:
    rows = [
        (
            "| Item | Song | Lag, samples | r | Difference, dB | "
            "Quiet passage | Difference there, dB | Loud passage | "
            "Difference there, dB |"
        ),
        "| --- | --- | ---: | ---: | ---: | --- | ---: | --- | ---: |",
    ]
    for song, report in sorted(songs.items()):
        result = report[version]
        quiet, loud = (result["quiet"], result["loud"])
        rows.append(
            f"| {clip_id(song)} | {song_title(song)} | {result['lag_samples']} | {result['r']:.4f} | {result['difference_db']:.1f} | {minutes(quiet['start_seconds'])} to {minutes(quiet['start_seconds'] + PASSAGE_SECONDS)} | {quiet['difference_db']:.1f} | {minutes(loud['start_seconds'])} to {minutes(loud['start_seconds'] + PASSAGE_SECONDS)} | {loud['difference_db']:.1f} |"  # noqa: E501
        )
    return rows


def window_rows(songs: dict) -> list[str]:
    rows = [
        (
            "| Item | Mixed sum peak, dBFS | Master peak, dBFS | "
            "Gain, quietest tenth, dB | Gain, loudest tenth, dB |"
        ),
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for song, report in sorted(songs.items()):
        result = report["mixed"]
        gains = result["window_gain"]
        rows.append(
            f"| {clip_id(song)} | {readme_signed(result['sum_peak_dbfs'], 1)} | {result['master_peak_dbfs']:.2f} | {gains['quietest_tenth_db']:.2f} | {gains['loudest_tenth_db']:.2f} |"  # noqa: E501
        )
    return rows


def track_rows(recipe: dict, clips: dict) -> list[str]:
    lines = []
    for clip in recipe["clips"]:
        measured = clips[clip["id"]]
        gain = clip["gain"]
        limited = ""
        if gain["limited_by_true_peak"]:
            peak = (
                "the sum" if gain["limited_by"] == "sum" else f"`{gain['limited_by']}`"
            )
            limited = f", lowered so that the true peak of {peak} stays at -3 dBTP"
        lines += [
            f"{clip['id']}, {song_title(clip['song'])}: gain {readme_signed(gain['db'], 2)} dB{limited}.",  # noqa: E501
            "",
            "| Track | Channels | Loudness, LUFS | Active | True peak, dBTP |",
            "| --- | --- | ---: | ---: | ---: |",
        ]
        for track in clip["tracks"]:
            values = measured["tracks"][track["name"]]
            name = (
                f"`{track['name']}`"
                if track["role"] == "vocal"
                else f"instrumental, {len(track['sources'])} tracks"
            )
            lines.append(
                f"| {name} | {track['channels']} | {values['I']:.1f} | {round(100 * values['active_share'])}% | {values['TP']:.1f} |"  # noqa: E501
            )
        reached = measured["reached"]
        lines += [f"| all tracks | | {reached['I']:.1f} | | {reached['TP']:.1f} |", ""]
    return lines


def write_tables(args: argparse.Namespace) -> None:
    recipe = read_json(args.recipe)
    measured = read_json(args.measured)
    tables = {
        "the Mixed sums against the masters": "\n".join(
            song_rows(measured["songs"], "mixed")
        ),
        "the gains of the Mixed sums by window": "\n".join(
            window_rows(measured["songs"])
        ),
        "the Mixed-Dry sums against the masters": "\n".join(
            song_rows(measured["songs"], "mixed_dry")
        ),
        "the tracks of the page": "\n".join(
            track_rows(recipe, measured["clips"])
        ).strip("\n"),
    }
    write_text(args.out, "\n\n".join(tables.values()) + "\n")
    if args.readme is None:
        return
    readme = args.readme.read_text(encoding="utf-8")
    missing = [name for name, table in tables.items() if table not in readme]
    for name in tables:
        emit(f"{('MISSING' if name in missing else 'found'):7}  {name}")
    if missing:
        raise SystemExit(
            f"{len(missing)} of {len(tables)} tables are not in {args.readme} as written"  # noqa: E501
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Write the records of round 2, the songs of AlbumDB "
            "v1.0 (Zenodo record 19683001), from the round's data "
            "folder: sources.json from the fetched archives, "
            "recipe.json and its clips from the extracted Mixed-Dry "
            "tracks, the measurements made before listening, "
            "listen-meta.json for the listening page, and the "
            "measurement tables of the round's README. Run the "
            "subcommands in this order; each has --help. Everything "
            "runs headless and nothing is played."
        )
    )
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")
    sources = commands.add_parser(
        "sources",
        help="write sources.json from the archives",
        description=(
            "Hash the AlbumDB archives in originals/ of the data "
            "folder and every track inside them, and write "
            "sources.json: each archive's size, MD5 and SHA-256, "
            "and each WAV entry's name, size, SHA-256 and the path "
            "unpack.py extracts it to (null for the Raw tracks, "
            "which stay zipped). Other files inside an archive are "
            "listed as skipped. The entries of the Mixed-Dry "
            "archive name the recipe track they become. Fetch the "
            "archives with tools/fetch/zenodo.py first: it checks "
            "them against the size and MD5 Zenodo publishes."
        ),
    )
    sources.add_argument(
        "--base",
        type=Path,
        required=True,
        help=(
            "a sources.json to take the round's description from, "
            "such as the committed one: everything is kept but its "
            "files, of which only the keys are read"
        ),
    )
    sources.add_argument(
        "--round",
        type=Path,
        required=True,
        help="the round's data folder, which holds originals/",
    )
    sources.add_argument(
        "--out", type=Path, required=True, help="the sources.json to write"
    )
    sources.set_defaults(run=write_sources)
    recipe = commands.add_parser(
        "recipe",
        help="write recipe.json and build its clips",
        description=(
            "Write recipe.json with one song clip per song of the "
            "Mixed-Dry archive: each vox_ track on its own, every "
            "other track summed into the instrumental, the channel "
            "mode of every source and track, the loudness of every "
            "track and of their sum, and one gain per song, as the "
            "song_steps of the base say. Each clip is then built "
            "with rebuild.py's own code, which measures again and "
            "checks the values, and the PCM md5 of every output is "
            "recorded. Clips are never overwritten."
        ),
    )
    recipe.add_argument(
        "--base",
        type=Path,
        required=True,
        help=(
            "a recipe.json to take the round's settings and steps "
            "from, such as the committed one: everything is kept "
            "but its clips"
        ),
    )
    recipe.add_argument(
        "--sources", type=Path, required=True, help="the round's sources.json"
    )
    recipe.add_argument(
        "--round",
        type=Path,
        required=True,
        help="the round's data folder, with the extracted tracks",
    )
    recipe.add_argument(
        "--clips",
        type=Path,
        required=True,
        help=(
            "where the clips go, at the recipe's paths (clips/a01 "
            "and on); it must not hold them yet"
        ),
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
        help="measure the songs, the clips and the Raw tracks",
        description=(
            "Measure what the README records before listening and "
            "write it as JSON: per song, the sums of its Mixed and "
            "of its Mixed-Dry tracks against its stereo master "
            "(lag, r, difference over the song and in its quiet and "
            "loud passages, gains by window), the format, level and "
            "active share of every track and the Mixed against the "
            "Mixed-Dry version of each; per clip, the loudness, "
            "true peak and active share of every track as the page "
            "plays it and of their sum; per Raw track, its format, "
            "channels and peak, read inside the zip."
        ),
    )
    measure.add_argument(
        "--sources", type=Path, required=True, help="the round's sources.json"
    )
    measure.add_argument(
        "--recipe", type=Path, required=True, help="the round's recipe.json"
    )
    measure.add_argument(
        "--round",
        type=Path,
        required=True,
        help=(
            "the round's data folder, with the extracted tracks and "
            "masters and the Raw zip"
        ),
    )
    measure.add_argument(
        "--clips",
        type=Path,
        required=True,
        help=(
            "the folder that holds the clips at the recipe's paths, "
            "such as the data folder or the --clips of the recipe "
            "subcommand; only read"
        ),
    )
    measure.add_argument(
        "--ffmpeg",
        required=True,
        help="ffmpeg executable; ffprobe is taken from the same folder",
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
            "Write listen-meta.json: one item per clip of the "
            "recipe with its tracks, their loudness and active "
            "share, the song's gain and the loudness reached, the "
            "Mixed sum against the master, the notes of the round "
            "and the questions of its README."
        ),
    )
    meta.add_argument(
        "--recipe", type=Path, required=True, help="the round's recipe.json"
    )
    meta.add_argument(
        "--measured",
        type=Path,
        required=True,
        help="the JSON of the measure subcommand",
    )
    meta.add_argument(
        "--part-kinds",
        type=Path,
        required=True,
        help=(
            "a listen-meta.json whose part_kinds and option list "
            "instrumental the round keeps: round 1's"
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
            "Write the tables of the README's section \"Measured "
            'before listening" as Markdown: the Mixed sums against '
            "the masters, their gains by window, the Mixed-Dry sums "
            "against the masters, and the tracks of the page. With "
            "--readme, check that each is in the README as written."
        ),
    )
    tables.add_argument(
        "--recipe", type=Path, required=True, help="the round's recipe.json"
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
    args.run(args)


if __name__ == "__main__":
    main()
