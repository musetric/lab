import argparse
import json
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TextIO

import numpy as np

AUDIO_SUFFIXES = (".flac", ".wav")
CLIPS_FOLDER = "clips"
SETS_FOLDER = "sets"
SPECTROGRAM_FOLDER = "spectrograms"
SPECTROGRAM_SUFFIX = ".bin"
MANIFEST_NAME = "manifest.json"
MANIFEST_FORMAT = 2
ITEM_ID_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*")
DURATION_TOLERANCE_SECONDS = 0.05
WORKERS = 4
HOP_SECONDS = 0.025
WINDOW_SECONDS = 0.093
BANDS = 160
LOW_HZ = 30.0
HIGH_HZ = 20000.0
DB_FLOOR = -130.0
DB_STEP = 0.5
DISPLAY_DB = (-105.0, -25.0)
FRAMES_PER_BLOCK = 256


@dataclass(frozen=True)
class Tools:
    ffmpeg: str
    ffprobe: str


@dataclass(frozen=True)
class Audio:
    samples: np.ndarray
    rate: int

    @property
    def duration(self) -> float:
        return len(self.samples) / self.rate


@dataclass(frozen=True)
class Track:
    key: str
    src: str
    duration: float
    codes: np.ndarray
    rate: int


def report(message: str, file: TextIO | None = None) -> None:
    stream = file if file is not None else sys.stdout
    stream.write(message + "\n")
    stream.flush()


def find_audio(folder: Path, key: str) -> Path | None:
    for suffix in AUDIO_SUFFIXES:
        path = folder / f"{key}{suffix}"
        if path.is_file():
            return path
    return None


def audio_keys(folder: Path) -> list[str]:
    return sorted(
        {
            path.stem
            for path in folder.iterdir()
            if path.is_file() and path.suffix in AUDIO_SUFFIXES
        }
    )


def read_audio(tools: Tools, path: Path) -> Audio:
    probe = subprocess.run(  # noqa: S603
        [
            tools.ffprobe,
            "-v",
            "error",
            "-select_streams",
            "a:0",
            "-show_entries",
            "stream=channels,sample_rate",
            "-of",
            "json",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    stream = json.loads(probe.stdout)["streams"][0]
    channels = int(stream["channels"])
    decoded = subprocess.run(  # noqa: S603
        [
            tools.ffmpeg,
            "-nostdin",
            "-v",
            "error",
            "-i",
            str(path),
            "-map",
            "0:a:0",
            "-f",
            "f32le",
            "-c:a",
            "pcm_f32le",
            "pipe:1",
        ],
        check=True,
        capture_output=True,
    )
    samples = np.frombuffer(decoded.stdout, dtype="<f4").reshape(-1, channels)
    return Audio(samples, int(stream["sample_rate"]))


def band_weights(rate: int, window: int) -> np.ndarray:
    edges = np.geomspace(LOW_HZ, HIGH_HZ, BANDS + 1)
    centres = np.sqrt(edges[:-1] * edges[1:])
    freqs = np.fft.rfftfreq(window, 1 / rate)
    step = freqs[1]
    weights = np.zeros((BANDS, len(freqs)))
    for band in range(BANDS):
        if centres[band] >= freqs[-1]:
            continue
        inside = np.flatnonzero((freqs >= edges[band]) & (freqs < edges[band + 1]))
        if len(inside) > 1:
            weights[band, inside] = 1 / len(inside)
        else:
            position = centres[band] / step
            lower = int(position)
            weights[band, lower] = 1 - (position - lower)
            weights[band, lower + 1] = position - lower
    return weights


def spectrogram_codes(audio: Audio) -> np.ndarray:
    rate = audio.rate
    window = 1 << round(np.log2(WINDOW_SECONDS * rate))
    hop = HOP_SECONDS * rate
    frames = max(1, round(len(audio.samples) / hop))
    centres = np.round((np.arange(frames) + 0.5) * hop).astype(np.int64)
    padded = np.pad(audio.samples, ((window // 2, window // 2), (0, 0)))
    slices = np.lib.stride_tricks.sliding_window_view(padded, window, axis=0)
    taper = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(window) / window)
    full_scale_sine_power = (taper.sum() / 2) ** 2
    weights = band_weights(rate, window).T
    bands = np.empty((frames, BANDS))
    for start in range(0, frames, FRAMES_PER_BLOCK):
        block = slices[centres[start : start + FRAMES_PER_BLOCK]] * taper
        power = (np.abs(np.fft.rfft(block, axis=-1)) ** 2).mean(
            axis=1
        ) / full_scale_sine_power
        bands[start : start + FRAMES_PER_BLOCK] = power @ weights
    with np.errstate(divide="ignore"):
        level = 10 * np.log10(bands)
    codes = np.clip(np.round((level - DB_FLOOR) / DB_STEP), 0, 255)
    return np.nan_to_num(codes, nan=0).astype(np.uint8)


def relative(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()


def check_options(meta: dict, meta_path: Path) -> None:
    lists = [
        question["options"]
        for kind in meta["part_kinds"].values()
        if "question" in kind
        for question in (kind, *kind.get("more", []))
    ]
    for item in meta["items"]:
        for question in item["questions"]:
            lists.extend(
                part["options"]
                for part in question["parts"]
                if isinstance(part.get("options"), str)
            )
    unknown = sorted({name for name in lists if name not in meta["options"]})
    if unknown:
        raise SystemExit(f"unknown option lists in {meta_path}: {', '.join(unknown)}")


def check_ids(meta: dict, meta_path: Path) -> None:
    seen = set()
    for item in meta["items"]:
        if not ITEM_ID_PATTERN.fullmatch(item["id"]):
            raise SystemExit(f"item {item['id']!r} in {meta_path}: invalid item ID")
        if item["id"].casefold() in seen:
            raise SystemExit(f"item {item['id']}: duplicate ID in {meta_path}")
        seen.add(item["id"].casefold())


def set_folder(item: dict, data_dir: Path) -> Path:
    candidates = [
        data_dir / CLIPS_FOLDER / SETS_FOLDER / item["dir"],
        data_dir / CLIPS_FOLDER / item["dir"],
    ]
    found = [folder for folder in candidates if folder.is_dir()]
    if len(found) != 1:
        state = "both exist" if found else "neither exists"
        raise SystemExit(
            f"set {item['id']}: choose one of "
            f"{' and '.join(map(str, candidates))}; {state}"
        )
    return found[0]


def set_parts(item: dict, folder: Path, meta_path: Path) -> list[Path]:
    found = [(part["file"], find_audio(folder, part["file"])) for part in item["parts"]]
    missing = [key for key, audio in found if audio is None]
    if missing:
        raise SystemExit(f"set {item['id']}: missing in {folder}: {', '.join(missing)}")
    listed = {part["file"] for part in item["parts"]}
    ignored = [key for key in audio_keys(folder) if key not in listed]
    if ignored:
        report(
            f"set {item['id']}: omitted by {meta_path}: {', '.join(ignored)}",
            file=sys.stderr,
        )
    return [audio for _, audio in found]


def analyse(tools: Tools, path: Path, data_dir: Path) -> Track:
    audio = read_audio(tools, path)
    return Track(
        path.stem,
        relative(path, data_dir),
        round(audio.duration, 3),
        spectrogram_codes(audio),
        audio.rate,
    )


def item_paths(item: dict, data_dir: Path, meta_path: Path) -> list[Path]:
    if item["type"] == "set":
        return set_parts(item, set_folder(item, data_dir), meta_path)
    if item["type"] == "clip":
        folder = data_dir / CLIPS_FOLDER
        audio = find_audio(folder, item["file"])
        if audio is None:
            raise SystemExit(
                f"clip {item['id']}: no audio {item['file']!r} in {folder}"
            )
        return [audio]
    raise SystemExit(f"item {item['id']}: unknown type {item['type']!r}")


def heard_together(item: dict) -> bool:
    parts = item.get("parts", [])
    return len(parts) > 1 and not any(
        part.get("off") or "layer" in part for part in parts
    )


def together(tools: Tools, paths: list[Path]) -> np.ndarray:
    total, rate = np.zeros((0, 1), np.float32), 0
    for path in paths:
        audio = read_audio(tools, path)
        rate = audio.rate
        length, sides = max(len(total), len(audio.samples)), max(
            total.shape[1], audio.samples.shape[1]
        )
        grown = np.zeros((length, sides), np.float32)
        grown[: len(total)] = total
        grown[: len(audio.samples)] += audio.samples
        total = grown
    return spectrogram_codes(Audio(total, rate))


def write_atomically(path: Path, data: bytes) -> None:
    partial = path.with_name(path.name + ".partial")
    partial.write_bytes(data)
    os.replace(partial, path)


def build_item(
    tools: Tools, pool: ThreadPoolExecutor, item: dict, data_dir: Path, meta_path: Path
) -> dict:
    paths = item_paths(item, data_dir, meta_path)
    tracks = list(pool.map(lambda path: analyse(tools, path, data_dir), paths))
    lengths = {track.duration for track in tracks}
    if max(lengths) - min(lengths) > DURATION_TOLERANCE_SECONDS:
        report(
            f"item {item['id']}: tracks differ in length: {sorted(lengths)}",
            file=sys.stderr,
        )
    if len({track.rate for track in tracks}) > 1:
        raise SystemExit(
            f"item {item['id']}: tracks differ in sample rate, their sum has no picture"
        )
    folder = data_dir / CLIPS_FOLDER / SPECTROGRAM_FOLDER
    folder.mkdir(exist_ok=True)
    path = folder / f"{item.get('spectrogram', item['id'])}{SPECTROGRAM_SUFFIX}"
    entries = []
    offset = 0
    for track in tracks:
        entries.append(
            {
                "key": track.key,
                "src": track.src,
                "duration": track.duration,
                "frames": track.codes.shape[0],
                "offset": offset,
            }
        )
        offset += track.codes.nbytes
    codes, summed = [track.codes for track in tracks], {}
    if heard_together(item):
        codes.append(together(tools, paths))
        summed = {"sum": {"offset": offset, "frames": codes[-1].shape[0]}}
        offset += codes[-1].nbytes
    write_atomically(path, b"".join(one.tobytes() for one in codes))
    return {
        "spectrogram": {
            "src": relative(path, data_dir),
            "bytes": offset,
            "rate": tracks[0].rate,
            **summed,
        },
        "tracks": entries,
    }


def write_manifest(data_dir: Path, items: dict) -> Path:
    data = {
        "format": MANIFEST_FORMAT,
        "generated": datetime.now(UTC).isoformat(timespec="seconds"),
        "spectrogram": {
            "hop": HOP_SECONDS,
            "bands": BANDS,
            "low_hz": LOW_HZ,
            "high_hz": HIGH_HZ,
            "db_floor": DB_FLOOR,
            "db_step": DB_STEP,
            "display_db": list(DISPLAY_DB),
        },
        "items": items,
    }
    manifest = data_dir / CLIPS_FOLDER / MANIFEST_NAME
    write_atomically(
        manifest, (json.dumps(data, separators=(",", ":")) + "\n").encode("utf-8")
    )
    return manifest


def build(tools: Tools, data_dir: Path, meta_path: Path) -> None:
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    check_options(meta, meta_path)
    check_ids(meta, meta_path)
    items = {}
    with ThreadPoolExecutor(WORKERS) as pool:
        for item in meta["items"]:
            items[item["id"]] = build_item(tools, pool, item, data_dir, meta_path)
            built = items[item["id"]]
            report(
                f"{item['id']}: {len(built['tracks'])} tracks, "
                f"{max(track['duration'] for track in built['tracks']):.3f} "
                f"s, spectrogram {built['spectrogram']['bytes']} bytes",
            )
    manifest = write_manifest(data_dir, items)
    tracks = sum(len(item["tracks"]) for item in items.values())
    spectrograms = sum(item["spectrogram"]["bytes"] for item in items.values())
    report(
        f"{len(items)} items, {tracks} tracks -> {manifest} "
        f"({manifest.stat().st_size} bytes), spectrograms {spectrograms} "
        f"bytes in {manifest.parent / SPECTROGRAM_FOLDER}"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a listening manifest and spectrograms for a local round."
    )
    parser.add_argument(
        "--meta",
        type=Path,
        required=True,
        help="path to the local round metadata",
    )
    parser.add_argument(
        "--data", type=Path, required=True, help="the round's data folder outside git"
    )
    parser.add_argument("--ffmpeg", default="ffmpeg", help="ffmpeg executable")
    parser.add_argument(
        "--ffprobe", help="ffprobe executable (default: next to --ffmpeg)"
    )
    return parser.parse_args()


def sibling_ffprobe(ffmpeg: str) -> str:
    path = Path(ffmpeg)
    if path.parent == Path("."):
        return "ffprobe"
    return str(path.with_name("ffprobe" + path.suffix))


def main() -> None:
    args = parse_args()
    data_dir = args.data.resolve()
    if not data_dir.is_dir():
        raise SystemExit(f"no data folder {data_dir}")
    tools = Tools(args.ffmpeg, args.ffprobe or sibling_ffprobe(args.ffmpeg))
    build(tools, data_dir, args.meta.resolve())


if __name__ == "__main__":
    main()
