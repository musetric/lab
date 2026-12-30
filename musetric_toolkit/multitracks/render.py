# ruff: noqa: S603
import argparse
import hashlib
import json
import logging
import re
import subprocess
from collections.abc import Iterator
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


def records(path: Path) -> Iterator[dict]:
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def run(ffmpeg: str, *options: str | Path, samples: bytes | None = None) -> bytes:
    return subprocess.run(
        [
            ffmpeg,
            "-nostdin",
            "-hide_banner",
            "-v",
            "error",
            "-filter_threads",
            "1",
            *options,
        ],
        input=samples,
        stdout=subprocess.PIPE,
        check=True,
    ).stdout


def source_path(root: Path, entry: dict, part: dict) -> Path:
    path = Path(entry["path"])
    if path.anchor or ".." in path.parts or path.parts[:1] != ("source_audio",):
        raise ValueError(f"Invalid source path {path}")
    if (
        entry["kind"] != "source"
        or path.stem != part["id"]
        or path.suffix not in (".flac", ".mp3")
    ):
        raise ValueError(f"Invalid source file {path}")
    if any(
        entry[k] != part[k]
        for k in ("id", "sha256", "frames", "sample_rate", "channels")
    ):
        raise ValueError(f"Source metadata mismatch for {path}")
    source = (root / path).resolve(strict=True)
    if not source.is_relative_to(root):
        raise ValueError("Source outside dataset")
    if digest(source) != part["sha256"]:
        raise ValueError(f"Source SHA-256 mismatch for {path}")
    return source


def decode(ffmpeg: str, path: Path, part: dict, resampling: str) -> np.ndarray:
    channels = part["channels"]
    if channels not in (1, 2):
        raise ValueError(f"Unsupported channel count for {path}")
    raw = run(
        ffmpeg,
        "-i",
        path,
        "-map",
        "0:a:0",
        "-af",
        resampling,
        "-f",
        "f32le",
        "-c:a",
        "pcm_f32le",
        "-ac",
        str(channels),
        "pipe:1",
    )
    samples = np.frombuffer(raw, dtype="<f4").reshape(-1, channels)
    if len(samples) != part["decoded_frames"] or not np.isfinite(samples).all():
        raise ValueError(f"Invalid decoded frames for {path}")
    return samples


def placed(samples: np.ndarray, frames: int, offset: int) -> np.ndarray:
    output = np.zeros((frames, samples.shape[1]), dtype=np.float64)
    start = max(0, -offset)
    end = min(frames, len(samples) - offset)
    if end > start:
        output[start:end] = samples[start + offset : end + offset]
    return output


def envelope(piece: dict, frames: int) -> np.ndarray:
    start, end, ramp = (
        piece[key] for key in ("from_sample", "to_sample", "ramp_samples")
    )
    if not 0 <= start < end <= frames or not 0 <= ramp <= end - start:
        raise ValueError("Invalid piece bounds")
    window = np.zeros(frames, dtype=np.float64)
    window[start:end] = 1.0
    if ramp:
        rising = (np.arange(ramp) + 0.5) / ramp
        if start > 0:
            window[start : start + ramp] = rising
        if end < frames:
            window[end : end + ramp] = (1 - rising)[: frames - end]
    return window[:, None]


def contribution(ffmpeg: str, source: Path, view: dict, part: dict) -> np.ndarray:
    samples = decode(ffmpeg, source, part, view["resampling"])
    frames = view["frames"]
    if part["pieces"]:
        if part["offset_samples"]:
            raise ValueError("Use an offset for each piece")
        track = np.zeros((frames, samples.shape[1]), dtype=np.float64)
        for piece in part["pieces"]:
            track += placed(samples, frames, piece["offset_samples"]) * envelope(
                piece, frames
            )
    else:
        track = placed(samples, frames, part["offset_samples"])
    gains = np.asarray(part["channel_gains"], dtype=np.float64)
    if gains.shape != (2,) or not np.isfinite(gains).all():
        raise ValueError("Expected two linear channel gains")
    return track * gains


def mix(ffmpeg: str, root: Path, sources: dict[str, dict], view: dict) -> np.ndarray:
    if (
        sorted(view["input_ids"]) != sorted(p["id"] for p in view["inputs"])
        or not view["inputs"]
    ):
        raise ValueError("Invalid recipe inputs")
    if (view["channels"], view["sample_rate"], view["bits"]) != (2, 44100, 16):
        raise ValueError("Expected two 16-bit channels at 44100 Hz")
    if (
        view["resampling"] != "aresample=44100:filter_size=64:phase_shift=10"
        or view["dither"] != "osf=s16:dither_method=triangular"
    ):
        raise ValueError("Unsupported filter settings")
    total = None
    for part in view["inputs"]:
        path = source_path(root, sources[part["id"]], part)
        values = contribution(ffmpeg, path, view, part)
        if total is None:
            total = values
        else:
            total += values
    if view["dual_mono"]:
        if not np.array_equal(total[:, 0], total[:, 1]):
            raise ValueError("Channels differ before mono dither")
        total = total[:, :1]
    total *= 10 ** (view["common_gain_db"] / 20)
    return np.ascontiguousarray(total, dtype="<f4")


def write_wave(ffmpeg: str, path: Path, view: dict, samples: np.ndarray) -> None:
    chain = view["resampling"] + ":" + view["dither"]
    if view["dual_mono"]:
        chain += ",pan=stereo|c0=c0|c1=c0"
    run(
        ffmpeg,
        "-f",
        "f32le",
        "-ar",
        "44100",
        "-ac",
        str(samples.shape[1]),
        "-i",
        "pipe:0",
        "-af",
        chain,
        "-map_metadata",
        "-1",
        "-fflags",
        "+bitexact",
        "-flags:a",
        "+bitexact",
        "-c:a",
        "pcm_s16le",
        "-ar",
        "44100",
        "-ac",
        "2",
        path,
        samples=samples.tobytes(),
    )


def streaminfo_only(flac: bytes) -> bytes:
    if flac[:8] != b"fLaC\x00\x00\x00\x22":
        raise ValueError("Expected a FLAC STREAMINFO block")
    pos = 42
    while pos + 4 <= len(flac):
        flag = flac[pos]
        if flag & 127 not in (1, 4):
            raise ValueError("Unexpected FLAC metadata block")
        pos += 4 + int.from_bytes(flac[pos + 1 : pos + 4], "big")
        if flag & 128 and pos < len(flac):
            return b"fLaC\x80" + flac[5:42] + flac[pos:]
    raise ValueError("Incomplete FLAC file")


def render(
    ffmpeg: str, root: Path, sources: dict[str, dict], view: dict, output: Path
) -> dict:
    key = view["id"]
    if not re.fullmatch(r"t[0-9]{4}", key):
        raise ValueError(f"Invalid view ID {key}")
    target = output / (key + ".flac")
    with TemporaryDirectory(dir=output) as scratch:
        wave = Path(scratch) / "audio.wav"
        encoded = Path(scratch) / "audio.flac"
        write_wave(ffmpeg, wave, view, mix(ffmpeg, root, sources, view))
        run(
            ffmpeg,
            "-i",
            wave,
            "-map",
            "0:a:0",
            "-c:a",
            "flac",
            "-sample_fmt",
            "s16",
            "-compression_level",
            str(view["compression_level"]),
            "-f",
            "flac",
            encoded,
        )
        content = streaminfo_only(encoded.read_bytes())
        encoded.write_bytes(content)
        pcm = run(
            ffmpeg,
            "-i",
            encoded,
            "-map",
            "0:a:0",
            "-c:a",
            "pcm_s32le",
            "-f",
            "hash",
            "-hash",
            "sha256",
            "pipe:1",
        )
        sound_hash = pcm.decode("ascii").strip().removeprefix("SHA256=")
        flac_hash = hashlib.sha256(content).hexdigest()
        if sound_hash != view["pcm_s32le_sha256"]:
            raise ValueError(
                f"{key} PCM SHA-256 mismatch ({sound_hash}). Check "
                f"FFmpeg {view['ffmpeg']}."
            )
        if target.exists():
            if digest(target) != flac_hash:
                raise FileExistsError(f"Refusing to replace {target}")
        else:
            with target.open("xb") as stream:
                stream.write(content)
    return dict(
        id=key,
        pcm_s32le_sha256=sound_hash,
        flac_sha256=flac_hash,
        pcm_matches=True,
        flac_matches=flac_hash == view["flac_sha256"],
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Rebuild listening views with NumPy and FFmpeg 9.0.2."
    )
    parser.add_argument(
        "dataset", type=Path, help="Dataset root with metadata and source_audio"
    )
    parser.add_argument(
        "output", type=Path, help="Directory for the generated FLAC files"
    )
    parser.add_argument("ids", nargs="*", help="View IDs to rebuild (default all)")
    parser.add_argument("--ffmpeg", default="ffmpeg", help="FFmpeg executable")
    parser.add_argument("--recipes", type=Path, help="Override metadata/recipes.jsonl")
    parser.add_argument(
        "--log-level", choices=["debug", "info", "warn", "error"], default="info"
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=args.log_level.upper())
    root = args.dataset.resolve()
    if args.output and args.output.resolve().is_relative_to(root):
        parser.error("Keep generated files outside the dataset")
    files = records(root / "metadata" / "files.jsonl")
    sources = {f["id"]: f for f in files if f["kind"] == "source"}
    views = {
        r["id"]: r for r in records(args.recipes or root / "metadata" / "recipes.jsonl")
    }
    if missing := set(args.ids) - views.keys():
        parser.error(f"Unknown views {sorted(missing)}")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    for key in args.ids or views:
        result = render(args.ffmpeg, root, sources, views[key], output)
        logging.info("%s", json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
