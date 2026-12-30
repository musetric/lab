# ruff: noqa: C901, PLR0913, PLR2004, S603
import argparse
import hashlib
import json
import logging
import re
import subprocess
import tempfile
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import soundfile as sf

from musetric_toolkit.multitracks import copies, returns


def populated(row: dict) -> dict:
    return {k: v for k, v in row.items() if v is not None}


def records(path: Path) -> dict[str, dict]:
    with path.open(encoding="utf8") as stream:
        return {
            v["id"]: v
            for v in (json.loads(line, object_hook=populated) for line in stream)
        }


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def decode(root: Path, source: dict, ffmpeg: str) -> np.ndarray:
    path = Path(source["path"])
    if (
        source["kind"] != "source"
        or path.anchor
        or ".." in path.parts
        or path.parts[:1] != ("source_audio",)
    ):
        raise ValueError(f"Invalid source {source['id']}")
    file = (root / path).resolve(strict=True)
    if not file.is_relative_to(root):
        raise ValueError("Source outside dataset")
    if digest(file) != source["sha256"]:
        raise ValueError(f"Source checksum mismatch for {source['id']}")
    if source["sample_rate"] == 44100 and source["codec"] == "flac":
        samples, rate = sf.read(file, dtype="float32", always_2d=True)
        if rate != 44100:
            raise ValueError(f"Wrong sample rate for {file}")
        return samples
    command = [
        ffmpeg,
        "-nostdin",
        "-v",
        "error",
        "-threads",
        "1",
        "-filter_threads",
        "1",
        "-i",
        file,
        "-map",
        "0:a:0",
        "-af",
        "aresample=44100:filter_size=64:phase_shift=10",
        "-f",
        "f32le",
        "-c:a",
        "pcm_f32le",
        "-ac",
        str(source["channels"]),
        "pipe:1",
    ]
    return np.frombuffer(subprocess.check_output(command), dtype="<f4").reshape(
        -1, source["channels"]
    )


def rising(length: int) -> np.ndarray:
    return ((np.arange(length) + 0.5) / length)[:, None]


def place(samples: np.ndarray, part: dict, count: int, gain: float) -> np.ndarray:
    if "source_span" in part:
        first, last = part["source_span"]
        samples = samples.copy()
        samples[:first] = 0
        samples[last:] = 0
    if part.get("side"):
        if part["side"] not in ("left", "right"):
            raise ValueError("Unknown stereo side")
        i = int(part["side"] == "right")
        samples = samples[:, i : i + 1]
    audio = np.zeros((count, 2))
    for piece in part.get("pieces", [part]):
        offset = piece["offset_samples"]
        first = piece.get("from_sample", 0)
        last = piece.get("to_sample", count)
        ramp = piece.get("ramp_samples", 0)
        start, stop = max(first, -offset), min(
            last + ramp, count, len(samples) - offset
        )
        for a in range(start, stop, 131072):
            b = min(a + 131072, stop)
            block = samples[a + offset : b + offset].astype(np.float64)
            if ramp and (a < first + ramp or b > last):
                ticks = np.arange(a, b) + 0.5
                if first:
                    block *= np.minimum(1, (ticks - first) / ramp)[:, None]
                if last < count:
                    block *= (1 - np.maximum(0, (ticks - last) / ramp))[:, None]
            audio[a:b] += block
    audio *= part["channel_gains"]
    audio *= gain
    for first, last, fade in part.get("mutes", []):
        audio[first:last] = 0
        audio[last : last + fade] *= rising(fade)
        if first:
            audio[first - fade : first] *= rising(fade)[::-1]
    return audio


def filtered(audio: np.ndarray, group: dict) -> np.ndarray:
    if "equaliser" in group:
        coefficients = group["equaliser"]
        size = 1 << int(np.ceil(np.log2(len(audio) + len(coefficients))))
        spectrum = np.fft.rfft(audio[:, 0], size) * np.fft.rfft(coefficients, size)
        audio[:] = np.fft.irfft(spectrum, size)[: len(audio), None]
    if "highpass" in group:
        low, high = group["highpass"]
        size = 1 << int(np.ceil(np.log2(len(audio) + 44100)))
        frequencies = np.fft.rfftfreq(size, 1 / 44100)
        ramp = np.clip((frequencies - low) / (high - low), 0, 1)
        scale = np.sin(ramp * np.pi / 2) ** 2
        for channel in range(2):
            audio[:, channel] = np.fft.irfft(
                np.fft.rfft(audio[:, channel], size) * scale, size
            )[: len(audio)]
    return audio


def route(stem: np.ndarray, audio: np.ndarray, group: dict) -> None:
    selected = group["selected"]
    pos = 0
    for i, (start, width) in enumerate(group["crossfades"]):
        end = start + width
        if i in selected:
            stem[pos:start] += audio[pos:start]
            stem[start:end] += audio[start:end] * (1 - rising(width))
        if i + 1 in selected:
            stem[start:end] += audio[start:end] * rising(width)
        pos = end
    if len(group["crossfades"]) in selected:
        stem[pos:] += audio[pos:]


def main_track(root: Path, files: dict, plan: dict, ffmpeg: str) -> np.ndarray:
    count = plan["frames"]
    stage = plan["gain_stage"]
    if stage not in ("group", "source", "stem"):
        raise ValueError(f"Unsupported gain stage {stage}")
    gain = 10 ** (plan["gain_db"] / 20)
    stem = np.zeros((count, 2))
    for group in plan["groups"]:
        audio = None
        for part in group["inputs"]:
            samples = decode(root, files[part["id"]], ffmpeg)
            if "clip_fade" in plan:
                start = part["offset_samples"]
                track = samples[start : start + count] * np.float32(
                    part["channel_gains"][0]
                )
            else:
                track = place(samples, part, count, gain if stage == "source" else 1)
            del samples
            if audio is None:
                audio = track
            else:
                audio += track
            del track
        if "clip_fade" in plan:
            width = plan["clip_fade"]
            slope = np.linspace(0, 1, width, dtype=np.float32)[:, None]
            audio[:width] *= slope
            audio[-width:] *= slope[::-1]
            audio *= np.float32(gain)
            ticks = np.rint(np.clip(audio.astype(np.float64), -1, 1) * 2**31)
            return np.clip(ticks, -(2**31), 2**31 - 1).astype("<i4") & -256
        for first, last, width in plan.get("silences", []):
            fade = np.linspace(1, 0, width)[:, None]
            audio[first : first + width] *= fade
            audio[first + width : last - width] = 0
            audio[last - width : last] *= fade[::-1]
        if stage == "group":
            audio *= gain
        if "subtract" in group:

            def references(
                group: dict = group,
            ) -> Iterator[tuple[np.ndarray, list[list[int]]]]:
                for ref in group["subtract"]:
                    recorded = sum(
                        place(decode(root, files[i["id"]], ffmpeg), i, count, 1)
                        for i in ref["inputs"]
                    )
                    yield (recorded * gain).mean(1), ref["spans"]

            audio = copies.subtract(audio, references())
        route(stem, filtered(audio, group), group)
        del audio
    if stage == "stem":
        stem *= gain
    return stem


def effect_track(
    root: Path, files: dict, plan: dict, ffmpeg: str, cache: dict
) -> np.ndarray:

    recipe = plan["effect"]

    def load(key: str) -> np.ndarray:
        if key not in plan["input_ids"]:
            raise ValueError("Undeclared effect input")
        samples = decode(root, files[key], ffmpeg).astype(np.float64)
        return np.repeat(samples, 2, axis=1) if samples.shape[1] == 1 else samples

    def reference() -> np.ndarray:
        return (
            render(root, files, recipe["reference"], ffmpeg).astype(np.float64) / 2**31
        )

    if "mix_id" in recipe:
        return returns.mix_return(recipe, load, reference, route)
    if "reference" in recipe:
        return returns.aligned_return(recipe, load, reference, route)
    key = json.dumps(recipe, sort_keys=True)
    if key not in cache:
        cache.clear()
        if "return_id" in recipe:
            cache[key] = returns.shared_return(recipe, load)
        elif "takes" in plan:
            cache[key] = returns.takes(recipe, load)
        else:
            cache[key] = returns.normalized_pair(recipe, load)
    if "takes" in plan:
        return sum(returns.arrange(cache[key][take], plan) for take in plan["takes"])
    if "share" in plan:
        combined = sum(load(k) for k in plan["mix_ids"]) + cache[key][plan["share"]]
        return returns.arrange(combined, plan)
    samples = cache[key][int(plan["role"] == "fx")]
    return returns.arrange(samples, plan)


def render(
    root: Path, files: dict, plan: dict, ffmpeg: str, cache: dict | None = None
) -> np.ndarray:
    if "effect" in plan:
        stem = effect_track(root, files, plan, ffmpeg, {} if cache is None else cache)
    else:
        stem = main_track(root, files, plan, ffmpeg)
        if "clip_fade" in plan:
            return stem
    stem *= 2**23
    np.rint(stem, out=stem)
    if "stereo_component" in plan:
        if plan["stereo_component"] == "mid":
            middle = np.rint((stem[:, 0] + stem[:, 1]) / 2)
            stem[:] = middle[:, None]
        elif plan["stereo_component"] == "side":
            side = np.rint((stem[:, 0] - stem[:, 1]) / 2)
            stem[:, 0], stem[:, 1] = side, -side
        else:
            raise ValueError("Invalid stereo component")
    if not np.isfinite(stem).all() or stem.max() >= 2**23 or stem.min() < -(2**23):
        raise ValueError("Invalid 24-bit PCM")
    return stem.astype("<i4") << 8


def save_audio(
    ffmpeg: str, target: Path, samples: np.ndarray, level: int | None
) -> str:
    if target.exists():
        raise FileExistsError(f"Refusing to replace {target}")
    with tempfile.TemporaryDirectory(dir=target.parent) as scratch:
        encoded = Path(scratch) / target.name
        if level is None:
            sf.write(encoded, samples, 44100, subtype="PCM_24")
        else:
            command = [
                ffmpeg,
                "-nostdin",
                "-v",
                "error",
                "-n",
                "-f",
                "s32le",
                "-ar",
                "44100",
                "-ac",
                "2",
                "-i",
                "pipe:0",
                "-map",
                "0:a:0",
                "-map_metadata",
                "-1",
                "-fflags",
                "+bitexact",
                "-flags:a",
                "+bitexact",
                "-c:a",
                "flac",
                "-sample_fmt",
                "s32",
                "-bits_per_raw_sample",
                "24",
                "-compression_level",
                str(level),
                "-threads",
                "1",
                encoded,
            ]
            subprocess.run(command, input=samples.tobytes(), check=True)
        with sf.SoundFile(encoded) as check:
            if (
                check.frames != len(samples)
                or check.channels != 2
                or check.subtype != "PCM_24"
            ):
                raise ValueError("FLAC format mismatch")
            pos = 0
            for block in check.blocks(65536, dtype="int32"):
                if not np.array_equal(block, samples[pos : pos + len(block)]):
                    raise ValueError("Encoding changed the audio")
                pos += len(block)
            if pos != len(samples):
                raise ValueError("Encoded file is too short")
        with target.open("xb") as stream:
            stream.write(encoded.read_bytes())
    return digest(target)


def rebuild(
    root: Path, files: dict, plan: dict, ffmpeg: str, output: Path | None, cache: dict
) -> dict:
    key = plan["id"]
    if not re.fullmatch(r"t[0-9]{4}", key):
        raise ValueError(f"Invalid stem ID {key}")
    if (plan["sample_rate"], plan["channels"], plan["bits"]) != (44100, 2, 24):
        raise ValueError("Expected stereo 24-bit PCM at 44100 Hz")
    pcm = render(root, files, plan, ffmpeg, cache)
    if pcm.shape != (plan["frames"], 2) or pcm.dtype != np.dtype("<i4"):
        raise ValueError("Unexpected rendered PCM layout")
    computed = hashlib.sha256(pcm).hexdigest()
    if computed != plan["rendered_pcm_s32le_sha256"]:
        raise ValueError(
            f"{key} replay hash mismatch ({computed}). Check "
            "FFmpeg and package versions."
        )
    matches = computed == plan["pcm_s32le_sha256"]
    if matches != plan["exact"]:
        raise ValueError(f"{key} inconsistent receipt")
    result = dict(id=key, pcm_s32le_sha256=computed, matches_published_pcm=matches)
    if output:
        level = None if "stereo_component" in plan else 5 if "clip_fade" in plan else 8
        encoded = save_audio(ffmpeg, output / (key + ".flac"), pcm, level)
        result.update(
            flac_sha256=encoded, matches_published_file=encoded == plan["flac_sha256"]
        )
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Replay aligned stems from source files and verify PCM SHA-256."
    )
    parser.add_argument(
        "dataset", type=Path, help="Directory with source_audio and metadata"
    )
    parser.add_argument(
        "ids", nargs="*", help="Stem IDs to replay (default all verified exact stems)"
    )
    parser.add_argument(
        "--output", type=Path, help="Write FLAC files here, otherwise only verify PCM"
    )
    parser.add_argument("--ffmpeg", default="ffmpeg", help="FFmpeg 9.0.2 executable")
    parser.add_argument("--plans", type=Path, help="Override metadata/processing.jsonl")
    parser.add_argument(
        "--include-approximate",
        action="store_true",
        help="Also accept measured, non-identical replays",
    )
    parser.add_argument(
        "--log-level", choices=["debug", "info", "warn", "error"], default="info"
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=args.log_level.upper())
    root = args.dataset.resolve()
    if args.output and args.output.resolve().is_relative_to(root):
        parser.error("Keep generated files outside the dataset")
    files = records(root / "metadata" / "files.jsonl")
    plans = records(args.plans or root / "metadata" / "processing.jsonl")
    accepted = {"exact", "approximate"} if args.include_approximate else {"exact"}
    eligible = {k: p for k, p in plans.items() if p["status"] in accepted}
    if missing := set(args.ids) - eligible.keys():
        parser.error(f"Requested IDs have no eligible replay plan {sorted(missing)}")
    if args.output:
        args.output.mkdir(parents=True, exist_ok=True)
    cache = {}
    for key in args.ids or eligible:
        result = rebuild(root, files, eligible[key], args.ffmpeg, args.output, cache)
        logging.info("%s", json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
