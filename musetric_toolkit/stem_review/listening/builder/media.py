import hashlib
import shutil
from pathlib import Path

import numpy as np
import soundfile as sf

from musetric_toolkit.stem_review.listening.build_manifest import (
    Audio,
    relative,
    spectrogram_codes,
)
from musetric_toolkit.stem_review.listening.builder.forms import (
    frame,
    identifier,
    number,
    only,
    text,
)

PAIR_SIZE = 2
MAX_DB = 36
MIN_RATE = 8000
MAX_RATE = 192000


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def pictures(item: dict, root: Path, out: Path | None) -> list:
    images = []
    for n, image in enumerate(item.get("images", [])):
        only(image, "path caption")
        source = root / text(image["path"])
        suffix = source.suffix.lower().replace(".jpeg", ".jpg")
        if suffix not in (".png", ".jpg", ".webp") or not source.is_file():
            raise ValueError(f"Expected a PNG, JPEG or WebP image: {source}")
        name = f"clips/images/{item['id']}-{n}{suffix}"
        if out:
            (out / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, out / name)
        images.append(
            {"src": name, "caption": text(image["caption"]), "sha256": digest(source)}
        )
    return images


def parts_for(item: dict) -> list[dict]:
    tracks = item.get("tracks", {})
    if not isinstance(tracks, dict):
        raise ValueError("Tracks must be keyed by track ID")
    parts = []
    seen = set()
    for key, source in tracks.items():
        identifier(key, seen)
        spec = {"path": source} if isinstance(source, str) else source
        only(spec, "path name about sha256")
        text(spec["path"])
        part = {"file": key, "name": text(spec.get("name", key)), "kind": "stem"}
        if "about" in spec:
            part["about"] = text(spec["about"])
        parts.append(part)
    return parts


def routing(item: dict, parts: list) -> dict:
    mode = item.get("mode", "switch")
    if mode not in ("switch", "mix", "difference"):
        raise ValueError(f"Unknown playback mode: {mode}")
    if mode != "difference" and "boost_db" in item:
        raise ValueError("Solo boost needs difference playback")
    if mode == "switch":
        for part in parts[1:]:
            part["off"] = True
    if mode != "difference":
        return {"mode": mode}
    if len(parts) < PAIR_SIZE:
        raise ValueError(
            "Difference playback needs an input and at least one candidate"
        )
    boost = number(item.get("boost_db", 0))
    if not 0 <= boost <= MAX_DB:
        raise ValueError("Solo boost must be between 0 and 36 dB")
    parts[0]["layer"] = "whole"
    candidates = parts[1:]
    del parts[1:]
    names = []
    for index, part in enumerate(candidates):
        key = part["file"]
        names.append(part["name"])
        parts.extend(
            [
                dict(part, layer="candidate", way=index),
                dict(
                    file="_delta-" + key,
                    kind="stem",
                    name="Removed",
                    layer="difference",
                    way=index,
                    raise_db=boost,
                    sub=f"+{boost:g} dB solo" if boost else "",
                ),
            ]
        )
    if len(set(names)) != len(names):
        raise ValueError("Give candidates distinct names")
    return {
        "mode": mode,
        "ways": names if len(names) > 1 else [],
        "opens_with": "candidate",
    }


def track_sources(item: dict, root: Path, cache: dict) -> tuple[dict, dict]:
    sources = {}
    shape = None
    for key, value in item.get("tracks", {}).items():
        spec = {"path": value} if isinstance(value, str) else value
        path = (root / spec["path"]).resolve()
        if path not in cache:
            info = sf.info(path)
            cache[path] = (info, digest(path))
        info, sha = cache[path]
        if "sha256" in spec and spec["sha256"] != sha:
            raise ValueError(f"{key}: wrong source hash")
        if info.channels not in (1, 2) or not MIN_RATE <= info.samplerate <= MAX_RATE:
            raise ValueError(f"{key}: expected mono or stereo at 8 to 192 kHz")
        start = frame(item.get("start_frame", 0))
        end = frame(item.get("end_frame", info.frames))
        if not start < end <= info.frames or end - start < info.samplerate * 0.025:
            raise ValueError(f"{key}: empty, short or out-of-bounds excerpt")
        current = (
            info.samplerate,
            start,
            end,
            info.channels if item.get("mode") == "difference" else None,
        )
        if shape and current != shape:
            raise ValueError(f"{key}: check alignment and channels for differences")
        shape = current
        sources[key] = dict(
            path=str(path),
            sha256=sha,
            channels=info.channels,
            start=start,
            end=end,
            frames=info.frames,
        )
    if not shape:
        if any(
            key in item for key in ("origin_frame", "start_frame", "end_frame", "mode")
        ):
            raise ValueError("Playback settings need tracks")
        return {}, {}
    rate, start, end, _ = shape
    origin = frame(item.get("origin_frame", 0))
    return sources, dict(rate=rate, start=origin + start, end=frame(origin + end))


def render(out: Path, key: str, parts: list, sources: dict, window: dict) -> dict:
    if not sources:
        return dict(tracks=[])
    rate = window["rate"]
    folder = out / "clips" / key
    folder.mkdir(parents=True)
    spectra = out / "clips/spectrograms" / (key + ".bin")
    spectra.parent.mkdir(exist_ok=True)
    tracks = []
    whole = None
    delta = None
    with spectra.open("xb") as stream:
        for part in parts:
            track = part["file"]
            if part.get("layer") == "difference":
                audio = delta
            else:
                source = sources[track]
                audio, hz = sf.read(
                    source["path"],
                    start=source["start"],
                    stop=source["end"],
                    always_2d=True,
                    dtype="float64",
                )
                if (
                    hz != rate
                    or len(audio) != window["end"] - window["start"]
                    or not np.isfinite(audio).all()
                ):
                    raise ValueError(f"{key}/{track}: bad samples or incomplete read")
                if part.get("layer") == "whole":
                    whole = audio
                elif whole is not None:
                    delta = whole - audio
            pcm = np.array_equal(
                audio, np.clip(np.rint(audio * 8388608), -8388608, 8388607) / 8388608
            )
            path = folder / (track + (".flac" if pcm else ".wav"))
            sf.write(path, audio, rate, subtype="PCM_24" if pcm else "FLOAT")
            decoded, _ = sf.read(path, always_2d=True)
            if (
                not np.array_equal(audio.astype(np.float32), decoded)
                or not np.isfinite(decoded).all()
            ):
                raise ValueError(f"Cannot represent {track} as a listening copy")
            codes = spectrogram_codes(Audio(decoded, rate))
            tracks.append(
                dict(
                    key=track,
                    src=relative(path, out),
                    duration=len(audio) / rate,
                    frames=len(codes),
                    offset=stream.tell(),
                    sha256=digest(path),
                )
            )
            stream.write(codes.tobytes())
    return {
        "tracks": tracks,
        "spectrogram": {
            "src": relative(spectra, out),
            "rate": rate,
            "bytes": spectra.stat().st_size,
        },
    }
