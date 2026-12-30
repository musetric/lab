# ruff: noqa: PLR0913, PLR2004
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from musetric_toolkit.stem_sources.locations import probe_for
from musetric_toolkit.stem_sources.output import emit

COPY_LEFT = "pan=stereo|c0=c0|c1=c0"
KEEP_TWO = "aformat=channel_layouts=stereo"
SIDES = {"left": slice(0, 1), "right": slice(1, 2)}


@dataclass(frozen=True)
class Tools:
    ffmpeg: str
    ffprobe: str

    def run(
        self, args: list[str], data: bytes | None = None
    ) -> subprocess.CompletedProcess:
        return subprocess.run(  # noqa: S603
            [self.ffmpeg, *args], input=data, capture_output=True, check=True
        )

    def channels(self, path: Path) -> int:
        out = subprocess.run(  # noqa: S603
            [
                self.ffprobe,
                "-v",
                "error",
                "-select_streams",
                "a:0",
                "-show_entries",
                "stream=channels",
                "-of",
                "csv=p=0",
                str(path),
            ],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        return int(out.strip().split(",")[0])

    def version(self) -> str:
        return self.run(["-version"]).stdout.decode("utf-8", "replace").splitlines()[0]


@dataclass(frozen=True)
class Recipe:
    data: dict

    @property
    def rate(self) -> int:
        return self.data["output"]["rate"]

    @property
    def resample(self) -> str:
        return self.data["resample"]

    @property
    def dither_filter(self) -> str:
        return f"{self.data['resample']}:{self.data['dither']}"

    @property
    def fade_seconds(self) -> float:
        return self.data["fade_seconds"]

    @property
    def loudness(self) -> dict:
        return self.data["loudness"]

    def grid_sample(self, seconds: float) -> int:
        grid = self.data["grid_seconds"]
        return round(seconds / grid) * round(grid * self.rate)


@dataclass
class Outcome:
    output: str
    expected: str
    actual: str
    note: str = ""

    @property
    def matches(self) -> bool:
        return self.expected == self.actual


def loudness(tools: Tools, path: Path) -> dict:
    log = subprocess.run(  # noqa: S603
        [
            tools.ffmpeg,
            "-nostdin",
            "-hide_banner",
            "-nostats",
            "-v",
            "info",
            "-i",
            str(path),
            "-af",
            "ebur128=peak=true:metadata=1,ametadata=mode=print",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stderr

    def last(key: str) -> float:
        return float(
            re.findall(f"lavfi\\.r128\\.{re.escape(key)}=(-?[\\d.]+|-inf)", log)[-1]
        )

    summary = log[log.rfind("Summary:") :]
    threshold = float(
        re.search("I:.*?\\n\\s*Threshold:\\s*(-?[\\d.]+) LUFS", summary, re.S).group(1)
    )
    true_peak = float(round(20 * np.log10(max(last("true_peak"), 1e-10)), 2))
    return {"I": last("I"), "LRA": last("LRA"), "TP": true_peak, "thresh": threshold}


def pcm_md5(tools: Tools, path: Path) -> str:
    out = (
        tools.run(
            [
                "-hide_banner",
                "-nostdin",
                "-v",
                "error",
                "-i",
                str(path),
                "-map",
                "0:a:0",
                "-c:a",
                "pcm_s16le",
                "-f",
                "md5",
                "-",
            ]
        )
        .stdout.decode()
        .strip()
    )
    return out.removeprefix("MD5=")


def to_flac(tools: Tools, recipe: Recipe, wav: Path, flac: Path) -> None:
    flac.parent.mkdir(parents=True, exist_ok=True)
    tools.run(
        [
            "-hide_banner",
            "-nostdin",
            "-v",
            "error",
            "-n",
            "-i",
            str(wav),
            "-map",
            "0:a:0",
            "-c:a",
            "flac",
            "-sample_fmt",
            "s16",
            "-compression_level",
            str(recipe.data["output"]["compression_level"]),
            "-f",
            "flac",
            str(flac),
        ]
    )
    wav.unlink()


def decode(
    tools: Tools,
    recipe: Recipe,
    path: Path,
    read_as_rate: int | None = None,
    side: str | None = None,
) -> np.ndarray:
    channels = tools.channels(path)
    chain = (
        recipe.resample
        if read_as_rate is None
        else f"asetrate={read_as_rate},{recipe.resample}"
    )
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
            "-af",
            chain,
            "-f",
            "f32le",
            "-c:a",
            "pcm_f32le",
            "-ac",
            str(channels),
            "pipe:1",
        ]
    ).stdout
    samples = np.frombuffer(raw, dtype="<f4").reshape(-1, channels)
    return (samples if side is None else samples[:, SIDES[side]]).astype(np.float64)


def write_float(tools: Tools, recipe: Recipe, path: Path, samples: np.ndarray) -> None:
    tools.run(
        [
            "-nostdin",
            "-hide_banner",
            "-v",
            "error",
            "-y",
            "-f",
            "f32le",
            "-ar",
            str(recipe.rate),
            "-ac",
            str(samples.shape[1]),
            "-i",
            "pipe:0",
            "-c:a",
            "pcm_f32le",
            str(path),
        ],
        np.ascontiguousarray(samples, dtype="<f4").tobytes(),
    )


def write_dithered(
    tools: Tools, recipe: Recipe, path: Path, samples: np.ndarray, copy_left: bool
) -> None:
    chain = recipe.dither_filter + (f",{COPY_LEFT}" if copy_left else "")
    tools.run(
        [
            "-nostdin",
            "-hide_banner",
            "-v",
            "error",
            "-y",
            "-f",
            "f32le",
            "-ar",
            str(recipe.rate),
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
            str(recipe.rate),
            "-ac",
            "2",
            str(path),
        ],
        np.ascontiguousarray(samples, dtype="<f4").tobytes(),
    )


def check_channels(
    mode: str, path: Path, samples: np.ndarray | None, count: int
) -> None:
    expected = 1 if mode == "mono" else 2
    if count != expected:
        raise SystemExit(f"{path}: {count} channels, the recipe says {mode}")
    if samples is not None and count == 2:
        identical = bool(np.array_equal(samples[:, 0], samples[:, 1]))
        if identical != (mode == "dual-mono"):
            raise SystemExit(
                f"{path}: channels {('identical' if identical else 'different')}, the recipe says {mode}"  # noqa: E501
            )


def build_single(
    tools: Tools,
    recipe: Recipe,
    clip: dict,
    round_dir: Path,
    out_dir: Path,
    stage: Path,
) -> list[Outcome]:
    source = round_dir / clip["source"]
    channels = tools.channels(source)
    check_channels(clip["channels"], source, None, channels)
    start = recipe.grid_sample(clip["start_seconds"])
    length = round(clip["length_seconds"] * recipe.rate)
    fade = recipe.fade_seconds
    layout = COPY_LEFT if channels == 1 else KEEP_TWO
    chain = f"{recipe.resample},atrim=start_sample={start}:end_sample={start + length},asetpts=PTS-STARTPTS,{layout},afade=t=in:st=0:d={fade:g},afade=t=out:st={clip['length_seconds'] - fade:g}:d={fade:g}"  # noqa: E501
    staged = stage / f"{clip['id']}.stage.wav"
    tools.run(
        [
            "-nostdin",
            "-hide_banner",
            "-v",
            "error",
            "-y",
            "-i",
            str(source),
            "-map",
            "0:a:0",
            "-af",
            chain,
            "-map_metadata",
            "-1",
            "-c:a",
            "pcm_f32le",
            str(staged),
        ]
    )
    first = loudness(tools, staged)
    if first != clip["pass1"]:
        raise SystemExit(
            f"{clip['id']}: pass 1 measured {first}, the recipe has {clip['pass1']}"
        )
    target = recipe.loudness
    copy_left = clip["channels"] in ("mono", "dual-mono")
    second = (
        f"loudnorm=I={target['integrated_lufs']}:TP={target['true_peak_dbtp']}:LRA={target['loudness_range_lu']}:measured_I={first['I']}:measured_TP={first['TP']}:measured_LRA={first['LRA']}:measured_thresh={first['thresh']}:linear=true:print_format=json,{recipe.dither_filter}"
        + (f",{COPY_LEFT}" if copy_left else "")
    )
    wav = stage / f"{clip['id']}.wav"
    log = subprocess.run(  # noqa: S603
        [
            tools.ffmpeg,
            "-nostdin",
            "-hide_banner",
            "-nostats",
            "-y",
            "-i",
            str(staged),
            "-af",
            second,
            "-map_metadata",
            "-1",
            "-fflags",
            "+bitexact",
            "-flags:a",
            "+bitexact",
            "-c:a",
            "pcm_s16le",
            "-ar",
            str(recipe.rate),
            "-ac",
            "2",
            str(wav),
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stderr
    staged.unlink()
    report = json.loads(log[log.rfind("{") : log.find("}", log.rfind("{")) + 1])
    if report["normalization_type"] != clip["loudnorm_mode"]:
        raise SystemExit(
            f"{clip['id']}: loudnorm used {report['normalization_type']} mode, the recipe has {clip['loudnorm_mode']}"  # noqa: E501
        )
    flac = out_dir / clip["output"]
    to_flac(tools, recipe, wav, flac)
    return [
        Outcome(
            clip["output"],
            clip["pcm_md5"],
            pcm_md5(tools, flac),
            f"{clip['loudnorm_mode']}, gain {clip['gain_db']:+.2f} dB",
        )
    ]


def faded(window: np.ndarray, fade: int) -> np.ndarray:
    envelope = np.ones(len(window), dtype=np.float64)
    ramp = np.arange(fade) / fade
    envelope[:fade] = ramp
    envelope[-fade:] = ramp[::-1]
    return window * envelope[:, None]


def cut(samples: np.ndarray, start: int, length: int) -> np.ndarray:
    window = np.zeros((length, samples.shape[1]), dtype=np.float64)
    first, last = (max(0, start), min(len(samples), start + length))
    if last > first:
        window[first - start : last - start] = samples[first:last]
    return window


def set_gain(
    tools: Tools, recipe: Recipe, clip: dict, tracks: dict[str, np.ndarray], stage: Path
) -> float:
    reference = np.sum([tracks[name] for name in clip["gain"]["measured_on"]], axis=0)
    staged = stage / f"{clip['id']}.sum.wav"
    write_float(tools, recipe, staged, reference)
    measured = loudness(tools, staged)
    staged.unlink()
    target = recipe.loudness
    gain = target["integrated_lufs"] - measured["I"]
    if measured["TP"] + gain > target["true_peak_dbtp"]:
        gain = target["true_peak_dbtp"] - measured["TP"]
    gain = round(gain, 2)
    if gain != clip["gain"]["db"] or measured["I"] != clip["gain"]["sum_before"]["I"]:
        raise SystemExit(
            f"set {clip['id']}: sum measured {measured}, gain {gain} dB; the recipe has {clip['gain']}"  # noqa: E501
        )
    return gain


def build_set(
    tools: Tools,
    recipe: Recipe,
    clip: dict,
    round_dir: Path,
    out_dir: Path,
    stage: Path,
) -> list[Outcome]:
    start = recipe.grid_sample(clip["start_seconds"])
    length = round(clip["length_seconds"] * recipe.rate)
    fade = round(recipe.fade_seconds * recipe.rate)
    tracks: dict[str, np.ndarray] = {}
    for track in clip["tracks"]:
        total = None
        for source in track["sources"]:
            path = round_dir / source["path"]
            samples = decode(tools, recipe, path)
            check_channels(
                source.get("channels", track["channels"]),
                path,
                samples,
                samples.shape[1],
            )
            if samples.shape[1] == 1:
                samples = np.repeat(samples, 2, axis=1)
            window = faded(
                cut(samples, start + source["offset_samples"], length), fade
            ) * source.get("gain", 1.0)
            total = window if total is None else total + window
        tracks[track["name"]] = total
    gain = set_gain(tools, recipe, clip, tracks, stage)
    factor = 10 ** (gain / 20)
    outcomes = []
    for track in clip["tracks"]:
        copy_left = track["channels"] in ("mono", "dual-mono")
        samples = tracks[track["name"]]
        wav = stage / f"{clip['id']}-{track['name']}.wav"
        write_dithered(
            tools,
            recipe,
            wav,
            (samples[:, :1] if copy_left else samples) * factor,
            copy_left,
        )
        output = f"{clip['folder']}/{track['name']}.flac"
        flac = out_dir / output
        to_flac(tools, recipe, wav, flac)
        outcomes.append(
            Outcome(
                output,
                track["pcm_md5"],
                pcm_md5(tools, flac),
                f"set gain {gain:+.2f} dB",
            )
        )
    return outcomes


def song_source(
    tools: Tools, recipe: Recipe, clip: dict, source: dict, round_dir: Path
) -> np.ndarray:
    path = round_dir / source["path"]
    samples = decode(
        tools, recipe, path, source.get("read_as_rate"), source.get("side")
    )
    check_channels(source["channels"], path, samples, samples.shape[1])
    expected = source.get("samples", clip["samples"])
    if len(samples) != expected:
        raise SystemExit(f"{path}: {len(samples)} samples, the recipe says {expected}")
    return np.repeat(samples, 2, axis=1) if samples.shape[1] == 1 else samples


def piece_envelope(piece: dict, length: int) -> np.ndarray:
    first, last = (piece.get("from_sample", 0), piece.get("to_sample", length))
    ramp = piece.get("ramp_samples", 0)
    rising = (np.arange(ramp) + 0.5) / max(ramp, 1)
    envelope = np.zeros(length)
    envelope[first:last] = 1.0
    if first > 0:
        envelope[first : first + ramp] = rising
    if last < length:
        envelope[last : last + ramp] = (1 - rising)[: length - last]
    return envelope


def song_pieces(samples: np.ndarray, source: dict, length: int) -> np.ndarray:
    total = np.zeros((length, 2))
    for piece in source["pieces"]:
        total += (
            cut(samples, piece["offset_samples"], length)
            * piece_envelope(piece, length)[:, None]
        )
    return total


def placed_source(samples: np.ndarray, source: dict, length: int) -> np.ndarray:
    offset = source.get("offset_samples", 0)
    if "pieces" in source:
        samples = song_pieces(samples, source, length)
    elif offset or len(samples) != length:
        samples = cut(samples, offset, length)
    return samples * source["gain"] if "gain" in source else samples


def song_track(
    tools: Tools, recipe: Recipe, clip: dict, track: dict, round_dir: Path
) -> np.ndarray:
    total = None
    for source in track["sources"]:
        samples = placed_source(
            song_source(tools, recipe, clip, source, round_dir), source, clip["samples"]
        )
        total = samples if total is None else total + samples
    check_channels(
        track["channels"], Path(clip["folder"]) / track["name"], total, total.shape[1]
    )
    return total


def measured_float(
    tools: Tools, recipe: Recipe, samples: np.ndarray, staged: Path
) -> dict:
    write_float(tools, recipe, staged, samples)
    measured = loudness(tools, staged)
    staged.unlink()
    return measured


@dataclass(frozen=True)
class SongLevels:
    before: dict[str, dict]
    gain: dict


def song_levels(
    tools: Tools,
    recipe: Recipe,
    clip_id: str,
    tracks: dict[str, np.ndarray],
    stage: Path,
) -> SongLevels:
    total = None
    for samples in tracks.values():
        total = samples if total is None else total + samples
    summed = measured_float(tools, recipe, total, stage / f"{clip_id}.sum.wav")
    del total
    before = {
        name: measured_float(tools, recipe, samples, stage / f"{clip_id}.{name}.wav")
        for name, samples in tracks.items()
    }
    target = recipe.loudness
    highest = max(summed["TP"], *(values["TP"] for values in before.values()))
    ceiling = target["true_peak_dbtp"] - highest
    gain = round(target["integrated_lufs"] - summed["I"], 2)
    limited_by = None
    if gain > ceiling:
        gain = round(ceiling, 2)
        if gain > ceiling:
            gain = round(gain - 0.01, 2)
        limited_by = (
            "sum"
            if summed["TP"] == highest
            else next(
                (name for name, values in before.items() if values["TP"] == highest)
            )
        )
    return SongLevels(
        before,
        {
            "db": gain,
            "sum_before": summed,
            "limited_by_true_peak": limited_by is not None,
            "limited_by": limited_by,
        },
    )


def song_gain(
    tools: Tools, recipe: Recipe, clip: dict, tracks: dict[str, np.ndarray], stage: Path
) -> float:
    levels = song_levels(tools, recipe, clip["id"], tracks, stage)
    for track in clip["tracks"]:
        if levels.before[track["name"]] != track["before"]:
            raise SystemExit(
                f"song {clip['id']}: {track['name']} measured {levels.before[track['name']]}, the recipe has {track['before']}"  # noqa: E501
            )
    if levels.gain != clip["gain"]:
        raise SystemExit(
            f"song {clip['id']}: measured {levels.gain}; the recipe has {clip['gain']}"
        )
    return levels.gain["db"]


def build_song(
    tools: Tools,
    recipe: Recipe,
    clip: dict,
    round_dir: Path,
    out_dir: Path,
    stage: Path,
) -> list[Outcome]:
    tracks = {
        track["name"]: song_track(tools, recipe, clip, track, round_dir)
        for track in clip["tracks"]
    }
    gain = song_gain(tools, recipe, clip, tracks, stage)
    factor = 10 ** (gain / 20)
    outcomes = []
    for track in clip["tracks"]:
        copy_left = track["channels"] == "dual-mono"
        samples = tracks.pop(track["name"])
        wav = stage / f"{clip['id']}-{track['name']}.wav"
        write_dithered(
            tools,
            recipe,
            wav,
            (samples[:, :1] if copy_left else samples) * factor,
            copy_left,
        )
        output = f"{clip['folder']}/{track['name']}.flac"
        flac = out_dir / output
        to_flac(tools, recipe, wav, flac)
        outcomes.append(
            Outcome(
                output,
                track["pcm_md5"],
                pcm_md5(tools, flac),
                f"song gain {gain:+.2f} dB",
            )
        )
    return outcomes


BUILDERS = {"single": build_single, "set": build_set, "song": build_song}


def source_files(sources: dict) -> list[dict]:
    return [
        file
        for group in sources.get("uploads", []) + sources.get("records", [])
        for file in group["files"]
    ]


def known_hashes(sources: dict) -> dict[str, str]:
    known = {}
    for file in source_files(sources):
        known[file["path"]] = file["sha256"]
        for entry in file.get("entries", []):
            if entry["path"] is not None:
                known[entry["path"]] = entry["sha256"]
    return known


def inputs_of(clip: dict) -> list[str]:
    if clip["kind"] == "single":
        return [clip["source"]]
    return [source["path"] for track in clip["tracks"] for source in track["sources"]]


def outputs_of(clip: dict) -> list[str]:
    if clip["kind"] == "single":
        return [clip["output"]]
    return [f"{clip['folder']}/{track['name']}.flac" for track in clip["tracks"]]


def check_inputs(clips: list[dict], sources: dict, round_dir: Path) -> None:
    known = known_hashes(sources)
    for path in sorted({path for clip in clips for path in inputs_of(clip)}):
        if path not in known:
            raise SystemExit(f"{path} is not in sources.json")
        digest = hashlib.sha256((round_dir / path).read_bytes()).hexdigest()
        if digest != known[path]:
            raise SystemExit(
                f"{path}: SHA-256 {digest}, sources.json has {known[path]}"
            )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Rebuild every clip of a round's recipe.json from the "
            "round's data folder with ffmpeg, headless, and compare "
            "the decoded 16-bit PCM of each output with the md5 the "
            "recipe records. A clip is a single excerpt, a set of "
            "tracks cut from one window, or a song: whole tracks, "
            "several sources summed into one track, each with an "
            "optional linear gain (a negative one subtracts a "
            "source; two numbers are the gains of the left and the "
            "right channel), one gain for all tracks. A source of a "
            "song may have its own length (samples) and an offset "
            "(offset_samples): the track's sample n is the source's "
            "sample n + offset, and the track is padded with "
            "silence where the source has no sample, up to the "
            "clip's samples. A source that its song cut and moved "
            "has pieces instead, each with its own offset, the "
            "track's samples it fills (from_sample to to_sample) "
            "and a linear ramp of ramp_samples after each cut, over "
            "which one piece gives way to the next. A source read "
            "as if its file had another sample rate (read_as_rate) "
            "changes its speed and pitch by the same factor. Of a "
            "source with a side, left or right, only that channel "
            "is read, as one signal. Measured loudness, true peaks "
            "and gains must equal those of the recipe. Inputs are "
            "checked against the SHA-256 of sources.json first. "
            "Nothing is played or shown."
        )
    )
    parser.add_argument(
        "--recipe", type=Path, required=True, help="the round's recipe.json"
    )
    parser.add_argument(
        "--sources", type=Path, required=True, help="the round's sources.json"
    )
    parser.add_argument(
        "--round",
        type=Path,
        required=True,
        help="the round's data folder, which holds the sources",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help=(
            "where the clips go, at the paths the recipe gives; "
            "existing clips are never overwritten"
        ),
    )
    parser.add_argument(
        "--ffmpeg",
        required=True,
        help="ffmpeg executable; ffprobe is taken from the same folder",
    )
    parser.add_argument(
        "--only",
        nargs="+",
        metavar="ID",
        help="rebuild only these clip ids, such as s02, A or a01",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ffmpeg = Path(args.ffmpeg)
    tools = Tools(str(ffmpeg), probe_for(ffmpeg))
    recipe = Recipe(json.loads(args.recipe.read_text(encoding="utf-8")))
    sources = json.loads(args.sources.read_text(encoding="utf-8"))
    clips = recipe.data["clips"]
    if args.only:
        unknown = set(args.only) - {clip["id"] for clip in clips}
        if unknown:
            raise SystemExit(f"no clips with ids {sorted(unknown)} in the recipe")
        clips = [clip for clip in clips if clip["id"] in args.only]
    version = tools.version()
    emit(version)
    if f"version {recipe.data['ffmpeg']}" not in version:
        emit(
            f"the recipe was built with ffmpeg {recipe.data['ffmpeg']}; another version may give other PCM"  # noqa: E501
        )
    check_inputs(clips, sources, args.round)
    present = [
        output
        for clip in clips
        for output in outputs_of(clip)
        if (args.out / output).exists()
    ]
    if present:
        raise SystemExit(f"{args.out} already holds {present}; not overwritten")
    args.out.mkdir(parents=True, exist_ok=True)
    outcomes: list[Outcome] = []
    with tempfile.TemporaryDirectory(dir=args.out, prefix=".stage-") as stage_name:
        stage = Path(stage_name)
        for clip in clips:
            for outcome in BUILDERS[clip["kind"]](
                tools, recipe, clip, args.round, args.out, stage
            ):
                state = "match" if outcome.matches else "DIFFERS"
                emit(
                    f"{state:7} {clip['status']:10} {outcome.output}  pcm md5 {outcome.actual}  {outcome.note}",  # noqa: E501
                    flush=True,
                )
                if not outcome.matches:
                    emit(f"        expected pcm md5 {outcome.expected}", flush=True)
                outcomes.append(outcome)
    differing = [outcome for outcome in outcomes if not outcome.matches]
    emit(
        f"{len(outcomes) - len(differing)} of {len(outcomes)} outputs match the recipe's PCM md5"  # noqa: E501
    )
    sys.exit(1 if differing else 0)


if __name__ == "__main__":
    main()
