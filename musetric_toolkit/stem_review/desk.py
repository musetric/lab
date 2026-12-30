# ruff: noqa: PLR0913, PLR2004
import argparse
import base64
import io
import itertools
import json
import re
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from PIL import Image, ImageDraw, ImageFont
from scipy.signal import butter, resample_poly, sosfiltfilt, stft

BANDS = (20, 40, 80, 150, 300, 600, 1200, 2400, 4800, 9600, 16000, 20000)
KINDS = (
    "hiss",
    "hum",
    "rumble",
    "device-noise",
    "click",
    "knock",
    "handling",
    "headphones-band",
    "headphones-metronome",
    "headphones-voice",
    "breath",
    "mouth",
    "clipping",
    "distortion",
    "bad-cut",
    "gate",
    "filter-or-coding",
    "cleaning-scar",
    "effect-in-dry",
    "other-voice",
    "voice-in-band",
    "instrument-in-voice",
    "wrong-role",
    "wrong-place",
    "silent",
    "network-fault",
    "other",
)
SEEN_DB, WIDE, HIGH, LONGEST_HEARD_S = 90, 1400, 300, 60
SHORTEST_WINDOW_MS, LONGEST_WINDOW_MS = 1, 400
COLOURS = np.array(
    [
        (0, 0, 4),
        (31, 12, 72),
        (85, 15, 109),
        (136, 34, 106),
        (186, 54, 85),
        (227, 89, 51),
        (249, 140, 10),
        (249, 201, 50),
        (252, 255, 164),
    ],
    float,
)


def text(value: object) -> dict:
    return {
        "type": "text",
        "text": (
            value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
        ),
    }


class Desk:
    def __init__(self, pack: Path, reports: Path) -> None:
        self.pack, self.reports = pack, reports
        self.marks = reports / "marks.jsonl"
        self.notes = (
            json.loads(notes.read_text(encoding="utf-8"))
            if (notes := pack / "our-notes.json").exists()
            else None
        )

    def path(self, track: str) -> Path:
        found = (self.pack / f"{track}.flac").resolve()
        if not found.is_relative_to(self.pack.resolve()) or not found.is_file():
            raise ValueError(f"no track {track}")
        return found

    def wave(
        self, tracks: str, start: float, end: float | None
    ) -> tuple[np.ndarray, int]:
        total, rate, parts = None, 0, re.split(r"\s+([+-])\s+", f" + {tracks.strip()}")
        for sign, name in zip(parts[1::2], parts[2::2], strict=False):
            with sf.SoundFile(self.path(name)) as file:
                rate = file.samplerate
                file.seek(min(len(file), max(0, round(start * rate))))
                wave = file.read(
                    -1 if end is None else max(0, round((end - start) * rate)),
                    dtype="float64",
                    always_2d=True,
                )
            wave = -wave if sign == "-" else wave
            total = wave if total is None else total[: len(wave)] + wave[: len(total)]
        if total is None or len(total) < rate // 20:
            raise ValueError("nothing there: look at the length in list_tracks")
        return total, rate

    def list_tracks(self) -> list[dict]:
        about = json.loads((self.pack / "about.json").read_text(encoding="utf-8"))
        rows = []
        for file in sorted(self.pack.rglob("*.flac")):
            name = file.relative_to(self.pack).with_suffix("").as_posix()
            rows.append(f"{name}  {sf.info(file).duration:.1f} s")
        return [
            text(about["text"] + "\n\nTracks:\n" + "\n".join(rows) + self.written())
        ]

    def written(self) -> str:
        if not self.reports.exists():
            return ""
        reports = [
            f"report {file.stem}, {file.stat().st_size} bytes"
            for file in sorted(self.reports.glob("*.md"))
        ]
        songs = (
            [
                json.loads(line)["song"]
                for line in self.marks.read_text(encoding="utf-8").splitlines()
            ]
            if self.marks.exists()
            else []
        )
        marks = [
            f"{songs.count(song)} marks in {song}" for song in dict.fromkeys(songs)
        ]
        return (
            "\n\nYou were interrupted in an earlier sitting. It had written: "
            + "; ".join(reports + marks)
            + ". read_own gives them back. Go on from there."
            if reports or marks
            else ""
        )

    def read_own(self, name: str) -> list[dict]:
        if name.startswith("marks "):
            song = name.removeprefix("marks ")
            lines = (
                self.marks.read_text(encoding="utf-8").splitlines()
                if self.marks.exists()
                else []
            )
            return [
                text(
                    "\n".join(
                        line for line in lines if json.loads(line)["song"] == song
                    )
                )
            ]
        if name not in {file.stem for file in self.reports.glob("*.md")}:
            raise ValueError(f"no report {name}")
        return [text((self.reports / f"{name}.md").read_text(encoding="utf-8"))]

    def hear(
        self,
        tracks: str,
        start: float = 0,
        end: float | None = None,
        gain_db: float | None = None,
        from_hz: float = 0,
        to_hz: float = 0,
        side: str = "middle",
    ) -> list[dict]:
        end = min(
            start + LONGEST_HEARD_S, end if end is not None else start + LONGEST_HEARD_S
        )
        wave, rate = self.wave(tracks, start, end)
        two = wave if wave.shape[1] > 1 else np.repeat(wave, 2, 1)
        mono = {
            "middle": two.mean(1),
            "left": two[:, 0],
            "right": two[:, 1],
            "sides": (two[:, 0] - two[:, 1]) / 2,
        }[side]
        for edge, kind in ((from_hz, "highpass"), (to_hz, "lowpass")):
            if edge:
                mono = sosfiltfilt(butter(6, edge, kind, fs=rate, output="sos"), mono)
        level = 10 * np.log10(np.square(mono).mean() + 1e-20)
        peak = 20 * np.log10(np.abs(mono).max() + 1e-10)
        gain = min(-20 - level, -1 - peak) if gain_db is None else gain_db
        heard = mono * 10 ** (gain / 20)
        clipped = float((np.abs(heard) > 1).mean())
        buffer = io.BytesIO()
        sf.write(
            buffer,
            np.clip(resample_poly(heard, 160, 147) if rate == 44100 else heard, -1, 1),
            48000 if rate == 44100 else rate,
            format="WAV",
            subtype="PCM_16",
        )
        told = (
            f"{tracks} {start:.2f}-{start + len(mono) / rate:.2f} s, {side}; as stored: mean {level:.1f} dBFS, peak {peak:.1f}; played {gain:+.1f} dB"  # noqa: E501
            + (
                f"; {clipped:.1%} of the samples clip, use less gain"
                if clipped > 1e-4
                else ""
            )
        )
        return [
            text(told),
            {
                "type": "audio",
                "data": base64.b64encode(buffer.getvalue()).decode(),
                "mimeType": "audio/wav",
            },
        ]

    def see(
        self,
        tracks: list[str],
        start: float = 0,
        end: float | None = None,
        from_hz: float = 20,
        to_hz: float = 16000,
        top_db: float | None = None,
        scale: str = "log",
        window_ms: float | None = None,
    ) -> list[dict]:
        tracks = tracks[:5]
        margin = LONGEST_WINDOW_MS / 2000
        early = max(0, start - margin)
        waves = {
            name: self.wave(name, early, None if end is None else end + margin)
            for name in tracks
        }
        length = max(len(wave) / rate for wave, rate in waves.values()) - (
            start - early
        )
        length = length if end is None else min(length, end - start)
        if length < 0.05:
            raise ValueError("nothing there: look at the length in list_tracks")
        grids, to_hz = [], min(to_hz, 21000)
        size = (
            8192 if to_hz <= 1500 else 4096 if end is None or end - start > 4 else 2048
        )
        if (
            window_ms is not None
            and not SHORTEST_WINDOW_MS <= window_ms <= LONGEST_WINDOW_MS
        ):
            raise ValueError(
                f"window_ms from {SHORTEST_WINDOW_MS} to {LONGEST_WINDOW_MS}"
            )
        rows = (
            np.geomspace(max(from_hz, 10), to_hz, HIGH)
            if scale == "log"
            else np.linspace(from_hz, to_hz, HIGH)
        )[::-1]
        for name in tracks:
            wave, rate = waves[name]
            size = size if window_ms is None else 2 * round(window_ms * rate / 2000)
            first, shown = round((start - early) * rate), round(length * rate)
            mono = np.pad(wave.mean(1), (0, max(0, first + shown - len(wave)) + size))
            step = min(
                size // 2,
                max(1 if window_ms is not None else 64, int(shown / WIDE / 1.5)),
            )
            hertz, _, cells = stft(mono, rate, "hann", size, size - step)
            power = np.abs(cells) ** 2
            columns = (np.linspace(first, first + shown, WIDE + 1) / step).astype(int)
            power = np.stack(
                [
                    power[:, a : max(a + 1, b)].max(1)
                    for a, b in itertools.pairwise(columns)
                ],
                1,
            )
            at = np.interp(rows, hertz, np.arange(len(hertz)))
            low = np.minimum(at.astype(int), len(hertz) - 2)
            level = 10 * np.log10(power + 1e-20)
            grids.append(
                level[low] + (level[low + 1] - level[low]) * (at - low)[:, None]
            )
        top = max(grid.max() for grid in grids) if top_db is None else top_db
        font, small = ImageFont.truetype("arial.ttf", 18), ImageFont.truetype(
            "arial.ttf", 14
        )
        sheet = Image.new("RGB", (WIDE + 70, len(grids) * (HIGH + 52)), (18, 22, 26))
        draw = ImageDraw.Draw(sheet)
        marks = [
            hz
            for hz in (
                20,
                30,
                50,
                100,
                200,
                300,
                500,
                1000,
                2000,
                3000,
                5000,
                8000,
                10000,
                12000,
                16000,
                20000,
            )
            if from_hz <= hz <= to_hz
        ]
        beat = next(
            gap
            for gap in (0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 20, 30, 60)
            if length / gap <= 16
        )
        for number, (name, grid) in enumerate(zip(tracks, grids, strict=False)):
            top_of = number * (HIGH + 52) + 28
            draw.text(
                (60, top_of - 24),
                f"{name}    colours from {top - SEEN_DB:.0f} to {top:.0f} dB",
                font=font,
                fill=(235, 235, 235),
            )
            shade = np.clip((grid - top + SEEN_DB) / SEEN_DB, 0, 1) * (len(COLOURS) - 1)
            picture = np.stack(
                [
                    np.interp(shade, np.arange(len(COLOURS)), COLOURS[:, c])
                    for c in range(3)
                ],
                -1,
            ).astype(np.uint8)
            sheet.paste(Image.fromarray(picture), (60, top_of))
            for hz in marks:
                draw.text(
                    (4, top_of + int(np.argmin(np.abs(rows - hz))) - 8),
                    str(hz),
                    font=small,
                    fill=(180, 180, 180),
                )
            for second in np.arange(np.ceil(start / beat) * beat, start + length, beat):
                x = 60 + int((second - start) / length * WIDE)
                draw.line(
                    (x, top_of + HIGH, x, top_of + HIGH + 5), fill=(180, 180, 180)
                )
                draw.text(
                    (x + 2, top_of + HIGH + 4),
                    f"{second:g}",
                    font=small,
                    fill=(180, 180, 180),
                )
        buffer = io.BytesIO()
        sheet.quantize(160, dither=Image.Dither.NONE).save(buffer, "PNG")
        return [
            text(
                f"seconds along the bottom, hertz on the left ({scale}); all panels share one scale of colours"  # noqa: E501
            ),
            {
                "type": "image",
                "data": base64.b64encode(buffer.getvalue()).decode(),
                "mimeType": "image/png",
            },
        ]

    def measure(
        self, tracks: list[str], start: float = 0, end: float | None = None
    ) -> list[dict]:
        lines = [
            (
                "dB per band: quietest tenth of the moments / middle / "
                "loudest tenth, frames of 93 ms"
            )
        ]
        for name in tracks[:8]:
            wave, rate = self.wave(name, start, end)
            hertz, _, cells = stft(wave.mean(1), rate, "hann", 4096, 2048)
            power, row = np.abs(cells) ** 2, []
            for low, high in itertools.pairwise(BANDS):
                level = 10 * np.log10(
                    power[(hertz >= low) & (hertz < high)].sum(0) + 1e-20
                )
                row.append(
                    f"{low}-{high} Hz "
                    + "/".join(
                        f"{value:.0f}" for value in np.quantile(level, (0.1, 0.5, 0.9))
                    )
                )
            lines.append(f"{name}: " + "; ".join(row))
        return [text("\n".join(lines))]

    def mark(
        self,
        song: str,
        track: str,
        start: float,
        end: float,
        kind: str,
        words: str,
        known_by: list[str],
        sure: float,
        level_db: float | None = None,
        against: str | None = None,
        harm: int | None = None,
    ) -> list[dict]:
        duration = sf.info(self.path(f"{song}/{track}")).duration
        if kind not in KINDS:
            raise ValueError(f"kind is one of {', '.join(KINDS)}")
        if (
            not 0 <= start < end <= duration
            or not 0 <= sure <= 100
            or not set(known_by) <= {"ear", "eye", "measured"}
            or not known_by
        ):
            raise ValueError(
                "start before end, sure from 0 to 100, known_by of ear, "
                "eye and measured"
            )
        self.reports.mkdir(parents=True, exist_ok=True)
        with self.marks.open("a", encoding="utf-8", newline="\n") as file:
            file.write(
                json.dumps(
                    {
                        "song": song,
                        "track": track,
                        "from": start,
                        "to": end,
                        "kind": kind,
                        "words": words,
                        "known_by": known_by,
                        "sure": sure,
                        "level_db": level_db,
                        "against": against,
                        "harm": harm,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
        return [text("marked")]

    def our_notes(self, song: str) -> list[dict]:
        if not (self.reports / f"{song}.md").exists():
            raise ValueError(
                f'write your own report "{song}" first, so that our words do not lead your ear'  # noqa: E501
            )
        return [
            text(
                "\n".join(
                    self.notes.get(song) or ["we have written nothing of this song"]
                )
            )
        ]

    def write_report(self, name: str, markdown: str) -> list[dict]:
        if not re.fullmatch(r"[a-z0-9-]{3,60}", name):
            raise ValueError("a name of small letters, digits and dashes")
        self.reports.mkdir(parents=True, exist_ok=True)
        (self.reports / f"{name}.md").write_text(
            markdown.rstrip() + "\n", encoding="utf-8", newline="\n"
        )
        return [
            text(
                f"written, {len(markdown.split())} words; calling it again with the same name writes it anew"  # noqa: E501
            )
        ]

    def tools(self) -> list[dict]:
        track = {
            "type": "string",
            "description": (
                "a track of list_tracks; a sum or a difference is "
                'written with + and -, with spaces: "song/lead + '
                'song/fx", "song/mix - song/band"'
            ),
        }
        many = {"type": "array", "items": track}
        start, end = {"type": "number", "description": "seconds"}, {
            "type": "number",
            "description": "seconds; the end of the track if left out",
        }
        listed = [
            (
                "list_tracks",
                "What lies on the desk: what the tracks are and how long each is.",
                {},
                [],
            ),
            (
                "hear",
                f"Plays a stretch of a track to you, at most {LONGEST_HEARD_S} s. Without gain_db it is brought to a usual loudness, which also raises noise that is very quiet as stored; the answer tells the level as stored and the gain, so judge how loud a thing really is by these. With from_hz and to_hz only a range is heard.",  # noqa: E501
                {
                    "tracks": track,
                    "start": start,
                    "end": end,
                    "gain_db": {"type": "number"},
                    "from_hz": {"type": "number"},
                    "to_hz": {"type": "number"},
                    "side": {
                        "type": "string",
                        "enum": ["middle", "left", "right", "sides"],
                    },
                },
                ["tracks"],
            ),
            (
                "see",
                (
                    "Spectrograms of up to five tracks over the same "
                    "stretch, one under the other, in one scale of colours, "
                    "90 dB deep. Zoom by a short stretch and a narrow range "
                    "of hertz. A lower top_db brings out what is quiet. "
                    "window_ms sets the length of the window: a few "
                    "milliseconds show every opening of the vocal folds as "
                    "an upright line, 100 and more part the overtones; left "
                    "out, it is 46 to 186."
                ),
                {
                    "tracks": many,
                    "start": start,
                    "end": end,
                    "from_hz": {"type": "number"},
                    "to_hz": {"type": "number"},
                    "top_db": {"type": "number"},
                    "scale": {"type": "string", "enum": ["log", "linear"]},
                    "window_ms": {
                        "type": "number",
                        "description": "milliseconds, 1 to 400",
                    },
                },
                ["tracks"],
            ),
            (
                "measure",
                "Levels in eleven bands from 20 Hz to 20 kHz.",
                {"tracks": many, "start": start, "end": end},
                ["tracks"],
            ),
            (
                "mark",
                (
                    "Writes down one find: a place in one track and what is "
                    "there. Many small marks are better than one vague one."
                ),
                {
                    "song": {"type": "string"},
                    "track": {
                        "type": "string",
                        "description": "the name within the song, such as dry_lead",
                    },
                    "start": start,
                    "end": {"type": "number"},
                    "kind": {"type": "string", "enum": list(KINDS)},
                    "words": {
                        "type": "string",
                        "description": "what it is, with hertz where it matters",
                    },
                    "known_by": {
                        "type": "array",
                        "items": {"type": "string", "enum": ["ear", "eye", "measured"]},
                    },
                    "sure": {"type": "number", "description": "percent"},
                    "level_db": {
                        "type": "number",
                        "description": "its own level as stored, dBFS",
                    },
                    "against": {
                        "type": "string",
                        "description": (
                            "against what belongs there, such as -35 dB under the "
                            "singing"
                        ),
                    },
                    "harm": {
                        "type": "integer",
                        "description": "0 none to 10 ruins this place as a teacher",
                    },
                },
                ["song", "track", "start", "end", "kind", "words", "known_by", "sure"],
            ),
            (
                "read_own",
                (
                    "Gives back what you have written: a report by its "
                    'name, or "marks <song>" for the marks of a song.'
                ),
                {"name": {"type": "string"}},
                ["name"],
            ),
            (
                "write_report",
                "Writes your report, in Markdown and in English, to a file of its own.",
                {"name": {"type": "string"}, "markdown": {"type": "string"}},
                ["name", "markdown"],
            ),
        ]
        if self.notes is not None:
            listed.append(
                (
                    "our_notes",
                    (
                        "What we have written of a song: the owner's words by "
                        "ear and our marks. It opens only after your own report "
                        "of that song is written."
                    ),
                    {"song": {"type": "string"}},
                    ["song"],
                )
            )
        return [
            {
                "name": name,
                "description": told,
                "inputSchema": {
                    "type": "object",
                    "properties": fields,
                    "required": needed,
                },
                "annotations": {
                    "readOnlyHint": name not in {"mark", "write_report"},
                    "openWorldHint": False,
                },
            }
            for name, told, fields, needed in listed
        ]

    def answer(self, message: dict) -> dict:
        method, params = message["method"], message.get("params") or {}
        if method == "initialize":
            return {
                "protocolVersion": params.get("protocolVersion", "2025-06-18"),
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "desk", "version": "1"},
            }
        if method == "tools/list":
            return {"tools": self.tools()}
        if method == "tools/call":
            if params["name"] not in {tool["name"] for tool in self.tools()}:
                raise KeyError(params["name"])
            try:
                return {
                    "content": getattr(self, params["name"])(
                        **(params.get("arguments") or {})
                    )
                }
            except Exception as error:
                return {
                    "isError": True,
                    "content": [text(f"{type(error).__name__}: {error}")],
                }
        return {}


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "A desk for a consultant who listens and looks: a "
            "server of the Model Context Protocol over stdin and "
            "stdout that plays stretches of the tracks of one "
            "folder, draws and measures them, takes reports and "
            "keeps track of listening marks. It reads nothing "
            "else and writes nothing but the reports."
        )
    )
    parser.add_argument(
        "--pack",
        type=Path,
        required=True,
        help="the folder with the tracks and about.json",
    )
    parser.add_argument("--reports", type=Path, required=True)
    parser.add_argument(
        "--log", type=Path, help="where the calls are written down, without the sound"
    )
    args = parser.parse_args()
    desk = Desk(args.pack, args.reports)
    sys.stdin.reconfigure(encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8", newline="\n")
    for line in sys.stdin:
        if not line.strip():
            continue
        message = json.loads(line)
        if "id" not in message:
            continue
        if args.log and message["method"] == "tools/call":
            called = {
                "name": message["params"]["name"],
                "arguments": {
                    key: value
                    for key, value in (message["params"].get("arguments") or {}).items()
                    if key != "markdown"
                },
            }
            with args.log.open("a", encoding="utf-8", newline="\n") as log:
                log.write(json.dumps(called, ensure_ascii=False) + "\n")
        print(  # noqa: T201
            json.dumps(
                {"jsonrpc": "2.0", "id": message["id"], "result": desk.answer(message)},
                ensure_ascii=False,
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
