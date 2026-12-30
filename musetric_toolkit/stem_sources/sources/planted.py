# ruff: noqa: PLC0415, PLR2004
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, fftconvolve, sosfiltfilt

import musetric_toolkit.stem_sources.rounds.leak_filter as lf
from musetric_toolkit.stem_sources.eyes import pauses
from musetric_toolkit.stem_sources.locations import STEM_PROJECT, catalog, room_path
from musetric_toolkit.stem_sources.output import emit
from musetric_toolkit.stem_sources.rounds.leak_filter_trial import ear_level
from musetric_toolkit.stem_sources.sources.leaks import read

SETTINGS = catalog("sources", "planted")
HERE = STEM_PROJECT / "tools" / "sources"
RATE = 44100
SECONDS = 150
VOICES = (
    (
        SETTINGS.get("voices_1", "unconfigured-voices_1"),
        SETTINGS.get("voices_2", "unconfigured-voices_2"),
    ),
    (
        SETTINGS.get("voices_3", "unconfigured-voices_3"),
        SETTINGS.get("voices_4", "unconfigured-voices_4"),
    ),
    ("018", SETTINGS.get("voices_5", "unconfigured-voices_5")),
    (
        SETTINGS.get("voices_6", "unconfigured-voices_6"),
        SETTINGS.get("voices_7", "unconfigured-voices_7"),
    ),
    (
        SETTINGS.get("voices_8", "unconfigured-voices_8"),
        SETTINGS.get("voices_9", "unconfigured-voices_9"),
    ),
    (
        SETTINGS.get("voices_10", "unconfigured-voices_10"),
        SETTINGS.get("voices_11", "unconfigured-voices_11"),
    ),
)
KINDS = {
    "loud": (35.0, 50.0),
    "soft": (50.0, 60.0),
    "none": (None, None),
    "hiss": (None, 40.0),
    "faint": (None, 50.0),
}
NOISES = tuple(SETTINGS.get("noises", []))
FADE, STROKES, FROM_VOICE = (RATE // 20, 6, 0.45)
SOUNDS = ("breath", "consonant", "voice", "tail")
BANK = pauses.DATA / "first-training" / "cleaner" / "bank"
ROOMS = HERE.parent / "train" / "recorded_rooms.json"


def heard_through(
    wave: np.ndarray, draw: np.random.Generator, length: int
) -> tuple[np.ndarray, dict]:
    rooms = [
        row
        for row in json.loads(ROOMS.read_text(encoding="utf-8"))
        if row["rt_s"] < 0.6
    ]
    room = rooms[int(draw.integers(len(rooms)))]
    echo, rate = sf.read(room_path(room["file"]), dtype="float32", always_2d=True)
    echo = echo[:, room["channels"][0]][
        int(room["sounds"][0] * rate) : int(room["sounds"][1] * rate)
    ]
    if rate != RATE:
        from scipy.signal import resample_poly

        echo = resample_poly(echo, RATE, rate)
    low, late = (float(draw.uniform(150, 400)), float(draw.uniform(0.005, 0.03)))
    made = fftconvolve(wave, echo)[: len(wave)]
    made = sosfiltfilt(butter(1, low, "highpass", fs=RATE, output="sos"), made)
    return (
        lf.moved(made.astype(np.float32), round(late * RATE), length),
        {"room": room["place"], "low_hz": round(low), "late_ms": round(1000 * late, 1)},
    )


def end_to_end(piece: np.ndarray, length: int) -> np.ndarray:
    made, at, turned, edge = (
        np.zeros(length + len(piece), np.float32),
        0,
        False,
        np.sin(np.linspace(0, np.pi / 2, FADE)).astype(np.float32),
    )
    shown = piece.copy()
    shown[:FADE] *= edge
    shown[-FADE:] *= edge[::-1]
    while at < length:
        made[at : at + len(piece)] += shown[::-1] if turned else shown
        at, turned = (at + len(piece) - FADE, not turned)
    return made[:length]


def strokes_of(
    song: str, rows: list[dict], songs: dict, root: Path, draw: np.random.Generator
) -> list[tuple[np.ndarray, dict]]:
    others, found = (
        [
            row
            for row in rows
            if row["song"] != song and row["kind"] in ("click", "knock")
        ],
        [],
    )
    for index in draw.permutation(len(others))[:STROKES]:
        row = others[int(index)]
        wave = read(root / songs[row["song"]]["stems"][row["track"]]["file"]).mean(0)
        begin, end = (
            round((row["from"] - 0.004) * RATE),
            round((row["to"] + 0.012) * RATE),
        )
        piece, edge = (wave[begin:end].copy(), RATE // 500)
        piece[:edge] *= np.linspace(0, 1, edge)
        piece[-edge:] *= np.linspace(1, 0, edge)
        found.append((piece / max(np.abs(wave).max(), 1e-09), row))
    return found


def far_from_voice(
    frames: Path, rows: list[dict], seconds: float
) -> list[tuple[float, float]]:
    with np.load(frames) as track:
        heard = pauses.sung(
            track["level"], track["hz"], track["periodic"], track["lined"]
        )
    for row in rows:
        if row["kind"] in SOUNDS:
            heard[
                round(row["from"] * pauses.FRAMES) : round(row["to"] * pauses.FRAMES)
            ] = True
    near = (
        np.convolve(heard, np.ones(2 * round(FROM_VOICE * pauses.FRAMES) + 1), "same")
        > 0
    )
    return [
        (at, at + 0.1)
        for start, stop in pauses.runs(~near)
        for at in np.arange(
            start / pauses.FRAMES, min(stop / pauses.FRAMES, seconds) - 0.1, 0.7
        )
    ]


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Lays the band of another song through a recorded room, "
            "noise from the pauses of other songs and confirmed "
            "strokes into clean voices, and writes them as a list "
            "of songs beside the truth."
        )
    )
    parser.add_argument("--songs", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--map", type=Path, required=True)
    parser.add_argument("--strokes", type=Path, required=True)
    parser.add_argument(
        "--kinds",
        nargs="+",
        choices=tuple(KINDS),
        default=["loud", "soft", "none"],
        help="hiss and faint lay noise alone, without a leak and without strokes",
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    pauses.idle()
    args.out.mkdir(parents=True, exist_ok=True)
    songs = {
        song["song"]: song
        for song in json.loads(args.songs.read_text(encoding="utf-8"))
    }
    known = [
        json.loads(line) for line in args.map.read_text(encoding="utf-8").splitlines()
    ]
    confirmed, listed, laid, plan, bleed = (
        json.loads(args.strokes.read_text(encoding="utf-8")),
        [],
        [],
        [],
        [],
    )
    for index, (name, band_of) in enumerate(VOICES):
        draw = np.random.default_rng(1810 + index)
        clean = read(args.root / songs[name]["stems"]["dry_lead"]["file"]).mean(0)[
            : SECONDS * RATE
        ]
        length = len(clean)
        band = np.stack(
            [
                lf.moved(one, 0, length)
                for one in read(
                    args.root / songs[band_of]["stems"]["instrumental"]["file"]
                )
            ]
        )
        voice, loud = (lf.voice_of(clean), pauses.noise.loudness(clean))
        sung = ear_level(clean, voice.sings)
        leak, about = heard_through(band.mean(0), draw, length)
        leak *= np.sqrt(sung / ear_level(leak, voice.sings))
        noise = end_to_end(
            np.load(BANK / f"{NOISES[index]}.npy").mean(0).astype(np.float32) / 32767,
            length,
        )
        noise *= np.sqrt(loud / np.square(noise).mean())
        rows = [
            row for row in known if (row["song"], row["track"]) == (name, "dry_lead")
        ]
        free, strokes, places = (
            far_from_voice(
                args.map.with_name("frames") / f"{name}.dry_lead.npz",
                rows,
                length / RATE,
            ),
            np.zeros(length, np.float32),
            [],
        )
        for (piece, row), place in zip(
            strokes_of(name, confirmed, songs, args.root, draw),
            [free[int(at)] for at in draw.permutation(len(free))],
            strict=False,
        ):
            at = round(place[0] * RATE)
            strokes[at : at + len(piece)] += (
                piece
                * np.sqrt(loud)
                * 10 ** (-40 / 20)
                / max(float(np.sqrt(np.square(piece).max() / 4)), 1e-09)
            )
            places.append(
                {
                    "at": place[0] + 0.004,
                    "from": place[0] + 0.004,
                    "to": place[0] + len(piece) / RATE - 0.012,
                    "kind": row["kind"],
                    "db": -40,
                }
            )
        sf.write(args.out / f"{name}-band.flac", band.T, RATE, subtype="PCM_24")
        for kind, (under, noise_under) in ((kind, KINDS[kind]) for kind in args.kinds):
            title = f"{name}-{kind}"
            parts = {
                "clean": clean,
                "leak": leak * 10 ** (-under / 20) if under else 0 * leak,
                "noise": (
                    noise * 10 ** (-noise_under / 20) if noise_under else 0 * noise
                ),
                "strokes": strokes if under else 0 * strokes,
            }
            np.savez(
                args.out / f"{title}.npz",
                **{part: wave.astype(np.float32) for part, wave in parts.items()},
            )
            whole = np.clip(sum(parts.values()), -1, 1)
            sf.write(
                args.out / f"{title}.flac",
                np.stack([whole, whole], 1),
                RATE,
                subtype="PCM_24",
            )
            listed.append(
                {
                    "song": title,
                    "stems": {
                        "dry_lead": {"file": f"{title}.flac"},
                        "instrumental": {"file": f"{name}-band.flac"},
                    },
                }
            )
            laid += [
                {"song": title, "track": "dry_lead", **place}
                for place in places
                if under
            ]
            plan.append({"song": title, "voice": "dry_lead"})
            bleed += (
                [
                    {
                        "song": title,
                        "track": "dry_lead",
                        "source": "instrumental",
                        "delay_ms": about["late_ms"],
                    }
                ]
                if under or not noise_under
                else []
            )
        emit(name, band_of, NOISES[index], about, len(places), "strokes", flush=True)
    for file, rows in (
        ("songs", listed),
        ("strokes", laid),
        ("plan", plan),
        ("bleed", bleed),
    ):
        (args.out / f"{file}.json").write_text(
            json.dumps(rows, indent=1) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
