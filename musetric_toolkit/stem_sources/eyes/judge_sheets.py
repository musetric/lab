# ruff: noqa: PLR2004
from __future__ import annotations

import argparse
import json
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf
from PIL import Image, ImageDraw, ImageFont

from musetric_toolkit.stem_sources.eyes import close_up, pauses
from musetric_toolkit.stem_sources.eyes.close_up import (
    BACK,
    FAINT,
    HIGH_HZ,
    INK,
    LOW_HZ,
    RATE,
    picture,
)
from musetric_toolkit.stem_sources.locations import STEM_PROJECT
from musetric_toolkit.stem_sources.output import emit

HERE = STEM_PROJECT / "tools" / "eyes"
WIDTH, HEIGHT, WAVE, FOOT, HEAD, LEFT, RIGHT = (350, 140, 44, 20, 15, 30, 6)
COLUMNS, EACH = (4, 24)
BESIDE, LONGEST, MARGIN = (0.3, 2.4, 0.15)
REACH_DB, AROUND = (55, 0.06)
RISE_DB, UNDER_LOUD_DB, BEFORE_PARTS, SAME_PARTS = (10.0, 35.0, 24, 20)
TICK, BAND = ((90, 230, 255), (255, 215, 80))


def window(place: dict) -> tuple[float, float]:
    start, end = (place["from"] - BESIDE, place["to"] + BESIDE)
    if end - start > LONGEST:
        middle = (place["from"] + place["to"]) / 2
        start, end = (middle - LONGEST / 2, middle + LONGEST / 2)
    return (start, end)


def cut(path: Path, start: float, end: float) -> np.ndarray:
    first, last = (round(start * RATE), round(end * RATE))
    with sf.SoundFile(path) as file:
        file.seek(min(max(first, 0), len(file)))
        wave = file.read(
            max(0, last - max(first, 0)), dtype="float32", always_2d=True
        ).mean(1)
    wave = np.pad(wave, (max(0, -first), 0))
    return np.pad(wave, (0, max(0, last - first - len(wave))))


def onsets(envelope: np.ndarray) -> list[int]:
    found = []
    for line in envelope.T:
        before = np.array(
            [
                np.median(line[max(0, at - BEFORE_PARTS) : max(1, at - 1)])
                for at in range(len(line))
            ]
        )
        rises = (line - before > RISE_DB) & (line > -UNDER_LOUD_DB)
        for start, stop in pauses.runs(rises):
            found.append(int(start + np.argmax(line[start:stop])))
    kept = []
    for at in sorted(found):
        if not kept or at - kept[-1] > SAME_PARTS:
            kept.append(at)
    return kept


def band_strokes(path: Path, loud: float, start: float, end: float) -> list[float]:
    wave = cut(path, start - 2 * MARGIN, end + MARGIN)
    envelope = pauses.strokes(wave, len(wave) // pauses.HOP, loud).astype("float32")
    times = [
        start - 2 * MARGIN + at / pauses.PARTS / pauses.FRAMES
        for at in onsets(envelope)
    ]
    return [time for time in times if start <= time <= end]


def tile(place: dict, title: str) -> Image.Image:
    font = ImageFont.load_default(11)
    start, end = window(place)
    wave = cut(pauses.DATA / place["file"], start - MARGIN, end + MARGIN)
    level = close_up.close(wave, MARGIN, MARGIN + end - start, WIDTH, HEIGHT)
    scale = WIDTH / (end - start)
    first, last = (
        max(0, round((time - start) * scale))
        for time in (place["from"] - AROUND, place["to"] + AROUND)
    )
    top = float(np.percentile(level[:, first : max(last, first + 1)], 99.5)) + 3
    image = Image.new("RGB", (LEFT + WIDTH + RIGHT, HEAD + HEIGHT + WAVE + FOOT), BACK)
    draw = ImageDraw.Draw(image)
    colour = np.clip((level - top + REACH_DB) / REACH_DB, 0, 1) * (
        len(picture.HEAT) - 1
    )
    image.paste(
        Image.fromarray(
            np.stack(
                [
                    np.interp(
                        colour,
                        range(len(picture.HEAT)),
                        [each[channel] for each in picture.HEAT],
                    )
                    for channel in range(3)
                ],
                -1,
            ).astype("uint8")
        ),
        (LEFT, HEAD),
    )
    draw.text((LEFT, 0), title, INK, font)
    for pitch in close_up.MARKS_HZ:
        y = HEAD + HEIGHT * (1 - np.log(pitch / LOW_HZ) / np.log(HIGH_HZ / LOW_HZ))
        draw.text(
            (0, y - 6),
            f"{pitch // 1000}k" if pitch >= 1000 else str(pitch),
            FAINT,
            font,
        )
        draw.line((LEFT - 4, y, LEFT, y), FAINT)
    edges = np.clip(
        np.linspace(MARGIN, MARGIN + end - start, WIDTH + 1) * RATE, 0, len(wave) - 1
    ).astype(int)
    highest, lowest = (
        np.maximum.reduceat(wave, edges[:-1]),
        np.minimum.reduceat(wave, edges[:-1]),
    )
    size = max(
        float(np.abs(wave[edges[first] : edges[min(last, WIDTH)] + 1]).max(initial=0)),
        1e-06,
    )
    middle, half = (HEAD + HEIGHT + WAVE / 2, WAVE / 2 - 2)
    for x in range(WIDTH):
        high, low = (
            float(np.clip(value / size, -1, 1)) * half
            for value in (highest[x], lowest[x])
        )
        draw.line((LEFT + x, middle - high, LEFT + x, middle - low), (90, 170, 120))
    for time in (
        (place["from"], place["to"])
        if place["to"] - place["from"] > 0.04
        else ((place["from"] + place["to"]) / 2,)
    ):
        x = LEFT + (time - start) * scale
        draw.line((x, HEAD - 5, x, HEAD - 1), TICK, 2)
        draw.line((x, HEAD + HEIGHT - 3, x, HEAD + HEIGHT + 3), TICK, 2)
    floor = HEAD + HEIGHT + WAVE + 2
    if place.get("band"):
        draw.line((LEFT, floor + 5, LEFT + WIDTH, floor + 5), (90, 80, 40))
        for time in band_strokes(
            pauses.DATA / place["band"], place["band_loud"], start, end
        ):
            x = LEFT + (time - start) * scale
            draw.line((x, floor, x, floor + 5), BAND, 2)
    else:
        draw.text((LEFT + WIDTH - 40, floor - 1), "no band", FAINT, font)
    step = 0.1 if end - start <= 1.0 else 0.2
    for index in range(int((end - start) / step) + 1):
        x = LEFT + index * step * scale
        draw.line((x, floor + 6, x, floor + 9), INK)
        if index % 2 == 0:
            draw.text((x + 2, floor + 5), f"{index * step:.1f}", FAINT, font)
    return image


def drawn(task: tuple[list[dict], Path]) -> str:
    pauses.idle()
    places, out = task
    close_up.sheet([tile(place, str(place["tile"])) for place in places], COLUMNS).save(
        out
    )
    return out.name


def spread(places: list[dict], seed: int) -> list[dict]:
    draw, songs, out = (random.Random(seed), {}, [])  # noqa: S311
    for place in places:
        songs.setdefault(place["song"], []).append(place)
    for own in songs.values():
        draw.shuffle(own)
    while songs:
        order = sorted(songs)
        draw.shuffle(order)
        for song in order:
            out.append(songs[song].pop())
            if not songs[song]:
                del songs[song]
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Lay places of voices on numbered sheets for eyes that "
            "know nothing of them: spectrogram over wave, the "
            "strokes of the band below, no name of song or kind. "
            "The key goes elsewhere."
        )
    )
    parser.add_argument(
        "places",
        type=Path,
        help="lines with song, track, file, from, to and whatever the key shall keep",
    )
    parser.add_argument("songs", type=Path)
    parser.add_argument("--name", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument(
        "--apart",
        nargs="*",
        default=(),
        help="songs that go on sheets of their own at the end",
    )
    parser.add_argument("--sheets", type=Path, required=True)
    parser.add_argument("--key", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    pauses.idle()
    places = [
        json.loads(line)
        for line in args.places.read_text(encoding="utf-8").splitlines()
    ]
    bands = {
        song["song"]: song["stems"]["instrumental"]["file"]
        for song in json.loads(args.songs.read_text(encoding="utf-8"))
        if "instrumental" in song["stems"]
    }
    louds = {}
    for song in sorted({place["song"] for place in places} & set(bands)):
        louds[song] = float(
            pauses.noise.loudness(
                sf.read(pauses.DATA / bands[song], dtype="float32", always_2d=True)[
                    0
                ].mean(1)
            )
        )
    args.sheets.mkdir(parents=True, exist_ok=True)
    key, tasks, tile_number, sheet_number = ([], [], 0, 0)
    for apart in (False, True):
        own = spread(
            [place for place in places if (place["song"] in args.apart) == apart],
            args.seed,
        )
        for first in range(0, len(own), EACH):
            sheet_number += 1
            name = f"{args.name}-{('apart-' if apart else '')}{sheet_number:02d}.png"
            some = []
            for place in own[first : first + EACH]:
                tile_number += 1
                some.append(
                    {
                        **place,
                        "tile": tile_number,
                        "sheet": name,
                        **(
                            {
                                "band": bands[place["song"]],
                                "band_loud": louds[place["song"]],
                            }
                            if place["song"] in bands
                            else {}
                        ),
                    }
                )
            key += some
            tasks.append((some, args.sheets / name))
    args.key.parent.mkdir(parents=True, exist_ok=True)
    args.key.write_text(
        "[\n" + ",\n".join(json.dumps(place) for place in key) + "\n]\n",
        encoding="utf-8",
    )
    emit(len(key), "places,", len(tasks), "sheets", flush=True)
    with ProcessPoolExecutor(args.jobs) as pool:
        for name in pool.map(drawn, tasks):
            emit(name, flush=True)


if __name__ == "__main__":
    main()
