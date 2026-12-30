# ruff: noqa: PLR0913, PLR2004
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from musetric_toolkit.stem_sources.clean.beside import give_way
from musetric_toolkit.stem_sources.clean.noise_laid import (
    ASSETS,
    BAND,
    BREATH,
    DATA,
    GATE_STEP,
    LISTS,
    LOW_END,
    SOLO,
    VOICE,
    from_hertz,
)
from musetric_toolkit.stem_sources.clean.sounds import read
from musetric_toolkit.stem_sources.locations import STEM_PROJECT, catalog
from musetric_toolkit.stem_sources.output import emit
from musetric_toolkit.stem_training.examples import FULL
from musetric_toolkit.stem_training.song_unet import RATE

SETTINGS = catalog("clean", "guaranteed")
ROOT = STEM_PROJECT
if __name__ == "__main__":
    give_way()
OPERA, BREATHS = (
    ASSETS / "zenodo.org" / "records-3628247",
    ASSETS / "zenodo.org" / "records-3841039",
)
WITHOUT_HUM = DATA / "first-training" / "cleaner" / "opera-without-hum"
MADE = DATA / "first-training" / "cleaner" / "heard-clean"
MOMENT, HEARD_DB, OPEN_DB = (RATE // 50, -45.0, -120.0)
BEFORE_S, AFTER_S, JOINED_S, SHORTEST_S, LONGEST_REST_S, EDGE_S = (
    0.1,
    0.2,
    0.3,
    0.15,
    1.5,
    0.02,
)
PEAK = 0.7
PLAYERS = (
    ("Verdi", "learning", "horn", "HO4", 110),
    ("Verdi", "learning", "oboe", "OB1", 180),
    ("Verdi", "learning", "trumpet", "TRP2", 150),
    ("Donizetti", "testing", "horn", "HR_2", 120),
    ("Verdi", "testing", "clarinet", "CLA1", 130),
)
SINGERS = (
    *((f"CORO_{at:02d}", 170) for at in (1, 3, 4, 5, 6, 10, 13, 14)),
    *((f"CORO_{at:02d}", 100) for at in (20, 21, 22, 23, 24)),
    ("SOPRANO_COLORITURA", 200),
)
ALONE = (
    ("Donizetti_CORO_25", "man of the choir", 100, 0, 1, "testing"),
    ("Donizetti_BARITONO", "baritone, first half", 90, 0, 0.5, "learning"),
    ("Donizetti_BARITONO", "baritone, second half", 90, 0.5, 1, "testing"),
)
HUM_STAYS_S = {"Verdi_CLA1": ((0, 2), (44, 47)), "Verdi_OB1": ((2, 4.5),)}
HUM_FROM_HZ = 170
HUM = (
    ("Verdi_CLA1", "learning", ((2.4, 4.7), (0.3, 1.8))),
    ("Verdi_CLA1", "testing", ((18.9, 20.6),)),
    ("Donizetti_HR_2", "learning", ((77.8, 79.9), (159.5, 161.2), (170.2, 171.0))),
    ("Donizetti_SOPRANO_COLORITURA", "learning", ((77.8, 79.8), (89.0, 90.4))),
    ("Donizetti_CORO_20", "learning", ((88.9, 90.6),)),
)
CHOIRS = 6
OURS = (
    (
        BAND,
        SETTINGS.get("ours_1", "unconfigured-ours_1"),
        "instrumental",
        "learning",
        0,
    ),
    (
        BAND,
        SETTINGS.get("ours_2", "unconfigured-ours_2"),
        "instrumental",
        "learning",
        0,
    ),
    (BAND, SETTINGS.get("ours_3", "unconfigured-ours_3"), "instrumental", "testing", 0),
    (SOLO, "piano-living", "piano, keys", "learning", 0),
    (
        SOLO,
        SETTINGS.get("ours_4", "unconfigured-ours_4"),
        "every hair - fretless bass",
        "learning",
        0,
    ),
    (
        SOLO,
        SETTINGS.get("ours_5", "unconfigured-ours_5"),
        "every hair - main guitar",
        "learning",
        0,
    ),
    (SOLO, SETTINGS.get("ours_6", "unconfigured-ours_6"), "lead guitar", "learning", 0),
)
MORE_OF_OURS = (
    (
        SETTINGS.get("more_of_ours_7", "unconfigured-more_of_ours_7"),
        "synthesizer bass",
        "learning",
        (
            "round-5/originals/acantilados/ACANTILADOS/ACANTILADOS/"
            "132BPM 1-- BAJO SYNTH.wav"
        ),
    ),
    (
        SETTINGS.get("more_of_ours_8", "unconfigured-more_of_ours_8"),
        "bass",
        "testing",
        SETTINGS.get("more_of_ours_9", "unconfigured-more_of_ours_9"),
    ),
    (
        SETTINGS.get("more_of_ours_10", "unconfigured-more_of_ours_10"),
        "bass drum",
        "learning",
        "round-2/originals/stems_mixed_dry/03 Karma/drums_kick.wav",
    ),
)
LOW_ENDS = (
    (
        SETTINGS.get("low_ends_11", "unconfigured-low_ends_11"),
        "dry_lead",
        SETTINGS.get("low_ends_12", "unconfigured-low_ends_12"),
        100,
        (148, 163),
    ),
    (
        SETTINGS.get("low_ends_13", "unconfigured-low_ends_13"),
        "voices",
        SETTINGS.get("low_ends_14", "unconfigured-low_ends_14"),
        70,
        (74, 89),
    ),
    (
        SETTINGS.get("low_ends_15", "unconfigured-low_ends_15"),
        "voices",
        SETTINGS.get("low_ends_16", "unconfigured-low_ends_16"),
        60,
        (99, 114),
    ),
)
LOW_FROM_HZ, LOUD_SINGING_DB, OVER_THE_REST_DB = (18, -15, 20)
SEEN = (
    "dark between the partials and under them where it "
    "plays loudest, and called clean by the listener by ear "
    "on 2026-12-29"
)
NOT_TICKED, NOT_TICKED_CLEAN = (
    (
        "dark between the partials and under them where it "
        "plays loudest; the listener heard it on 2026-12-29 on "
        "the page of round 37, ticked a strange sound from "
        "headphones and not clean, wrote of a quiet steady hum "
        "as of the mains, and has not heard it since"
    ),
    ("man of the choir",),
)
LEARNING_READERS = 15


def levels_of(wave: torch.Tensor) -> tuple[torch.Tensor, float]:
    moments = (
        wave[:, : wave.shape[1] // MOMENT * MOMENT]
        .square()
        .mean(0)
        .view(-1, MOMENT)
        .mean(1)
    )
    loud = torch.quantile(moments[moments > moments.max() * 0.0001], 0.95)
    return (10 * torch.log10(moments / loud + 1e-20), float(loud))


def stretches(level: torch.Tensor) -> list[tuple[int, int]]:
    heard = np.flatnonzero(level.numpy() > HEARD_DB)
    found: list[list[int]] = []
    for at in heard:
        if found and at - found[-1][1] <= round(JOINED_S * 50):
            found[-1][1] = int(at)
        else:
            found.append([int(at), int(at)])
    before, after = (round(BEFORE_S * 50), round(AFTER_S * 50))
    return [
        (max(0, first - before) * MOMENT, (last + 1 + after) * MOMENT)
        for first, last in found
        if last + 1 - first >= round(SHORTEST_S * 50)
    ]


def own_noise(level: torch.Tensor) -> float | None:
    rest = level[(level > OPEN_DB) & (level < HEARD_DB)]
    return round(float(torch.quantile(rest, 0.25)), 1) if len(rest) >= 25 else None


def cut_out(
    wave: torch.Tensor, found: list[tuple[int, int]]
) -> list[tuple[torch.Tensor, float]]:
    pieces, edge = ([], round(EDGE_S * RATE))
    rise = torch.linspace(0, 1, edge)
    for index, (first, last) in enumerate(found):
        piece = wave[:, first:last].clone()
        piece[:, :edge] *= rise
        piece[:, -edge:] *= rise.flip(0)
        rest = (
            (found[index + 1][0] - last) / RATE
            if index + 1 < len(found)
            else LONGEST_REST_S
        )
        pieces.append((piece, float(np.clip(rest, 0, LONGEST_REST_S))))
    return pieces


def joined(pieces: list[tuple[torch.Tensor, float]]) -> torch.Tensor:
    return torch.cat(
        [
            part
            for piece, rest in pieces
            for part in (piece, piece.new_zeros(len(piece), round(rest * RATE)))
        ],
        1,
    )


def written(name: str, wave: torch.Tensor) -> tuple[str, float]:
    path = MADE / f"{name}.npy"
    wave = wave * PEAK / wave.abs().max()
    np.save(path, (wave * FULL).round().to(torch.int16).numpy())
    return (str(path).replace("\\", "/"), round(wave.shape[1] / RATE, 1))


def recorded(folder: Path, name: str) -> Path:
    return next(
        path
        for ending in ("", "-006", "_-006")
        for path in folder.glob(f"**/{name}{ending}.wav")
    )


def heard_in(
    path: Path, lowest: float
) -> tuple[torch.Tensor, list[tuple[int, int]], float, float | None]:
    wave = from_hertz(read(path).mean(0, keepdim=True), lowest)
    for first, last in next(
        (times for name, times in HUM_STAYS_S.items() if path.stem.startswith(name)), ()
    ):
        wave[:, round(first * RATE) : round(last * RATE)] = 0
    level, loud = levels_of(wave)
    return (wave, stretches(level), loud, own_noise(level))


def row_of(
    kind: str,
    song: str,
    track: str,
    half: str,
    file: str,
    seconds: float,
    own: float | None,
    why: str,
    **more,
) -> dict:
    return {
        "kind": kind,
        "song": song,
        "track": track,
        "half": half,
        "file": file,
        "sounding_s": seconds,
        "own_db": own,
        "why": why,
        "seen_under": SEEN,
        "held": False,
        **more,
    }


def players(opera_folder: Path) -> list[dict]:
    rows = []
    for opera, half, what, name, lowest in PLAYERS:
        wave, found, _, own = heard_in(
            recorded(opera_folder, f"{opera}_{name}"), lowest
        )
        file, seconds = written(f"{opera} {name}", joined(cut_out(wave, found)))
        why = f"played alone in a room without echo; its rests are left out and what lies under {lowest} Hz is cut off, for a rumble of the room stands there"  # noqa: E501
        rows.append(
            row_of(
                SOLO,
                f"{opera} {what}",
                name,
                half,
                file,
                seconds,
                own,
                why,
                what=what,
                from_hz=lowest,
            )
        )
    return rows


def singers(opera_folder: Path) -> list[dict]:
    voices, worst = ([], [])
    for name, lowest in SINGERS:
        wave, found, loud, own = heard_in(
            recorded(opera_folder, f"Donizetti_{name}"), lowest
        )
        voices.append(
            (name, [(piece / loud**0.5, rest) for piece, rest in cut_out(wave, found)])
        )
        worst.append(own)
        emit(
            name,
            round(sum((piece.shape[1] for piece, _ in voices[-1][1])) / RATE, 1),
            "s, own noise",
            own,
            flush=True,
        )
    rows = []
    for at in range(CHOIRS):
        draw = np.random.default_rng(at)
        order = [voices[index] for index in draw.permutation(len(voices))]
        wave = joined(
            [
                (piece, float(draw.uniform(0.2, LONGEST_REST_S)))
                for _, pieces in order
                for piece, _ in pieces
            ]
        )
        file, seconds = written(f"Donizetti singers {at + 1}", wave)
        why = f"{len(voices)} singers in turn, each recorded alone in a room without echo; the rests, where the headphones are heard, are left out, and the rumble under their lowest notes is cut off"  # noqa: E501
        rows.append(
            row_of(
                VOICE,
                "Donizetti singers",
                f"order {at + 1}",
                "learning",
                file,
                seconds,
                None,
                why,
                rest_db=max(own for own in worst if own is not None),
                seen_under=NOT_TICKED,
            )
        )
    for name, track, lowest, begin, end, half in ALONE:
        wave, found, _, own = heard_in(recorded(opera_folder, name), lowest)
        part = [
            (first, last)
            for first, last in found
            if begin <= (first + last) / 2 / wave.shape[1] < end
        ]
        file, seconds = written(
            f"{name.split('_')[0]} {track}", joined(cut_out(wave, part))
        )
        rows.append(
            row_of(
                VOICE,
                f"{name.split('_')[0]} {track}",
                track,
                half,
                file,
                seconds,
                None,
                (
                    "recorded alone in a room without echo, without the "
                    "rests and the rumble under the lowest note"
                ),
                rest_db=own,
                seen_under=NOT_TICKED if track in NOT_TICKED_CLEAN else SEEN,
            )
        )
    return rows


def hum() -> list[dict]:
    rows = []
    for name, half, times in HUM:
        file, _ = written(
            f"hum of {name}",
            from_hertz(read(recorded(OPERA, name)).mean(0, keepdim=True), HUM_FROM_HZ),
        )
        rows += [
            {
                "song": "hum",
                "track": name,
                "kind": "hum of the mains",
                "half": half,
                "file": file,
                "from": first,
                "to": last,
            }
            for first, last in times
        ]
    return rows


def breaths() -> list[dict]:
    rows, readers = (
        [],
        sorted({path.name.split("_")[0] for path in BREATHS.glob("*.wav")}),
    )
    for at, reader in enumerate(readers):
        pieces = []
        for path in sorted(BREATHS.glob(f"{reader}_*.wav")):
            wave = from_hertz(read(path)[:1], 120)
            edge = min(round(EDGE_S * RATE), wave.shape[1] // 3)
            wave[:, :edge] *= torch.linspace(0, 1, edge)
            wave[:, -edge:] *= torch.linspace(1, 0, edge)
            pieces.append((wave / wave.abs().max(), 0.3))
        file, seconds = written(f"breaths of reader {reader}", joined(pieces))
        rows.append(
            row_of(
                BREATH,
                "breaths",
                f"reader {reader}",
                "learning" if at < LEARNING_READERS else "testing",
                file,
                seconds,
                None,
                "a breath at the mouth, recorded in a chamber almost without echo",
                seen_under=(
                    "between one breath and the next stands nothing; the "
                    "listener has not heard it"
                ),
            )
        )
    return rows


def more_of_ours() -> list[dict]:
    rows = []
    for song, track, half, name in MORE_OF_OURS:
        wave = read(DATA / name)
        level, _ = levels_of(wave)
        file, seconds = written(f"{song} {track}", wave)
        rows.append(
            row_of(
                SOLO,
                song,
                track,
                half,
                file,
                seconds,
                own_noise(level),
                "called clean by the listener by ear on the page of round 37",
            )
        )
    return rows


def low_ends() -> list[dict]:
    rows = []
    for song, track, name, up_to, held_back in LOW_ENDS:
        wave = read(DATA / name).mean(0, keepdim=True)
        low = from_hertz(wave - from_hertz(wave, up_to / 0.8), LOW_FROM_HZ)

        def moments(sound):
            return torch.nn.functional.avg_pool1d(
                sound[0, : sound.shape[1] // GATE_STEP * GATE_STEP]
                .square()
                .view(-1, GATE_STEP)
                .mean(1)[None, None],
                5,
                1,
                2,
            )[0, 0]

        sung, under = (moments(from_hertz(wave, 150)), moments(low))
        level = 10 * torch.log10(
            sung / torch.quantile(sung[sung > sung.max() * 0.0001], 0.95) + 1e-12
        )
        rest = (
            float(torch.quantile(under[level < -40], 0.5))
            if (level < -40).sum() > 100
            else 0.0
        )
        wide = torch.nn.functional.avg_pool1d(under[None, None], 21, 1, 10)[0, 0]
        kept = (level > LOUD_SINGING_DB) & (wide > rest * 10 ** (OVER_THE_REST_DB / 10))
        kept[held_back[0] * RATE // GATE_STEP : held_back[1] * RATE // GATE_STEP] = (
            False
        )
        flat = low[:, : len(sung) * GATE_STEP] / torch.nn.functional.interpolate(
            sung[None, None], size=len(sung) * GATE_STEP, mode="linear"
        )[0].sqrt().clamp(min=1e-06)
        edges = np.flatnonzero(np.diff(np.r_[False, kept.numpy(), False].astype(int)))
        pieces, edge = ([], 2 * GATE_STEP)
        rise = torch.linspace(0, 1, edge)
        for first, last in edges.reshape(-1, 2):
            if last - first >= 30:
                piece = flat[:, first * GATE_STEP : last * GATE_STEP].clone()
                piece[:, :edge] *= rise
                piece[:, -edge:] *= rise.flip(0)
                if pieces:
                    pieces[-1][:, -edge:] += piece[:, :edge]
                    piece = piece[:, edge:]
                pieces.append(piece)
        whole = torch.cat(pieces, 1)
        file, seconds = written(f"low end of {song}", whole)
        why = f"what comes and goes with the singing between {LOW_FROM_HZ} and {up_to} Hz, only where it stands {OVER_THE_REST_DB} dB over the floor of the rests; divided by the loudness of its own voice; {held_back[0]} to {held_back[1]} s are held back for the test"  # noqa: E501
        rows.append(
            row_of(
                LOW_END,
                song,
                track,
                "learning",
                file,
                seconds,
                None,
                why,
                seen_under=(
                    "it comes and goes with the singing in the picture of 9 "
                    "s; the listener has not heard it alone"
                ),
            )
        )
        emit(
            song,
            seconds,
            "s of low end,",
            round(float(10 * torch.log10(whole.square().mean())), 1),
            "dB against its voice",
            flush=True,
        )
    return rows


def ours() -> list[dict]:
    listed = {
        (row.get("song"), row.get("track")): row
        for row in json.loads((LISTS / "clean.json").read_text(encoding="utf-8"))
    }
    rows = []
    for kind, song, track, half, lowest in OURS:
        old = listed[song, track]
        made = {
            **row_of(
                kind,
                song,
                track,
                half,
                old["file"],
                old["sounding_s"],
                None,
                old["why"],
            ),
            **{
                name: old[name]
                for name in ("sha256", "sounds", "own_db", "what", "who")
                if name in old
            },
        }
        if lowest:
            file, _ = written(
                f"{song} {track}", from_hertz(read(DATA / old["file"]), lowest)
            )
            made = {
                **{name: value for name, value in made.items() if name != "sha256"},
                "file": file,
                "from_hz": lowest,
                "why": f"{old['why']}; what lies under {lowest} Hz is cut off",
            }
        rows.append(made)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Make the list of guaranteed clean sounds for the noise "
            "network, and the files it names: singers and players "
            "recorded alone in a room without echo, without their "
            "rests and without the rumble under their lowest note, "
            "breaths of twenty readers, and the few tracks of our "
            "own that are dark between and under their partials."
        )
    )
    parser.add_argument("--out", type=Path, default=LISTS / "heard-clean.json")
    parser.add_argument(
        "--noises",
        type=Path,
        default=LISTS / "pure-and-hum.json",
        help=(
            "the pure noises, and the rests of these recordings "
            "where the hum of the mains stands alone"
        ),
    )
    parser.add_argument(
        "--opera",
        type=Path,
        default=WITHOUT_HUM,
        help="the folder with the singers and players, the hum of the mains taken out",
    )
    args = parser.parse_args()
    MADE.mkdir(parents=True, exist_ok=True)
    rows = [
        *singers(args.opera),
        *players(args.opera),
        *breaths(),
        *ours(),
        *more_of_ours(),
        *low_ends(),
    ]
    rows.append(
        row_of(
            VOICE,
            "n14",
            "dry_lead",
            "testing",
            "round-15/stems/n14/lead_fx.flac",
            59.0,
            None,
            (
                "a soprano in a room without echo, cut under 100 Hz by "
                "the listener's word; the measure for all others"
            ),
            seen_under=NOT_TICKED,
        )
    )
    noises = json.loads((LISTS / "pure.json").read_text(encoding="utf-8"))
    noises = (
        noises
        if isinstance(noises, list)
        else next(value for value in noises.values() if isinstance(value, list))
    )
    args.noises.write_text(
        json.dumps([*noises, *hum()], ensure_ascii=False, indent=1),
        encoding="utf-8",
        newline="\n",
    )
    args.out.write_text(
        json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n"
    )
    for row in rows:
        emit(
            row["half"],
            row["kind"],
            row["song"],
            row["track"],
            row["sounding_s"],
            "s, own noise",
            row["own_db"],
        )
    for half in ("learning", "testing"):
        emit(
            half,
            {
                kind: round(
                    sum(
                        row["sounding_s"]
                        for row in rows
                        if row["kind"] == kind and row["half"] == half
                    )
                    / 60,
                    1,
                )
                for kind in (VOICE, SOLO, BAND, BREATH, LOW_END)
            },
            "minutes",
        )


if __name__ == "__main__":
    main()
