from __future__ import annotations

import argparse
import ctypes
import json
import types
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional

import musetric_toolkit.stem_training.laid as laid_in
from musetric_toolkit.stem_training.examples import FULL, read_file, turned
from musetric_toolkit.stem_training.laid import ANY_DB, stretches
from musetric_toolkit.stem_training.manifest import say
from musetric_toolkit.stem_training.song_unet import RATE
from musetric_toolkit.stem_training.train import (
    BAND,
    DATA,
    DECODED,
    Pool,
    examples_of,
    options,
    planned,
)

FFT, HOP = (4096, RATE // 20)
LOW, HIGH = (24, 186)
HELD, LEAST, MEAN, QUIET_DB = (12, 0.15, 0.25, -15.0)
SOUNDS_DB, JOINED, LONG = (-30.0, 10, 20)
APART = 10
COMES_DB, IN_SINGING, LOUD_DB, COMES_S = (-30.0, 0.25, -20.0, 0.3)
FRAME, TOGETHER = (RATE // 20, 6)
SPEEDS, SPOT_DB, AT_ONCE = ((0.0, -4.0, -2.5, 2.5, 4.0), -15.0, 4)


def spectra(wave: torch.Tensor) -> torch.Tensor:
    window = torch.hann_window(FFT, device=wave.device)
    return (
        torch.stft(
            wave.mean(0), FFT, HOP, window=window, center=False, return_complex=True
        )
        .abs()
        .square()[LOW:HIGH]
        .T
    )


def held_notes(power: torch.Tensor) -> list[float]:
    loud = power.sum(1)
    if len(loud) <= HELD:
        return []
    near = (
        functional.avg_pool1d(power[:, None], 3, 1, 1)[:, 0]
        * 3
        / (loud[:, None] + 1e-09)
    )
    spans = near.unfold(0, HELD, 1)
    share = torch.where(spans.amin(2) > LEAST, spans.mean(2), 0.0).amax(1)
    stays = loud.unfold(0, HELD, 1).amin(1) >= torch.quantile(loud, 0.95) * 10 ** (
        QUIET_DB / 10
    )
    best, found = (torch.where(stays, share, 0.0).cpu().numpy(), [])
    for at in np.argsort(-best, kind="stable"):
        if best[at] <= MEAN:
            break
        if all(abs(int(at) - other) >= APART for other in found):
            found.append(int(at))
    return [round(at * HOP / RATE, 2) for at in sorted(found)]


def passages(power: torch.Tensor) -> list[list[float]]:
    loud = power.sum(1)
    found: list[list[int]] = []
    for at in (
        torch.nonzero(loud > torch.quantile(loud, 0.95) * 10 ** (SOUNDS_DB / 10))
        .flatten()
        .tolist()
    ):
        if found and at - found[-1][1] <= JOINED:
            found[-1][1] = at + 1
        else:
            found.append([at, at + 1])
    return [
        [round(begin * HOP / RATE, 2), round(end * HOP / RATE, 2)]
        for begin, end in found
        if end - begin >= LONG
    ]


def table(args: argparse.Namespace) -> None:
    rows, lent = (json.loads(args.tracks.read_text(encoding="utf-8")), 0)
    for row in rows:
        for track in row["tracks"] if row["song"] not in args.without else ():
            power = spectra(read_file(DATA, track, decoded=DECODED).float() / FULL)
            if sounds := passages(power):
                track |= {"sounds": sounds, "held": held_notes(power)}  # noqa: PLW2901
                lent += 1
        say(
            row["song"],
            [
                (
                    track["name"][-24:],
                    round(sum((end - begin for begin, end in track["sounds"]))),
                    len(track["held"]),
                )
                for track in row["tracks"]
                if "sounds" in track
            ],
            flush=True,
        )
    args.out.write_text(json.dumps(rows, indent=1), encoding="utf-8", newline="\n")
    say(
        f"{lent} tracks of {sum(any('sounds' in track for track in row['tracks']) for row in rows)} songs may lend"  # noqa: E501
    )


def framed(wave: torch.Tensor) -> torch.Tensor:
    return functional.avg_pool1d(wave.mean(0, keepdim=True), FRAME)[0]


def by_frame(wave: torch.Tensor) -> torch.Tensor:
    return framed(wave.square())


def comes(
    given: torch.Tensor,
    plain: torch.Tensor,
    piece: torch.Tensor,
    band: torch.Tensor,
    silent: torch.Tensor,
) -> tuple[float, float]:
    more = given - plain
    sounds = by_frame(piece) > by_frame(piece).amax() * 10 ** (COMES_DB / 10)
    alone = silent & sounds & (by_frame(more) > by_frame(band) * 10 ** (COMES_DB / 10))
    theirs, power, sung = (
        functional.avg_pool1d(row[None], TOGETHER)[0]
        for row in (framed(more * piece), by_frame(piece), (~silent).float())
    )
    beside = (
        (sung == 1)
        & (power > power.amax() * 10 ** (LOUD_DB / 10))
        & (theirs > IN_SINGING * power)
    )
    return (
        float(alone.sum()) * FRAME / RATE,
        float(beside.sum()) * TOGETHER * FRAME / RATE,
    )


def silent_frames(voices: torch.Tensor, loud: float) -> torch.Tensor:
    silent = torch.ones(
        voices.shape[-1] // FRAME, dtype=torch.bool, device=voices.device
    )
    for begin, end in stretches(voices, loud, ANY_DB):
        silent[round(begin * 20) : round(end * 20)] = False
    return silent


def spots_of(voices_of, wave: torch.Tensor, semitones: float) -> list[list[float]]:
    length, wave = (wave.shape[1], turned(wave, semitones))
    faster = length / wave.shape[1]
    given = functional.avg_pool1d(by_frame(wave)[None], TOGETHER)[0]
    comes = (given > given.amax() * 10 ** (LOUD_DB / 10)) & (
        functional.avg_pool1d(voices_of(wave)[None], TOGETHER)[0]
        > given * 10 ** (SPOT_DB / 10)
    )
    found: list[list[int]] = []
    for at in torch.nonzero(comes).flatten().tolist():
        if found and at == found[-1][1]:
            found[-1][1] = at + 1
        else:
            found.append([at, at + 1])
    return [
        [
            round(begin * COMES_S * faster, 2),
            round(end * COMES_S * faster, 2),
            semitones,
        ]
        for begin, end in found
    ]


def voices_by_frame(model, levels_of, wave: torch.Tensor) -> torch.Tensor:
    window, step, device = (
        model.config.window,
        model.config.window // FRAME * FRAME,
        next(model.parameters()).device,
    )
    level = wave.square().mean().sqrt() + 1e-09
    levels, power = (
        levels_of.song_levels(wave / level)[None].to(device),
        torch.zeros(wave.shape[1] // FRAME),
    )
    loud, given = (by_frame(wave), [])
    for at in range(0, wave.shape[1], step):
        there = loud[at // FRAME : (at + step) // FRAME]
        if len(there) and there.amax() > loud.amax() * 10 ** (LOUD_DB / 10):
            given.append(at)
    for some in range(0, len(given), AT_ONCE):
        those = given[some : some + AT_ONCE]
        mixtures = torch.stack(
            [
                functional.pad(
                    wave[:, at : at + window], (0, max(0, window - wave.shape[1] + at))
                )
                for at in those
            ]
        ).to(device) / level.to(device)
        found = model(
            mixtures,
            levels.expand(len(those), *levels.shape[1:]),
            torch.tensor(those, dtype=torch.float32, device=device),
        )[:, :BAND].sum(1)
        for at, voices in zip(
            those, found.square().mean(1, keepdim=True), strict=False
        ):
            theirs = functional.avg_pool1d(voices, FRAME)[0].cpu() * level**2
            there = power[at // FRAME : at // FRAME + len(theirs)]
            there.copy_(theirs[: len(there)])
    return power


def spots(args: argparse.Namespace) -> None:
    from musetric_toolkit.stem_training.separate import load_model  # noqa: PLC0415

    torch.cuda.set_per_process_memory_fraction(
        args.gib * 2**30 / torch.cuda.get_device_properties(0).total_memory
    )
    torch.set_num_threads(3)
    model, levels_of = (
        load_model(args.weights, torch.device(name)) for name in ("cuda", "cpu")
    )
    rows, kept = (json.loads(args.tracks.read_text(encoding="utf-8")), [])
    with torch.inference_mode():
        for row in rows:
            tracks = []
            for track in row["tracks"]:
                if "sounds" not in track:
                    continue
                wave = read_file(DATA, track, decoded=DECODED).float() / FULL
                if found := [
                    spot
                    for semitones in SPEEDS
                    for spot in spots_of(
                        lambda some: voices_by_frame(model, levels_of, some),
                        wave,
                        semitones,
                    )
                ]:
                    tracks.append({**track, "spots": found})
                say(
                    row["song"],
                    track["name"][-30:],
                    {
                        semitones: round(
                            sum(
                                spot[1] - spot[0]
                                for spot in found
                                if spot[2] == semitones
                            ),
                            1,
                        )
                        for semitones in SPEEDS
                    },
                    flush=True,
                )
            if tracks:
                kept.append({**row, "tracks": tracks})
    args.out.write_text(json.dumps(kept, indent=1), encoding="utf-8", newline="\n")
    say(
        f"{sum(len(row['tracks']) for row in kept)} tracks of {len(kept)} songs come into the voices by themselves at some speed; {torch.cuda.max_memory_reserved() / 2 ** 30:.2f} GiB of the card at most"  # noqa: E501
    )


def ask(args: argparse.Namespace) -> None:
    from musetric_toolkit.stem_training.separate import load_model  # noqa: PLC0415

    torch.cuda.set_per_process_memory_fraction(
        args.gib * 2**30 / torch.cuda.get_device_properties(0).total_memory
    )
    torch.set_num_threads(3)
    if args.kinds:
        laid_in.KINDS = tuple((kind, 1 / len(args.kinds)) for kind in args.kinds)
    device, here = (torch.device("cuda"), torch.device("cpu"))
    model, plan = (
        load_model(args.weights, device),
        planned(options().parse_args(args.run)),
    )
    examples, _ = examples_of(plan, here)
    levels_of = types.SimpleNamespace(
        song_levels=lambda song: model.song_levels(song).to(here), config=model.config
    )
    pool, windows, laid, rows = (Pool(examples, levels_of, plan), 0, 0, [])
    stop = Path(f"{args.out}.STOP")
    stop.unlink(missing_ok=True)
    args.out.write_text("", encoding="utf-8")
    pool.resume(args.begin)
    with torch.inference_mode():
        for step in range(args.begin, args.begin + args.steps):
            if stop.exists():
                say(f"told to stop before step {step}", flush=True)
                break
            pool.fill(step)
            for turn in range(args.turns):
                stems, levels, starts, *_ = pool.batch(step + turn * args.steps * 10)
                windows += len(stems)
                those = [
                    index
                    for index, row in enumerate(pool.laid)
                    if "kind" in row and (not args.kinds or row["kind"] in args.kinds)
                ]
                if not those:
                    continue
                by_song = {
                    example.song: (example, theirs) for example, theirs in pool.slots
                }
                before = torch.stack(
                    [
                        by_song[pool.laid[index]["song"]][0]
                        .stems[
                            :,
                            :,
                            int(starts[index]) : int(starts[index]) + stems.shape[-1],
                        ]
                        .float()
                        for index in those
                    ]
                )
                old_levels = torch.stack(
                    [by_song[pool.laid[index]["song"]][1] for index in those]
                )
                given, plain = (
                    model(
                        mixture.to(device), theirs.to(device), starts[those].to(device)
                    )[:, :BAND]
                    .sum(1)
                    .cpu()
                    for mixture, theirs in (
                        (stems[those].sum(1), levels[those]),
                        (before.sum(1), old_levels),
                    )
                )
                for place, index in enumerate(those):
                    row, after = (pool.laid[index], stems[index])
                    loud = by_song[row["song"]][0].sung
                    alone, beside = comes(
                        given[place],
                        plain[place],
                        after[BAND] - before[place, BAND],
                        after[BAND],
                        silent_frames(after[:BAND], loud),
                    )
                    rows.append(
                        {
                            **row,
                            "start_s": int(starts[index]) / RATE,
                            "alone_s": round(alone, 2),
                            "beside_s": round(beside, 2),
                            "comes_s": round(alone + beside, 2),
                        }
                    )
                laid += len(those)
            if (step + 1) % 10 == 0:
                args.out.write_text(
                    "".join(json.dumps(row) + "\n" for row in rows),
                    encoding="utf-8",
                    newline="\n",
                )
                say(
                    step + 1,
                    windows,
                    laid,
                    sum(row["comes_s"] >= COMES_S for row in rows),
                    flush=True,
                )
    args.out.write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8", newline="\n"
    )
    say(
        f"{windows} windows, {laid} with a laid instrument, in {sum(row['comes_s'] >= COMES_S for row in rows)} it comes into the voices for {COMES_S} s or more; {torch.cuda.max_memory_reserved() / 2 ** 30:.2f} GiB of the card at most"  # noqa: E501
    )


def places(args: argparse.Namespace) -> None:
    rows = [
        json.loads(line)
        for file in args.asked
        for line in file.read_text(encoding="utf-8").splitlines()
    ]
    rows = [row for row in rows if row["comes_s"] >= COMES_S]
    one, most = (dict(pair.split("=") for pair in args.one), args.most)

    def playing(row):
        return (row["song"], one.get(row["track"], row["track"]))

    rows.sort(key=lambda row: (row["song"], -row["comes_s"]))
    while True:
        by_track, by_song, kept = (Counter(), Counter(), [])
        for row in rows:
            if by_track[playing(row)] < most and by_song[row["song"]] < args.of_song:
                by_track[playing(row)] += 1
                by_song[row["song"]] += 1
                kept.append(
                    {
                        name: value
                        for name, value in row.items()
                        if name not in ("gain_db", "found", "band")
                    }
                )
        if most <= max(1, len(kept) // 10):
            break
        most -= 1
    args.out.write_text(json.dumps(kept, indent=1), encoding="utf-8", newline="\n")
    say(
        f"{len(kept)} places of {len(rows)}, {len(by_track)} tracks of {len({song for song, _ in by_track})} songs",  # noqa: E501
        Counter(row["kind"] for row in kept),
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "The recorded instruments that --laid-tracks lays "
            "into other places of their songs: where each of them "
            "sounds and where it holds a note, and where a "
            "network takes them for a voice."
        )
    )
    kinds = parser.add_subparsers(required=True)
    told = kinds.add_parser(
        "table",
        help=(
            "add to the table of single_tracks.py where each "
            "track sounds and holds a note for 0.6 s or more; "
            "only these may lend"
        ),
    )
    told.add_argument("tracks", type=Path)
    told.add_argument("out", type=Path)
    told.add_argument(
        "--without",
        type=lambda names: set(names.split(",")),
        default=set(),
        help="songs that lend nothing",
    )
    told.set_defaults(does=table)
    asked = kinds.add_parser(
        "ask",
        help=(
            "draw windows as a run does, until a file <out>.STOP "
            "stands beside the table, and write in which of them "
            "the laid instrument comes into the voices of a "
            "network: over -30 dB of the band where nobody sings, "
            "or by a quarter of itself beside a voice"
        ),
    )
    asked.add_argument("weights", type=Path)
    asked.add_argument("out", type=Path)
    asked.add_argument(
        "--begin", type=int, default=0, help="the first step of the draw"
    )
    asked.add_argument("--steps", type=int, default=300)
    asked.add_argument(
        "--turns", type=int, default=1, help="batches drawn from the pool at each step"
    )
    asked.add_argument(
        "--kinds",
        type=lambda names: names.split(","),
        default=[],
        help="only these kinds, evenly, and no other window is asked",
    )
    asked.add_argument("--gib", type=float, default=3.0)
    asked.add_argument(
        "--run",
        nargs=argparse.REMAINDER,
        required=True,
        help="the arguments of the run, its folder first",
    )
    asked.set_defaults(does=ask)
    spotted = kinds.add_parser(
        "spots",
        help=(
            "the tracks alone at five speeds and over their whole "
            "length: where a network takes them for a voice. ask "
            "with this table as --single-tracks lays these "
            "moments in"
        ),
    )
    spotted.add_argument("weights", type=Path)
    spotted.add_argument("tracks", type=Path)
    spotted.add_argument("out", type=Path)
    spotted.add_argument("--gib", type=float, default=2.8)
    spotted.set_defaults(does=spots)
    found = kinds.add_parser(
        "places",
        help=(
            "the table for --laid-places of train.py from what "
            "ask wrote: where the instrument came into the "
            "voices, over the song's own band or another"
        ),
    )
    found.add_argument("out", type=Path)
    found.add_argument("asked", type=Path, nargs="+")
    found.add_argument(
        "--most",
        type=int,
        default=10,
        help="places of one track, and never more than a tenth of all",
    )
    found.add_argument("--of-song", type=int, default=30, help="places of one song")
    found.add_argument(
        "--one",
        nargs="*",
        default=[],
        help="track=track: two tracks of a song that are one playing",
    )
    found.set_defaults(does=places)
    ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1), 16384)
    args = parser.parse_args(argv)
    args.does(args)


if __name__ == "__main__":
    main()
