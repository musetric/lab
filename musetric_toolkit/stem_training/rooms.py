# ruff: noqa: PLR2004
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional

from musetric_toolkit.stem_training.check import CHECK, SONGS, stems_of
from musetric_toolkit.stem_training.examples import decibels, reverb
from musetric_toolkit.stem_training.manifest import say
from musetric_toolkit.stem_training.recorded_rooms import rooms_for
from musetric_toolkit.stem_training.separate import learned_songs, load_model
from musetric_toolkit.stem_training.song_unet import RATE

OUTS = {"effects": slice(1, 2), "harmony or backing": slice(2, 4), "band": slice(4, 5)}
UNDER_BAND_DB, LEAD_DB, LEAD_ROOM_DB, OVER_DRY_DB = (-7.0, -4.0, -10.0, 5.0)
ROOM_OF_TWO_SECONDS, COPIES, WINDOWS = (123, 8, 3)
FFT, HOP, LOW, HIGH = (4096, 1024, 100, 8000)
KINDS = ("as they are", "eight copies", "room 5 dB over", "only the room")


def room_of(wave: torch.Tensor) -> torch.Tensor:
    length = 2 ** math.ceil(math.log2(2 * wave.shape[1]))
    tail, _ = reverb(
        np.random.default_rng(ROOM_OF_TWO_SECONDS), rooms_for("testing"), wave.device
    )
    spectrum = torch.fft.rfft(wave.mean(0, keepdim=True), length) * torch.fft.rfft(
        tail, length
    )
    return torch.fft.irfft(spectrum, length)[:, : wave.shape[1]]


def copies_of(wave: torch.Tensor) -> torch.Tensor:
    middle, spread = (wave.mean(0), torch.zeros_like(wave))
    time = torch.arange(len(middle), device=wave.device, dtype=torch.float64)
    for copy in range(COPIES):
        swing = (
            0.012
            * RATE
            * torch.sin(2 * math.pi * (0.3 + 0.13 * copy) * time / RATE + copy)
        )
        at = (time - swing - 0.02 * RATE * (1 + copy / 4)).clamp(0, len(middle) - 2)
        below = at.long()
        moved = torch.lerp(middle[below], middle[below + 1], (at - below).float())
        side = 1.8 * copy / (COPIES - 1) - 0.9
        spread += torch.stack((moved * (1 - side), moved * (1 + side)))
    return spread


def at_level(wave: torch.Tensor, db: float) -> torch.Tensor:
    return wave / wave.square().mean().sqrt() * decibels(db)


def second_voices(voices: torch.Tensor) -> dict[str, torch.Tensor]:
    dry, room = (at_level(voices, 0.0), at_level(room_of(voices), 0.0))
    return dict(
        zip(
            KINDS,
            (dry, copies_of(voices), dry + room * decibels(OVER_DRY_DB), room),
            strict=False,
        )
    )


def shares(found: torch.Tensor, parts: list[torch.Tensor]) -> dict[str, float]:
    window = torch.hann_window(FFT, device=found.device)
    low, high = (LOW * FFT // RATE, HIGH * FFT // RATE)

    def cells(wave: torch.Tensor) -> torch.Tensor:
        return (
            torch.view_as_real(
                torch.stft(wave, FFT, HOP, window=window, return_complex=True)[
                    :, low:high
                ]
            )
            .flatten()
            .double()
        )

    held = torch.stack([cells(part) for part in parts])
    alike = held @ held.T
    return {
        name: float(torch.linalg.solve(alike, held @ cells(found[which].sum(0)))[0])
        for name, which in OUTS.items()
    }


def loudest_windows(voices: torch.Tensor, window: int) -> list[int]:
    power = voices.square().mean(0).unfold(0, window, window // 2).mean(1)
    chosen = []
    for at in power.argsort(descending=True).tolist():
        if (
            len(chosen) < WINDOWS
            and power[at] > 0.001 * power.max()
            and all(abs(at - other) >= 2 for other in chosen)
        ):
            chosen.append(at)
    return [at * window // 2 for at in chosen]


def asked_of_song(
    model: torch.nn.Module, stems: torch.Tensor
) -> dict[str, list[dict[str, float]]]:
    window, rows = (model.config.window, {})
    whole = stems.sum(0)
    levels = model.song_levels(whole / whole.square().mean().sqrt())[None]

    def ask(name: str, start: int, parts: list[torch.Tensor]) -> None:
        mixture = sum(parts)
        size = mixture.square().mean().sqrt()
        found = (
            model(
                mixture[None] / size,
                levels,
                torch.tensor([float(start)], device=mixture.device),
            )[0]
            * size
        )
        rows.setdefault(name, []).append(shares(found, parts))

    for start in loudest_windows(stems[2:4].sum(0), window):
        part = functional.pad(stems, (0, window))[:, :, start : start + window]
        lead, voices, band = (part[:2].sum(0), part[2:4].sum(0), at_level(part[4], 0.0))
        sung = float(lead.square().mean().sqrt()) > 0.0001
        for kind, wave in second_voices(voices).items():
            ask(
                f"second voices, {kind}, no lead",
                start,
                [at_level(wave, UNDER_BAND_DB), band],
            )
            if sung:
                ask(
                    f"second voices, {kind}, with a lead",
                    start,
                    [at_level(wave, UNDER_BAND_DB), band, at_level(lead, LEAD_DB)],
                )
        if sung:
            ask(
                "the lead's own room",
                start,
                [at_level(room_of(lead), LEAD_ROOM_DB), band, at_level(lead, LEAD_DB)],
            )
    return rows


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Where does a room go? The second voices of songs "
            "with true stems are set 7 dB under the band as they "
            "are, as eight shifted and spread copies, with a room "
            "5 dB over the dry voice, and as the room alone, with "
            "and without the lead; then the lead's own room 6 dB "
            "under it, with no second voices. What every stem "
            "gets of the voice asked about is told apart from the "
            "band and the lead by least squares between 100 Hz "
            "and 8 kHz, in the three windows of each song with "
            "the loudest second voices. The room is a recorded "
            "one that nothing learns from and lasts 2 seconds."
        )
    )
    parser.add_argument(
        "weights", type=Path, nargs="+", help="weights kept by a run, inside its folder"
    )
    parser.add_argument("--songs", required=True)
    parser.add_argument("--every", action="store_true", help="print every song too")
    parser.add_argument(
        "--processor", action="store_true", help="compute on the processor"
    )
    args = parser.parse_args(argv)
    device = torch.device("cpu" if args.processor else "cuda")
    if not args.processor:
        torch.cuda.set_per_process_memory_fraction(0.25)
    listed = {
        song["song"]: song for song in json.loads(SONGS.read_text(encoding="utf-8"))
    }
    checked = {
        song["song"]: song for song in json.loads(CHECK.read_text(encoding="utf-8"))
    }
    songs = {
        name: stems_of(checked[name], listed, device).cpu()
        for name in args.songs.split(",")
    }
    for path in args.weights:
        learned_from, model = (learned_songs(path), load_model(path, device))
        say(
            f"\n{path.parent.name}, {path.stem}: share of what is asked "
            f"about in {', '.join(OUTS)}",
            flush=True,
        )
        held = {"unseen": {}, "learned": {}}
        for name, stems in songs.items():
            with torch.inference_mode():
                rows = asked_of_song(model, stems.to(device))
            group = "learned" if name in learned_from else "unseen"
            for kind, windows in rows.items():
                mean = {
                    out: float(np.mean([row[out] for row in windows])) for out in OUTS
                }
                held[group].setdefault(kind, []).append(mean)
                if args.every:
                    say(
                        f"  {name} {group:<8} {kind:<46} "
                        + "  ".join(f"{100 * share:4.0f}%" for share in mean.values()),
                        flush=True,
                    )
        for group, kinds in held.items():
            for kind, rows in kinds.items():
                say(
                    f"{group}, {len(rows)} songs  {kind:<46} "
                    + "  ".join(
                        f"{100 * np.mean([row[out] for row in rows]):4.0f}%"
                        for out in OUTS
                    ),
                    flush=True,
                )


if __name__ == "__main__":
    main()
