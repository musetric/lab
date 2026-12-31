from __future__ import annotations

import json
import time
from functools import cache
from threading import RLock
from typing import TYPE_CHECKING

import numpy as np
import torch
from torch.nn import functional

from musetric_toolkit.stem_training.card import free_gib
from musetric_toolkit.stem_training.check import CHECK, SONGS, stems_of
from musetric_toolkit.stem_training.coverage_probe import (
    HALF,
    HEARD,
    LOUD_PART,
    densest,
    leveled,
    looped,
    power,
    shares,
)
from musetric_toolkit.stem_training.kinds import kinds
from musetric_toolkit.stem_training.manifest import DATA, ROUNDS, setting
from musetric_toolkit.stem_training.markers import enough, memory, wait_for_memory
from musetric_toolkit.stem_training.separate import load_model
from musetric_toolkit.stem_training.song_unet import (
    RATE,
    STEMS,
    SongNetwork,
    lowest_to_the_band,
)
from musetric_toolkit.stem_training.voice_levels import BUSY, read

if TYPE_CHECKING:
    from pathlib import Path

KEPT = DATA / "first-training" / "coverage"
VERSE_S, SOLO_S = 12, 14
BAND, OTHER_THAN_FX = 4, [0, 2, 3]
THREADS, NEED_GIB, LEAST_GIB, SHARE_GIB = 6, 3, 1, 1.9
LOOK_S, REST = 8, 0.3
UNTOUCHED = "as it is"
LINE, ON_NOTES, HELD_AT_LEAST_S = 0.6, 0.8, 1
PASSAGE_S, PASSAGES, RAMP_S = (4, 12), 3, 0.02
SIGNED = ("part", "name", "band", "at", "view", "db", "noise", "wide", "way")


def singer_of_the_probe() -> str:
    return setting("solo_probe", "singer", "the voice that sings before every solo")


def bands_of_the_probe() -> tuple[str, ...]:
    return tuple(setting("solo_probe", "bands", "the bands a solo is laid over"))


def rows_of(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def kept_at(weights: Path) -> Path:
    return KEPT / f"{weights.parent.name}-{weights.stem.removeprefix('weights-')}.jsonl"


def with_error(values) -> tuple[float, float]:
    if len(values) < 2:  # noqa: PLR2004
        return float(np.mean(values)), float("nan")
    return float(np.mean(values)), float(np.std(values, ddof=1) / len(values) ** 0.5)


def points(values) -> str:
    if not len(values):
        return ""
    middle, error = with_error(values)
    return f"{100 * middle:+.1f} ± {100 * error:.1f}"


def solo_layout(
    singer: torch.Tensor, solo: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, slice, slice]:
    verse, long = VERSE_S * RATE, solo.shape[1]
    total = verse + 2 * long
    voice, played = torch.zeros(2, total), torch.zeros(2, total)
    voice[:, :verse] = singer[:, :verse]
    voice[:, verse + long :] = singer[:, verse : verse + long]
    played[:, verse : verse + long] = played[:, verse + long :] = solo
    return voice, played, slice(verse, verse + long), slice(verse + long, total)


def together(lead: torch.Tensor, second: torch.Tensor) -> list[tuple[int, int]]:
    loud = [power(wave) for wave in (lead, second)]
    both = (loud[0] > LOUD_PART * loud[0].max()) & (loud[1] > LOUD_PART * loud[1].max())
    least, most = (2 * seconds for seconds in PASSAGE_S)
    edges = np.flatnonzero(
        np.diff(np.concatenate(([0], both.numpy().astype(np.int8), [0])))
    ).reshape(-1, 2)
    found = [(int(begin), int(end)) for begin, end in edges if end - begin >= least]
    longest = sorted(found, key=lambda run: (-min(run[1] - run[0], most), run[0]))[
        :PASSAGES
    ]
    return sorted(
        (begin * HALF, min(end, begin + most) * HALF) for begin, end in longest
    )


def over_db(second: torch.Tensor, lead: torch.Tensor) -> float:
    return float(10 * torch.log10(second.square().sum() / lead.square().sum()))


def louder(wave: torch.Tensor, gain: float, begin: int, end: int) -> torch.Tensor:
    ramp = int(RAMP_S * RATE)
    gains = torch.ones(wave.shape[1])
    gains[begin:end] = gain
    for edge, start, stop in ((begin, 1, gain), (end - ramp, gain, 1)):
        gains[edge : edge + ramp] = torch.linspace(start, stop, ramp)
    return wave * gains


class Near:
    def __init__(self, network: SongNetwork, begin: int, end: int) -> None:
        self.network, self.config = network, network.config
        self.song_levels = network.song_levels
        self.begin, self.end = begin, end

    def __call__(
        self, parts: torch.Tensor, levels: torch.Tensor, starts: torch.Tensor
    ) -> torch.Tensor:
        reached = (starts < self.end) & (starts + self.config.window > self.begin)
        if reached.any():
            return self.network(parts, levels, starts)
        return parts.new_zeros(len(parts), len(STEMS), *parts.shape[1:])

    def separate(self, song: torch.Tensor) -> torch.Tensor:
        return SongNetwork.separate(self, song)[..., self.begin : self.end]


class SoloProbe:
    rest = REST

    def __init__(
        self, weights: Path, out: Path, device: torch.device, until: float
    ) -> None:
        self.model, self.device, self.until = load_model(weights, device), device, until
        self.voiceless = self.model.config.voiceless
        self.out, self.had = out, {self.sign(row) for row in rows_of(out)}
        self.listed = {
            song["song"]: song for song in json.loads(SONGS.read_text(encoding="utf-8"))
        }
        self.check = {
            song["song"]: song
            for song in json.loads(CHECK.read_text(encoding="utf-8"))
            if "place" not in song
        }
        self.voices = {voice["name"]: voice for voice in kinds()["voices"]}
        self.asking, self.making, self.writing = RLock(), RLock(), RLock()
        self.looked, self.room = 0.0, True

    @staticmethod
    def sign(row: dict) -> tuple:
        return tuple(str(row.get(key)) for key in SIGNED)

    def may_go_on(self) -> bool:
        wait_for_memory(self.until)
        if self.device.type == "cuda" and time.monotonic() - self.looked > LOOK_S:
            self.looked, self.room = time.monotonic(), free_gib() >= LEAST_GIB
        free = self.device.type == "cpu" or not BUSY.exists()
        return self.room and free and time.monotonic() < self.until

    def asked(self, **row) -> bool:
        return self.sign(row) not in self.had

    def near(self, mix: torch.Tensor, begin: int, end: int) -> torch.Tensor:
        with self.asking, torch.inference_mode():
            begun = time.monotonic()
            found = Near(self.model, begin, end).separate(mix.to(self.device)).cpu()
            time.sleep(
                self.rest * (time.monotonic() - begun)
                if self.device.type == "cuda"
                else 0
            )
        return found

    def separate(self, mix: torch.Tensor) -> torch.Tensor:
        return self.near(mix, 0, mix.shape[1])

    def true(self, voice: torch.Tensor, band: torch.Tensor) -> torch.Tensor:
        return lowest_to_the_band(torch.stack([voice, band]), self.voiceless)

    def keep(self, row: dict) -> None:
        with self.writing, self.out.open("a", encoding="utf-8") as out:
            out.write(json.dumps(row) + "\n")

    @cache  # noqa: B019
    def _band(self, name: str) -> torch.Tensor:
        if name in self.check:
            wave = stems_of(self.check[name], self.listed, torch.device("cpu"), 0)[BAND]
        else:
            wave = read(DATA / self.listed[name]["stems"]["instrumental"]["file"])
        return leveled(densest(wave, VERSE_S + 2 * SOLO_S))

    @cache  # noqa: B019
    def _singer(self, name: str) -> torch.Tensor:
        wave = leveled(
            densest(read(DATA / self.voices[name]["file"]), VERSE_S + SOLO_S)
        )
        return looped(wave, (VERSE_S + SOLO_S) * RATE)

    @cache  # noqa: B019
    def _reference(self, band: str, singer: str, long: int) -> torch.Tensor:
        voice, silent, _, _ = solo_layout(self.singer(singer), torch.zeros(2, long))
        return self.separate(voice + silent + looped(self.band(band), voice.shape[1]))

    def band(self, name: str) -> torch.Tensor:
        with self.making:
            return self._band(name)

    def singer(self, name: str) -> torch.Tensor:
        with self.making:
            return self._singer(name)

    def reference(self, band: str, singer: str, long: int) -> torch.Tensor:
        with self.making:
            return self._reference(band, singer, long)

    def solo_heard(  # noqa: PLR0913
        self,
        voice: torch.Tensor,
        laid: tuple[torch.Tensor, ...],
        under: torch.Tensor,
        before: torch.Tensor,
        alone: slice,
        loud: torch.Tensor,
    ) -> tuple[dict[str, float], list]:
        found = self.near(voice + sum(laid) + under, alone.start, alone.stop)
        asked = power(sum(laid)[:, alone])
        heard = {}
        for part, stems in (("heard", OTHER_THAN_FX), ("with_fx", [0, 1, 2, 3])):
            added = power(found[stems].sum(0)) - power(before[stems].sum(0))
            heard[part] = round(float((added > HEARD * asked)[loud].float().mean()), 3)
        return heard, [
            shares(stem, *(part[:, alone] for part in (*laid, under))) for stem in found
        ]


def front_parts(name: str, probe: SoloProbe) -> dict[str, torch.Tensor]:
    if name in probe.check:
        stems = stems_of(probe.check[name], probe.listed, torch.device("cpu"), 0)
        return {
            "lead": stems[0],
            "second": stems[2],
            "others": stems[1] + stems[3],
            "band": stems[BAND],
        }
    fronts = setting(
        "solo_probe", "front", "songs of a round with their lead and second"
    )
    if name not in fronts:
        raise SystemExit(
            f"{name} is neither in {CHECK.name} nor in 'front' of"
            " solo_probe.settings.json"
        )
    told = fronts[name]
    songs = json.loads(
        (ROUNDS / f"round-{told['round']}" / "songs.json").read_text(encoding="utf-8")
    )["songs"]
    song = next(song for song in songs if song["item"] == name)
    parts: dict[str, torch.Tensor] = {}
    for track in song["tracks"]:
        part = (
            "lead"
            if track["name"] == told["lead"]
            else (
                "second"
                if track["name"] in told["second"]
                else "others" if track["kind"] == "vocal" else "band"
            )
        )
        wave = read(
            DATA / f"round-{told['round']}" / "clips" / name / f"{track['name']}.flac"
        )
        parts[part] = parts.get(part, 0) + functional.pad(
            wave, (0, song["samples"] - wave.shape[1])
        )
    return {"others": torch.zeros_like(parts["lead"])} | parts


def take_the_card() -> None:
    if BUSY.exists() or free_gib() < NEED_GIB:
        raise SystemExit("nothing measured: the card is taken")
    whole = torch.cuda.get_device_properties(0).total_memory / 2**30
    torch.cuda.set_per_process_memory_fraction(SHARE_GIB / whole)


def waited_until(minutes: float) -> float:
    until = time.monotonic() + 60 * minutes
    wait_for_memory(until)
    if not enough(memory()):
        raise SystemExit("nothing done: too little memory is free")
    return until
