from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np
import soundfile
import torch
from torch.nn.functional import avg_pool2d

from musetric_toolkit.stem_sources.output import emit

RATE, SIZE, HOP = (44100, 8192, 2048)
LOW, HIGH, FINE, REACH = (250.0, 8000.0, 16000, 0.15)
AROUND, FLOOR, SILENT_DB, LEAST = ((9, 3), 0.02, -100.0, 1e-13)
MOST, SPREAD, SURE, BESIDE = (3.5, 1.25, 5.5, 1.25)
MOVED_S = [
    way * moved
    for moved, way in product((3, 5, 7, 11, 13, 17, 19, 23, 29, 31), (1, -1))
]
SUNG_DB, OCTAVES = (25.0, 5)


@dataclass
class Answer:
    late: float
    sure: float
    beside: float
    sung: np.ndarray
    under_db: np.ndarray

    @property
    def found(self) -> bool:
        return self.sure > max(SURE, BESIDE * self.beside)

    def nearer_than(self, bound_db: float) -> np.ndarray:
        return self.sung & (self.under_db.min(0) < bound_db)


def middle_of(values: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    order = values.argsort(1)
    passed = weights.gather(1, order).cumsum(1)
    at = (passed < passed[:, -1:] / 2).sum(1, keepdim=True)
    return values.gather(1, order).gather(1, at)[:, 0]


class Question:

    def __init__(
        self, voice: np.ndarray, band: np.ndarray, reach: float = REACH
    ) -> None:
        window, hertz = (
            torch.hann_window(SIZE),
            torch.arange(SIZE // 2 + 1) * RATE / SIZE,
        )
        inner = (hertz > LOW) & (hertz < HIGH)
        self.hertz, length = (hertz[inner], min(len(voice), len(band)))

        def lines(sound: np.ndarray) -> torch.Tensor:
            one = torch.as_tensor(
                np.ascontiguousarray(sound[:length]), dtype=torch.float32
            )
            whole = torch.stft(
                one, SIZE, HOP, window=window, center=False, return_complex=True
            )
            return whole[inner] / (window.sum() / 2)

        heard = lines(voice)
        self.band = lines(band) * torch.sqrt(self.hertz / 1000)[:, None]
        self.power = heard.abs() ** 2
        live = 10 * torch.log10(self.power.sum(0) + 1e-20) > SILENT_DB
        if not live.any():
            raise ValueError("the voice is silent")
        edges = tuple(side // 2 for side in AROUND)
        around = avg_pool2d(
            self.power[None, None], AROUND, 1, edges, count_include_pad=False
        )[0, 0]
        floor = around[:, live].quantile(FLOOR, dim=1, keepdim=True)
        self.weigh = torch.where(
            live, 1 / torch.maximum(around, floor).clamp_min(LEAST), 0
        )
        self.voice = heard * self.weigh
        self.third = torch.floor(torch.log2(self.hertz / LOW) * 3).long()
        self.second = torch.arange(heard.shape[1]) * HOP // RATE
        self.lags = torch.arange(-reach, reach + 1e-06, 1 / FINE)

    def by_second(self, cells: torch.Tensor) -> torch.Tensor:
        seconds = int(self.second[-1]) + 1
        return torch.zeros(len(cells), seconds, dtype=cells.dtype).index_add_(
            1, self.second, cells
        )

    def met(self, moved: int, lags: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        band = torch.roll(self.band, round(moved * RATE / HOP), 1)
        crossed = self.by_second(self.voice * band.conj())
        chance = self.by_second((self.voice.abs() * band.abs()) ** 2)
        turned = torch.exp(
            2j * torch.pi * self.hertz[:, None].double() * lags[None].double()
        )
        rows, spread = ([], [])
        for third in range(int(self.third[-1]) + 1):
            here = self.third == third
            rows.append(crossed[here].T @ turned[here].to(crossed.dtype))
            spread.append(torch.sqrt(SPREAD * chance[here].sum(0)))
        return (torch.stack(rows), torch.stack(spread)[..., None].clamp_min(1e-12))

    def best(self, moved: int) -> tuple[float, float]:
        met, spread = self.met(moved, self.lags)
        told = torch.minimum(
            torch.maximum(met.real, -MOST * spread), MOST * spread
        ).sum((0, 1))
        at = int(told.argmax())
        return (float(told[at] / torch.sqrt((spread**2).sum())), float(self.lags[at]))

    def power_left(self, late: float, found: bool) -> torch.Tensor:
        met, spread = self.met(0, torch.tensor([late]))
        met, spread = (met[..., 0], spread[..., 0] * 2**0.5)
        played, chance = (self.band.abs() ** 2, (spread**2).sum(1))
        thirds = torch.zeros(len(met), played.shape[1])
        full = self.by_second(thirds.index_add_(0, self.third, played * self.weigh))
        if found:
            kept = met * torch.clamp(MOST * spread / met.abs().clamp_min(1e-20), max=1)
            way = kept.sum(1, keepdim=True)
            along = (met * way.conj()).real / way.abs().clamp_min(1e-20)
            sums = torch.sqrt((way[:, 0].abs() ** 2 - chance).clamp_min(0)) / full.sum(
                1
            )
            middle = middle_of(along / full.clamp_min(1e-20), (full / spread) ** 2)
            level = torch.where(sums > 0, torch.maximum(sums, middle), 0)
        else:
            level = 3 * torch.sqrt(chance) / full.sum(1).clamp_min(1e-20)
        return played * (level**2)[self.third, None]

    def answer(self) -> Answer:
        sure, late = self.best(0)
        beside = max(self.best(moved)[0] for moved in MOVED_S)
        answer = Answer(late, sure, beside, np.zeros(0, bool), np.zeros(0))
        left = self.power_left(late, answer.found)
        octave = torch.log2(self.hertz / LOW).long().clamp(max=OCTAVES - 1)

        def by_octave(power: torch.Tensor) -> np.ndarray:
            parts = torch.zeros(OCTAVES, power.shape[1]).index_add_(0, octave, power)
            return self.by_second(parts).numpy()

        voice, band = (by_octave(self.power) + 1e-14, by_octave(left) + 1e-16)
        whole = 10 * np.log10(voice.sum(0))
        loud = np.percentile(whole[whole > whole.max() - 60], 95)
        answer.sung, answer.under_db = (
            whole > loud - SUNG_DB,
            10 * np.log10(voice / band),
        )
        return answer


def read(path: Path) -> np.ndarray:
    return soundfile.read(path, dtype="float32", always_2d=True)[0].mean(1)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Ask a voice under its singing whether the band stands "
            "in it, how late and how far under the voice. It needs "
            "no rests: the band shows between the partials. The "
            "same question with the band moved by whole seconds "
            "tells what chance gives."
        )
    )
    parser.add_argument("band", type=Path)
    parser.add_argument("voices", type=Path, nargs="+")
    parser.add_argument(
        "--reach", type=float, default=REACH, help="seconds to either side"
    )
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument(
        "--bound", type=float, default=50.0, help="decibels under the voice"
    )
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    band = read(args.band)
    for path in args.voices:
        answer = Question(read(path), band, args.reach).answer()
        under, near = (answer.under_db[:, answer.sung], answer.nearer_than(args.bound))
        row = {
            "voice": path.as_posix(),
            "found": answer.found,
            "late_ms": round(answer.late * 1000, 1),
            "sure": round(answer.sure, 1),
            "beside": round(answer.beside, 1),
            "sung_s": int(answer.sung.sum()),
            "under_db": np.round(np.median(under, 1)).tolist(),
            "nearer_s": np.flatnonzero(near).tolist(),
        }
        emit(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
