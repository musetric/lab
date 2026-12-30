# ruff: noqa: PLR2004
import copy
from dataclasses import asdict, dataclass
from itertools import pairwise

import numpy as np
import torch
from torch.nn.functional import avg_pool1d, avg_pool2d, max_pool1d, pad

from musetric_toolkit.denoise_audio.band_time import (
    Take,
    by_takes,
    copies_among,
    takes_in,
    within,
)

RATE = 44100
WINDOW, HOP, OVERLAP = 4096, 1024, 2.5
EARLY, LATE, FADE = 0.002, 0.016, 0.004
FILTER_HZ = (40.0, 16000.0)
WIDE, LONG = 9, 5
QUIET, QUIET_TIMES, LEAST = 0.1, 0.7, 1e-14

STEP, FAR, TO_A_SAMPLE = 0.2, 0.0012, 3
HEARD_HZ, HOLES = (200.0, 6000.0), 10.0
PACES = (0.003, 0.006, 0.012, 0.025, 0.05, 0.1)
JUMP, GATE = 14.0, 10.0
ROUNDS = 6

PROVED_HZ, PROVED_FROM, PROVED_TIMES, PROVED_TIMES_LOW, LOW_HZ = (
    (112.0, 17000.0),
    4.0,
    3.0,
    10.0,
    190,
)
OTHER_MOMENTS = (0.11, 0.23, 0.37, 0.52, 0.64, 0.78, 0.89)

EDGES = (0, 400, 800, 1400, 2000, 3000, 5000, 9000, 30000)
HANDS, PIECE = 5, 3.0
FOUND_AT_LEAST, SURELY_WORSE = 0.5, 10.0
SHORTEST_REST, REST_EDGE = 0.35, 0.05
LEVELS, SURE_LEVEL, AROUND_REST = 4, 50.0, 0.1
STILL = 0.01
SIDES_FROM = 1e-4
TRACE_WINDOW, TRACE_HOP, TRACE_CELLS, TRACE_DB = 2048, 512, (3, 5), (-11.0, -7.0)
TRACE_FADE = 0.05
SHARE_CELLS = (3, 3)
FULL = 2**23
FEWEST_MOMENTS = 20
CARD_GB, SPARE_GB = 3.6, 1.0


Stretch = tuple[float, float]


@dataclass
class Piece:
    start: float
    end: float
    foretold: list[float]
    found: list[float]


def inside(at: np.ndarray, stretches: list[Stretch], edge: float) -> np.ndarray:
    marked = np.zeros(len(at), bool)
    for start, end in stretches:
        marked |= (at >= start + edge) & (at <= end - edge)
    return marked


def in_pieces(rests: list[Stretch]) -> list[Stretch]:
    pieces = []
    for start, end in rests:
        edges = np.linspace(
            start, end, max(1, round((end - start) / PIECE)) + 1
        ).tolist()
        pieces += list(pairwise(edges))
    return pieces


def steps_in(start: float, end: float) -> slice:
    return slice(int(start / STEP), int(np.ceil(end / STEP)))


class HeadphoneBand:
    def __init__(
        self,
        voice: np.ndarray,
        band: np.ndarray,
        rests: list[Stretch],
        device: str = "cpu",
        middle: "HeadphoneBand | None" = None,
    ) -> None:
        self.middle = middle
        self.length = min(voice.shape[-1], band.shape[-1])
        self.device = torch.device(device)
        self.voice, self.band = (
            torch.as_tensor(
                np.ascontiguousarray(sound[..., : self.length]), device=self.device
            ).to(torch.float32)
            for sound in (voice, band)
        )
        self.rests = [
            (start + REST_EDGE, end - REST_EDGE)
            for start, end in rests
            if end - start > SHORTEST_REST
        ]
        self.shape = torch.hann_window(WINDOW, device=self.device)
        self.before = int(EARLY * RATE)
        self.taps = self.before + int(LATE * RATE)
        late = torch.arange(self.taps, device=self.device) - self.before
        self.expected = (torch.exp(-late.abs() / (FADE * RATE)) + 1e-3).double()
        self.places = late % WINDOW
        self.hertz = torch.arange(WINDOW // 2 + 1, device=self.device) * RATE / WINDOW
        thirds = torch.floor(torch.log2(self.hertz.clamp_min(1.0)) * 3)
        self.groups = (thirds % 2).long()
        self.used = (self.hertz > FILTER_HZ[0]) & (self.hertz < FILTER_HZ[1])
        self.heard, self.played = self.spectrum(self.voice), self.spectrum(self.band)
        self.at = (np.arange(self.heard.shape[-1]) * HOP + WINDOW / 2) / RATE
        self.sounds = (self.heard.abs() ** 2).sum(0) > 1e-7
        self.in_rest = self.moments(self.rests, WINDOW / RATE / 2) & self.sounds
        cells = np.floor(self.at / STEP).astype(int)
        self.steps = int(cells.max()) + 1
        self.cell = torch.as_tensor(cells, device=self.device)
        most = int(FAR * RATE * TO_A_SAMPLE)
        self.delays = torch.arange(-most, most + 1, device=self.device) / (
            TO_A_SAMPLE * RATE
        )
        self.turns = torch.exp(-2j * torch.pi * self.hertz[:, None] * self.delays[None])
        self.delay = torch.zeros(self.steps, device=self.device)
        self.keep = torch.ones(self.steps, len(EDGES) - 1, device=self.device)
        self.pieces: list[Piece] = []
        self.level = torch.ones(self.steps, len(EDGES) - 1, device=self.device)
        self.levels: list[tuple[float, float]] = []
        self.sung: list[list[float]] = []
        self.way, self.there = "as the middle", np.ones(len(EDGES) - 1, bool)
        self.takes: list[Take] = []
        self.reach: list[Stretch] = []
        self.unknown: list[Stretch] = []
        edges = [PROVED_HZ[0]]
        while edges[-1] < PROVED_HZ[1]:
            edges.append(max(edges[-1] * 2 ** (1 / 3), edges[-1] + 25))
        self.edges = np.array(edges)
        self.thirds = np.sqrt(self.edges[:-1] * self.edges[1:])

    def moments(self, stretches: list[Stretch], edge: float) -> torch.Tensor:
        return torch.as_tensor(inside(self.at, stretches, edge), device=self.device)

    def spectrum(self, sound: torch.Tensor) -> torch.Tensor:
        return torch.stft(
            sound, WINDOW, HOP, window=self.shape, center=False, return_complex=True
        )

    def beside(self, left: torch.Tensor) -> torch.Tensor:
        power = (left.abs() ** 2)[None, None]
        around = (WIDE // 2, LONG // 2)
        return avg_pool2d(power, (WIDE, LONG), 1, around, count_include_pad=False)[0, 0]

    def answer(self, taps: torch.Tensor) -> torch.Tensor:
        whole = torch.zeros(len(taps), WINDOW, dtype=torch.float64, device=self.device)
        whole[:, self.places] = taps
        return torch.fft.rfft(whole).to(torch.complex64)

    def ramp(self) -> torch.Tensor:
        return torch.exp(
            -2j * torch.pi * self.hertz[:, None] * self.delay[self.cell][None]
        )

    def still_band(self) -> torch.Tensor:
        return (self.answer(self.taps_now)[:, :, None] * self.played).sum(0)

    def solve(
        self, among: torch.Tensor, against: torch.Tensor, size: float
    ) -> torch.Tensor:
        channels, steps = len(among), torch.arange(self.taps, device=self.device)
        among = torch.where(self.used, among, 0).to(torch.complex128)
        against = torch.where(self.used, against, 0).to(torch.complex128)
        between = torch.fft.irfft(among, WINDOW, dim=-1) * WINDOW
        right = (torch.fft.irfft(against, WINDOW, dim=-1) * WINDOW)[
            :, self.places
        ].reshape(-1)
        apart = (steps[:, None] - steps[None]) % WINDOW
        rows = [
            torch.cat([between[a, b][apart] for b in range(channels)], 1)
            for a in range(channels)
        ]
        whole = torch.cat(rows)
        held = torch.diag(size / self.expected.repeat(channels))
        return torch.linalg.solve((whole + whole.T) / 2 + held, right).reshape(
            channels, -1
        )

    def learn(self, use: torch.Tensor, rounds: int) -> torch.Tensor:
        at = torch.nonzero(use)[:, 0]
        heard, played = self.heard[:, at], self.played[:, :, at] * self.ramp()[:, at]
        left, floor, size, taps = heard, None, None, None
        for _ in range(rounds):
            power = self.beside(left)
            if floor is None:
                floor = power.quantile(QUIET, dim=1, keepdim=True) * QUIET_TIMES
            weight = 1 / torch.maximum(power, floor).clamp_min(LEAST)
            channels = range(len(played))
            among = torch.stack(
                [
                    torch.stack(
                        [
                            (weight * played[a].conj() * played[b]).sum(1)
                            for b in channels
                        ]
                    )
                    for a in channels
                ]
            )
            against = torch.stack(
                [(weight * played[a].conj() * heard).sum(1) for a in channels]
            )
            if size is None:
                size = 2e-3 * float(torch.where(self.used, among[0, 0].real, 0).sum())
            taps = self.solve(among, against, size)
            size = 1 / max(float((taps * taps / self.expected).mean()), 1e-30)
            left = heard - (self.answer(taps)[:, :, None] * played).sum(0)
        return taps

    def evidence(self, among: torch.Tensor | None = None) -> torch.Tensor:
        band = self.still_band()
        power = self.beside(self.heard - band * self.ramp())
        floor = (
            power[:, self.in_rest].quantile(0.2, dim=1, keepdim=True).clamp_min(LEAST)
        )
        tones = (self.hertz > HEARD_HZ[0]) & (self.hertz < HEARD_HZ[1])
        if among is not None:
            tones &= among
        asked = (power < floor * HOLES) & tones[:, None] & self.sounds
        weight = torch.where(asked, 1 / torch.maximum(power, floor), 0.0)
        alike = torch.zeros(
            len(self.hertz), self.steps, dtype=torch.complex64, device=self.device
        )
        alike.index_add_(1, self.cell, weight * band.conj() * self.heard)
        size = torch.zeros(self.steps, device=self.device)
        size.index_add_(0, self.cell, (weight * band.abs() ** 2).sum(0))
        return (2 * (alike.T @ self.turns.conj()).real - size[:, None]) / OVERLAP

    def from_one_to_the_next(self, pace: float) -> np.ndarray:
        delays = self.delays.double().cpu().numpy() * 1000
        count = len(delays)
        apart = np.minimum(((delays[:, None] - delays[None]) / pace) ** 2 / 2, JUMP)
        go_on = np.exp(-apart)
        ways = np.full((count + 1, count + 1), np.exp(-GATE))
        ways[:count, :count] = go_on / go_on.sum(0, keepdims=True)
        ways[:count, count] = np.exp(-GATE) / count
        ways[count, count] = 1
        return ways

    def likely(self, evidence: torch.Tensor, pace: float) -> tuple[np.ndarray, float]:
        ways = self.from_one_to_the_next(pace)
        told = np.c_[evidence.double().cpu().numpy(), np.zeros(self.steps)]
        most = told.max(1)
        here = np.exp(told - most[:, None])
        before, after = np.empty_like(here), np.ones_like(here)
        before[0], fits = here[0], float(most.sum())
        for step in range(1, self.steps):
            now = (ways @ before[step - 1]) * here[step]
            fits += float(np.log(now.sum()))
            before[step] = now / now.sum()
        for step in range(self.steps - 1, 0, -1):
            now = ways.T @ (after[step] * here[step])
            after[step - 1] = now / now.sum()
        both = before * after
        return both / both.sum(1, keepdims=True), fits

    def look(self, anew: bool) -> None:
        evidence = self.evidence()
        if anew:
            told = {pace: self.likely(evidence, pace) for pace in PACES}
            self.pace = max(told, key=lambda pace: told[pace][1])
            chance = told[self.pace][0]
        else:
            chance = self.likely(evidence, self.pace)[0]
        self.chance = torch.as_tensor(chance, device=self.device)
        self.delay = self.delays[self.chance[:, :-1].argmax(1)].float()

    def ask_other_tones(self) -> None:
        self.by_others = [
            torch.as_tensor(
                self.likely(self.evidence(self.groups != group), self.pace)[0],
                device=self.device,
            )
            for group in range(2)
        ]

    def follow(self, use: torch.Tensor) -> None:
        if self.middle:
            self.chance, self.delay = self.middle.chance, self.middle.delay
            self.by_others = self.middle.by_others
            self.pace, self.taught = self.middle.pace, use & self.middle.taught
            self.taps_now = self.learn(self.taught, rounds=5)
            return
        now = use
        for turn in range(ROUNDS):
            self.taps_now = self.learn(now, rounds=4 if turn else 3)
            self.look(anew=turn != 1)
            taught = use & (self.chance[:, -1] < 0.5)[self.cell]
            now = taught if taught.sum() >= FEWEST_MOMENTS else use
            self.delay = self.delay - self.delay[torch.unique(self.cell[now])].median()
        self.taps_now = self.learn(now, rounds=5)
        self.look(anew=True)
        self.ask_other_tones()
        self.taught = now

    def surely(
        self,
        hertz: torch.Tensor,
        steps: slice | torch.Tensor,
        chance: torch.Tensor | None = None,
    ) -> torch.Tensor:
        chance = self.chance if chance is None else chance
        turns = torch.exp(
            -2j * torch.pi * self.delays.double()[:, None] * hertz.double()[None]
        )
        return ((chance[steps, :-1] + 0j) @ turns).to(torch.complex64)

    def told_by_others(self) -> torch.Tensor:
        turned = torch.empty(
            len(self.hertz), self.steps, dtype=torch.complex64, device=self.device
        )
        for group, chance in enumerate(self.by_others):
            tones = self.groups == group
            turned[tones] = self.surely(self.hertz[tones], slice(None), chance).T
        return self.still_band() * turned[:, self.cell]

    def prove(self) -> None:
        pieces, half = in_pieces(self.rests), WINDOW / RATE / 2 * 0.6
        kinds = copies_among(self.voice.cpu().numpy(), pieces, str(self.device))
        held = [
            [
                piece
                for piece, kind in zip(pieces, kinds, strict=True)
                if kind % HANDS == hand
            ]
            for hand in range(min(HANDS, max(kinds, default=-1) + 1))
        ]
        asked, others, sums = [], [], []
        for part in held:
            near = self.moments([(start - 0.1, end + 0.1) for start, end in part], 0.0)
            learned = self.in_rest & ~near
            if learned.sum() < FEWEST_MOMENTS:
                for start, end in part:
                    self.keep[steps_in(start, end)] = 0
                continue
            other = copy.copy(self)
            other.delay = torch.zeros_like(self.delay)
            other.follow(learned)
            asked.append(part)
            others.append(other)
            at = self.moments(part, half) & self.sounds
            sums.append(self.alike(other.told_by_others(), at))
        nothing = np.zeros((1, 2 + len(OTHER_MOMENTS), len(self.thirds)))
        sums = np.stack(sums) if asked else nothing
        self.shares = self.shares_by(sums.sum(0))
        for hand, (part, other) in enumerate(zip(asked, others, strict=True)):
            shares = self.shares_by(np.delete(sums, hand, axis=0).sum(0))
            band = other.told_by_others() * self.share(self.hertz, shares)[:, None]
            self.ask(part, band, half)
        self.pieces.sort(key=lambda piece: piece.start)
        found, foretold = (
            np.sum([getattr(piece, name) for piece in self.pieces] or [[0.0]], axis=0)
            for name in ("found", "foretold")
        )
        self.ranges = np.broadcast_to(
            found > FOUND_AT_LEAST * foretold, len(EDGES) - 1
        ).copy()
        self.keep *= torch.as_tensor(self.ranges, device=self.device).float()[None]

    def under_the_singing(self) -> None:
        if self.middle:
            self.level = self.middle.level
            return
        rests = [(start - AROUND_REST, end + AROUND_REST) for start, end in self.rests]
        sung = (self.sounds & ~self.moments(rests, 0.0)).cpu().numpy()
        tones = (self.hertz > HEARD_HZ[0]) & (self.hertz < HEARD_HZ[1])
        loud = (
            10
            * torch.log10((self.heard[tones].abs() ** 2).sum(0) + LEAST).cpu().numpy()
        )
        quiet = float(np.median(loud[self.in_rest.cpu().numpy()]))
        band = self.foretold()
        weight = self.weights(band)
        starts = np.searchsorted(self.hertz.cpu().numpy(), EDGES)
        size, alike = (
            np.stack(
                [
                    part[low:high].sum(0).double().cpu().numpy() * taken
                    for low, high, taken in zip(
                        starts[:-1], starts[1:], self.ranges, strict=True
                    )
                ]
            )
            for part in (
                weight * band.abs() ** 2,
                weight * (band.conj() * self.heard).real,
            )
        )

        def fit(use: np.ndarray) -> tuple[np.ndarray, list[tuple[float, float]]]:
            there = alike[:, use].sum(1) > 0
            sizes, alikes = size[there].sum(0), alike[there].sum(0)
            at = np.nonzero(use)[0]
            at = at[np.argsort(loud[at], kind="stable")]
            whole = np.cumsum(sizes[at])
            count = min(LEVELS, int(whole[-1] / SURE_LEVEL)) if len(at) else 0
            cuts = (
                np.searchsorted(whole, whole[-1] * np.arange(1, count) / count)
                if count
                else []
            )
            parts = [part for part in np.split(at, cuts) if len(part)] if count else []
            return there, [
                (
                    float(np.average(loud[part], weights=sizes[part] + LEAST)),
                    float(
                        np.clip(
                            alikes[part].sum() / max(sizes[part].sum(), LEAST), 0, 1
                        )
                    ),
                )
                for part in parts
            ]

        def ways(use: np.ndarray) -> list[np.ndarray]:
            there, levels = fit(use)
            known = [(quiet, 1.0)] + [level for level in levels if level[0] > quiet]
            followed = np.interp(loud, *np.transpose(known))
            return [
                np.where(sung, there[:, None] * level, 1.0)
                for level in (np.zeros_like(loud), np.ones_like(loud), followed)
            ]

        hand = np.floor(self.at / PIECE).astype(int) % HANDS
        unseen = [np.ones_like(size) for _ in range(3)]
        for held in range(HANDS):
            for way, level in enumerate(ways(sung & (hand != held))):
                unseen[way] = np.where(hand == held, level, unseen[way])
        self.sung = [
            [
                float((size * level**2)[:, sung].sum()),
                float((2 * alike * level - size * level**2)[:, sung].sum()),
            ]
            for level in unseen
        ]
        best = int(np.argmax([found for _, found in self.sung]))
        self.way = ("nothing", "as in the rests", "by the loudness of the singer")[best]
        there, levels = fit(sung)
        self.there, self.levels = there & (best > 0), levels if best == 2 else []
        frames = torch.as_tensor(
            ways(sung)[best].T, device=self.device, dtype=torch.float32
        )
        count = torch.bincount(self.cell, minlength=self.steps).clamp_min(1)
        whole = torch.zeros(self.steps, len(size), device=self.device)
        whole.index_add_(0, self.cell, frames)
        self.level = whole / count[:, None]

    def weights(self, band: torch.Tensor) -> torch.Tensor:
        power = self.beside(self.heard - band)
        floor = (
            power[:, self.in_rest].quantile(QUIET, dim=1, keepdim=True) * QUIET_TIMES
        )
        return 1 / torch.maximum(power, floor).clamp_min(LEAST) / OVERLAP

    def alike(self, band: torch.Tensor, at: torch.Tensor) -> np.ndarray:
        weight = self.weights(band)[:, at]
        heard, there = self.heard[:, at], band[:, at]
        moments = torch.nonzero(self.in_rest | at)[:, 0]
        within = at[moments]
        rows = [
            (weight * there.abs() ** 2).sum(1),
            (weight * (there.conj() * heard).real).sum(1),
        ]
        for part in OTHER_MOMENTS:
            moved = band[:, torch.roll(moments, int(len(moments) * part))][:, within]
            rows.append((weight * (moved.conj() * heard).real).sum(1))
        tones = torch.stack(rows).double().cpu().numpy()
        starts = np.searchsorted(self.hertz.cpu().numpy(), self.edges)
        return np.stack(
            [tones[:, low:high].sum(1) for low, high in pairwise(starts)],
            axis=1,
        )

    def shares_by(self, sums: np.ndarray) -> np.ndarray:
        size, found, others = (
            np.maximum(sums[0], 1e-30),
            sums[1],
            np.abs(sums[2:]).max(0),
        )
        times = np.where(self.thirds > LOW_HZ, PROVED_TIMES, PROVED_TIMES_LOW)
        proved = (found / np.sqrt(size) > PROVED_FROM) & (found > times * others)
        return np.where(proved, np.minimum(found / size, 1.0), 0.0)

    def ask(self, pieces: list[Stretch], band: torch.Tensor, half: float) -> None:
        weight = self.weights(band)
        better = weight * (self.heard.abs() ** 2 - (self.heard - band).abs() ** 2)
        size = weight * band.abs() ** 2
        edges = np.searchsorted(self.hertz.cpu().numpy(), EDGES)
        for start, end in pieces:
            at = self.moments([(start, end)], half) & self.sounds
            if not at.any():
                continue
            found, foretold = (
                [float(part[low:high][:, at].sum()) for low, high in pairwise(edges)]
                for part in (better, size)
            )
            worse = torch.as_tensor([part < 0 for part in found], device=self.device)
            steps = steps_in(start, end)
            self.keep[steps] *= (~worse).float()[None]
            self.keep[steps] *= self.helps(better[:, at], self.cell[at], steps, edges)
            self.pieces.append(Piece(start, end, foretold, found))

    def helps(
        self, better: torch.Tensor, cells: torch.Tensor, steps: slice, edges: np.ndarray
    ) -> torch.Tensor:
        count = len(self.keep[steps])
        judged, turn = torch.unique(cells - steps.start, return_inverse=True)
        sums = better.new_zeros(len(edges) - 1, len(judged))
        for row, (low, high) in zip(sums, pairwise(edges), strict=True):
            row.index_add_(0, turn, better[low:high].sum(0))
        nearest = (
            (torch.arange(count, device=self.device)[:, None] - judged).abs().argmin(1)
        )
        return (sums > -SURELY_WORSE).float()[:, nearest].T

    def share(
        self, hertz: torch.Tensor, shares: np.ndarray | None = None
    ) -> torch.Tensor:
        at = np.log(np.maximum(hertz.cpu().numpy(), 1.0))
        shares = self.shares if shares is None else shares
        share = np.interp(at, np.log(self.thirds), shares, left=0, right=0)
        return torch.as_tensor(share, device=self.device, dtype=torch.float32)

    def foretold(self) -> torch.Tensor:
        return self.told_by_others() * self.share(self.hertz)[:, None]

    def leak(self, at_once: int = 24, *, soft_edges: bool = False) -> np.ndarray:
        hop = int(STEP * RATE)
        count = 1 << (4 * hop - 1).bit_length()
        hertz = torch.fft.rfftfreq(count, 1 / RATE, device=self.device)
        shape = torch.hann_window(2 * hop, device=self.device)
        aside = (count - 2 * hop) // 2
        out = torch.zeros(self.length + 3 * count, device=self.device)
        band, share = pad(self.band, (count, 2 * count)), self.share(hertz)
        inner = torch.as_tensor(EDGES[1:-1], device=self.device, dtype=hertz.dtype)
        which = torch.bucketize(hertz, inner, right=True)
        if soft_edges:
            ranges = soft_ranges(hertz)
        taps = torch.zeros(len(self.band), count, device=self.device)
        taps[:, (torch.arange(self.taps, device=self.device) - self.before) % count] = (
            self.taps_now.float()
        )
        way = torch.fft.rfft(taps) * share
        for first in range(0, self.steps, at_once):
            steps = torch.arange(
                first, min(first + at_once, self.steps), device=self.device
            )
            levels = (self.keep * self.level)[steps]
            turned = self.surely(hertz, steps) * (
                levels.float() @ ranges.T if soft_edges else levels[:, which]
            )
            starts = [count + int(step) * hop - hop // 2 - aside for step in steps]
            parts = torch.stack([band[:, start : start + count] for start in starts])
            sound = torch.fft.irfft(
                (torch.fft.rfft(parts) * way).sum(1) * turned, count
            )
            for step, start, part in zip(steps.tolist(), starts, sound, strict=True):
                faded = shape.clone()
                if step == 0:
                    faded[:hop] = 1
                if step == self.steps - 1:
                    faded[hop:] = 1
                out[start + aside : start + aside + 2 * hop] += (
                    part[aside : aside + 2 * hop] * faded
                )
        return (out[count : count + self.length] * self.alive()).cpu().numpy()

    def alive(self) -> torch.Tensor:
        reach = int(STILL * RATE)
        size = 2 * reach + 1
        moves = (self.voice != 0).float()[None, None]
        still = (avg_pool1d(moves, size, 1, reach) == 0).float()
        return 1 - avg_pool1d(max_pool1d(still, size, 1, reach), size, 1, reach)[0, 0]


def soft_ranges(hertz: torch.Tensor) -> torch.Tensor:
    factors = [torch.ones_like(hertz)]
    for edge in EDGES[1:-1]:
        part = (torch.log2(hertz.clamp_min(1) / edge) * 3 + 0.5).clamp(0, 1)
        factors.append(0.5 - 0.5 * torch.cos(torch.pi * part))
    factors.append(torch.zeros_like(hertz))
    return torch.stack([low - high for low, high in pairwise(factors)], 1)


def band_in_the_voice(
    voice: np.ndarray,
    band: np.ndarray,
    rests: list[Stretch],
    device: str = "cpu",
    *,
    soft_edges: bool = False,
) -> tuple[np.ndarray, list[HeadphoneBand]]:
    voice, band = np.atleast_2d(voice), np.atleast_2d(band)
    if len(voice) > 2:
        raise ValueError("a voice of one or two channels is asked for")
    parts = [voice.mean(0)]
    if len(voice) == 2 and np.abs(voice[0] - voice[1]).max() > SIDES_FROM:
        parts.append((voice[0] - voice[1]) / 2)
    takes = takes_in(parts[0], band.mean(0), rests, device)
    bands, unknown = by_takes(parts[0], band, takes)
    steps: list[HeadphoneBand] = []
    leaks = np.zeros((2, voice.shape[-1]), np.float32)
    for played, reach in bands:
        middle = None
        for part, leak in zip(parts, leaks, strict=False):
            step = HeadphoneBand(part, played, within(rests, reach), device, middle)
            if step.in_rest.sum() < FEWEST_MOMENTS:
                if middle:
                    continue
                break
            step.takes, step.reach, step.unknown = takes, reach, unknown
            step.follow(step.in_rest)
            step.prove()
            step.under_the_singing()
            leak[: step.length] += step.leak(soft_edges=soft_edges)
            del step.heard, step.played
            steps.append(step)
            middle = middle or step
    if not steps:
        raise ValueError("too few rests to learn from")
    middle, sides = leaks
    return np.stack([middle + sides, middle - sides])[: len(voice)], steps


def traces(
    voice: np.ndarray, leak: np.ndarray, rests: list[Stretch], device: str = "cpu"
) -> np.ndarray:
    shape = torch.hann_window(TRACE_WINDOW, device=device)
    left, taken = (
        torch.stft(
            torch.as_tensor(sound, dtype=torch.float32, device=device),
            TRACE_WINDOW,
            TRACE_HOP,
            window=shape,
            return_complex=True,
        )
        for sound in (voice, leak)
    )

    def even(part: torch.Tensor) -> torch.Tensor:
        around = (TRACE_CELLS[0] // 2, TRACE_CELLS[1] // 2)
        power = (part.abs() ** 2)[:, None]
        return avg_pool2d(power, TRACE_CELLS, 1, around, count_include_pad=False)[:, 0]

    against = 10 * torch.log10((even(left) + 1e-20) / (even(taken) + 1e-20))
    low, high = TRACE_DB
    share = ((high - against) / (high - low)).clamp(0, 1) * (even(taken) > 0)
    at = np.arange(left.shape[-1]) * TRACE_HOP / RATE
    inner = np.zeros(len(at))
    for start, end in rests:
        near = np.minimum(at - start - REST_EDGE, end - REST_EDGE - at) / TRACE_FADE
        inner = np.maximum(inner, np.clip(near, 0, 1))
    share = share * torch.as_tensor(inner, dtype=torch.float32, device=device)
    size = voice.shape[-1]
    trace = torch.istft(
        left * share, TRACE_WINDOW, TRACE_HOP, window=shape, length=size
    )
    return trace.cpu().numpy()


def part_in_the_voice(
    recording: np.ndarray, voice: np.ndarray, leak: np.ndarray, device: str = "cpu"
) -> np.ndarray:
    shape = torch.hann_window(TRACE_WINDOW, device=device)
    heard, kept, band = (
        torch.stft(
            torch.as_tensor(sound, dtype=torch.float32, device=device),
            TRACE_WINDOW,
            TRACE_HOP,
            window=shape,
            return_complex=True,
        )
        for sound in (recording, voice, leak)
    )

    def even(part: torch.Tensor) -> torch.Tensor:
        return avg_pool2d(part[None], SHARE_CELLS, 1, 1, count_include_pad=False)[0]

    share = even((kept * heard.conj()).real) / even(heard.abs() ** 2).clamp_min(1e-20)
    sound = torch.istft(
        share.clamp(0, 1) * band,
        TRACE_WINDOW,
        TRACE_HOP,
        window=shape,
        length=len(recording),
    )
    return sound.cpu().numpy()


def three_layers(
    recording: np.ndarray,
    cut: np.ndarray,
    band: np.ndarray,
    rests: list[Stretch],
    device: str = "cpu",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict]]:
    heard, kept = (sound.astype(np.float32) / FULL for sound in (recording, cut))
    leak, steps = band_in_the_voice(heard, band, rests, device)
    account = [told(step) for step in steps]
    del steps
    whole = [np.round(side.astype(np.float64) * FULL).astype(np.int64) for side in leak]
    voice, noise = cut.copy(), recording - cut
    for side in range(len(recording)):
        within = leak[side]
        if noise[side].any():
            within = part_in_the_voice(heard[side], kept[side], leak[side], device)
        inner = np.round(within.astype(np.float64) * FULL).astype(np.int64)
        left = traces((kept[side] - within)[None], leak[side][None], rests, device)[0]
        taken = np.round((within + left).astype(np.float64) * FULL).astype(np.int64)
        voice[side] = np.clip(voice[side] - taken, -FULL, FULL - 1)
        noise[side] = np.clip(noise[side] - (whole[side] - inner), -FULL, FULL - 1)
    return voice, noise, recording - voice - noise, account


def told(step: HeadphoneBand) -> dict:
    return {
        "takes": [asdict(take) for take in step.takes],
        "from and to": step.reach,
        "time not known": step.unknown,
        "ranges": list(EDGES),
        "taken": step.ranges.tolist(),
        "pace, ms a step": step.pace,
        "delay, ms": (step.delay * 1000).round(decimals=3).tolist(),
        "no band": step.chance[:, -1].round(decimals=3).tolist(),
        "under the singing": step.way,
        "ranges under the singing": step.there.tolist(),
        "loudness and level": step.levels,
        "nothing, as in the rests, by loudness: foretold and found": step.sung,
        "pieces": [vars(piece) for piece in step.pieces],
    }
