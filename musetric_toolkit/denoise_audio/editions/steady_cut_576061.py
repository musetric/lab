# ruff: noqa: PLR0913, PLR2004
from __future__ import annotations

import itertools
import math

import numpy as np
import torch

from musetric_toolkit.denoise_audio import (
    gates,
    noise_floor,
    standing_lines,
    straight,
    tensors,
)
from musetric_toolkit.denoise_audio.cells import (
    HOP,
    lowest_partial,
    mirrored,
    over_time,
    second_of,
    smooth_in_time,
    sounding,
)
from musetric_toolkit.denoise_audio.edges import quiet_edges
from musetric_toolkit.denoise_audio.lone_lips import without_lone_lips
from musetric_toolkit.denoise_audio.moved_lines import HOP as MOVED_HOP
from musetric_toolkit.denoise_audio.moved_lines import SIZE as MOVED_SIZE
from musetric_toolkit.denoise_audio.moved_lines import Moved
from musetric_toolkit.denoise_audio.rest_floor import floor_of
from musetric_toolkit.denoise_audio.steady_cut import (
    BARE_ALONE,
    BARE_BESIDE,
    BARE_FROM_HZ,
    BARE_IN,
    BARE_LOBE,
    BARE_LONG,
    BARE_LOUDER,
    BARE_MOST,
    BARE_MOST_ALONE,
    BARE_OWN,
    BARE_REACH,
    BARE_ROOM,
    BARE_STANDS_DB,
    BARE_TIMES,
    BARE_TO_HZ,
    BARE_TO_RATE,
    BARE_TOGETHER,
    BARE_WITHIN_HZ,
    DEEP_BODY_HZ,
    DEEP_FROM_HZ,
    DEEP_HELD,
    DEEP_HELD_HZ,
    DEEP_IN,
    DEEP_LOUD,
    DEEP_LOW_HZ,
    DEEP_MISSING,
    DEEP_NOBODYS_HZ,
    DEEP_S,
    DEEP_TO_HZ,
    DEEP_UNDER,
    HOLDS_CHUNK,
    LIFT_ROUNDS,
    PIECES,
    SWAY_ENOUGH_S,
    SWAY_FADE_DB,
    SWAY_LEAST_DB,
    SWAY_QUANTILE,
    SWAY_S,
    SWAY_UNKNOWN_DB,
    VOICE_TONES_IN,
    as_loud_as_in_the_rests,
    behind_by,
    evenly,
    held,
    held_to,
    joined,
    known_at,
    lines_first,
    lines_that_drift,
    lines_through_the_notes,
    lowest_note,
    never_louder,
    no_louder_than_the_rests,
    nothing_that_was_not_there,
    only_the_room,
    path_near,
    rests_of,
    sounding_above,
    stretches_of,
    sung_itself,
    takens_of,
    times_a_line,
    tones_as_beside,
    whole_where_nothing_sounds,
    without_clicks,
    without_what_stays,
)
from musetric_toolkit.denoise_audio.tensors import array, boxed, fade, quantile, tensor
from musetric_toolkit.denoise_audio.whole_sounds import LOOK_DEEP, Sounds, whole_sounds

BARE_DEEPER_HZ, BARE_DEEPER, BARE_CLEAR, BARE_MOST_HIGHER, BARE_A_NOTE = (
    180.0,
    (30.0, 100.0),
    (2.0, 5.0),
    (10.0, 300.0),
    (300.0, 600.0),
)


def over_the_sway(deep: Sounds, rest: np.ndarray, rate: int) -> torch.Tensor:
    wide = 2 * round(SWAY_S * rate / deep.hop / 2) + 1
    level = 10 * boxed(10 ** (deep.over_db / 10), wide, 0).clamp(min=1e-06).log10()
    resting = tensor(
        (
            rest[
                np.minimum(
                    np.round(np.arange(len(level)) * deep.hop / HOP).astype(int),
                    len(rest) - 1,
                )
            ]
            > 0.5
        ).astype(np.float32)
    )
    calm = level[boxed(resting[:, None], wide, 0)[:, 0] > 0.99]
    known = len(calm) * deep.hop / rate >= SWAY_ENOUGH_S
    sways = (
        quantile(calm, SWAY_QUANTILE, 0).clamp(min=SWAY_LEAST_DB)
        if known
        else torch.full_like(level[0], SWAY_UNKNOWN_DB)
    )
    return ((level - sways) / SWAY_FADE_DB).clamp(0, 1)


@tensors.carries("taken", "audio")
def low_end_of_a_sound(
    taken: torch.Tensor,
    audio: torch.Tensor,
    deep: Sounds,
    known: np.ndarray,
    sung: np.ndarray,
    rest: np.ndarray,
    rate: int,
) -> torch.Tensor:
    size = DEEP_IN * max(1, round(rate / 48000))
    edge, length = (min(size, len(audio) - 1), len(audio))
    heard, voice = (
        mirrored(wave.to(torch.float32), edge) for wave in (audio, audio - taken)
    )
    hop, hertz, shape, count = (
        size // 8,
        np.arange(size // 2 + 1) * rate / size,
        tensors.root_hann(size),
        len(voice) // (size // 8) + 1,
    )
    places = np.clip(np.arange(count) * hop - edge, 0, length - 1)
    here = fade(hertz, *DEEP_FROM_HZ) * (1 - fade(hertz, *DEEP_TO_HZ))
    above, low, body = (
        tensor((hertz >= begin) & (hertz <= end))
        for begin, end in (DEEP_HELD_HZ, DEEP_LOW_HZ, DEEP_BODY_HZ)
    )
    loud = fade(
        deep.at(
            boxed(
                10 ** (deep.over_db / 10),
                2 * round(SWAY_S * rate / deep.hop / 2) + 1,
                0,
            ),
            places,
            hertz,
        )[:, low].mean(1),
        *DEEP_LOUD,
    )
    under_hz = 1 - fade(hertz, *DEEP_NOBODYS_HZ)
    unsung = 1 - sung[np.minimum(places // straight.HOP, len(sung) - 1)]
    seen, out = (
        over_time(
            known[second_of(places, rate, len(known))]
            * smooth_in_time(unsung.astype(np.float64), 5)
        ),
        torch.zeros((len(voice) + 2 * size, audio.shape[1]), device=audio.device),
    )
    wide, sure = (
        2 * round(DEEP_S * rate / hop / 2) + 1,
        deep.gain * over_the_sway(deep, rest, rate),
    )
    for first in range(0, count, HOLDS_CHUNK * PIECES):
        last = min(first + HOLDS_CHUNK * PIECES, count)
        begin, end = (max(0, first - wide), min(count, last + wide))
        sound, left = (
            tensors.spectra(wave, begin, end, size, hop, shape)
            for wave in (heard, voice)
        )
        share = deep.at(sure, places[begin:end], hertz)
        heard_there, left_there = (
            boxed(tensors.energy(cells), wide, 0) for cells in (sound, left)
        )
        held = fade(
            left_there[:, above].sum(1)
            / heard_there[:, above].sum(1).clamp(min=noise_floor.TINY),
            *DEEP_HELD,
        )[:, None]
        under = fade(
            left_there[:, body].sum(1)
            / heard_there[:, low].sum(1).clamp(min=noise_floor.TINY),
            *DEEP_UNDER,
        )
        nobodys = (1 - torch.maximum(under, loud[begin:end])[:, None]) * under_hz
        whole, stays = (
            tensors.even(cells, tensor(hertz), 1 / 6, 30.0)
            for cells in (heard_there, left_there)
        )
        missing = 1 - fade(
            stays / (share * whole).clamp(min=noise_floor.TINY), *DEEP_MISSING
        )
        gain = share * missing * here * held * (1 - nobodys) * seen[begin:end]
        inside = slice(first - begin, last - begin)
        turned = torch.complex(gain, (gain * (1 - gain)).clamp(min=0).sqrt())
        tensors.laid(
            out,
            tensors.back(
                (sound * turned[:, None] - left * (nobodys * seen[begin:end])[:, None])[
                    inside
                ],
                size,
                shape,
            ),
            first,
            hop,
        )
    return taken - out[size + edge : size + edge + length] * (
        hop / float(shape.square().sum())
    )


@tensors.carries("audio", "floors", "drifts", "waves")
def cut_by_floor(
    audio: torch.Tensor,
    floors: torch.Tensor,
    known: np.ndarray,
    rate: int,
    named: tuple[standing_lines.Line, ...] = (),
    sings: bool = True,
    drifts: torch.Tensor | float = 1.0,
    waves: torch.Tensor | None = None,
) -> tuple[torch.Tensor, float]:
    exact, audio, drifted = (audio, audio.to(torch.float32), floors * drifts)
    rest, shut = rests_of(noise_floor.power_of(audio), drifted, known, audio, rate)
    found = straight.evened(exact, rate)
    if found is not None:
        found = (found[0].to(torch.float32), *found[1:])
    takens = takens_of(audio, floors, known, rest, rate, found, named)
    taken = joined(
        list(takens.values()),
        behind_by(audio, list(takens), floors, rate),
        floors,
        rate,
        rest,
        named,
        lowest_note(exact, rate),
    )
    del takens, found
    taken = (
        tones_as_beside(taken, audio, floors, rate, VOICE_TONES_IN)
        if sings
        else held(taken, audio, floors, rate)
    )
    lowest = lowest_partial(exact, rate)
    sung = sung_itself(lowest, rate)
    weak = whole_sounds(audio, drifted, rest, HOP, rate, sung=sung) if sings else None
    taken = evenly(taken, audio, drifted, known, rest, lowest, rate, sings, named, weak)
    taken = lines_through_the_notes(
        taken, audio, drifted, known, rest, lowest, rate, named, waves
    )
    if sings:
        taken = only_the_room(taken, audio, drifted, rest, lowest, rate)
        for _ in range(LIFT_ROUNDS):
            taken = as_loud_as_in_the_rests(taken, audio, drifted, known, rate)
            taken = no_louder_than_the_rests(
                taken, audio, drifted, rest, lowest, rate, waves
            )
        taken = whole_where_nothing_sounds(taken, audio, weak, known, rate)
        taken = low_end_of_a_sound(
            taken,
            audio,
            whole_sounds(audio, drifted, rest, HOP, rate, LOOK_DEEP),
            known,
            sung,
            rest,
            rate,
        )
    return (noise_floor.as_written(taken, audio), shut)


def cut_through_gates(
    audio: torch.Tensor,
    floors: torch.Tensor,
    known: np.ndarray,
    rate: int,
    found: list[gates.Gate],
    named: tuple[standing_lines.Line, ...] = (),
    sings: bool = True,
    drifts: torch.Tensor | float = 1.0,
    waves: torch.Tensor | None = None,
    turned: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, float]:
    if turned:
        between, opening = turned
        noise, shut = (torch.zeros_like(audio), [])
        for at, state in enumerate(between):
            cut, shut_s = cut_by_floor(
                audio, state, known, rate, named, sings, drifts, waves
            )
            noise += (1 - (opening - at).abs()).clamp(min=0) * cut
            shut.append(shut_s)
        return (noise_floor.as_written(noise, audio), shut[0])
    noise, shut = cut_by_floor(audio, floors, known, rate, named, sings, drifts, waves)
    if not found:
        return (noise, shut)
    power = noise_floor.power_of(audio)
    opened = torch.stack([gates.open_floor(power, gate, rate) for gate in found]).clamp(
        min=noise_floor.TINY
    )
    nearest = np.abs(
        np.arange(len(floors))[:, None] - np.array([gate.shuts_s for gate in found])
    ).argmin(1)
    closed = tensor(gates.shut_at(audio, opened.mean(0), rate)).to(torch.float32)[
        :, None
    ]
    under, _ = cut_by_floor(
        audio,
        opened[tensor(nearest)],
        np.ones_like(known),
        rate,
        named,
        sings,
        waves=waves,
    )
    return (noise_floor.as_written(closed * noise + (1 - closed) * under, audio), shut)


def steady_cut(
    audio: np.ndarray,
    rate: int,
    sings: bool = True,
    stays_hz: tuple[tuple[float, float], ...] = (),
    named_hz: tuple[float, ...] = (),
    rests_beside: np.ndarray | list[np.ndarray] | None = None,
    borders_s: tuple[float, ...] = (),
    rests_s: tuple[tuple[float, ...], ...] = (),
    lines_alone_s: tuple[float, ...] = (),
    told_noise: tuple[np.ndarray, int, np.ndarray] | None = None,
) -> tuple[np.ndarray, dict]:
    by_hand = bool(
        borders_s or rests_s or rests_beside is not None or (told_noise is not None)
    )
    if told_noise is not None and borders_s:
        raise ValueError("a noise told from outside is for a recording without borders")
    begins, ends = (
        (0, len(audio))
        if by_hand
        else quiet_edges(np.asarray(audio, np.float64).reshape(len(audio), -1), rate)
    )
    places = [begins, *(round(border * rate) for border in sorted(borders_s)), ends]
    with torch.inference_mode():
        parts = []
        for first, last in itertools.pairwise(places):
            own = [
                audio[round(begins * rate) : round(ends * rate)]
                * 10 ** (sum(gain_db) / 20)
                for begins, ends, place, *gain_db in (
                    (*rest, rest[0])[:3] + tuple(rest[3:]) for rest in rests_s
                )
                if first <= place * rate < last
            ]
            beside = own or (
                [rests_beside] if isinstance(rests_beside, np.ndarray) else rests_beside
            )
            noise, told = cut_whole(
                audio[first:last],
                rate,
                sings,
                stays_hz,
                named_hz,
                beside,
                any(first <= place * rate < last for place in lines_alone_s),
                told_noise,
            )
            parts.append(
                (
                    noise,
                    told
                    | {
                        "floor_not_known_s": [
                            [round(moment + first / rate, 2) for moment in one]
                            for one in told["floor_not_known_s"]
                        ]
                    },
                )
            )
    if len(parts) == 1:
        noise, told = parts[0]
        return (
            (noise, told)
            if ends - begins == len(audio)
            else (
                np.pad(noise, ((begins, len(audio) - ends), (0, 0))),
                told | {"edges_s": [round(begins / rate, 3), round(ends / rate, 3)]},
            )
        )
    told = {
        "seconds": round(len(audio) / rate, 1),
        "floor_known_s": sum((told["floor_known_s"] for _, told in parts)),
        "floor_not_known_s": [
            one for _, told in parts for one in told["floor_not_known_s"]
        ],
        "borders_s": list(borders_s),
        "parts": [told for _, told in parts],
    }
    return (np.concatenate([noise for noise, _ in parts]), told)


def lines_as_beside(
    noise: torch.Tensor,
    audio: torch.Tensor,
    named: list[standing_lines.Line],
    moved: Moved | None,
    rate: int,
) -> torch.Tensor:
    lines = [(one.hertz, one.power, False) for one in named if not one.under_voice] + [
        (one.hertz, one.power, True) for one in (moved.lines if moved else [])
    ]
    lines = [
        one
        for one in lines
        if BARE_FROM_HZ < one[0] < min(BARE_TO_HZ, BARE_TO_RATE * rate)
    ]
    if not lines:
        return noise
    sizes = [size * max(1, round(rate / 48000)) for size in BARE_IN]
    bare = (
        [bare_multiples(audio, lines, moved, size, rate) for size in sizes]
        if any((moves for _, _, moves in lines))
        else []
    )
    for size in sizes:
        noise = brought_down(noise, audio, lines, moved, size, rate, bare)
    return noise


def multiples_of(hertz: np.ndarray, moves: np.ndarray) -> torch.Tensor:
    return tensor(
        (moves & (hertz > 1.5 * hertz[moves].min(initial=np.inf))).astype(np.float32)
    )


def bare_multiples(
    audio: torch.Tensor,
    lines: list[tuple[float, float, bool]],
    moved: Moved,
    size: int,
    rate: int,
) -> tuple[np.ndarray, torch.Tensor]:
    edge, length = (min(size, len(audio) - 1), len(audio))
    sound = mirrored(audio.to(torch.float32), edge)
    hop, shape, count = (
        size // 8,
        tensors.root_hann(size),
        len(sound) // (size // 8) + 1,
    )
    at = np.clip(np.arange(count) * hop - edge, 0, length - 1)
    path, _ = path_near(
        moved, np.arange(len(moved.factor)) * MOVED_HOP + MOVED_SIZE // 2, at, rate
    )
    hertz, power, moves = (np.array(values) for values in zip(*lines, strict=False))
    higher, those = (multiples_of(hertz, moves), tensor(np.flatnonzero(moves)))
    middle = tensor(
        np.round(
            np.where(moves[None], path[:, None], 1.0) * hertz[None] * size / rate
        ).astype(np.int64)
    )
    power = tensor(
        (power * size * float(shape.square().sum()) * audio.shape[1] / 2).astype(
            np.float32
        )
    )
    aside, rows = (
        tensor(
            np.r_[
                -BARE_BESIDE[1] : -BARE_BESIDE[0] + 1,
                BARE_BESIDE[0] : BARE_BESIDE[1] + 1,
            ]
        ),
        [],
    )
    for first in range(0, count, HOLDS_CHUNK * PIECES):
        last = min(first + HOLDS_CHUNK * PIECES, count)
        whole, own = (
            tensors.energy(tensors.spectra(sound, first, last, size, hop, shape)),
            middle[first:last],
        )
        beside, loudest, alone, unsung = seen_at(whole, own, aside, size, rate)
        together, no_note = (
            stand_together(loudest, beside, power, those),
            1 - fade(times_a_line(loudest, power), *BARE_A_NOTE),
        )
        clear = together * fade(
            loudest / beside.clamp(min=noise_floor.TINY), *BARE_CLEAR
        )
        rows.append(
            torch.where(
                higher > 0,
                torch.maximum(
                    (alone * unsung * no_note)[:, those].amax(1, keepdim=True), clear
                ),
                clear * unsung,
            )
        )
    return (at, torch.cat(rows))


def stand_together(
    loudest: torch.Tensor,
    beside: torch.Tensor,
    power: torch.Tensor,
    those: torch.Tensor,
) -> torch.Tensor:
    stand = (
        (loudest > 10 ** (BARE_STANDS_DB / 10) * beside)
        .to(torch.float32)[:, those]
        .mean(1)[:, None]
    )
    return fade(stand, *BARE_TOGETHER) * (
        1 - fade(times_a_line(loudest, power), BARE_LOUDER, 2 * BARE_LOUDER)
    )


def beside_cells(
    values: torch.Tensor, own: torch.Tensor, aside: torch.Tensor
) -> torch.Tensor:
    return tensors.median(
        values.gather(
            1, (own[:, :, None] + aside).clamp(0, values.shape[1] - 1).flatten(1)
        )
        .reshape(-1, len(aside))
        .T
    ).reshape(own.shape) / math.log(2)


def seen_at(
    whole: torch.Tensor, own: torch.Tensor, aside: torch.Tensor, size: int, rate: int
) -> tuple[torch.Tensor, ...]:
    reach = whole.shape[1] - 1
    loudest = torch.stack(
        [whole.gather(1, (own + step).clamp(0, reach)) for step in BARE_REACH]
    ).amax(0)
    summed = torch.nn.functional.pad(whole.cumsum(1, dtype=torch.float64), (1, 0))

    def between(low, high):
        return (
            summed.gather(1, (high + 1).clamp(0, reach + 1))
            - summed.gather(1, low.clamp(0, reach + 1))
        ).to(torch.float32)

    lobe = between(own - BARE_LOBE, own + BARE_LOBE)
    octave = between(
        torch.minimum((own / math.sqrt(2)).round().long(), own - BARE_LOBE - 2),
        torch.maximum((own * math.sqrt(2)).round().long(), own + BARE_LOBE + 2),
    )
    alone = fade(
        lobe / (octave - lobe).clamp(min=noise_floor.TINY * 1e-06), *BARE_ALONE
    )
    deeper = between(
        torch.full_like(own, math.ceil(BARE_DEEPER_HZ * size / rate)),
        torch.minimum((own / math.sqrt(2)).round().long(), own - BARE_LOBE - 2),
    )
    return (
        beside_cells(whole, own, aside),
        loudest,
        alone,
        1 - fade(deeper / lobe.clamp(min=noise_floor.TINY * 1e-06), *BARE_DEEPER),
    )


def brought_down(
    noise: torch.Tensor,
    audio: torch.Tensor,
    lines: list[tuple[float, float, bool]],
    moved: Moved | None,
    size: int,
    rate: int,
    bare: list[tuple[np.ndarray, torch.Tensor]],
) -> torch.Tensor:
    edge, length = (min(size, len(audio) - 1), len(audio))
    sound, voice = (
        mirrored(wave.to(torch.float32), edge) for wave in (audio, audio - noise)
    )
    hop, shape, count, short = (
        size // 8,
        tensors.root_hann(size),
        len(sound) // (size // 8) + 1,
        size < BARE_LONG * max(1, round(rate / 48000)),
    )
    energy = float(shape.square().sum())
    as_a_tone, at = (
        size * energy * audio.shape[1] / 2,
        np.clip(np.arange(count) * hop - edge, 0, length - 1),
    )
    middles = (
        np.arange(len(moved.factor)) * MOVED_HOP + MOVED_SIZE // 2
        if moved
        else np.zeros(1)
    )
    path, off = (
        path_near(moved, middles, at, rate)
        if moved
        else (np.ones(count), np.zeros(count))
    )
    hertz, power, moves = (np.array(values) for values in zip(*lines, strict=False))
    places = np.where(moves[None], path[:, None], 1.0) * hertz[None] * size / rate
    sure = tensor(
        np.where(
            moves[None],
            1
            - np.clip(
                (off[:, None] * hertz[None] - BARE_WITHIN_HZ[0])
                / (BARE_WITHIN_HZ[1] - BARE_WITHIN_HZ[0]),
                0,
                1,
            ),
            1.0,
        ).astype(np.float32)
    )
    middle, power = (
        tensor(np.round(places).astype(np.int64)),
        tensor((power * as_a_tone).astype(np.float32)),
    )
    moving = tensor(moves.astype(np.float32))
    higher = multiples_of(hertz, moves)
    aside = tensor(
        np.r_[
            -BARE_BESIDE[1] : -BARE_BESIDE[0] + 1, BARE_BESIDE[0] : BARE_BESIDE[1] + 1
        ]
    )
    out = torch.zeros((len(sound) + 2 * size, audio.shape[1]), device=audio.device)
    in_gaps = (
        torch.stack(
            [
                rows[tensor(np.searchsorted((told[1:] + told[:-1]) / 2, at))]
                for told, rows in bare
            ]
        ).amax(0)
        if bare
        else None
    )
    for first in range(0, count, HOLDS_CHUNK * PIECES):
        last = min(first + HOLDS_CHUNK * PIECES, count)
        heard, left = (
            tensors.spectra(wave, first, last, size, hop, shape)
            for wave in (sound, voice)
        )
        whole, stays, own = (
            tensors.energy(heard),
            tensors.energy(left),
            middle[first:last],
        )
        reach = whole.shape[1] - 1
        beside = beside_cells(stays, own, aside)
        around, loudest, alone, unsung = seen_at(whole, own, aside, size, rate)
        in_a_gap = alone * unsung
        ours = sure[first:last] * (1 - fade(times_a_line(loudest, power), *BARE_OWN))
        if moves.any():
            together = moving * stand_together(
                loudest, around, power, tensor(np.flatnonzero(moves))
            )
            no_note = 1 - fade(times_a_line(loudest, power), *BARE_A_NOTE)
            in_a_gap = torch.where(
                higher > 0,
                in_gaps[first:last] * no_note,
                torch.maximum(in_a_gap, in_gaps[first:last]),
            )
            by_itself = (
                higher
                * in_gaps[first:last]
                * fade(loudest / around.clamp(min=noise_floor.TINY), *BARE_CLEAR)
                * torch.maximum(
                    alone * no_note,
                    1
                    - fade(times_a_line(loudest, power), BARE_LOUDER, 2 * BARE_LOUDER),
                )
            )
            ours = torch.maximum(ours, torch.maximum(together, by_itself))
        if short:
            ours = ours * torch.maximum(alone, higher * in_a_gap)
        reached = [(own + step).clamp(0, reach) for step in BARE_REACH]
        shares = [
            ours
            * (
                1
                - held_to(
                    BARE_TIMES * beside,
                    stays.gather(1, cells),
                    noise_floor.TINY * 1e-06,
                )
            )
            for cells in reached
        ]
        taken = heard - left
        lies, more = (
            sum(parts).sqrt()
            for parts in (
                [tensors.energy(taken).gather(1, cells) for cells in reached],
                [
                    stays.gather(1, cells) * share.square()
                    for cells, share in zip(reached, shares, strict=False)
                ],
            )
        )
        most = (
            torch.lerp(
                BARE_MOST * (1 - moving / 2).expand_as(alone),
                torch.where(
                    higher > 0,
                    BARE_MOST_HIGHER[0]
                    + (BARE_MOST_HIGHER[1] - BARE_MOST_HIGHER[0]) * alone,
                    BARE_MOST_ALONE,
                ),
                torch.where(moving > 0, in_a_gap, alone),
            )
            * power
        ).sqrt()
        within = (
            (most - lies).clamp(min=0) / more.clamp(min=noise_floor.TINY * 0.001)
        ).clamp(max=1)
        room = (
            BARE_ROOM * len(reached) * beside_cells(tensors.energy(taken), own, aside)
        )
        given = (
            1 - (most.square() + room).sqrt() / lies.clamp(min=noise_floor.TINY * 0.001)
        ).clamp(min=0) * (
            moving
            if size == BARE_IN[0] * max(1, round(rate / 48000))
            else moving - higher
        )
        gone, back = (torch.zeros_like(whole), torch.zeros_like(whole))
        for cells, share in zip(reached, shares, strict=False):
            gone.scatter_reduce_(1, cells, share * within, "amax")
            back.scatter_reduce_(1, cells, given, "amax")
        tensors.laid(
            out,
            tensors.back(left * gone[:, None] - taken * back[:, None], size, shape),
            first,
            hop,
        )
    return noise + (out[size + edge : size + edge + length] * (hop / energy)).to(
        noise.dtype
    )


def cut_whole(
    given: np.ndarray,
    rate: int,
    sings: bool,
    stays_hz: tuple[tuple[float, float], ...],
    named_hz: tuple[float, ...],
    rests_beside: list[np.ndarray] | None,
    lines_alone: bool = False,
    told_noise: tuple[np.ndarray, int, np.ndarray] | None = None,
) -> tuple[np.ndarray, dict]:
    given = np.asarray(given, np.float64)
    given = given[:, None] if given.ndim == 1 else given
    exact = tensor(given)
    audio = exact.to(torch.float32)
    read = floor_of(given, audio, rate, sings, rests_beside, told_noise)
    floors, known, shutting = (read.floors, read.known, read.shutting)
    lines, floors, named, moved = lines_first(
        exact, floors, known, rate, sings, stays_hz, named_hz
    )
    noise, shut = (lines, 0.0)
    if not lines_alone:
        without, waves = (exact - lines, lines.to(torch.float32))
        drifts = (
            without_what_stays(
                lines_that_drift(without, floors, known, rate) / floors, rate, stays_hz
            )
            if moved
            else 1.0
        )
        turned = (
            (
                tensor(read.turned.floors) * floors / read.floors,
                tensor(read.turned.opening).to(torch.float32)[:, None],
            )
            if read.turned
            else None
        )
        noise, shut = cut_through_gates(
            without,
            floors,
            known,
            rate,
            shutting,
            tuple(named),
            sings,
            drifts,
            waves,
            turned,
        )
        noise = never_louder(noise + waves, audio, rate)
        sounds = sounding(noise, audio, rate)[:, None] if sings else 1.0
        rested = without_clicks(
            noise - waves,
            rate,
            sounds,
            sounding_above(noise, audio, rate) if sings else None,
        )
        noise = lines + (
            without_lone_lips(rested, floors, rate, sounds) if sings else rested
        )
        if known.any() and (not known.all()) and (not shutting):
            noise = lines + (noise - lines) * known_at(len(noise), known, rate)
        noise = lines_as_beside(noise, exact, named, moved, rate)
    noise = nothing_that_was_not_there(noise, exact, rate)
    noise = array(noise_floor.as_written(noise, exact))
    if not np.isfinite(noise).all():
        raise ValueError("the cut holds values that are no numbers")
    told = {
        "seconds": round(len(audio) / rate, 1),
        "floor_known_s": int(known.sum()),
        "floor_not_known_s": stretches_of(~np.asarray(known, bool), len(audio) / rate),
        "rests_shut_s": shut,
        "floor_over_the_quietest_db": read.over_the_quietest_db,
        "takes": read.takes,
        "lines_hz": [line.hertz for line in named],
        "moved": moved and moved.told,
        "gate_shuts_s": [gate.shuts_s for gate in shutting],
        "rooms": read.heard,
    }
    return (noise, told)
