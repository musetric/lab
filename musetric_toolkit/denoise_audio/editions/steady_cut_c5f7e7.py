# ruff: noqa: PLR0913, PLR0915, PLR2004
from __future__ import annotations

import itertools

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
    decibels,
    even,
    lowest_partial,
    over_time,
)
from musetric_toolkit.denoise_audio.edges import quiet_edges
from musetric_toolkit.denoise_audio.editions.cells_0cc5de import sounding
from musetric_toolkit.denoise_audio.editions.rest_floor_0cc5de import floor_of
from musetric_toolkit.denoise_audio.editions.steady_cut_0cc5de import (
    behind_by,
    floor_rows,
    held,
    joined,
    known_at,
    lines_through_the_notes,
    mirrored,
    never_louder,
    rows_at,
    second_of,
    takens_of,
    tones_as_beside,
    without_clicks,
    without_what_stays,
)
from musetric_toolkit.denoise_audio.editions.steady_cut_764d5a import (
    lines_first,
    only_the_room,
)
from musetric_toolkit.denoise_audio.pick import nth_lowest
from musetric_toolkit.denoise_audio.steady_cut import (
    BODY_CLEAR,
    BODY_HZ,
    CELLS_ENOUGH,
    CLEAR_FRAMES,
    CLEAR_OF_ROOM,
    CLEAR_OVER,
    CLEAR_QUANTILE,
    CLEAR_TIMES,
    EVENLY_CHANCE,
    EVENLY_CHANCE_ALONE,
    EVENLY_CHANCE_IN_LOWS,
    EVENLY_CHANCE_IN_REST,
    EVENLY_IN,
    EVENLY_LOWS_HZ,
    EVENLY_NEAR,
    EVENLY_OCTAVE,
    EVENLY_TO_DB,
    EVENLY_TOP_HZ,
    EVENLY_WIDE,
    FAINT_TIMES,
    HOLDS_CHUNK,
    HUM_ALONE_DB,
    HUM_BINS,
    HUM_SEEN_DB,
    HUM_SWELLS_DB,
    HUM_UNDER_NOTE_TIMES,
    KNOCK_MOST,
    KNOCK_TIMES,
    KNOCK_UNDER,
    ON_A_PARTIAL,
    OVER_AT_MOST,
    PAD,
    PARTIALS_TOLD,
    PASSED_BY_DB,
    PIECES,
    SEEN_BEFORE_S,
    SEEN_TO_MEAN,
    SHORT_ALONE,
    SHORT_CLEAR,
    SHORT_HZ,
    SHORT_OCTAVES,
    SHORT_TIMES,
    SURGE_FADE,
    SURGE_MOST,
    SURGE_TIMES,
    SURGE_TO_HZ,
    THROUGH_NEAR_HZ,
    TURNS_HZ,
    UNDER_THE_NOTE,
    UNSUNG_TO_DB,
    VOICE_TONES_IN,
    WHINE_ITSELF_DB,
    beside_in_time,
    beside_of,
    bodies_at,
    goes_on,
    held_to,
    lines_of_the_noise,
    lines_seen,
    lines_that_drift,
    lowest_note,
    rests_of,
    surges_in_rests,
    whines_at,
    wider,
    without_notes,
)
from musetric_toolkit.denoise_audio.tensors import array, boxed, fade, padded, tensor


@tensors.carries("taken", "audio", "floors")
def evenly(
    taken: torch.Tensor,
    audio: torch.Tensor,
    floors: torch.Tensor,
    known: np.ndarray,
    rest: np.ndarray,
    lowest: np.ndarray,
    rate: int,
    sings: bool = True,
    named: tuple[standing_lines.Line, ...] = (),
) -> torch.Tensor:
    quiet = without_notes(rest, lowest, rate)
    below, surges = (
        None,
        (
            surges_in_rests(audio, floors, quiet, rate)
            if sings
            else torch.zeros((len(floors), 2), device=audio.device)
        ),
    )
    bodies = bodies_at(audio, floors, quiet, rate) if sings else np.zeros(2)
    for nominal_size, from_hz, to_hz, frames in EVENLY_IN:
        size = nominal_size * max(1, round(rate / 48000))
        edge, length = (min(size, len(audio) - 1), len(audio))
        whole_sound, whole_cut = (mirrored(wave, edge) for wave in (audio, taken))
        hop, hertz, shape, count = (
            size // 8,
            np.arange(size // 2 + 1) * rate / size,
            tensors.root_hann(size),
            len(whole_sound) // (size // 8) + 1,
        )
        energy, real_hz = (
            float(shape.square().sum()),
            tensor(hertz.astype(np.float32)),
        )
        scale, out, before = (
            2 / (noise_floor.SIZE * energy * audio.shape[1]),
            torch.zeros(
                (len(whole_sound) + 2 * size, audio.shape[1]), device=audio.device
            ),
            max(PAD, round(SEEN_BEFORE_S * rate / hop)),
        )
        here, begun, clear_so_far = (
            fade(hertz, *from_hz) * (1 - fade(hertz, *to_hz)),
            None,
            None,
        )
        inside_here = tensor(np.flatnonzero(array(here) > 0.5))
        over_the_border, sounded = (
            1 - fade(np.log2(np.maximum(hertz, 1) / np.mean(from_hz)), *CLEAR_OVER),
            [],
        )
        whines = tensor(
            whines_at(
                floors, rate, named, hertz, max(THROUGH_NEAR_HZ, 1.5 * hertz[1])
            ).astype(np.float32)
        )
        lows, turns = (
            1 - fade(hertz, *EVENLY_LOWS_HZ),
            fade(hertz, *TURNS_HZ[:2]) * fade(rate / 2 - hertz, 0, TURNS_HZ[2]),
        )
        chance = 1 + EVENLY_CHANCE_IN_LOWS * lows
        roomy = rows_at(
            hertz, np.arange(surges.shape[1]) * rate / noise_floor.SIZE, surges
        )
        surging = (
            ((SURGE_TIMES[1] + (SURGE_TIMES[0] - SURGE_TIMES[1]) * lows) * roomy).clamp(
                max=SURGE_MOST
            )
            - 1
        ) * (1 - fade(hertz, *SURGE_TO_HZ))
        sure = fade(
            np.minimum(hertz, 4500.0)
            * (2 ** (EVENLY_OCTAVE / 2) - 1)
            * 2
            / hertz[1]
            * frames
            / 3,
            *CELLS_ENOUGH,
        ) * float(sings)
        higher = [
            tensor(
                np.minimum(
                    np.round(np.arange(len(hertz)) * octave).astype(int),
                    int(SURGE_TO_HZ[1] / hertz[1]),
                )
            )
            for octave in SHORT_OCTAVES
        ]
        rows = floor_rows(floors, hertz, rate)
        hum_rows, beside_rows = (
            lines_of_the_noise(rows, hertz),
            beside_of(rows, hertz),
        )
        heavy_rows, wide_rows = (
            even(rows, hertz, EVENLY_OCTAVE, EVENLY_TOP_HZ),
            boxed(rows, HUM_BINS, 1),
        )
        for first in range(0, count, HOLDS_CHUNK * PIECES):
            last = min(first + HOLDS_CHUNK * PIECES, count)
            begin, end = (max(0, first - before), min(count, last + before))
            heard, cut = (
                tensors.spectra(wave, begin, end, size, hop, shape)
                for wave in (whole_sound, whole_cut)
            )
            at = np.clip(np.arange(begin, end) * hop - edge, 0, length - 1)
            calm = over_time(np.interp(at / HOP, np.arange(len(rest)), rest))
            told = over_time(known[second_of(at, rate, len(known))])
            partial = over_time(
                lowest[
                    np.minimum(np.round(at / straight.HOP).astype(int), len(lowest) - 1)
                ]
            )
            pitched, second = (
                partial.isfinite(),
                tensor(second_of(at, rate, len(floors))),
            )
            power, floor = (tensors.energy(heard) * scale, rows[second])
            heavy = (
                boxed(even(power, hertz, EVENLY_OCTAVE, EVENLY_TOP_HZ), 3, 0)
                / heavy_rows[second]
            )
            sounds = torch.maximum(
                fade(decibels(heavy), *EVENLY_TO_DB),
                pitched.to(torch.float32) if sings else 1 - calm,
            )
            hum = hum_rows[second] * told
            swells = boxed(boxed(power, HUM_BINS, 1), 3, 0) / wide_rows[second]
            line = boxed(boxed(power, 3, 1), 3, 0)
            beside_line = beside_of(line, hertz)
            stands = (
                10
                * (
                    line.clamp(min=noise_floor.TINY)
                    / beside_line.clamp(min=noise_floor.TINY)
                ).log10()
            )
            alone, stands = (
                wider(boxed(fade(stands, *seen_db), 3, 0))
                for seen_db in (HUM_ALONE_DB, HUM_SEEN_DB)
            )
            swells_db, tone = (decibels(swells), real_hz / partial)
            over_note, passes = (
                fade(tone, *UNDER_THE_NOTE),
                fade(swells_db, *PASSED_BY_DB),
            )
            goes = (
                hum
                * stands
                * (
                    (1 - fade(swells_db, *HUM_SWELLS_DB)) * (1 - over_note)
                    + (1 - passes) * over_note
                )
            )
            level = held_to(beside_rows[second] / SEEN_TO_MEAN, floor, 0)
            cut = cut * (1 - hum * over_note * passes * (1 - level))[:, None]
            seen, found, goes_so_far = lines_seen(
                power / floor, hertz, sounds, calm, begun
            )
            begun = goes_so_far[max(0, last - before - 1 - begin)].clone()
            del stands, over_note, passes, level, goes_so_far, heavy
            sung = (tone > 1 - ON_A_PARTIAL) & (
                ((tone - tone.round()).abs() < ON_A_PARTIAL) | (tone > PARTIALS_TOLD)
            )
            whining = whines * ~sung * (1 - fade(swells_db, *WHINE_ITSELF_DB))
            seen = seen * (1 - goes) * (1 - whining)
            clear = (1 - found) * (1 - hum) + 0.001
            parts = [
                (
                    even(power * clear, hertz, octave, EVENLY_TOP_HZ),
                    even(floor * clear, hertz, octave, EVENLY_TOP_HZ),
                    wide,
                )
                for octave, wide in ((EVENLY_OCTAVE, frames), (EVENLY_WIDE, 3 * frames))
            ]
            del tone, sung, swells_db, clear, sounds
            moment = (parts[1][0] / parts[1][1]).clamp(max=OVER_AT_MOST)
            sides = beside_in_time(moment).clamp(min=1e-09)
            told_apart = size < KNOCK_UNDER * max(1, round(rate / 48000))
            knock = (
                fade(moment / sides, KNOCK_MOST, KNOCK_TIMES[0])
                if told_apart
                else torch.zeros_like(moment)
            )
            calmer = torch.where(knock > 0, sides, 0) if told_apart else knock
            over, far = (
                (
                    boxed(heard_in * (1 - knock) + calmer * floor_in * knock, wide, 0)
                    / boxed(floor_in, wide, 0)
                ).clamp(max=OVER_AT_MOST)
                for heard_in, floor_in, wide in parts
            )
            inside_body = over_time(
                np.interp(at / noise_floor.HOP, np.arange(len(bodies)), bodies)
            )
            del parts, knock, calmer
            quick, hour = (
                boxed(moment, 3, 0),
                tensor(np.minimum((at / rate).astype(int), len(floors) - 1)),
            )
            usual, surge = (roomy[hour], surging[hour])
            clear_of_room = quick / usual.clamp(min=1)
            least_of = torch.minimum(over, far)
            over = far + (over - far) * torch.maximum(
                fade(least_of, *EVENLY_NEAR), sure
            )
            octaves = [clear_of_room[:, one] for one in higher]
            in_three = torch.maximum(torch.maximum(octaves[0], octaves[1]), octaves[2])
            short = (
                (1 - fade(hertz, *SHORT_HZ))
                * torch.maximum(
                    fade(torch.maximum(in_three, octaves[3]), *SHORT_CLEAR),
                    fade(clear_of_room, *SHORT_ALONE),
                )
                * fade(quick / sides, *SHORT_TIMES)
            )
            body = fade(hertz, *BODY_HZ) * torch.maximum(
                inside_body, fade(in_three, *BODY_CLEAR)
            )
            del octaves, in_three, clear_of_room, far
            short = torch.maximum(short, body)
            surge = surge * (1 - body)
            least_of = torch.minimum(least_of, quick)
            like_the_room = (
                (
                    1
                    - (
                        (least_of / (1 + surge).clamp(min=1) - 1) / (SURGE_FADE - 1)
                    ).clamp(0, 1)
                )
                * (surge > 0)
                * (1 - short)
            )
            over = over + (least_of - over) * like_the_room
            del short, least_of
            usual, among = (usual[:, inside_here], over[:, inside_here])
            loudest = tensors.quantile(among, CLEAR_QUANTILE, 1)[:, None]
            stands_clear = tensors.quantile(
                among / usual.clamp(min=1), CLEAR_QUANTILE, 1
            )[:, None]
            loudest = torch.where(
                usual.amin(1)[:, None] > 0,
                CLEAR_TIMES[0]
                + (stands_clear - CLEAR_OF_ROOM[0])
                * (CLEAR_TIMES[1] - CLEAR_TIMES[0])
                / (CLEAR_OF_ROOM[1] - CLEAR_OF_ROOM[0]),
                loudest,
            )
            lasts = nth_lowest(
                padded(loudest, CLEAR_FRAMES // 2, CLEAR_FRAMES // 2, 0),
                CLEAR_FRAMES,
                CLEAR_FRAMES // 2,
                0,
            )
            surely = torch.maximum(fade(lasts, *CLEAR_TIMES), pitched)
            sounded.append(
                np.stack([at, array(surely[:, 0])])[:, first - begin : last - begin]
            )
            starts = (
                torch.maximum(
                    surely, over_time(np.interp(at, *below)) * over_the_border
                )
                if below is not None
                else surely
            )
            clearly = goes_on(
                torch.maximum(fade(over, *FAINT_TIMES), surely), starts, clear_so_far
            )
            clear_so_far = clearly[max(0, last - before - 1 - begin)].clone()
            unsure = torch.maximum(
                (EVENLY_CHANCE + EVENLY_CHANCE_IN_REST * calm) * chance,
                EVENLY_CHANCE_ALONE * (1 - torch.maximum(clearly, body)),
            )
            unsure = torch.maximum(unsure, surge * like_the_room)
            del clearly, body, surge, like_the_room, among
            if told_apart:
                over = over + (torch.maximum(over, quick) - over) * fade(
                    moment / sides, *KNOCK_TIMES
                )
            del moment, sides, quick
            soft = 1 - fade(decibels(over), *EVENLY_TO_DB)
            over = (over - 1 - unsure).clamp(min=0)
            sound = over / (1 + over)
            unsung = boxed((~pitched).to(torch.float32), 5, 0)
            soft = (
                soft
                + (1 - fade(decibels(over + 1), *UNSUNG_TO_DB) - soft) * unsung * turns
            )
            weigh = soft + 0.001
            del over, unsure
            heavy = even(weigh, hertz, EVENLY_OCTAVE / 2, EVENLY_TOP_HZ / 2)
            for _ in range(2):
                sound = (
                    even(sound * weigh, hertz, EVENLY_OCTAVE / 2, EVENLY_TOP_HZ / 2)
                    / heavy
                )
            sound = boxed(sound, 3, 0).clamp(0, 1)
            share = torch.complex(
                1 - sound, -turns * (1 - found) * (sound * (1 - sound)).sqrt()
            )
            share = 1 - (1 - share) * (
                1
                - whining
                * (1 - held_to(beside_line / SEEN_TO_MEAN, line, noise_floor.TINY))
            )
            held_low = torch.where(
                pitched, held_to(HUM_UNDER_NOTE_TIMES, swells, 1e-09), 1
            )
            share = share * (1 - goes) + goes * (held_low + (1 - held_low) * alone)
            whole = (here * told * (1 - seen) * torch.maximum(soft, goes))[:, None]
            inside = slice(first - begin, last - begin)
            made = (1 - whole[inside]) * cut[inside] + whole[inside] * share[inside][
                :, None
            ] * heard[inside]
            tensors.laid(out, tensors.back(made, size, shape), first, hop)
        taken, below = (
            out[size + edge : size + edge + length] * (hop / energy),
            np.concatenate(sounded, 1),
        )
    return taken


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
    taken = evenly(taken, audio, drifted, known, rest, lowest, rate, sings, named)
    taken = lines_through_the_notes(
        taken, audio, drifted, known, rest, lowest, rate, named, waves
    )
    if sings:
        taken = only_the_room(taken, audio, drifted, rest, lowest, rate)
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
            parts.append(
                cut_whole(
                    audio[first:last],
                    rate,
                    sings,
                    stays_hz,
                    named_hz,
                    beside,
                    any(first <= place * rate < last for place in lines_alone_s),
                    told_noise,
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
        "borders_s": list(borders_s),
        "parts": [told for _, told in parts],
    }
    return (np.concatenate([noise for noise, _ in parts]), told)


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
        drifts = without_what_stays(
            lines_that_drift(without, floors, known, rate) / floors, rate, stays_hz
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
        noise = lines + without_clicks(
            noise - waves, rate, sounding(noise, audio, rate)[:, None] if sings else 1.0
        )
        if known.any() and (not known.all()) and (not shutting):
            noise = lines + (noise - lines) * known_at(len(noise), known, rate)
    noise = array(noise_floor.as_written(noise, exact))
    if not np.isfinite(noise).all():
        raise ValueError("the cut holds values that are no numbers")
    told = {
        "seconds": round(len(audio) / rate, 1),
        "floor_known_s": int(known.sum()),
        "rests_shut_s": shut,
        "floor_over_the_quietest_db": read.over_the_quietest_db,
        "takes": read.takes,
        "lines_hz": [line.hertz for line in named],
        "moved": moved,
        "gate_shuts_s": [gate.shuts_s for gate in shutting],
        "rooms": read.heard,
    }
    return (noise, told)
