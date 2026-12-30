from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy import fft, linalg

import musetric_toolkit.stem_sources.rounds.split_roles as split
from musetric_toolkit.stem_sources.locations import probe_for
from musetric_toolkit.stem_sources.output import emit
from musetric_toolkit.stem_sources.rounds import equaliser

albumdb = split.albumdb
rebuild = split.rebuild
RATE = split.RATE
RESAMPLE = "aresample=44100:filter_size=64:phase_shift=10"
FULL_SCALE = 1 << 23
PEAK = 0.95
LAG_LIMIT = 60 * RATE
MEASURED = 60 * RATE
BEFORE = RATE // 50
RESPONSE = 3 * RATE
STEPS = 100
RIDGE = 1e-05
SMOOTHING = 10
PASSES = 2
GAIN_PASSES = 4
STIFFNESS = 0.1
STIFF_FLOOR = 0.0001
DIRECT = RATE // 2000
FRAME = RATE // 10
AUDIBLE_DB = 24
SILENT_DB = 50
SHORT_FRAME = RATE // 20
ONSET = RATE // 100
ONSET_DB = 30
RISE_DB = 20
QUIET = 10
LOUD_DB = 12
BANDS_MS = (0.5, 5, 20, 50, 100, 300, 1000, 3000)
ECHO = RATE // 500
ECHO_FROM_MS = 5
ECHO_OVER = 8
ECHO_ABOVE_DB = -30
ECHOES = 8
DECAY_BLOCK = RATE // 20
DECAY_BLOCKS = 4
DECAY_OVER = 3


def db(power: float) -> float:
    return float(10 * np.log10(max(power, 1e-20)))


def rounded(value: float) -> float:
    return round(float(value), 1)


def power(samples: np.ndarray) -> float:
    return float(np.mean(np.square(samples)))


def decoded(tools, path: Path) -> np.ndarray:
    samples = rebuild.decode(tools, rebuild.Recipe({"resample": RESAMPLE}), path)
    return np.repeat(samples, 2, axis=1) if samples.shape[1] == 1 else samples


def fft_size(samples: int) -> int:
    return fft.next_fast_len(samples, real=True)


def lag_of(dry: np.ndarray, wet: np.ndarray) -> tuple[int, float]:
    first, second = (np.diff(dry), np.diff(wet))
    size = fft_size(max(len(first), len(second)) + LAG_LIMIT)
    found = fft.irfft(fft.rfft(second, size) * np.conj(fft.rfft(first, size)), size)
    near = np.concatenate([found[-LAG_LIMIT:], found[: LAG_LIMIT + 1]])
    near /= np.sqrt(np.sum(first**2) * np.sum(second**2))
    best = int(np.argmax(np.abs(near)))
    return (best - LAG_LIMIT, float(near[best]))


def moved(samples: np.ndarray, lag: int, length: int) -> np.ndarray:
    placed = np.zeros((length, *samples.shape[1:]))
    start, end = (max(0, lag), min(length, len(samples) + lag))
    placed[start:end] = samples[start - lag : end - lag]
    return placed


def loudest(samples: np.ndarray, length: int) -> slice:
    if len(samples) <= length:
        return slice(0, len(samples))
    total = np.concatenate([[0], np.cumsum(samples**2)])
    start = int(np.argmax(total[length:] - total[:-length]))
    return slice(start, start + length)


def responses(
    sources: list[np.ndarray], target: np.ndarray
) -> tuple[np.ndarray, float]:
    taps, count = (BEFORE + RESPONSE, len(sources))
    size, short = (fft_size(len(target) + taps), fft_size(2 * taps))
    spectra = [fft.rfft(source.astype(np.float32), size) for source in sources]
    late = fft.rfft(
        np.concatenate([np.zeros(BEFORE), target])[:size].astype(np.float32), size
    )
    rest = np.stack(
        [fft.irfft(late * np.conj(own), size)[:taps] for own in spectra]
    ).astype(np.float64)
    matrix = np.zeros((short // 2 + 1, count, count), complex)
    smooth = np.zeros_like(matrix)
    fade = 1 - np.arange(taps) / taps
    for row in range(count):
        for column in range(row, count):
            shared = fft.irfft(np.conj(spectra[row]) * spectra[column], size).astype(
                np.float64
            )
            lags = np.zeros(short)
            lags[:taps], lags[-taps + 1 :] = (shared[:taps], shared[-taps + 1 :])
            matrix[:, row, column] = fft.rfft(lags)
            lags[:taps] *= fade
            lags[-taps + 1 :] *= fade[:0:-1]
            smooth[:, row, column] = fft.rfft(lags)
            matrix[:, column, row], smooth[:, column, row] = (
                np.conj(own[:, row, column]) for own in (matrix, smooth)
            )
    ridge = RIDGE * float(
        np.mean([matrix[:, own, own].real.mean() for own in range(count)])
    )
    inverse = np.linalg.inv(smooth + SMOOTHING * ridge * np.eye(count))
    matrix += ridge * np.eye(count)

    def through(taps_in: np.ndarray, gains: np.ndarray) -> np.ndarray:
        return fft.irfft(
            np.einsum("frc,cf->rf", gains, fft.rfft(taps_in, short)), short
        )[:, :taps]

    found = np.zeros((count, taps))
    step = better = through(rest, inverse)
    scale = float(np.sum(rest * step))
    goal = scale * 1e-14
    for _ in range(STEPS):
        if scale <= goal:
            break
        turned = through(step, matrix)
        length = scale / float(np.sum(step * turned))
        found += length * step
        rest -= length * turned
        better = through(rest, inverse)
        previous, scale = (scale, float(np.sum(rest * better)))
        step = better + scale / previous * step
    made_of = sum(
        (applied(source, own) for source, own in zip(sources, found, strict=False))
    )
    return (found, db(np.sum((target - made_of) ** 2) / np.sum(target**2)))


def response(source: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, float]:
    found, left = responses([source], target)
    return (found[0], left)


def applied(source: np.ndarray, taps: np.ndarray) -> np.ndarray:
    size = fft_size(len(source) + len(taps))
    return fft.irfft(fft.rfft(taps, size) * fft.rfft(source, size), size)[
        BEFORE : BEFORE + len(source)
    ]


def without_late(
    dry: np.ndarray, wet: np.ndarray, direct: int
) -> tuple[np.ndarray, np.ndarray]:
    part = loudest(dry, MEASURED)
    source, target = (dry[part], wet[part])
    found = response(source, target)[0]
    found[BEFORE - DIRECT : BEFORE + direct + 1] = 0
    return (source, target - applied(source, found))


def direct_gain(dry: np.ndarray, wet: np.ndarray) -> float:
    gain = 0.0
    for _ in range(PASSES):
        source, direct = without_late(dry, wet - gain * dry, DIRECT)
        gain += float(np.sum(direct * source) / np.sum(source**2))
    return gain


def equalised(dry: np.ndarray, wet: np.ndarray, taps: int) -> np.ndarray:
    return equaliser.applied(dry, equaliser.fitted(*without_late(dry, wet, taps), taps))


def moving_gain(source: np.ndarray, target: np.ndarray, hop: int) -> np.ndarray:
    count = len(source) // hop + 2
    left = np.arange(len(source)) // hop
    share = np.arange(len(source)) % hop / hop
    energy, shared = (source**2, source * target)
    own = np.bincount(left, energy * (1 - share) ** 2, count) + np.bincount(
        left + 1, energy * share**2, count
    )
    across = np.bincount(left, energy * share * (1 - share), count)[:-1]
    goal = np.bincount(left, shared * (1 - share), count) + np.bincount(
        left + 1, shared * share, count
    )
    around = np.sqrt((own[:-1] + 1e-20) * (own[1:] + 1e-20))
    stiff = STIFFNESS * around + STIFF_FLOOR * own.max()
    own[:-1] += stiff
    own[1:] += stiff
    bands = np.stack([np.concatenate([[0], across - stiff]), own + 1e-09 * own.max()])
    knots = linalg.solveh_banded(bands, goal)
    return knots[left] * (1 - share) + knots[left + 1] * share


def followed(
    dry: np.ndarray, wet: np.ndarray, taps: int, hop: int
) -> tuple[np.ndarray, np.ndarray]:
    middle, target = (dry.mean(axis=1), wet.mean(axis=1))
    lead, gain, late = (middle, np.ones(len(middle)), np.zeros_like(wet))
    for _ in range(GAIN_PASSES):
        for side in range(2):
            found = responses([lead], wet[:, side])[0][0]
            found[BEFORE - DIRECT : BEFORE + taps + 1] = 0
            late[:, side] = applied(lead, found)
        direct = target - late.mean(axis=1)
        part = loudest(middle, MEASURED)
        voice = equaliser.applied(
            middle, equaliser.fitted((middle * gain)[part], direct[part], taps)
        )
        gain = moving_gain(voice, direct, hop)
        lead = voice * gain
    sides = np.sum((wet - late) * lead[:, None], axis=0) / np.sum(lead**2)
    return (lead[:, None] * sides, gain)


def loud_gains(dry: np.ndarray, wet: np.ndarray) -> list[float]:
    count = len(dry) // SHORT_FRAME
    first = dry[: count * SHORT_FRAME].reshape(count, SHORT_FRAME)
    second = wet[: count * SHORT_FRAME].reshape(count, SHORT_FRAME)
    own = np.sum(first**2, axis=1)
    loud = own > own.max() * 10 ** (-LOUD_DB / 10)
    return [
        float(value)
        for value in np.percentile(
            np.sum(first * second, axis=1)[loud] / own[loud], [1, 50, 99]
        )
    ]


def local_gains(dry: np.ndarray, wet: np.ndarray) -> list[float]:
    return [
        round(float(20 * np.log10(abs(value) + 1e-09)), 2)
        for value in loud_gains(dry, wet)
    ]


def frame_loud(samples: np.ndarray) -> np.ndarray:
    levels = np.convolve(samples**2, np.ones(SHORT_FRAME) / SHORT_FRAME, mode="same")
    return levels > levels.max() * 10 ** (-LOUD_DB / 10)


def frame_levels(samples: np.ndarray) -> np.ndarray:
    count = len(samples) // FRAME
    return 10 * np.log10(
        np.mean(samples[: count * FRAME].reshape(count, -1) ** 2, axis=1) + 1e-20
    )


def active_level(levels: np.ndarray) -> float:
    active = levels[levels > levels.max() - AUDIBLE_DB]
    return db(float(np.mean(10 ** (active / 10))))


def onset_level(dry: np.ndarray, effect: np.ndarray) -> tuple[int, float | None]:
    count = len(dry) // ONSET
    voice = 10 * np.log10(
        np.mean(dry[: count * ONSET].reshape(count, -1) ** 2, axis=1) + 1e-20
    )
    other = 10 * np.log10(
        np.mean(effect[: count * ONSET].reshape(count, -1) ** 2, axis=1) + 1e-20
    )
    top = voice.max()
    found = [
        place
        for place in range(QUIET, count)
        if voice[place] > top - ONSET_DB
        and voice[place - QUIET : place].max() < voice[place] - RISE_DB
        and (other[place - QUIET : place].max() < voice[place] - ONSET_DB)
    ]
    return (
        len(found),
        (
            rounded(np.median([other[place] - voice[place] for place in found]))
            if found
            else None
        ),
    )


def echoes(found: np.ndarray) -> list[list[float]]:
    start = BEFORE + RATE * ECHO_FROM_MS // 1000
    count = (len(found) - start) // ECHO
    energy = np.sum(
        found[start : start + count * ECHO].reshape(count, ECHO) ** 2, axis=1
    ) / np.sum(found**2)
    around = np.array(
        [np.median(energy[max(0, place - 15) : place + 16]) for place in range(count)]
    )
    peaks = [
        place
        for place in range(1, count - 1)
        if energy[place] >= max(energy[place - 1], energy[place + 1])
        and energy[place] > ECHO_OVER * around[place]
        and (db(energy[place]) > ECHO_ABOVE_DB)
    ]
    kept = sorted(sorted(peaks, key=lambda place: -energy[place])[:ECHOES])
    return [
        [round(ECHO_FROM_MS + place * 1000 * ECHO / RATE), rounded(db(energy[place]))]
        for place in kept
    ]


def decay_seconds(found: np.ndarray) -> float | None:
    floor = float(np.mean(found[: BEFORE - DIRECT] ** 2)) * DECAY_BLOCK
    count = RESPONSE // DECAY_BLOCK
    blocks = (
        np.sum(
            found[BEFORE : BEFORE + count * DECAY_BLOCK].reshape(count, DECAY_BLOCK)
            ** 2,
            axis=1,
        )
        - floor
    )
    start = int(np.argmax(blocks))
    under = np.flatnonzero(blocks[start:] < DECAY_OVER * floor)
    end = start + int(under[0]) if len(under) else count
    if end - start < DECAY_BLOCKS:
        return None
    slope = np.polyfit(
        np.arange(start, end) * DECAY_BLOCK / RATE, 10 * np.log10(blocks[start:end]), 1
    )[0]
    return round(-60 / float(slope), 2) if slope < 0 else None


def response_record(dry: np.ndarray, effect: np.ndarray) -> dict:
    part = loudest(dry, MEASURED)
    sides = (
        [effect[:, 0]]
        if np.array_equal(effect[:, 0], effect[:, 1])
        else [effect[:, 0], effect[:, 1]]
    )
    found = [response(dry[part], side[part]) for side in sides]
    energy = sum((taps**2 for taps, _ in found))
    whole = float(np.sum(energy))
    edges = [round(value * RATE / 1000) for value in BANDS_MS]
    bands = {
        f"{low:g}-{high:g} ms": rounded(
            db(float(np.sum(energy[BEFORE + start : BEFORE + end])) / whole)
        )
        for low, high, start, end in zip(
            BANDS_MS, BANDS_MS[1:], edges, edges[1:], strict=False
        )
    }
    direct = []
    for taps, _ in found:
        near = taps[BEFORE - DIRECT : BEFORE + DIRECT + 1]
        voice = np.convolve(dry[part], near, mode="same")
        direct.append(power(voice))
    return {
        "measured_from_seconds": rounded(part.start / RATE),
        "measured_seconds": rounded((part.stop - part.start) / RATE),
        "left_by_response_db": [rounded(left) for _, left in found],
        "direct_voice_against_fx_db": rounded(
            db(float(np.mean(direct)) / power(effect[part]))
        ),
        "direct_voice_against_lead_db": rounded(
            db(float(np.mean(direct)) / power(dry[part]))
        ),
        "energy_db": {
            "before": rounded(db(float(np.sum(energy[: BEFORE - DIRECT])) / whole)),
            "0 +- 0.5 ms": rounded(
                db(float(np.sum(energy[BEFORE - DIRECT : BEFORE + DIRECT + 1])) / whole)
            ),
            **bands,
        },
        "echoes_ms_db": [echoes(taps) for taps, _ in found],
        "decay_60_db_seconds": [decay_seconds(taps) for taps, _ in found],
    }


def sound_record(dry: np.ndarray, effect: np.ndarray) -> dict:
    lead, tail = (frame_levels(dry), frame_levels(effect))
    heard = tail > tail.max() - AUDIBLE_DB
    silent = lead < lead.max() - SILENT_DB
    first = int(np.argmax(~silent))
    before = effect[: max(0, first - 1) * FRAME]
    onsets, at_onsets = onset_level(dry, effect)
    return {
        "seconds": rounded(len(effect) / RATE),
        "audible_fx_seconds": rounded(np.sum(heard) / 10),
        "of_them_without_the_voice": rounded(np.sum(heard & silent) / 10),
        "fx_against_lead_db": rounded(active_level(tail) - active_level(lead)),
        "before_the_first_sound_dbfs": (
            rounded(db(power(before))) if len(before) and np.any(before) else None
        ),
        "onsets": onsets,
        "fx_against_lead_at_onsets_db": at_onsets,
        "first_sound_seconds": rounded(first / 10),
        "peak_dbfs": rounded(20 * np.log10(np.max(np.abs(effect)) + 1e-10)),
    }


def name_of(part: str | dict) -> str:
    return Path(part if isinstance(part, str) else part["file"]).stem


def placed(tools, root: Path, part: str | dict) -> np.ndarray:
    if isinstance(part, str):
        return decoded(tools, root / part)
    samples = decoded(tools, root / part["file"]) * part.get("times", 1)
    lag = part.get("lag_samples", 0)
    return moved(samples, lag, len(samples) + lag)


def matched(tools, root: Path, files: list) -> np.ndarray:
    found = [placed(tools, root, part) for part in files]
    length = max(len(samples) for samples in found)
    return sum(moved(samples, 0, length) for samples in found)


def joint_fit(middles: list[np.ndarray], whole: np.ndarray) -> dict:
    taps, left, powers = ([], [], np.zeros(len(middles)))
    for side in range(2):
        found, rest = responses(middles, whole[:, side])
        left.append(rounded(rest))
        taps.append(found.astype(np.float32))
        powers += [
            np.sum(applied(middle, own) ** 2)
            for middle, own in zip(middles, found, strict=False)
        ]
    return {
        "taps": taps,
        "left_db": left,
        "shares_db": [rounded(db(own / np.sum(whole**2))) for own in powers],
    }


def share_of(
    tools, root: Path, item: dict, fits: dict
) -> tuple[np.ndarray, np.ndarray, dict]:
    voices = sorted([item["lead"], *item["others"]], key=json.dumps)
    own = voices.index(item["lead"])
    whole = matched(tools, root, item["return"])
    if not fits:
        middles = [
            moved(matched(tools, root, files), 0, len(whole)).mean(axis=1)
            for files in voices
        ]
        fits["return"] = joint_fit(middles, whole)
        if "mix" in item:
            fits["mix"] = joint_fit(
                middles, moved(matched(tools, root, item["mix"]), 0, len(whole))
            )
    lead = moved(matched(tools, root, item["lead"]), 0, len(whole))
    through = {
        name: np.stack(
            [applied(lead.mean(axis=1), taps[own]) for taps in fit["taps"]], axis=1
        )
        for name, fit in fits.items()
    }
    record = {}
    for name, fit in fits.items():
        labels = [name_of(files[0]) for files in voices]
        record |= {
            f"left_of_the_{name}_db": fit["left_db"],
            f"shares_of_the_{name}_db": dict(
                zip(labels, fit["shares_db"], strict=False)
            ),
        }
    if "mix" in fits:
        gain = float(np.sqrt(np.sum(through["mix"] ** 2) / np.sum(lead**2)))
        record["gain_in_the_mix_db"] = round(20 * float(np.log10(gain)), 2)
        lead = lead * gain
    return (lead, through["return"], record)


def voices_apart(tools, root: Path, item: dict) -> tuple[np.ndarray, np.ndarray, dict]:
    wet = matched(tools, root, item["wet"])
    middles, places = ([], {})
    for files in item["voices"]:
        middle = matched(tools, root, files).mean(axis=1)
        lag, likeness = lag_of(middle, wet.mean(axis=1))
        middles.append(moved(middle, lag, len(wet)))
        places[name_of(files[0])] = {"lag_samples": lag, "likeness": round(likeness, 4)}
    part = loudest(sum(middles), MEASURED)
    direct = slice(
        BEFORE - DIRECT, BEFORE + equaliser.taps_of(item["equaliser_ms"]) + 1
    )
    lead, left = (np.zeros_like(wet), [])
    for side in range(2):
        found, rest = responses([middle[part] for middle in middles], wet[part, side])
        left.append(rounded(rest))
        for middle, taps in zip(middles, found, strict=False):
            near = np.zeros_like(taps)
            near[direct] = taps[direct]
            lead[:, side] += applied(middle, near)
    return (
        lead,
        wet - lead,
        {
            "voices": places,
            "equaliser_ms": item["equaliser_ms"],
            "left_by_all_responses_db": left,
            "local_gain_db": local_gains(lead.mean(axis=1), wet.mean(axis=1)),
        },
    )


def effect_of(
    tools, root: Path, item: dict, fits: dict
) -> tuple[np.ndarray, np.ndarray, dict]:
    if "return" in item:
        return share_of(tools, root, item, fits)
    if "voices" in item:
        return voices_apart(tools, root, item)
    dry, wet = (matched(tools, root, item["dry"]), matched(tools, root, item["wet"]))
    lag, likeness = lag_of(dry.mean(axis=1), wet.mean(axis=1))
    dry = moved(dry, lag, len(wet))
    record = {"lag_samples": lag, "likeness": round(likeness, 4)}
    if "seconds" in item:
        passage = slice(*(round(edge * RATE) for edge in item["seconds"]))
        dry, wet = (dry[passage], wet[passage])
        record["passage_seconds"] = item["seconds"]
    middle = dry.mean(axis=1)
    if "gain_ms" in item:
        lead, moving = followed(
            dry,
            wet,
            equaliser.taps_of(item["equaliser_ms"]),
            round(item["gain_ms"] * RATE / 1000),
        )
        loud = frame_loud(lead.mean(axis=1))
        record |= {
            "equaliser_ms": item["equaliser_ms"],
            "gain_ms": item["gain_ms"],
            "moving_gain_db": [
                round(20 * float(np.log10(abs(value) + 1e-09)), 1)
                for value in np.percentile(
                    moving[loud] / np.median(moving[loud]), [1, 50, 99]
                )
            ],
        }
        gain = 1.0
    elif "equaliser_ms" in item:
        taps = equaliser.taps_of(item["equaliser_ms"])
        lead = np.stack(
            [equalised(middle, wet[:, side], taps) for side in range(2)], axis=1
        )
        record["equaliser_ms"] = item["equaliser_ms"]
        gain = 1.0
    else:
        gain = direct_gain(middle, wet.mean(axis=1))
        lead = dry
    record["gain_db"] = round(20 * float(np.log10(abs(gain))), 2)
    record["inverted"] = gain < 0
    record["local_gain_db"] = local_gains(lead.mean(axis=1) * gain, wet.mean(axis=1))
    return (lead, wet / gain - lead, record)


def role_of(item: dict, part: dict) -> dict:
    name = item.get("roles_of", item["id"])
    found = [
        track
        for song in split.read_json(Path(item["roles"]))["songs"]
        if song["id"] == name
        for track in song["tracks"]
        if track["name"] == part["track"]
    ]
    if not found or not any(
        passage["role"] == "dry_lead" for passage in found[0]["passages"]
    ):
        raise SystemExit(
            f"{item['id']}: {part['track']} of {name} never leads in {item['roles']}"
        )
    return found[0]


def leading(item: dict, part: dict, samples: np.ndarray) -> np.ndarray:
    if "track" not in part:
        return samples
    stems = {name: np.zeros_like(samples) for name in split.STEMS}
    split.add_track(stems, samples, role_of(item, part))
    return stems["dry_lead"]


def in_the_stem(
    item: dict, part: dict, stem: np.ndarray, lead: np.ndarray, effect: np.ndarray
) -> tuple:
    lag, _ = lag_of(lead.mean(axis=1), stem.mean(axis=1))
    lead, effect = (moved(lead, lag, len(stem)), moved(effect, lag, len(stem)))
    heard = leading(item, part, lead)
    scale = loud_gains(heard.mean(axis=1), stem.mean(axis=1))[1]
    return (
        lead * scale,
        effect * scale,
        heard * scale,
        leading(item, part, effect) * scale,
        {"scale_db": round(20 * float(np.log10(scale)), 2), "lag_samples": lag},
    )


def write(tools, path: Path, samples: np.ndarray) -> str:
    ints = np.rint(samples * FULL_SCALE).astype(np.int64)
    if np.max(np.abs(ints)) >= FULL_SCALE:
        raise SystemExit(f"{path}: over full scale")
    path.unlink(missing_ok=True)
    return split.write_stem(tools, path, ints.astype(np.int32))


def made(job: tuple[dict, argparse.Namespace]) -> dict:
    item, args = job
    ffmpeg = Path(args.ffmpeg)
    tools = rebuild.Tools(str(ffmpeg), probe_for(ffmpeg))
    stem = decoded(tools, args.data / item["stem"]) if "stem" in item else None
    lead = effect = 0
    records, fits = ([], {})
    for part in item.get("parts", [item]):
        voice, wet, record = effect_of(tools, args.data, item | part, fits)
        heard, tail = (voice, wet)
        if stem is not None:
            voice, wet, heard, tail, record["stem"] = in_the_stem(
                item, part, stem, voice, wet
            )
        records.append(record | response_record(voice.mean(axis=1), wet))
        lead, effect = (lead + heard, effect + tail)
    record = {"id": item["id"], "song": item["song"]}
    record |= {"parts": records} if "parts" in item else records[0]
    if stem is not None:
        record["left_of_the_stem_db"] = rounded(
            db(np.sum((stem - lead) ** 2) / np.sum(stem**2))
        )
    elif (peak := max(np.max(np.abs(lead)), np.max(np.abs(effect)))) > PEAK:
        lead, effect = (lead * PEAK / peak, effect * PEAK / peak)
        record["turned_down_db"] = round(20 * float(np.log10(PEAK / peak)), 2)
    record |= sound_record(lead, effect)
    if args.out and (not item.get("measure_only")):
        folder = args.out / item["id"]
        record["md5"] = {"fx": write(tools, folder / "fx.flac", effect)}
        if stem is None:
            record["md5"]["dry_lead"] = write(tools, folder / "dry_lead.flac", lead)
    return record


def make(args: argparse.Namespace) -> None:
    items = [
        item
        for item in albumdb.read_json(args.plan)["songs"]
        if not args.only or item["id"] in args.only
    ]
    for item in items:
        for part in item.get("parts", []):
            if "track" in part:
                role_of(item, part)
    kept = albumdb.read_json(args.record)["songs"] if args.record.exists() else []
    with ProcessPoolExecutor(args.workers) as pool:
        for record in pool.map(made, [(item, args) for item in items]):
            emit(json.dumps(record), flush=True)
            kept = sorted(
                [old for old in kept if old["id"] != record["id"]] + [record],
                key=lambda one: one["id"],
            )
            albumdb.write_text(
                args.record, json.dumps({"songs": kept}, indent=1) + "\n"
            )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Make the time effects of a lead, fx, as its wet "
            "version less its dry one, and measure them."
        )
    )
    parser.add_argument(
        "--plan",
        type=Path,
        required=True,
        help="JSON: per song its dry and wet files, and its stem",
    )
    parser.add_argument(
        "--data",
        type=Path,
        required=True,
        help="folder the paths of the plan start from",
    )
    parser.add_argument(
        "--record",
        type=Path,
        required=True,
        help="JSON the measurements are written to",
    )
    parser.add_argument(
        "--out",
        type=Path,
        help="folder for <song>/fx.flac; without it nothing but the record is written",
    )
    parser.add_argument("--only", nargs="+", help="songs of the plan to make, by id")
    parser.add_argument(
        "--workers", type=int, default=4, help="songs made side by side"
    )
    parser.add_argument(
        "--ffmpeg", required=True, help="path to ffmpeg, with ffprobe beside it"
    )
    return parser.parse_args()


if __name__ == "__main__":
    make(parse_args())
