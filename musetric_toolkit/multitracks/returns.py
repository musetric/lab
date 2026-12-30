from collections.abc import Callable

import numpy as np
from scipy import fft, linalg
from scipy.signal import istft, stft

RATE = 44100
FULL_SCALE = 1 << 23
PEAK = 0.95
MEASURED = 60 * RATE
BEFORE = RATE // 50
RESPONSE = 3 * RATE
STEPS = 100
RIDGE = 1e-5
SMOOTHING = 10
PASSES = 2
GAIN_PASSES = 4
STIFFNESS = 0.1
STIFF_FLOOR = 1e-4
DIRECT = RATE // 2000

SHORT_FRAME = RATE // 20
LOUD_DB = 12


def eq_fft_size(samples: int, taps: int) -> int:
    return 1 << int(np.ceil(np.log2(samples + taps)))


def fitted(dry: np.ndarray, wet: np.ndarray, taps: int, lead_in: int = 0) -> np.ndarray:
    size = eq_fft_size(len(dry), taps)
    late = np.concatenate([np.zeros(lead_in), wet])[: len(dry)]
    source = np.fft.rfft(dry, size)
    own = np.fft.irfft(np.abs(source) ** 2, size)[:taps]
    cross = np.fft.irfft(np.fft.rfft(late, size) * np.conj(source), size)[:taps]
    matrix = own[np.abs(np.subtract.outer(np.arange(taps), np.arange(taps)))]
    matrix[np.diag_indices(taps)] *= 1 + 1e-4
    return np.linalg.solve(matrix, cross)


def eq_applied(
    samples: np.ndarray, coefficients: np.ndarray, lead_in: int = 0
) -> np.ndarray:
    size = eq_fft_size(len(samples), len(coefficients))
    return np.fft.irfft(
        np.fft.rfft(coefficients, size) * np.fft.rfft(samples, size), size
    )[lead_in : len(samples)]


def db(power: float) -> float:
    return float(10 * np.log10(max(power, 1e-20)))


def fft_size(samples: int) -> int:
    return fft.next_fast_len(samples, real=True)


def moved(samples: np.ndarray, lag: int, length: int) -> np.ndarray:
    placed = np.zeros((length, *samples.shape[1:]))
    start, end = max(0, lag), min(length, len(samples) + lag)
    placed[start:end] = samples[start - lag : end - lag]
    return placed


def loudest(samples: np.ndarray, length: int) -> slice:
    if len(samples) <= length:
        return slice(0, len(samples))
    total = np.concatenate([[0], np.cumsum(samples**2)])
    start = int(np.argmax(total[length:] - total[:-length]))
    return slice(start, start + length)


def correlations(spectra: list[np.ndarray], size: int) -> tuple[np.ndarray, np.ndarray]:
    taps = BEFORE + RESPONSE
    count = len(spectra)
    short = fft_size(2 * taps)
    matrix = np.zeros((short // 2 + 1, count, count), complex)
    smooth = np.zeros_like(matrix)
    fade = 1 - np.arange(taps) / taps
    for row in range(count):
        for column in range(row, count):
            shared = fft.irfft(np.conj(spectra[row]) * spectra[column], size).astype(
                np.float64
            )
            lags = np.zeros(short)
            lags[:taps], lags[-taps + 1 :] = shared[:taps], shared[-taps + 1 :]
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
    matrix += ridge * np.eye(count)
    for start in range(0, len(smooth), 4096):
        block = smooth[start : start + 4096]
        block[:] = np.linalg.inv(block + SMOOTHING * ridge * np.eye(count))
    return matrix, smooth


def solve_response(
    rest: np.ndarray, matrix: np.ndarray, inverse: np.ndarray
) -> np.ndarray:
    count, taps = rest.shape
    short = fft_size(2 * taps)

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
        previous, scale = scale, float(np.sum(rest * better))
        step = better + scale / previous * step
    return found


def responses(
    sources: list[np.ndarray], target: np.ndarray
) -> tuple[np.ndarray, float]:
    taps = BEFORE + RESPONSE
    size = fft_size(len(target) + taps)
    spectra = [fft.rfft(source.astype(np.float32), size) for source in sources]
    late = fft.rfft(
        np.concatenate([np.zeros(BEFORE), target])[:size].astype(np.float32), size
    )
    rest = np.stack(
        [fft.irfft(late * np.conj(own), size)[:taps] for own in spectra]
    ).astype(np.float64)
    matrix, inverse = correlations(spectra, size)
    found = solve_response(rest, matrix, inverse)
    made_of = sum(
        applied(source, own) for source, own in zip(sources, found, strict=False)
    )
    return found, db(np.sum((target - made_of) ** 2) / np.sum(target**2))


def response(source: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, float]:
    found, left = responses([source], target)
    return found[0], left


def applied(source: np.ndarray, taps: np.ndarray) -> np.ndarray:
    size = fft_size(len(source) + len(taps))
    return fft.irfft(fft.rfft(taps, size) * fft.rfft(source, size), size)[
        BEFORE : BEFORE + len(source)
    ]


def without_late(
    dry: np.ndarray, wet: np.ndarray, direct: int
) -> tuple[np.ndarray, np.ndarray]:
    part = loudest(dry, MEASURED)
    source, target = dry[part], wet[part]
    found = response(source, target)[0]
    found[BEFORE - DIRECT : BEFORE + direct + 1] = 0
    return source, target - applied(source, found)


def direct_gain(dry: np.ndarray, wet: np.ndarray) -> float:
    gain = 0.0
    for _ in range(PASSES):
        source, direct = without_late(dry, wet - gain * dry, DIRECT)
        gain += float(np.sum(direct * source) / np.sum(source**2))
    return gain


def equalised(dry: np.ndarray, wet: np.ndarray, taps: int) -> np.ndarray:
    return eq_applied(dry, fitted(*without_late(dry, wet, taps), taps))


def moving_gain(source: np.ndarray, target: np.ndarray, hop: int) -> np.ndarray:
    count = len(source) // hop + 2
    left = np.arange(len(source)) // hop
    share = np.arange(len(source)) % hop / hop
    energy, shared = source**2, source * target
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
    bands = np.stack([np.concatenate([[0], across - stiff]), own + 1e-9 * own.max()])
    knots = linalg.solveh_banded(bands, goal)
    return knots[left] * (1 - share) + knots[left + 1] * share


def followed(
    dry: np.ndarray, wet: np.ndarray, taps: int, hop: int, fir_passes: list[list[float]]
) -> tuple[np.ndarray, np.ndarray]:
    filters = np.asarray(fir_passes, dtype=np.float64)
    if filters.shape != (GAIN_PASSES, taps) or not np.isfinite(filters).all():
        raise ValueError("Invalid equalizer coefficients")
    middle, target = dry.mean(axis=1), wet.mean(axis=1)
    lead, gain, late = middle, np.ones(len(middle)), np.zeros_like(wet)
    identical = np.array_equal(wet[:, 0], wet[:, 1])
    for iteration in range(GAIN_PASSES):
        for side in range(2):
            if side and identical:
                late[:, 1] = late[:, 0]
                continue
            found = responses([lead], wet[:, side])[0][0]
            found[BEFORE - DIRECT : BEFORE + taps + 1] = 0
            late[:, side] = applied(lead, found)
        direct = target - late.mean(axis=1)
        voice = eq_applied(middle, filters[iteration])
        gain = moving_gain(voice, direct, hop)
        lead = voice * gain
    sides = np.sum((wet - late) * lead[:, None], axis=0) / np.sum(lead**2)
    return lead[:, None] * sides, gain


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


def pair(
    inputs: dict, load: Callable[[str], np.ndarray]
) -> tuple[np.ndarray, np.ndarray]:
    dry = sum(load(i) for i in inputs["dry_ids"])
    wet = sum(load(i) for i in inputs["wet_ids"])
    dry = moved(dry, inputs["lag_samples"], len(wet))
    if inputs.get("crop"):
        selection = slice(*inputs["crop"])
        dry = dry[selection]
        wet = wet[selection]
    middle = dry.mean(axis=1)
    if inputs.get("hop_samples"):
        lead, _ = followed(
            dry, wet, inputs["taps"], inputs["hop_samples"], inputs["fir_passes"]
        )
        gain = 1.0
    elif inputs.get("taps"):
        lead = np.stack(
            [equalised(middle, wet[:, side], inputs["taps"]) for side in range(2)],
            axis=1,
        )
        gain = 1.0
    else:
        gain = direct_gain(middle, wet.mean(axis=1))
        lead = dry
    return lead, wet / gain - lead


def aligned_return(
    recipe: dict,
    load: Callable[[str], np.ndarray],
    reference: Callable[[], np.ndarray],
    route: Callable,
) -> np.ndarray:
    lead_reference = reference()
    result = np.zeros_like(lead_reference)
    for component in recipe["components"]:
        lead, tail = pair(component, load)
        voice = moved(lead, component["stem_delay"], len(result))
        echo = moved(tail, component["stem_delay"], len(result))
        solo = np.zeros_like(result)
        wet = np.zeros_like(result)
        route(solo, voice, component)
        route(wet, echo, component)
        scale = loud_gains(solo.mean(axis=1), lead_reference.mean(axis=1))[1]
        result += wet * scale
    return result


def normalized_pair(
    recipe: dict, load: Callable[[str], np.ndarray]
) -> tuple[np.ndarray, np.ndarray]:
    lead, return_track = pair(recipe["components"][0], load)
    maximum = max(np.max(np.abs(lead)), np.max(np.abs(return_track)))
    if maximum > PEAK:
        lead = lead * PEAK / maximum
        return_track = return_track * PEAK / maximum
    for samples in (lead, return_track):
        samples[:] *= FULL_SCALE
        np.rint(samples, out=samples)
        samples[:] /= FULL_SCALE
    if "align_id" in recipe:
        align = load(recipe["align_id"])
        summed = lead + return_track
        length = min(len(summed), len(align))
        reference = summed[:length]
        factor = float(np.sum(reference * align[:length]) / np.sum(reference**2))
        lead *= factor
        return_track *= factor
        lead *= recipe["level"]
        return_track *= recipe["level"]
    return lead, return_track


def arrange(audio: np.ndarray, plan: dict) -> np.ndarray:
    first = plan["effect"].get("start", 0)
    aligned = moved(audio, -first, plan["frames"])
    for a, b, length in plan.get("silences", []):
        fade = np.linspace(1, 0, length)[:, None]
        aligned[a : a + length] *= fade
        aligned[a + length : b - length] = 0
        aligned[b - length : b] *= fade[::-1]
    aligned *= 10 ** (plan["gain_db"] / 20)
    return aligned


def shared_return(
    spec: dict, load: Callable[[str], np.ndarray]
) -> dict[str, np.ndarray]:
    target = load(spec["return_id"])
    ids = spec["voice_ids"]
    middles = [load(id_).mean(1) for id_ in ids]
    shares = {id_: np.zeros_like(target) for id_ in ids}
    for side in range(2):
        filters = responses(middles, target[:, side])[0].astype(np.float32)
        for id_, middle, taps in zip(ids, middles, filters, strict=False):
            shares[id_][:, side] = applied(middle, taps)
    lead_id = spec["lead_id"]
    lead = load(lead_id)
    fitted = np.rint(lead * FULL_SCALE) / FULL_SCALE
    scale = float(np.sum(fitted * lead) / np.sum(fitted**2))
    shares[lead_id] = (np.rint(shares[lead_id] * FULL_SCALE) / FULL_SCALE) * scale
    shares["lead"] = fitted * scale
    return shares


def split_power(first: np.ndarray, second: np.ndarray, total: np.ndarray) -> np.ndarray:
    options = dict(fs=RATE, nperseg=2048)
    a = np.abs(stft(first, **options)[2]) ** 2
    b = np.abs(stft(second, **options)[2]) ** 2
    rest = stft(total - first - second, **options)[2]
    return istft(rest * a / (a + b + 1e-30), **options)[1][: len(total)]


def takes(spec: dict, load: Callable[[str], np.ndarray]) -> dict[str, np.ndarray]:
    target = load(spec["wet_id"])
    inputs = [
        moved(load(i).mean(1), lag, len(target))
        for i, lag in zip(spec["voice_ids"], spec["delays"], strict=False)
    ]
    section = loudest(sum(inputs), MEASURED)
    direct = slice(BEFORE - DIRECT, BEFORE + spec["taps"] + 1)
    near = [np.zeros_like(target) for _ in inputs]
    late = [np.zeros_like(target) for _ in inputs]
    for side in range(2):
        taps = responses([a[section] for a in inputs], target[section, side])[0]
        for i, (source, impulse) in enumerate(zip(inputs, taps, strict=False)):
            voice = np.zeros_like(impulse)
            voice[direct] = impulse[direct]
            near[i][:, side] = applied(source, voice)
            late[i][:, side] = applied(source, impulse - voice)
    del inputs
    direct_mix = sum(near)
    quantized = np.rint(direct_mix * FULL_SCALE) / FULL_SCALE
    level = float(np.sum(direct_mix * quantized) / np.sum(direct_mix**2))
    effect = np.rint((target - direct_mix) * FULL_SCALE) / FULL_SCALE
    del target, direct_mix, quantized
    for signal in near + late:
        signal[:] *= level
    for side in range(2):
        rest = split_power(late[0][:, side], late[1][:, side], effect[:, side])
        late[1][:, side] = effect[:, side] - late[0][:, side] - rest
        late[0][:, side] += rest
    return {
        "first": near[0],
        "second": near[1],
        "first_fx": late[0],
        "second_fx": late[1],
    }


def mix_return(
    recipe: dict,
    load: Callable[[str], np.ndarray],
    reference: Callable[[], np.ndarray],
    route: Callable,
) -> np.ndarray:
    wet = load(recipe["return_id"])
    n = len(wet)
    taps = BEFORE + RESPONSE
    size = fft_size(n + taps)
    spectra = []
    for key in recipe["ordered_ids"]:
        middle = moved(load(key), 0, n).mean(axis=1)
        spectra.append(fft.rfft(middle.astype(np.float32), size))
    del middle
    right = []
    for target in (wet, moved(load(recipe["mix_id"]), 0, n)):
        for side in range(2):
            shifted = np.concatenate([np.zeros(BEFORE), target[:, side]])[:size]
            late = fft.rfft(shifted.astype(np.float32), size)
            right.append(
                np.stack(
                    [fft.irfft(late * np.conj(x), size)[:taps] for x in spectra]
                ).astype(np.float64)
            )
    del target, late, shifted, wet
    matrix, inverse = correlations(spectra, size)
    del spectra
    filters = [solve_response(b, matrix, inverse).astype(np.float32) for b in right]
    del matrix, inverse, right
    ref = reference()
    result = np.zeros_like(ref)
    for part in recipe["components"]:
        key = part["lead_id"]
        index = recipe["ordered_ids"].index(key)
        source = moved(load(key), 0, n)
        mid = source.mean(axis=1)
        tail = np.stack([applied(mid, h[index]) for h in filters[:2]], axis=1)
        ducked = np.stack([applied(mid, h[index]) for h in filters[2:]], axis=1)
        gain = float(np.sqrt(np.sum(ducked**2) / np.sum(source**2)))
        heard = np.zeros_like(result)
        echo = np.zeros_like(result)
        route(heard, moved(source * gain, part["stem_delay"], len(result)), part)
        route(echo, moved(tail, part["stem_delay"], len(result)), part)
        level = loud_gains(heard.mean(axis=1), ref.mean(axis=1))[1]
        result += echo * level
    return result
