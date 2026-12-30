# ruff: noqa: PLR2004
import numpy as np

MAINS_HZ, TOP_HZ, STEP_S = 50, 9000, 0.25
HEARD_FROM_HZ, HEARD_WHOLE_HZ = 100, 130
FOLLOWED = slice(2, 61, 2)
MOST_DRIFT_HZ, DRIFTS, ONE_LINE_AT_MOST = 0.06, 121, 60.0
LEVEL_OF_SILENCE, QUIET_SHARE = 1e-13, 0.05
SURE_SHARE, EVENED_STEPS = 0.6, 4
PASSES = ((3.5, 10.0, 3.0), (1.6, 5.0, 4.0))


def without_lows(wave: np.ndarray, rate: int) -> np.ndarray:
    hertz = np.fft.rfftfreq(len(wave), 1 / rate)
    return np.fft.irfft(
        np.fft.rfft(wave)
        * np.clip((hertz - HEARD_FROM_HZ) / (HEARD_WHOLE_HZ - HEARD_FROM_HZ), 0, 1),
        len(wave),
    )


def quiet_weights(
    wave: np.ndarray, blocks: int, period: int
) -> tuple[np.ndarray, np.ndarray]:
    steep = np.append(wave[1:] - 0.97 * wave[:-1], 0)[: blocks * period].reshape(
        blocks, period
    )
    power = np.square(steep).mean(1)
    power = np.maximum(
        power, np.maximum(np.append(power[1:], 0), np.append(0, power[:-1]))
    )
    live = power > LEVEL_OF_SILENCE
    return (
        live / (power + np.quantile(power[live], QUIET_SHARE))
        if live.any()
        else np.zeros(blocks)
    ), live


def lines_in(
    wave: np.ndarray, orders: np.ndarray, blocks: int, period: int
) -> np.ndarray:
    window = np.hanning(2 * period + 1)[:-1]
    turns = np.exp(
        -2j * np.pi * orders[:, None] * (np.arange(2 * period) - period // 2) / period
    )
    padded = np.concatenate(
        [np.zeros(period // 2), wave[: blocks * period], np.zeros(2 * period)]
    )
    return (
        np.stack(
            [
                (padded[at * period : (at + 2) * period] * window) @ turns.T
                for at in range(blocks)
            ]
        )
        / window.sum()
    )


def hum_of(
    wave: np.ndarray, rate: int, width_s: float, reach_s: float, strict: float
) -> np.ndarray:
    period, orders = rate // MAINS_HZ, np.arange(1, TOP_HZ // MAINS_HZ + 1)
    blocks, block_s = len(wave) // period, 1 / MAINS_HZ
    heard = without_lows(wave, rate)
    weights, live = quiet_weights(heard, blocks, period)
    if not live.any():
        return np.zeros_like(wave)
    lines, middles = (
        lines_in(heard, orders, blocks, period),
        (np.arange(blocks) + 0.5) * block_s,
    )
    times, reach = np.arange(0, blocks * block_s, STEP_S), int(reach_s / block_s)
    drifts, drift, sure = (
        np.linspace(-MOST_DRIFT_HZ, MOST_DRIFT_HZ, DRIFTS),
        np.zeros(len(times)),
        np.zeros(len(times)),
    )

    def near(time: float) -> tuple[slice, np.ndarray, np.ndarray] | None:
        middle = int(time / block_s)
        part = slice(max(0, middle - reach), min(blocks, middle + reach + 1))
        share = weights[part] * np.exp(
            -0.5 * np.square((middles[part] - time) / width_s)
        )
        return (
            (part, share / share.sum(), middles[part] - time)
            if share.sum() > 0
            else None
        )

    for at, time in enumerate(times):
        if (found := near(time)) is None:
            continue
        part, share, away = found
        rows = lines[part][:, FOLLOWED] * share[:, None]
        whole = np.square(np.abs(rows)).sum(0) + 1e-30
        scores = [
            np.minimum(
                np.square(
                    np.abs(
                        (
                            rows
                            * np.exp(
                                -2j * np.pi * by * away[:, None] * orders[FOLLOWED]
                            )
                        ).sum(0)
                    )
                )
                / whole,
                ONE_LINE_AT_MOST,
            ).sum()
            for by in drifts
        ]
        drift[at], sure[at] = drifts[int(np.argmax(scores))], max(scores)
    if not np.any(sure > 0):
        return np.zeros_like(wave)
    good = sure > np.quantile(sure[sure > 0], 0.5) * SURE_SHARE
    drift = np.interp(times, times[good], drift[good])
    drift = np.array(
        [
            np.median(drift[max(0, at - EVENED_STEPS) : at + EVENED_STEPS + 1])
            for at in range(len(drift))
        ]
    )
    heights = np.zeros((len(times), len(orders)), complex)
    for at, time in enumerate(times):
        if (found := near(time)) is None:
            continue
        part, share, away = found
        still = lines[part] * np.exp(-2j * np.pi * drift[at] * away[:, None] * orders)
        height = (still * share[:, None]).sum(0)
        unsure = (np.square(np.abs(still - height)) * np.square(share)[:, None]).sum(0)
        heights[at] = height * (np.square(np.abs(height)) > strict**2 * unsure)
    hum, inside = np.zeros(blocks * period), np.arange(period)
    waves = np.exp(2j * np.pi * orders[:, None] * inside / period)
    for block in np.flatnonzero(live):
        time = block * block_s
        at = min(int(time / STEP_S + 0.5), len(times) - 1)
        turned = heights[at] * np.exp(
            2j * np.pi * drift[at] * orders * (time - times[at])
        )
        hum[block * period : (block + 1) * period] = 2 * np.real(
            turned
            @ (waves * np.exp(2j * np.pi * drift[at] * orders[:, None] * inside / rate))
        )
    return np.append(
        hum * (np.abs(wave[: blocks * period]) > 1e-9),
        np.zeros(len(wave) - blocks * period),
    )


def without_hum(wave: np.ndarray, rate: int) -> np.ndarray:
    if rate % MAINS_HZ:
        raise ValueError(f"Expected a sample rate divisible by 50, got {rate}")
    for width_s, reach_s, strict in PASSES:
        wave = wave - hum_of(wave, rate, width_s, reach_s, strict)
    return wave
