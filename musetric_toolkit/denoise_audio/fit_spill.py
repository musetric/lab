# ruff: noqa: PLR2004
from dataclasses import dataclass

import numpy as np
import torch

import musetric_toolkit.denoise_audio.spill_path as path
from musetric_toolkit.denoise_audio import (
    fit_spill_filter,
    fit_spill_proof,
    fit_spill_timing,
    headphone_band,
    tensors,
)
from musetric_toolkit.denoise_audio.prepare_spill import (
    check_preparation,
    quiet,
)
from musetric_toolkit.denoise_audio.spill import _samples
from musetric_toolkit.denoise_audio.spill_levels import by_second

NEAR_S = (-0.25, -0.11, 0.13, 0.27)
ALIKE = 0.85
MINIMUM_S = 12
STEADY_DB = 9.0
LOUDER_DB = 0.05
DUPLICATE = 0.995


@dataclass
class Comparison:
    voice: torch.Tensor
    instrumental: torch.Tensor
    heard: torch.Tensor
    live: torch.Tensor
    delays: np.ndarray
    rests: list[tuple[float, float]]

    def aligned(self, offset: float) -> tuple[torch.Tensor, list[int]]:
        result = None
        for lag in np.unique(self.delays):
            shift = int(lag) + round(offset * path.RATE)
            played = torch.stack(
                [path.lines(torch.roll(side, shift)) for side in self.instrumental]
            )
            result = (
                played
                if result is None
                else torch.where(
                    torch.as_tensor(self.delays == lag)[None, None], played, result
                )
            )
        if result is None:
            raise ValueError("No delay estimates")
        low = path.BELOW
        level = 10 * torch.log10(
            (result[:, low].abs() ** 2).sum(0)[:, self.live] + 1e-20
        )
        lower, upper = (
            level.kthvalue(max(1, round(q * level.shape[1])), 1).values
            for q in (0.15, 0.85)
        )
        groups = path.OF[low][(upper - lower < STEADY_DB) & (upper > -110)]
        steady = torch.zeros(path.GROUPS, dtype=torch.bool)
        steady[groups] = True
        result[:, low & steady[path.OF]] = 0
        return result, [round(v) for v in path.MIDDLES[steady].tolist()]

    def nearby(self, gain: np.ndarray, accepted: np.ndarray) -> list[dict]:
        report = []
        use = accepted & (np.arange(len(accepted)) > 1)
        for offset in NEAR_S:
            played, _ = self.aligned(offset)
            shifted, score = fit_spill_proof.evidence(self.heard, played, self.live)
            fraction = float(np.maximum(shifted[use], 0).mean() / gain[use].mean())
            report.append(
                dict(
                    offset_s=offset,
                    gain=shifted.tolist(),
                    score=score.tolist(),
                    fraction=fraction,
                )
            )
            if round(fraction, 2) > ALIKE:
                break
        return report

    def louder(self, layer: torch.Tensor) -> np.ndarray:
        before = by_second(self.heard.abs() ** 2)
        after = by_second(path.lines(self.voice - layer).abs() ** 2)
        pauses = np.zeros(before.shape[1], bool)
        for start, end in self.rests:
            pauses[int(np.ceil(start)) : int(end)] = True
        pauses &= fit_spill_timing.db(before[2:7].sum(0) + 1e-20) > -100
        if pauses.sum() <= 2:
            return np.zeros(len(before), bool)
        original = fit_spill_timing.db(before[:, pauses].sum(1) + 1e-20)
        return (
            fit_spill_timing.db(after[:, pauses].sum(1) + 1e-20) - original > LOUDER_DB
        )


def signal(sound: np.ndarray, name: str) -> np.ndarray:
    if not isinstance(sound, np.ndarray) or sound.dtype not in (np.float32, np.float64):
        raise ValueError(f"Expected a float32 or float64 {name} array")
    pcm = _samples(sound.astype(np.float64, copy=False), name)
    return pcm.astype(np.float32) / headphone_band.FULL


def timing(
    mono: np.ndarray, band: np.ndarray, report: dict
) -> tuple[Comparison, dict] | None:
    rests = quiet(mono)
    report["rest_count"] = len(rests)
    spans, details = fit_spill_timing.locate(mono, band.mean(0), rests)
    report.update(details)
    if not spans:
        report["reason"] = "delay_not_supported"
        return None
    if len(band) == 2:
        left, right = band
        if (
            left.std() > 0
            and right.std() > 0
            and np.corrcoef(left, right)[0, 1] > DUPLICATE
        ):
            band = band[:1]
    voice = tensors.tensor(mono)
    heard = path.lines(voice)
    if not (heard.abs() > 0).any():
        report["reason"] = "silent_vocal_band"
        return None
    gated = fit_spill_timing.gated(mono, rests)
    live = path.honest(heard, gated)
    report["active_s"] = int(live.sum()) * path.HOP / path.RATE
    report["takes"] = spans
    base = max(spans, key=lambda row: row[1] - row[0])[2]
    report["delay_samples"] = base
    if report["active_s"] < MINIMUM_S and report["timing"] != "vocal_rests":
        report["reason"] = "insufficient_active_audio"
        return None
    centers = (np.arange(len(live)) * path.HOP + path.SIZE / 2) / path.RATE
    delays = np.full(len(live), base, dtype=int)
    for start, end, lag in spans:
        delays[(centers >= start) & (centers < end)] = lag
    recording = Comparison(voice, tensors.tensor(band), heard, live, delays, rests)
    return recording, dict(
        model="song", gated_s=gated, rests_only=False, base_samples=base, takes=spans
    )


def rest_fit(
    sample: Comparison, band: np.ndarray, params: dict, report: dict
) -> dict | None:
    report["reason"] = "insufficient_octave_evidence"
    if report["timing"] != "vocal_rests":
        return None
    reference = band if len(band) == 2 else np.repeat(band, 2, 0)
    try:
        leak, steps = headphone_band.band_in_the_voice(
            sample.voice.cpu().numpy()[None],
            reference,
            sample.rests,
            str(tensors.DEVICE),
            soft_edges=True,
        )
    except ValueError as error:
        if str(error) == "too few rests to learn from":
            return None
        raise
    report["rest_fits"] = len(steps)
    del steps
    layer = path.standing(sample.voice, tensors.tensor(leak[0]))
    if not torch.isfinite(layer).all() or float(layer.square().mean()) <= 1e-15:
        report["reason"] = "insufficient_rest_evidence"
        return None
    if sample.louder(layer).any():
        report["reason"] = "louder_in_rests"
        return None
    return dict(model="rests", rests_only=True, gated_s=params["gated_s"])


def response(
    sample: Comparison, played: torch.Tensor, params: dict, report: dict
) -> bool:
    fit = fit_spill_filter.fit_filter(sample.heard, played, sample.live)
    share, scores, chance = fit_spill_filter.gains(
        fit, sample.heard, played, sample.live
    )
    if not torch.isfinite(scores).all() or not torch.isfinite(fit.response).all():
        report["reason"] = "unstable_fit"
        return False
    report["octave_fit"] = dict(
        detected=scores.tolist(),
        chance=chance.tolist(),
        power=by_second(fit.spill.abs() ** 2).tolist(),
        band=by_second((played.abs() ** 2).sum(0)).tolist(),
    )
    params.update(
        response=torch.view_as_real(fit.response.contiguous()).tolist(),
        share=share.tolist(),
        lag_s=fit.lag_s.tolist(),
    )
    if not share.any():
        report["reason"] = "no_filter_above_chance"
        return False
    return True


def solve(
    sample: Comparison, band: np.ndarray, params: dict, report: dict
) -> dict | None:
    if report["active_s"] < MINIMUM_S:
        return rest_fit(sample, band, params, report)
    played, hums = sample.aligned(0.0)
    gain, score = fit_spill_proof.evidence(sample.heard, played, sample.live)
    accepted = fit_spill_proof.accepted(gain, score)
    report.update(gain=gain.tolist(), score=score.tolist(), hum_hz=hums)
    if not accepted.any():
        del played
        return rest_fit(sample, band, params, report)
    nearby = sample.nearby(gain, accepted)
    report["controls"] = nearby
    if any(round(r["fraction"], 2) > ALIKE for r in nearby):
        report["reason"] = "nearby_delays_equally_likely"
        return None
    kept = np.clip(2 * gain / (1 + np.maximum(gain, 0)), 0, 1) * accepted
    params.update(
        hum_hz=hums, kept=kept.tolist(), taken=accepted.tolist(), correct_octaves=False
    )
    if not response(sample, played, params, report):
        return None
    del played
    return check_layer(sample, params, report, accepted)


def check_layer(
    sample: Comparison, params: dict, report: dict, accepted: np.ndarray
) -> dict | None:
    layer = path.pathway(sample.voice, sample.instrumental, params)
    if not torch.isfinite(layer).all() or float(layer.square().mean()) <= 1e-15:
        report["reason"] = "no_supported_filter"
        return None
    louder = sample.louder(layer) & accepted
    if louder.any():
        accepted &= ~louder
        report["excluded_louder_octaves"] = np.flatnonzero(louder).tolist()
        if not accepted[2:7].any():
            report["reason"] = "louder_in_rests"
            return None
        params.update(taken=accepted.tolist(), correct_octaves=True)
    report["accepted_octaves"] = np.flatnonzero(accepted).tolist()
    return params


def fit_spill(audio: np.ndarray, band: np.ndarray) -> tuple[dict | None, dict]:
    vocal = signal(audio, "vocal")
    accompaniment = signal(band, "instrumental")
    if vocal.shape[1] != accompaniment.shape[1]:
        raise ValueError("Align both recordings on the same 44100 Hz timebase")
    report = {"detected": False}
    mono = vocal.mean(0)
    if (
        not mono.any()
        or not accompaniment.any()
        or np.array_equal(mono, accompaniment.mean(0))
    ):
        return None, dict(detected=False, reason="no_independent_signal")
    if len(mono) < MINIMUM_S * path.RATE:
        return None, dict(detected=False, reason="insufficient_active_audio")
    with torch.inference_mode(), torch.device(tensors.DEVICE):
        inputs = timing(mono, accompaniment, report)
        if inputs is None:
            return None, report
        sample, params = inputs
        try:
            result = solve(sample, accompaniment, params, report)
        except ValueError as error:
            if str(error) not in (
                "No reliable delay fit",
                "Spill fit contains undefined frequencies",
            ):
                raise
            result = None
            report["reason"] = "unstable_fit"
    if result is not None:
        check_preparation(result, len(audio), len(accompaniment))
        report.update(detected=True, reason="confirmed", model=result["model"])
    return result, report
