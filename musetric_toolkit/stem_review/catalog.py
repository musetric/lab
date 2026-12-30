from __future__ import annotations

from typing import TYPE_CHECKING

from musetric_toolkit.multitracks.noise import read_rows

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

ROLES = frozenset(("lead", "backing", "double_harmony", "voices"))
KINDS = frozenset(("strict", "soft by the band", "by the measured level"))


def checked_windows(plan: dict, assessment: dict) -> Iterator[dict]:
    seen = {}
    for span in assessment["counted_windows"]:
        rate = plan["sample_rate"]
        start = span["start_sample"]
        end = span["end_sample"]
        kind = span["kind"]
        if (
            kind not in KINDS
            or not assessment["counted"]
            or rate != span["sample_rate"]
            or not 0 <= start < end <= plan["frames"]
            or start < seen.get(kind, 0)
            or span["duration_samples"] != end - start
            or round(span["start_s"] * rate) != start
            or round(span["end_s"] * rate) != end
        ):
            raise ValueError(f"Invalid interval for {plan['id']}")
        seen[kind] = end
        yield span


def trial_for(plan: dict, assessment: dict) -> dict | None:
    trial = assessment.get("trial_id")
    if not trial:
        if assessment["counted"]:
            raise ValueError("A counted selection needs a render")
        return None
    if assessment.get("trial_source") == "raw_rebuild":
        raw = plan["raw_rebuild"]
        stage = assessment["output_stage"]
        if (
            trial != raw["trial_id"]
            or raw["raw_role_flac_sha256"] != assessment["mask_source_sha256"]
            or stage not in {"layers_before_manual", "layers_after_manual"}
            or stage != raw["output_stage"]
        ):
            raise ValueError("Wrong raw input or manual repair stage")
        selected = {**raw, "layers": raw[stage]}
    else:
        (selected,) = (row for row in plan["noise_replays"] if row["trial_id"] == trial)
    if (
        selected["layers"]["cleaned"]["sha256"] != assessment["cleaned_sha256"]
        or selected["layers"]["taken"]["sha256"] != assessment["removed_sha256"]
    ):
        raise ValueError(f"Render changed for {plan['id']}")
    return selected


def catalog(dataset: Path) -> Iterator[dict]:
    tracks = {r["id"]: r for r in read_rows(dataset, "files") if r["kind"] == "aligned"}
    for plan in read_rows(dataset, "processing"):
        selection = plan.get("joint_assessment")
        if not selection:
            continue
        track = tracks[plan["id"]]
        if (
            track["role"] not in ROLES
            or track["role"] != plan["role"]
            or track["sha256"] != plan["flac_sha256"]
            or track["frames"] != plan["frames"]
        ):
            raise ValueError(f"Track mismatch for {plan['id']}")
        trial = trial_for(plan, selection)
        yield {
            "id": plan["id"],
            "path": track["path"],
            "sha256": track["sha256"],
            "role": track["role"],
            "trial_id": trial["trial_id"] if trial else None,
            "trial_source": selection.get("trial_source"),
            "replay_status": selection.get("replay_status"),
            "output_stage": selection.get("output_stage"),
            "profile_id": trial["profile_id"] if trial else None,
            "decision": selection["decision"],
            "review_status": selection["reconciliation"],
            "historical_intervals": list(checked_windows(plan, selection)),
        }
