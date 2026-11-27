"""Frozen high-HU patient-support rule for G5 intensity signal B (Decision 1).

Support is computed from the reference CT and the fixed Protocol A outline mask
ONLY. It never reads predictions or arm identity, so the same patients support
the same bins for every arm.

The 500 voxel / 8 patient / 3-per-centre thresholds are a prespecified
operational minimum for this internal pilot, not a universal medical or
statistical standard.
"""

from __future__ import annotations

import math
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from synthrad_sct.evaluation.option_b_protocol_a.constants import (
    ALLOWED_CENTERS,
    HIGH_HU_G5_BIN_KEYS,
    HIGH_HU_G5_BINS,
    MIN_SUPPORT_PATIENTS,
    MIN_SUPPORT_PER_CENTER,
    NOT_EVALUABLE_HIGH_HU_REASON,
    PRIMARY_VOXEL_MIN,
    SENSITIVITY_VOXEL_MINS,
)
from synthrad_sct.evaluation.option_b_protocol_a.safety import ProtocolAEvalSafetyError

COUNT_SUFFIX = "_n_voxels"


def count_key(bin_key: str) -> str:
    return f"{bin_key}{COUNT_SUFFIX}"


def _bin_key(lo: int, hi: int) -> str:
    return f"bias_{int(lo)}_{int(hi)}"


def patient_bin_voxel_counts(gt: np.ndarray, mask: np.ndarray) -> dict[str, int]:
    """Reference-CT voxel counts per primary high-HU bin inside the outline mask.

    Keys are ``bias_<lo>_<hi>_n_voxels`` (same names as the patient-table columns).
    Bins are half-open ``[lo, hi)`` except the top bin which is inclusive of 3071.
    """
    valid = np.asarray(mask).astype(bool)
    g = np.asarray(gt)
    if g.shape != valid.shape:
        raise ProtocolAEvalSafetyError(f"gt/mask shape mismatch {g.shape} vs {valid.shape}")
    out: dict[str, int] = {}
    last = len(HIGH_HU_G5_BINS) - 1
    for i, (lo, hi) in enumerate(HIGH_HU_G5_BINS):
        if i == last:
            region = valid & (g >= lo) & (g <= hi)
        else:
            region = valid & (g >= lo) & (g < hi)
        out[count_key(_bin_key(lo, hi))] = int(region.sum())
    return out


def patient_supports_bin(count: int | float, voxel_min: int = PRIMARY_VOXEL_MIN) -> bool:
    """True when the patient has at least ``voxel_min`` reference voxels in the bin."""
    try:
        c = float(count)
    except (TypeError, ValueError):
        return False
    if not math.isfinite(c):
        return False
    return bool(c >= float(voxel_min))


def _validate_rows(patient_rows: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    rows = list(patient_rows)
    if not rows:
        raise ProtocolAEvalSafetyError("high-HU support: no patient rows")
    seen: set[str] = set()
    for r in rows:
        pid = str(r.get("patient_id", ""))
        if not pid:
            raise ProtocolAEvalSafetyError("high-HU support: row missing patient_id")
        if pid in seen:
            raise ProtocolAEvalSafetyError(f"high-HU support: duplicate patient {pid}")
        seen.add(pid)
        center = str(r.get("center", "")).upper()
        if center not in ALLOWED_CENTERS:
            raise ProtocolAEvalSafetyError(
                f"high-HU support: centre {center!r} for {pid} not in {sorted(ALLOWED_CENTERS)}"
            )
        for key in HIGH_HU_G5_BIN_KEYS:
            if count_key(key) not in r:
                raise ProtocolAEvalSafetyError(
                    f"high-HU support: patient {pid} missing reference count {count_key(key)}"
                )
    return rows


def _evaluate_one_threshold(
    rows: Sequence[Mapping[str, Any]],
    voxel_min: int,
    *,
    min_patients: int,
    min_per_center: int,
) -> dict[str, Any]:
    per_bin: dict[str, Any] = {}
    for key in HIGH_HU_G5_BIN_KEYS:
        sup = [r for r in rows if patient_supports_bin(r[count_key(key)], voxel_min)]
        ids = sorted(str(r["patient_id"]) for r in sup)
        centers = {str(r["patient_id"]): str(r["center"]).upper() for r in sup}
        n_a = sum(1 for c in centers.values() if c == "A")
        n_c = sum(1 for c in centers.values() if c == "C")
        supported = bool(
            len(ids) >= int(min_patients)
            and n_a >= int(min_per_center)
            and n_c >= int(min_per_center)
        )
        per_bin[key] = {
            "cohort_supported": supported,
            "n_supporting_patients": len(ids),
            "n_centre_A": n_a,
            "n_centre_C": n_c,
            "supporting_patient_ids": ids,
            "supporting_patient_centers": {pid: centers[pid] for pid in ids},
            "voxel_min": int(voxel_min),
        }
    return per_bin


def evaluate_cohort_support(
    patient_rows: Iterable[Mapping[str, Any]],
    voxel_min: int = PRIMARY_VOXEL_MIN,
    *,
    sensitivity_mins: Sequence[int] | None = SENSITIVITY_VOXEL_MINS,
    min_patients: int = MIN_SUPPORT_PATIENTS,
    min_per_center: int = MIN_SUPPORT_PER_CENTER,
) -> dict[str, Any]:
    """Cohort-level bin support (8 patients, >=3 Centre A, >=3 Centre C by default).

    ``patient_rows`` need ``patient_id``, ``center`` and the reference counts
    ``bias_1000_1500_n_voxels`` / ``bias_1500_3071_n_voxels``. Sensitivity tables
    use the same cohort rule with other per-patient voxel minimums and are
    descriptive only; the gate is always the primary result.
    """
    rows = _validate_rows(list(patient_rows))
    primary = _evaluate_one_threshold(
        rows, int(voxel_min), min_patients=min_patients, min_per_center=min_per_center
    )
    supported_bins = [k for k in HIGH_HU_G5_BIN_KEYS if primary[k]["cohort_supported"]]
    sens: dict[str, Any] = {}
    for vm in sensitivity_mins or ():
        sens[str(int(vm))] = _evaluate_one_threshold(
            rows, int(vm), min_patients=min_patients, min_per_center=min_per_center
        )
    return {
        "rule": "frozen_high_hu_patient_support_v1",
        "bins": [list(b) for b in HIGH_HU_G5_BINS],
        "primary_voxel_min": int(voxel_min),
        "min_support_patients": int(min_patients),
        "min_support_per_centre": int(min_per_center),
        "n_patients": len(rows),
        "reference_only": True,
        "primary": primary,
        "supported_bins": supported_bins,
        "any_primary_bin_supported": bool(supported_bins),
        "status": ("EVALUABLE" if supported_bins else NOT_EVALUABLE_HIGH_HU_REASON),
        "sensitivity_descriptive_only": sens,
        "note": (
            "Prespecified operational minimum for this internal pilot; "
            "not a universal medical/statistical standard."
        ),
    }


def support_rows_from_df(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Extract (patient_id, center, reference counts) rows from a patient table."""
    need = ["patient_id", "center", *[count_key(k) for k in HIGH_HU_G5_BIN_KEYS]]
    missing = [c for c in need if c not in df.columns]
    if missing:
        raise ProtocolAEvalSafetyError(
            f"patient table missing reference-count columns for high-HU support: {missing}"
        )
    return df.loc[:, need].to_dict(orient="records")


def apply_support_to_bias_values(
    values: Mapping[str, Any],
    cohort_support: Mapping[str, Any],
    *,
    patient_id: str | None = None,
    voxel_min: int | None = None,
) -> tuple[dict[str, Any], dict[str, str]]:
    """Mask bias values that are not supported under the primary rule.

    For each primary bin: bias -> NaN (never 0) if the bin is not cohort-supported,
    or if this patient does not support it. ``bias_500_1000`` is descriptive-only
    and is returned untouched. Returns ``(new_values, reasons)``.
    """
    primary = cohort_support["primary"]
    vmin = int(voxel_min if voxel_min is not None else cohort_support["primary_voxel_min"])
    out = dict(values)
    reasons: dict[str, str] = {}
    for key in HIGH_HU_G5_BIN_KEYS:
        info = primary[key]
        if not info["cohort_supported"]:
            out[key] = float("nan")
            reasons[key] = "bin_not_cohort_supported"
            continue
        pid = str(patient_id if patient_id is not None else values.get("patient_id", ""))
        if pid and pid not in set(info["supporting_patient_ids"]):
            out[key] = float("nan")
            reasons[key] = f"patient_below_{vmin}_voxels"
            continue
        if count_key(key) in values and not patient_supports_bin(values[count_key(key)], vmin):
            out[key] = float("nan")
            reasons[key] = f"patient_below_{vmin}_voxels"
    return out, reasons


def apply_support_to_bias_df(
    df: pd.DataFrame, cohort_support: Mapping[str, Any]
) -> tuple[pd.DataFrame, list[dict[str, str]]]:
    """Row-wise :func:`apply_support_to_bias_values`; reports every masked cell."""
    out = df.copy()
    log: list[dict[str, str]] = []
    for idx, row in df.iterrows():
        _new, reasons = apply_support_to_bias_values(
            row.to_dict(), cohort_support, patient_id=str(row["patient_id"])
        )
        for key, reason in reasons.items():
            out.at[idx, key] = float("nan")
            log.append({"patient_id": str(row["patient_id"]), "bin": key, "reason": reason})
    return out, log
