"""Patient-equal cohort summaries and arm−M0 paired bootstrap wrappers."""

from __future__ import annotations

from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from synthrad_sct.evaluation.option_b_protocol_a.constants import (
    BOOTSTRAP_N,
    BOOTSTRAP_SEED,
    EXPECTED_CENTER_COUNTS,
    EXPECTED_N_VAL,
)
from synthrad_sct.evaluation.option_b_protocol_a.safety import ProtocolAEvalSafetyError


CORE_SUMMARY_KEYS: tuple[str, ...] = (
    "mae_hu",
    "rmse_hu",
    "ssim",
    "ms_ssim",
    "air_mae_hu",
    "soft_mae_hu",
    "bone_mae_hu",
    "dense_bone_mae_hu",
    "bone_precision",
    "bone_recall",
    "bone_dice",
    "bone_fpr",
    "fp_bone_frac",
    "auprc",
    "recall_200",
    "edge_localisation_error",
    "edge_width_deviation",
    "edge_strength_deviation",
    "through_plane_gradient_mae",
    "through_plane_gradient_correlation",
)


def patient_equal_summary(
    rows: Sequence[Mapping[str, Any]],
    keys: Iterable[str] = CORE_SUMMARY_KEYS,
) -> dict[str, Any]:
    """One value per patient; never voxel-pool across patients."""
    out: dict[str, Any] = {
        "n_patients": len(rows),
        "aggregation": "patient_equal_mean_median",
        "not_voxel_pooled": True,
    }
    for key in keys:
        vals = np.array(
            [float(r[key]) for r in rows if key in r and np.isfinite(float(r[key]))],
            dtype=np.float64,
        )
        if vals.size == 0:
            out[key] = {"mean": float("nan"), "median": float("nan"), "n_finite": 0}
            continue
        out[key] = {
            "mean": float(vals.mean()),
            "median": float(np.median(vals)),
            "std": float(vals.std(ddof=0)),
            "n_finite": int(vals.size),
        }
    return out


def centre_stratified_summaries(df: pd.DataFrame) -> dict[str, Any]:
    if "center" not in df.columns:
        raise ProtocolAEvalSafetyError("patient table missing center")
    out: dict[str, Any] = {"combined": patient_equal_summary(df.to_dict(orient="records"))}
    for c in ("A", "C"):
        sub = df.loc[df["center"].astype(str).str.upper() == c]
        out[f"center_{c}"] = patient_equal_summary(sub.to_dict(orient="records"))
        out[f"center_{c}"]["n_patients"] = int(len(sub))
    return out


def assert_validation_cohort_table(df: pd.DataFrame) -> None:
    if len(df) != EXPECTED_N_VAL:
        raise ProtocolAEvalSafetyError(
            f"expected {EXPECTED_N_VAL} patient rows, got {len(df)}"
        )
    counts = df["center"].astype(str).str.upper().value_counts().to_dict()
    for c, n in EXPECTED_CENTER_COUNTS.items():
        if int(counts.get(c, 0)) != n:
            raise ProtocolAEvalSafetyError(
                f"center {c}: expected {n}, got {counts.get(c, 0)}"
            )


def voxel_pooled_mae(pred_list: Sequence[np.ndarray], gt_list: Sequence[np.ndarray], masks: Sequence[np.ndarray]) -> float:
    """Anti-pattern helper for tests: voxel-pool MAE across patients."""
    diffs = []
    for p, g, m in zip(pred_list, gt_list, masks):
        mm = m.astype(bool)
        diffs.append(np.abs(p[mm] - g[mm]))
    return float(np.concatenate(diffs).mean())


def bootstrap_arm_minus_m0(
    arm_df: pd.DataFrame,
    m0_df: pd.DataFrame,
    *,
    metrics: Sequence[str],
    n_boot: int = BOOTSTRAP_N,
    seed: int = BOOTSTRAP_SEED,
    expected_n: int | None = EXPECTED_N_VAL,
    center_counts: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    """Centre-stratified patient-level paired bootstrap (arm − M0-101).

    Uses the same resampling convention as ``bootstrap_paired_differences``
    (10k, seed 42, centre-stratified). Incomplete pairs → unavailable.
    ``expected_n=None`` skips the frozen n=24 check (synthetic unit tests only).
    """
    center_counts = dict(center_counts or EXPECTED_CENTER_COUNTS)
    a_idx = arm_df.set_index(arm_df["patient_id"].astype(str))
    m_idx = m0_df.set_index(m0_df["patient_id"].astype(str))
    common = sorted(set(a_idx.index) & set(m_idx.index))
    if expected_n is not None and len(common) != int(expected_n):
        return {
            "status": "unavailable",
            "reason": f"incomplete_or_wrong_n common={len(common)} expected={expected_n}",
            "n_boot": n_boot,
            "seed": seed,
            "metrics": {},
        }
    if not common:
        return {
            "status": "unavailable",
            "reason": "no_common_patients",
            "n_boot": n_boot,
            "seed": seed,
            "metrics": {},
        }

    paired_rows: list[dict[str, Any]] = []
    for pid in common:
        ar = a_idx.loc[pid]
        mr = m_idx.loc[pid]
        # handle duplicate index edge case
        if isinstance(ar, pd.DataFrame):
            ar = ar.iloc[0]
        if isinstance(mr, pd.DataFrame):
            mr = mr.iloc[0]
        if str(ar["center"]).upper() != str(mr["center"]).upper():
            raise ProtocolAEvalSafetyError(f"center mismatch for patient {pid}")
        row: dict[str, Any] = {
            "patient_id": pid,
            "center": str(ar["center"]).upper(),
        }
        for met in metrics:
            if met not in ar.index or met not in mr.index:
                return {
                    "status": "unavailable",
                    "reason": f"missing_metric_{met}",
                    "n_boot": n_boot,
                    "seed": seed,
                    "metrics": {},
                }
            av = float(ar[met])
            mv = float(mr[met])
            row[f"arm_{met}"] = av
            row[f"m0_{met}"] = mv
            row[f"delta_{met}"] = av - mv
        paired_rows.append(row)
    paired = pd.DataFrame(paired_rows)

    # Verify centre counts
    for c, n_exp in center_counts.items():
        n_obs = int((paired["center"] == c).sum())
        if n_obs != int(n_exp):
            return {
                "status": "unavailable",
                "reason": f"center_{c}_count_{n_obs}_!=_{n_exp}",
                "n_boot": n_boot,
                "seed": seed,
                "metrics": {},
            }

    # Reuse historical resampling via a temporary frame with baseline/bone labels
    tmp_rows: list[dict[str, Any]] = []
    # bootstrap_paired_differences needs baseline_* / bone_weighted_* / delta_* via build_paired_table
    # Implement identical stratified draw inline to avoid REQUIRED_METRICS coupling.
    rng = np.random.default_rng(seed)
    by_center = {
        c: paired.loc[paired["center"] == c, "patient_id"].astype(str).to_numpy()
        for c in center_counts
    }
    parts = [
        rng.choice(by_center[c], size=(n_boot, int(n_exp)), replace=True)
        for c, n_exp in center_counts.items()
    ]
    draws = np.concatenate(parts, axis=1)
    idx = paired.set_index("patient_id")
    remapped: dict[str, Any] = {}
    for met in metrics:
        deltas = idx[f"delta_{met}"]
        point_delta = float(deltas.mean())
        boot_means = np.empty(n_boot, dtype=np.float64)
        dmap = deltas.to_dict()
        for i in range(n_boot):
            boot_means[i] = float(np.mean([dmap[pid] for pid in draws[i]]))
        lo, hi = np.percentile(boot_means, [2.5, 97.5])
        remapped[met] = {
            "m0_101_mean": float(idx[f"m0_{met}"].mean()),
            "arm_mean": float(idx[f"arm_{met}"].mean()),
            "delta_mean_arm_minus_m0": point_delta,
            "ci95_percentile": {"low": float(lo), "high": float(hi)},
            "n_patients": int(len(paired)),
        }
    return {
        "status": "ok",
        "n_boot": n_boot,
        "seed": seed,
        "stratify_centers": True,
        "center_counts": dict(center_counts),
        "control": "M0_101",
        "note": "M0-202 is not used as paired control; historical 10k/seed42/centre-stratified convention",
        "metrics": remapped,
    }
