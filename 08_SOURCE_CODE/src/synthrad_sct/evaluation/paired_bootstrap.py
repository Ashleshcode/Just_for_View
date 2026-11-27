"""Patient-level paired bootstrap for matched two-model comparisons.

Resamples patients (optionally center-stratified), never voxels/slices.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

REQUIRED_METRICS: tuple[str, ...] = (
    "mae_hu",
    "rmse_hu",
    "bone_mae_hu",
    "bone_signed_mean_hu",
    "soft_mae_hu",
    "air_mae_hu",
)

# Negative delta (bone - baseline) favours bone weighting.
LOWER_IS_BETTER: frozenset[str] = frozenset(
    {
        "mae_hu",
        "rmse_hu",
        "bone_mae_hu",
        "soft_mae_hu",
        "air_mae_hu",
        "abs_bone_signed_mean_hu",
    }
)

# Positive delta (bone - baseline) favours bone weighting for structural similarity.
HIGHER_IS_BETTER: frozenset[str] = frozenset({"ssim", "ms_ssim", "psnr"})

# Positive delta means signed error moves upward (less underestimation if baseline < 0).
HIGHER_SIGNED_MEANS_LESS_UNDERESTIMATION: frozenset[str] = frozenset({"bone_signed_mean_hu"})


def validate_paired_patient_metrics(
    df: pd.DataFrame,
    *,
    val_ids: set[str],
    train_ids: set[str],
    test_ids: set[str],
    expected_n: int = 24,
    expected_centers: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Hard-fail validation of matched baseline vs bone-weighted patient rows."""
    expected_centers = expected_centers or {"A": 14, "C": 10}
    issues: list[str] = []

    if "model" not in df.columns or "patient_id" not in df.columns or "center" not in df.columns:
        raise ValueError("CSV missing required columns: model, patient_id, center")

    for col in REQUIRED_METRICS:
        if col not in df.columns:
            issues.append(f"missing metric column: {col}")

    models = sorted(df["model"].astype(str).unique())
    if set(models) != {"baseline", "bone_weighted"}:
        issues.append(f"unexpected models: {models}")

    if df.duplicated(["model", "patient_id"]).any():
        issues.append("duplicate model/patient_id rows")

    base = df.loc[df["model"] == "baseline"].copy()
    bone = df.loc[df["model"] == "bone_weighted"].copy()
    if len(base) != expected_n or len(bone) != expected_n:
        issues.append(f"expected {expected_n} rows per model; got baseline={len(base)}, bone={len(bone)}")

    base_ids = set(base["patient_id"].astype(str))
    bone_ids = set(bone["patient_id"].astype(str))
    if base_ids != bone_ids:
        issues.append(
            "patient ID mismatch between models: "
            f"only_baseline={sorted(base_ids - bone_ids)} "
            f"only_bone={sorted(bone_ids - base_ids)}"
        )
    if len(base_ids) != expected_n:
        issues.append(f"expected {expected_n} unique patients, got {len(base_ids)}")

    if not base_ids <= val_ids:
        issues.append(f"non-validation patients present: {sorted(base_ids - val_ids)}")
    train_leak = sorted(base_ids & train_ids)
    test_leak = sorted(base_ids & test_ids)
    if train_leak:
        issues.append(f"training patients present: {train_leak}")
    if test_leak:
        issues.append(f"test patients present: {test_leak}")

    for model_name, sub in (("baseline", base), ("bone_weighted", bone)):
        counts = sub["center"].astype(str).value_counts().to_dict()
        for center, n_exp in expected_centers.items():
            n_obs = int(counts.get(center, 0))
            if n_obs != n_exp:
                issues.append(f"{model_name} center {center}: expected {n_exp}, got {n_obs}")

    for col in REQUIRED_METRICS:
        if col not in df.columns:
            continue
        vals = pd.to_numeric(df[col], errors="coerce")
        if vals.isna().any() or not np.isfinite(vals.to_numpy(dtype=np.float64)).all():
            bad = df.loc[~np.isfinite(vals.to_numpy(dtype=np.float64)), ["model", "patient_id", col]]
            issues.append(f"non-finite values in {col}: {bad.to_dict(orient='records')}")

    if issues:
        raise ValueError("patient_metrics validation failed:\n- " + "\n- ".join(issues))

    return {
        "n_patients": expected_n,
        "center_counts": dict(expected_centers),
        "patient_ids": sorted(base_ids),
        "models": ["baseline", "bone_weighted"],
        "in_validation_only": True,
        "no_train_leakage": True,
        "no_test_leakage": True,
        "duplicates": 0,
        "all_required_metrics_finite": True,
    }


def build_paired_table(df: pd.DataFrame) -> pd.DataFrame:
    """One row per patient with baseline/bone metrics and paired differences."""
    base = df.loc[df["model"] == "baseline"].set_index("patient_id")
    bone = df.loc[df["model"] == "bone_weighted"].set_index("patient_id")
    # Align on shared patient order (deterministic).
    ids = sorted(base.index.astype(str))
    base = base.loc[ids]
    bone = bone.loc[ids]
    if not (base["center"].astype(str).to_numpy() == bone["center"].astype(str).to_numpy()).all():
        raise ValueError("center mismatch for paired patients")

    rows: list[dict[str, Any]] = []
    for pid in ids:
        b = base.loc[pid]
        w = bone.loc[pid]
        row: dict[str, Any] = {
            "patient_id": pid,
            "center": str(b["center"]),
        }
        for col in REQUIRED_METRICS:
            bv = float(b[col])
            wv = float(w[col])
            row[f"baseline_{col}"] = bv
            row[f"bone_weighted_{col}"] = wv
            row[f"delta_{col}"] = wv - bv
        # Absolute bone bias at patient level (|mean signed bone error|).
        b_abs = abs(float(b["bone_signed_mean_hu"]))
        w_abs = abs(float(w["bone_signed_mean_hu"]))
        row["baseline_abs_bone_signed_mean_hu"] = b_abs
        row["bone_weighted_abs_bone_signed_mean_hu"] = w_abs
        row["delta_abs_bone_signed_mean_hu"] = w_abs - b_abs
        rows.append(row)
    return pd.DataFrame(rows)


def _point_means(paired: pd.DataFrame, ids: list[str] | None, metric: str) -> dict[str, float]:
    sub = paired if ids is None else paired.loc[paired["patient_id"].isin(ids)]
    b = float(sub[f"baseline_{metric}"].mean())
    w = float(sub[f"bone_weighted_{metric}"].mean())
    return {"baseline": b, "bone_weighted": w, "delta": w - b, "n_patients": int(len(sub))}


def bootstrap_paired_differences(
    paired: pd.DataFrame,
    *,
    metrics: list[str],
    n_boot: int = 10_000,
    seed: int = 42,
    stratify_centers: bool = True,
    center_counts: dict[str, int] | None = None,
    center_filter: str | None = None,
) -> dict[str, Any]:
    """Percentile bootstrap CIs for mean paired differences.

    Parameters
    ----------
    stratify_centers:
        If True and ``center_filter`` is None, draw ``center_counts[c]`` patients
        with replacement from each center (overall cohort).
    center_filter:
        If set to ``'A'`` or ``'C'``, bootstrap within that center only.
    """
    rng = np.random.default_rng(seed)
    if center_filter is not None:
        pool = paired.loc[paired["center"].astype(str) == center_filter].copy()
        if pool.empty:
            raise ValueError(f"no patients for center {center_filter}")
        patient_ids = pool["patient_id"].astype(str).to_numpy()
        n = len(patient_ids)
        config = {
            "mode": "within_center",
            "center": center_filter,
            "n_draw": n,
            "stratified": False,
        }
        draws = rng.choice(patient_ids, size=(n_boot, n), replace=True)
    elif stratify_centers:
        center_counts = center_counts or {
            "A": int((paired["center"] == "A").sum()),
            "C": int((paired["center"] == "C").sum()),
        }
        by_center = {
            c: paired.loc[paired["center"].astype(str) == c, "patient_id"].astype(str).to_numpy()
            for c in center_counts
        }
        for c, n_exp in center_counts.items():
            if len(by_center[c]) != n_exp:
                raise ValueError(
                    f"center {c}: paired table has {len(by_center[c])} patients, expected {n_exp}"
                )
        config = {
            "mode": "center_stratified",
            "center_counts": dict(center_counts),
            "stratified": True,
        }
        parts = []
        for c, n_exp in center_counts.items():
            parts.append(rng.choice(by_center[c], size=(n_boot, n_exp), replace=True))
        draws = np.concatenate(parts, axis=1)
    else:
        patient_ids = paired["patient_id"].astype(str).to_numpy()
        n = len(patient_ids)
        config = {"mode": "simple", "n_draw": n, "stratified": False}
        draws = rng.choice(patient_ids, size=(n_boot, n), replace=True)

    id_list = None if center_filter is None else list(paired.loc[paired["center"] == center_filter, "patient_id"])
    results: dict[str, Any] = {
        "n_boot": n_boot,
        "seed": seed,
        "resampling": config,
        "metrics": {},
    }

    # Precompute delta vectors for speed
    idx = paired.set_index("patient_id")
    for metric in metrics:
        point = _point_means(paired, id_list, metric)
        delta_map = idx[f"delta_{metric}"].to_dict()
        # Vectorized: for each replicate, mean of deltas[ids]
        # Build array via list comprehension over replicates (n_boot=10k, n=24 is fine)
        boot_means = np.empty(n_boot, dtype=np.float64)
        for i in range(n_boot):
            boot_means[i] = float(np.mean([delta_map[pid] for pid in draws[i]]))

        lo, hi = np.percentile(boot_means, [2.5, 97.5])
        if metric in LOWER_IS_BETTER:
            intended = "negative_delta_favours_bone_weighted"
            improve_frac = float(np.mean(boot_means < 0.0))
        elif metric in HIGHER_IS_BETTER:
            intended = "positive_delta_favours_bone_weighted"
            improve_frac = float(np.mean(boot_means > 0.0))
        elif metric in HIGHER_SIGNED_MEANS_LESS_UNDERESTIMATION:
            intended = "positive_delta_moves_signed_error_upward"
            improve_frac = float(np.mean(boot_means > 0.0))
        else:
            intended = "unspecified"
            improve_frac = float("nan")

        results["metrics"][metric] = {
            "baseline_mean": point["baseline"],
            "bone_weighted_mean": point["bone_weighted"],
            "delta_mean_bone_minus_baseline": point["delta"],
            "n_patients": point["n_patients"],
            "ci95_percentile": {"low": float(lo), "high": float(hi)},
            "bootstrap_improvement_proportion": improve_frac,
            "improvement_direction": intended,
            "note": (
                "bootstrap_improvement_proportion is the fraction of bootstrap "
                "replicates with a difference in the labelled direction; it is "
                "not a posterior probability."
            ),
        }
    return results
