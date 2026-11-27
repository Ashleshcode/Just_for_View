"""Predeclared paired analysis and internal engineering screen (frozen before training).

* Paired deltas are candidate - V1 per patient (patient-equal; never voxel pooled).
* Bootstrap: 10,000 centre-stratified patient-level replicates, seed 42, same draw
  convention as ``option_b_protocol_a.aggregation.bootstrap_arm_minus_m0``
  (one draw matrix shared across metrics; centres in A, C order).
* Across-seed summary: per patient, the mean of the five seed deltas; patient
  resampling of that per-patient mean gives the patient-uncertainty interval.
  Seed variability is reported separately (SD / range of seed-level means).
  The five seeds are never treated as extra patients.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from synthrad_sct.bone_core_refinement import constants as K

LOWER_IS_BETTER = {
    "mae_hu", "rmse_hu", "soft_mae_hu", "air_mae_hu", "bone_mae_hu", "dense_bone_mae_hu",
    "fp_bone_frac", "bone_fpr",
    "bin_200_500_mae_hu", "bin_500_1000_mae_hu", "bin_1000_1500_mae_hu", "bin_1500_3071_mae_hu",
}
HIGHER_IS_BETTER = {
    "ssim", "ms_ssim", "psnr", "bone_precision", "bone_recall", "bone_dice", "auprc",
    "bin_200_500_recall_200", "bin_500_1000_recall_200", "bin_1000_1500_recall_200", "bin_1500_3071_recall_200",
}
ABS_TO_ZERO = {
    "soft_signed_mean_hu", "air_signed_mean_hu", "bone_signed_mean_hu", "dense_bone_signed_mean_hu",
    "bin_200_500_signed_hu", "bin_500_1000_signed_hu", "bin_1000_1500_signed_hu", "bin_1500_3071_signed_hu",
}
REPORT_METRICS = [
    "mae_hu", "rmse_hu", "ssim", "ms_ssim", "psnr",
    "soft_mae_hu", "soft_signed_mean_hu", "air_mae_hu", "air_signed_mean_hu",
    "bone_mae_hu", "bone_signed_mean_hu", "dense_bone_mae_hu", "dense_bone_signed_mean_hu",
    "bone_precision", "bone_recall", "bone_dice", "fp_bone_frac", "bone_fpr", "auprc",
    "bin_200_500_mae_hu", "bin_200_500_signed_hu", "bin_200_500_recall_200",
    "bin_500_1000_mae_hu", "bin_500_1000_signed_hu", "bin_500_1000_recall_200",
    "bin_1000_1500_mae_hu", "bin_1000_1500_signed_hu", "bin_1000_1500_recall_200",
    "bin_1500_3071_mae_hu", "bin_1500_3071_signed_hu", "bin_1500_3071_recall_200",
]


def draw_matrix(paired_centres: pd.Series, *, n_boot: int = K.BOOTSTRAP_N, seed: int = K.BOOTSTRAP_SEED,
                center_counts: Mapping[str, int] = K.EXPECTED_VAL_CENTERS) -> np.ndarray:
    """Row-index draws (n_boot x n) with the historical centre-stratified convention."""
    rng = np.random.default_rng(seed)
    pos = {c: np.flatnonzero(paired_centres.to_numpy() == c) for c in center_counts}
    parts = [rng.choice(pos[c], size=(n_boot, int(n)), replace=True) for c, n in center_counts.items()]
    return np.concatenate(parts, axis=1)


def paired_table(cand: pd.DataFrame, ref: pd.DataFrame, metrics: Sequence[str]) -> pd.DataFrame:
    a = cand.set_index(cand["patient_id"].astype(str)).sort_index()
    r = ref.set_index(ref["patient_id"].astype(str)).sort_index()
    if list(a.index) != list(r.index) or a.index.duplicated().any():
        raise ValueError("candidate/reference patient sets differ or contain duplicates")
    if not (a["center"].astype(str).str.upper() == r["center"].astype(str).str.upper()).all():
        raise ValueError("centre mismatch between candidate and reference")
    out = pd.DataFrame({"patient_id": a.index, "center": a["center"].astype(str).str.upper().to_numpy()})
    for m in metrics:
        out[f"cand_{m}"] = a[m].astype(float).to_numpy()
        out[f"ref_{m}"] = r[m].astype(float).to_numpy()
        out[f"delta_{m}"] = out[f"cand_{m}"] - out[f"ref_{m}"]
    return out


def bootstrap_mean_ci(values: np.ndarray, draws: np.ndarray) -> tuple[float, float, float, int]:
    v = np.asarray(values, dtype=np.float64)
    finite = np.isfinite(v)
    if not finite.all():
        return float(np.nanmean(v)) if finite.any() else float("nan"), float("nan"), float("nan"), int(finite.sum())
    boot = v[draws].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return float(v.mean()), float(lo), float(hi), int(v.size)


def direction_counts(delta: np.ndarray, cand: np.ndarray, ref: np.ndarray, metric: str) -> dict[str, Any]:
    if metric in LOWER_IS_BETTER:
        better, worse, rule = delta < 0, delta > 0, "lower_is_better"
    elif metric in HIGHER_IS_BETTER:
        better, worse, rule = delta > 0, delta < 0, "higher_is_better"
    elif metric in ABS_TO_ZERO:
        better, worse, rule = np.abs(cand) < np.abs(ref), np.abs(cand) > np.abs(ref), "abs_closer_to_zero"
    else:
        return {"better": None, "worse": None, "tie": None, "rule": "undirected"}
    fin = np.isfinite(delta)
    return {
        "better": int((better & fin).sum()),
        "worse": int((worse & fin).sum()),
        "tie": int((fin & ~better & ~worse).sum()),
        "rule": rule,
    }


def effects_vs_reference(cand: pd.DataFrame, ref: pd.DataFrame, label: str, metrics: Sequence[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    pt = paired_table(cand, ref, metrics)
    draws = draw_matrix(pt["center"])
    rows = []
    for m in metrics:
        d = pt[f"delta_{m}"].to_numpy()
        mean, lo, hi, n = bootstrap_mean_ci(d, draws)
        dc = direction_counts(d, pt[f"cand_{m}"].to_numpy(), pt[f"ref_{m}"].to_numpy(), m)
        row = {
            "candidate": label, "metric": m, "n_patients": n,
            "ref_mean": float(np.nanmean(pt[f"ref_{m}"])), "cand_mean": float(np.nanmean(pt[f"cand_{m}"])),
            "delta_mean": mean, "ci95_low": lo, "ci95_high": hi,
            "dir_better": dc["better"], "dir_worse": dc["worse"], "dir_tie": dc["tie"], "dir_rule": dc["rule"],
            "worst_patient_delta": _worst(d, m), "worst_patient_id": _worst_id(pt, d, m),
        }
        for c in ("A", "C"):
            sel = (pt["center"] == c).to_numpy()
            row[f"delta_mean_center_{c}"] = float(np.nanmean(d[sel]))
            row[f"n_center_{c}"] = int(sel.sum())
        rows.append(row)
    pt.insert(0, "candidate", label)
    return pd.DataFrame(rows), pt


def _worst(d: np.ndarray, m: str) -> float:
    if not np.isfinite(d).any():
        return float("nan")
    return float(np.nanmin(d)) if m in HIGHER_IS_BETTER else float(np.nanmax(d))


def _worst_id(pt: pd.DataFrame, d: np.ndarray, m: str) -> str:
    if not np.isfinite(d).any():
        return ""
    i = int(np.nanargmin(d)) if m in HIGHER_IS_BETTER else int(np.nanargmax(d))
    return str(pt["patient_id"].iloc[i])


def across_seed_effects(seed_tables: Mapping[str, pd.DataFrame], ref: pd.DataFrame, metrics: Sequence[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-patient mean over seeds of (seed - V1); bootstrap over patients only."""
    tabs = {s: paired_table(t, ref, metrics) for s, t in seed_tables.items()}
    base = next(iter(tabs.values()))
    for t in tabs.values():
        if list(t["patient_id"]) != list(base["patient_id"]):
            raise ValueError("seed tables disagree on patients")
    draws = draw_matrix(base["center"])
    per_patient = base[["patient_id", "center"]].copy()
    rows = []
    for m in metrics:
        stack = np.vstack([tabs[s][f"delta_{m}"].to_numpy() for s in tabs])
        pm = stack.mean(axis=0)
        per_patient[f"acrossseed_delta_{m}"] = pm
        mean, lo, hi, n = bootstrap_mean_ci(pm, draws)
        seed_means = stack.mean(axis=1)
        cand_mean = np.vstack([tabs[s][f"cand_{m}"].to_numpy() for s in tabs]).mean(axis=0)
        dc = direction_counts(pm, cand_mean, base[f"ref_{m}"].to_numpy(), m)
        row = {
            "candidate": "BCR_across_seed_mean", "metric": m, "n_patients": n,
            "ref_mean": float(np.nanmean(base[f"ref_{m}"])),
            "delta_mean": mean, "ci95_low_patient_resampling": lo, "ci95_high_patient_resampling": hi,
            "seed_level_delta_means": {s: float(v) for s, v in zip(tabs, seed_means)},
            "seed_sd_of_delta_means": float(np.std(seed_means, ddof=1)) if len(seed_means) > 1 else float("nan"),
            "seed_range_of_delta_means": float(np.ptp(seed_means)),
            "dir_better": dc["better"], "dir_worse": dc["worse"], "dir_tie": dc["tie"], "dir_rule": dc["rule"],
            "worst_patient_delta": _worst(pm, m), "worst_patient_id": _worst_id(base, pm, m),
        }
        for c in ("A", "C"):
            sel = (base["center"] == c).to_numpy()
            row[f"delta_mean_center_{c}"] = float(np.nanmean(pm[sel]))
        rows.append(row)
    return pd.DataFrame(rows), per_patient


def evaluate_screen(seed_effects: Mapping[str, pd.DataFrame], across: pd.DataFrame, across_pp: pd.DataFrame) -> dict[str, Any]:
    """Apply the predeclared internal engineering screen. Returns criteria + overall decision."""
    g = K.GUARDRAILS
    a = across.set_index("metric")

    def seed_delta(metric: str) -> dict[str, float]:
        return {s: float(t.set_index("metric").loc[metric, "delta_mean"]) for s, t in seed_effects.items()}

    crit: list[dict[str, Any]] = []
    bone_seeds = seed_delta("bone_mae_hu")
    if len(bone_seeds) != len(K.SEEDS):
        raise ValueError(f"screen requires all {len(K.SEEDS)} seeds, got {sorted(bone_seeds)}")
    crit.append({
        "criterion": "bone_mae_improved_all_seeds_and_across_seed_mean",
        "observed": {"across_seed_mean": float(a.loc["bone_mae_hu", "delta_mean"]), "seeds": bone_seeds},
        "pass": bool(a.loc["bone_mae_hu", "delta_mean"] < 0 and all(v < 0 for v in bone_seeds.values())),
    })
    dense_seeds = seed_delta("dense_bone_mae_hu")
    n_dense = sum(v < 0 for v in dense_seeds.values())
    crit.append({
        "criterion": f"dense_bone_mae_improved_in_>={g['dense_bone_min_seeds_improved']}_of_{len(dense_seeds)}_seeds",
        "observed": {"seeds": dense_seeds, "n_improved": int(n_dense)},
        "pass": bool(n_dense >= g["dense_bone_min_seeds_improved"]),
    })
    for metric, key, lim in (
        ("soft_mae_hu", "soft_mae_upper_ci", g["soft_mae_upper_ci_max_hu"]),
        ("air_mae_hu", "air_mae_upper_ci", g["air_mae_upper_ci_max_hu"]),
        ("fp_bone_frac", "fp_bone_frac_upper_ci", g["fp_bone_frac_upper_ci_max"]),
        ("mae_hu", "overall_mae_upper_ci", g["overall_mae_upper_ci_max_hu"]),
    ):
        hi = float(a.loc[metric, "ci95_high_patient_resampling"])
        crit.append({
            "criterion": f"{key}_<=_{lim}",
            "observed": {"across_seed_delta_mean": float(a.loc[metric, "delta_mean"]), "ci95_high": hi},
            "pass": bool(np.isfinite(hi) and hi <= lim),
        })
    worst_overall = float(np.nanmax(across_pp["acrossseed_delta_mae_hu"]))
    worst_soft = float(np.nanmax(across_pp["acrossseed_delta_soft_mae_hu"]))
    crit.append({
        "criterion": "no_severe_patient_regression",
        "observed": {"worst_patient_overall_mae_delta": worst_overall, "worst_patient_soft_mae_delta": worst_soft},
        "pass": bool(worst_overall <= g["severe_patient_overall_mae_increase_hu"] and worst_soft <= g["severe_patient_soft_mae_increase_hu"]),
    })
    centre_obs, centre_ok = {}, True
    for c in ("A", "C"):
        s = float(a.loc["soft_mae_hu", f"delta_mean_center_{c}"])
        f = float(a.loc["fp_bone_frac", f"delta_mean_center_{c}"])
        b = float(a.loc["bone_mae_hu", f"delta_mean_center_{c}"])
        centre_obs[c] = {"soft_mae_delta": s, "fp_bone_frac_delta": f, "bone_mae_delta": b}
        centre_ok &= s <= g["centre_soft_mae_point_max_hu"] and f <= g["centre_fp_bone_frac_point_max"] and b < 0
    crit.append({"criterion": "no_centre_subgroup_regression", "observed": centre_obs, "pass": bool(centre_ok)})
    passed = all(c["pass"] for c in crit)
    return {
        "screen": "predeclared internal engineering screen (not clinical tolerances)",
        "guardrails": dict(g),
        "criteria": crit,
        "all_pass": passed,
        "decision": (
            "ELIGIBLE_FOR_SUPERVISED_DOSIMETRIC_EVALUATION_ONLY (not clinically validated, not promoted)"
            if passed else "NOT_ACCEPTED: V1 remains the fallback for the dosimetric phase"
        ),
    }
