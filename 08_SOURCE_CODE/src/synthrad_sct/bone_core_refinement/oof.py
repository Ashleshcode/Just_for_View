"""Centre-stratified out-of-fold (OOF) folds and gate-threshold calibration (training patients only).

* 5 folds over the 110 training patients, stratified by centre (A / C).
  OOF run ``OOF-45k`` (k = 1..5) holds out fold ``k-1`` and trains on the other 4 folds.
* Every patient is held out exactly once (asserted).
* Threshold rule: among thresholds whose patient-equal mean
  ``fp_bone_frac(final) - fp_bone_frac(V1)`` (same OOF patients, exact occupancy_ext definition) is
  <= ``FP_GUARDRAIL_DELTA``, select the MOST PERMISSIVE one = highest patient-equal gate core recall.
  Exact ties -> the HIGHER threshold. No feasible threshold -> ``NoFeasibleGateThreshold``
  (``NO_FEASIBLE_GATE_THRESHOLD``) and the experiment stops.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from synthrad_sct.bone_core_refinement import constants as K
from synthrad_sct.bone_core_refinement.safety import BoneCoreSafetyError

FOLD_SPLIT_SEED = 450
RECALL_TIE_TOL = 1e-12


class NoFeasibleGateThreshold(BoneCoreSafetyError):
    """NO_FEASIBLE_GATE_THRESHOLD: no OOF threshold satisfies the FP guardrail."""


# --------------------------------------------------------------------------- folds


def make_folds(
    train_ids: Sequence[str],
    centre_of: Mapping[str, str],
    *,
    n_folds: int = K.OOF_N_FOLDS,
    seed: int = FOLD_SPLIT_SEED,
) -> list[list[str]]:
    """Deterministic centre-stratified folds.

    Within each centre (A then C) patients are sorted, permuted with a seeded RNG and dealt round-robin with a
    counter that continues across centres, so fold sizes differ by at most one and each centre is spread
    over all folds.
    """
    ids = [str(p) for p in train_ids]
    if len(set(ids)) != len(ids):
        raise BoneCoreSafetyError("duplicate training patient ids")
    rng = np.random.default_rng(int(seed))
    folds: list[list[str]] = [[] for _ in range(int(n_folds))]
    counter = 0
    for c in sorted({str(centre_of[p]).upper() for p in ids}):
        members = sorted(p for p in ids if str(centre_of[p]).upper() == c)
        order = rng.permutation(len(members))
        for i in order:
            folds[counter % n_folds].append(members[int(i)])
            counter += 1
    return [sorted(f) for f in folds]


def assert_folds_valid(
    folds: Sequence[Sequence[str]], train_ids: Sequence[str], centre_of: Mapping[str, str] | None = None
) -> None:
    flat = [p for f in folds for p in f]
    if len(flat) != len(set(flat)):
        raise BoneCoreSafetyError("a patient appears in more than one OOF fold (folds not disjoint)")
    if set(flat) != set(str(p) for p in train_ids):
        raise BoneCoreSafetyError("OOF folds do not cover exactly the training patients (each held out once)")
    if any(len(f) == 0 for f in folds):
        raise BoneCoreSafetyError("empty OOF fold")
    sizes = [len(f) for f in folds]
    if max(sizes) - min(sizes) > 1:
        raise BoneCoreSafetyError(f"fold sizes unbalanced: {sizes}")
    if centre_of is not None:
        for c in {str(centre_of[p]).upper() for p in flat}:
            cnt = [sum(1 for p in f if str(centre_of[p]).upper() == c) for f in folds]
            if max(cnt) - min(cnt) > 1:
                raise BoneCoreSafetyError(f"centre {c} not stratified across folds: {cnt}")


def ids_digest(ids: Sequence[str]) -> str:
    return hashlib.sha256(("|".join(sorted(str(p) for p in ids))).encode("utf-8")).hexdigest()


def fold_membership_record(folds: Sequence[Sequence[str]], centre_of: Mapping[str, str]) -> dict[str, Any]:
    rec: dict[str, Any] = {"n_folds": len(folds), "split_seed": FOLD_SPLIT_SEED, "folds": []}
    for k, f in enumerate(folds):
        rec["folds"].append(
            {
                "fold": k,
                "run_id": K.OOF_FOLD_IDS[k],
                "seed": K.OOF_SEEDS[k],
                "n_heldout": len(f),
                "heldout_centres": {c: sum(1 for p in f if str(centre_of[p]).upper() == c) for c in sorted(K.ALLOWED_CENTERS)},
                "heldout_patients": list(f),
                "heldout_patients_sha256": ids_digest(f),
            }
        )
    rec["folds_sha256"] = hashlib.sha256(json.dumps(rec["folds"], sort_keys=True).encode("utf-8")).hexdigest()
    return rec


def fold_for_run(run_id: str) -> int:
    if run_id not in K.OOF_FOLD_IDS:
        raise BoneCoreSafetyError(f"{run_id!r} is not an OOF run id")
    return K.OOF_FOLD_IDS.index(run_id)


def split_for_fold(folds: Sequence[Sequence[str]], fold: int) -> tuple[list[str], list[str]]:
    held = list(folds[int(fold)])
    train = sorted(p for k, f in enumerate(folds) if k != int(fold) for p in f)
    if set(train) & set(held):
        raise BoneCoreSafetyError("fold train/held-out overlap")
    return train, held


# --------------------------------------------------------------------------- threshold sweep


def sweep_patient(
    *,
    v1_hu: np.ndarray,
    p_core: np.ndarray,
    bounded_delta: np.ndarray,
    mri_body: np.ndarray,
    ct_hu: np.ndarray,
    outline: np.ndarray,
    core: np.ndarray,
    thresholds: Sequence[float] = K.OOF_THRESHOLD_GRID,
) -> list[dict[str, Any]]:
    """Per-threshold FP / core-recall statistics for one patient, without materialising one volume per threshold.

    Voxels outside ``body & (p >= min(thr))`` are identical to V1 for every threshold, so only that subset is
    re-scored; the result equals ``compose_final`` + ``occupancy_metrics_patient`` exactly (asserted in tests).
    """
    thr_arr = [float(t) for t in thresholds]
    valid = outline.astype(bool)
    n_valid = max(int(valid.sum()), 1)
    ref_b = valid & (ct_hu >= K.BONE_HU)
    v1_b = valid & (v1_hu >= K.BONE_HU)
    fp_v1 = int((~ref_b & v1_b).sum())
    n_core = int(core.sum())
    cand = mri_body.astype(bool) & (p_core >= np.float32(min(thr_arr)))
    idx = np.flatnonzero(cand.ravel())
    p_c = p_core.ravel()[idx]
    d_c = bounded_delta.ravel()[idx]
    v_c = v1_hu.ravel()[idx]
    valid_c = valid.ravel()[idx]
    ref_c = ref_b.ravel()[idx]
    v1b_c = v1_b.ravel()[idx]
    core_c = core.astype(bool).ravel()[idx]
    fp_v1_cand = int((~ref_c & v1b_c).sum())
    final_all_c = np.clip(v_c + d_c, K.CT_MIN_HU, K.CT_MAX_HU).astype(np.float32)
    bone_if_gated_c = valid_c & (final_all_c >= K.BONE_HU)
    rows = []
    for t in thr_arr:
        sel = p_c >= np.float32(t)
        pred_b_c = np.where(sel, bone_if_gated_c, v1b_c)
        fp_t = fp_v1 - fp_v1_cand + int((~ref_c & pred_b_c).sum())
        n_gate = int(sel.sum())
        rows.append(
            {
                "threshold": t,
                "fp_bone_frac_final": fp_t / n_valid,
                "fp_bone_frac_v1": fp_v1 / n_valid,
                "fp_delta": (fp_t - fp_v1) / n_valid,
                "gate_voxels": n_gate,
                "gate_core_voxels": int((sel & core_c).sum()),
                "n_core_voxels": n_core,
                "gate_core_recall": (int((sel & core_c).sum()) / n_core) if n_core else float("nan"),
                "gate_precision_vs_core": (int((sel & core_c).sum()) / n_gate) if n_gate else float("nan"),
                "n_valid": n_valid,
            }
        )
    return rows


def aggregate_sweep(per_patient: pd.DataFrame) -> pd.DataFrame:
    """Patient-equal means per threshold (patients with an empty core are skipped for recall only)."""
    g = per_patient.groupby("threshold", sort=True)
    out = g.agg(
        n_patients=("patient_id", "nunique"),
        mean_fp_bone_frac_final=("fp_bone_frac_final", "mean"),
        mean_fp_bone_frac_v1=("fp_bone_frac_v1", "mean"),
        mean_fp_delta=("fp_delta", "mean"),
        mean_core_recall=("gate_core_recall", "mean"),  # NaN (empty core) skipped by pandas
        mean_gate_voxels=("gate_voxels", "mean"),
    ).reset_index()
    out["feasible"] = out["mean_fp_delta"] <= K.FP_GUARDRAIL_DELTA
    return out


def select_threshold(table: pd.DataFrame, *, fp_limit: float = K.FP_GUARDRAIL_DELTA) -> dict[str, Any]:
    """Most permissive feasible threshold; exact-recall ties -> higher threshold; none -> NoFeasibleGateThreshold."""
    t = table.copy()
    t["feasible"] = t["mean_fp_delta"] <= fp_limit
    feas = t[t["feasible"]]
    if feas.empty:
        raise NoFeasibleGateThreshold(
            f"NO_FEASIBLE_GATE_THRESHOLD: min mean FP delta {float(t['mean_fp_delta'].min()):.6g} > {fp_limit} "
            "for every threshold in the grid"
        )
    best_recall = float(feas["mean_core_recall"].max())
    tied = feas[(feas["mean_core_recall"] - best_recall).abs() <= RECALL_TIE_TOL]
    chosen = tied.sort_values("threshold").iloc[-1]  # higher threshold wins ties
    return {
        "threshold": float(chosen["threshold"]),
        "mean_core_recall": float(chosen["mean_core_recall"]),
        "mean_fp_delta": float(chosen["mean_fp_delta"]),
        "n_tied": int(len(tied)),
        "n_feasible": int(len(feas)),
        "fp_limit": float(fp_limit),
        "rule": "most permissive (highest patient-equal core recall) with mean(fp_bone_frac_final - fp_bone_frac_V1) <= limit; ties -> higher threshold",
    }
