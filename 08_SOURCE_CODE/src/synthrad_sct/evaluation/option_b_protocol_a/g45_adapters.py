"""Adapters from Protocol A patient tables → G4 / G5 harness schemas."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import pandas as pd

from synthrad_sct.evaluation.g4_warning import evaluate_g4_warning
from synthrad_sct.evaluation.option_b_protocol_a.aggregation import patient_equal_summary
from synthrad_sct.evaluation.option_b_protocol_a.constants import (
    HIGH_HU_G5_BIN_KEYS,
    HIGH_HU_SUPPORT_RULE_STATUS,
    NOT_EVALUABLE_HIGH_HU_REASON,
    PRIMARY_EPOCH,
)
from synthrad_sct.evaluation.option_b_protocol_a.high_hu_support import (
    apply_support_to_bias_df,
    count_key,
    evaluate_cohort_support,
    support_rows_from_df,
)
from synthrad_sct.evaluation.option_b_protocol_a.safety import ProtocolAEvalSafetyError
from synthrad_sct.evaluation.pilot_decision_harness import evaluate_pilot_decision

G4_COLS = (
    "patient_id",
    "edge_localisation_error",
    "edge_width_deviation",
    "edge_strength_deviation",
    "through_plane_gradient_mae",
    "through_plane_gradient_correlation",
)

G5_SCALAR_KEYS = (
    "bone_mae",
    "soft_mae",
    "air_mae",
    "fp_bone_frac",
    "auprc",
    "recall_200",
    "common_cond_mae",
    "common_support_fraction",
)
# G5 signal-B bias keys: ONLY the two primary high-HU bins, and only when the bin
# is cohort-supported under the frozen rule. ``bias_500_1000`` is descriptive only.
G5_BIAS_KEYS = HIGH_HU_G5_BIN_KEYS


def g4_table_from_patient_df(df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in G4_COLS if c not in df.columns]
    if missing:
        raise ProtocolAEvalSafetyError(f"G4 table missing columns: {missing}")
    return df.loc[:, list(G4_COLS)].copy()


def run_g4_for_arm(
    *,
    arm_df: pd.DataFrame,
    m0_101_df: pd.DataFrame,
    m0_202_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Documentation-only G4. Never gates C."""
    result = evaluate_g4_warning(
        arm_patient_metrics=g4_table_from_patient_df(arm_df),
        m0_101_patient_metrics=g4_table_from_patient_df(m0_101_df),
        m0_202_patient_metrics=(
            g4_table_from_patient_df(m0_202_df) if m0_202_df is not None else None
        ),
        meta={"split": "validation", "protocol": "A", "epoch": PRIMARY_EPOCH},
    )
    assert result.get("controls_c_gate") is False
    assert result.get("hard_fail") is False
    return result


def _mean_scalar(df: pd.DataFrame, key: str) -> float:
    if key not in df.columns:
        return float("nan")
    import numpy as np

    vals = pd.to_numeric(df[key], errors="coerce").to_numpy(dtype=np.float64)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return float("nan")
    return float(vals.mean())


def cohort_scalars_for_g5(
    df: pd.DataFrame,
    *,
    require_common: bool = False,
    supported_bins: Sequence[str] | None = None,
) -> dict[str, float]:
    """Patient-equal means for G5 harness keys.

    Bias keys are emitted ONLY for ``supported_bins`` (cohort-supported under the
    frozen rule); unsupported bins are omitted, never defaulted to 0. The df
    should already have per-patient support masking applied. ``bias_500_1000`` is
    descriptive-only and never emitted here.
    """
    out: dict[str, float] = {}
    for key in G5_SCALAR_KEYS:
        out[key] = _mean_scalar(df, key)
    for key in supported_bins or ():
        if key in G5_BIAS_KEYS:
            out[key] = _mean_scalar(df, key)
    if require_common and (
        not np_isfinite(out.get("common_cond_mae"))
        or out.get("common_support_fraction") is None
    ):
        raise ProtocolAEvalSafetyError(
            "G5 intensity signal requires common_cond_mae and common_support_fraction "
            "on the arm table (arm∩M0 common detection); incomplete artefact"
        )
    return out


def np_isfinite(x: Any) -> bool:
    import math

    try:
        return math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def _assert_same_reference_counts(
    arm_df: pd.DataFrame, others: Mapping[str, pd.DataFrame]
) -> None:
    """Support depends only on reference CT + outline: counts must match across arms."""
    cols = [count_key(k) for k in HIGH_HU_G5_BIN_KEYS]
    missing_arm = [c for c in cols if c not in arm_df.columns]
    if missing_arm:
        raise ProtocolAEvalSafetyError(f"G5: arm table missing reference-count columns {missing_arm}")
    base = arm_df.set_index(arm_df["patient_id"].astype(str)).loc[:, cols].sort_index()
    for label, df in others.items():
        missing = [c for c in cols if c not in df.columns]
        if missing:
            raise ProtocolAEvalSafetyError(
                f"G5: {label} table missing reference-count columns {missing}"
            )
        o = df.set_index(df["patient_id"].astype(str)).loc[:, cols].sort_index()
        if list(o.index) != list(base.index):
            raise ProtocolAEvalSafetyError(
                f"G5: {label} patient set differs from arm patient set"
            )
        if not (o.to_numpy(dtype="float64") == base.to_numpy(dtype="float64")).all():
            raise ProtocolAEvalSafetyError(
                f"G5: {label} reference high-HU voxel counts differ from arm "
                "(support must be arm-independent)"
            )


def build_g5_input(
    *,
    arm_name: str,
    arm_df: pd.DataFrame,
    m0_101_df: pd.DataFrame,
    m0_202_df: pd.DataFrame,
) -> dict[str, Any]:
    """Build schema payload for ``evaluate_pilot_decision``.

    Implements frozen Decision 1 (high-HU support) and Decision 2 (pairwise
    common support): signal-B bias keys exist only for cohort-supported bins; the
    conditional-MAE comparison uses the arm∩M0_101 set, with M0_101 and M0_202
    scored on that same set when the per-patient columns are available.
    """
    required_arms = (arm_df, m0_101_df, m0_202_df)
    for label, df in zip(("arm", "m0_101", "m0_202"), required_arms):
        if df is None or df.empty:
            raise ProtocolAEvalSafetyError(f"G5 incomplete: missing {label} patient table")

    # --- Decision 1: reference-only support, identical for every arm ---
    _assert_same_reference_counts(arm_df, {"m0_101": m0_101_df, "m0_202": m0_202_df})
    support = evaluate_cohort_support(support_rows_from_df(arm_df))
    supported_bins = list(support["supported_bins"])
    arm_m, mask_log_arm = apply_support_to_bias_df(arm_df, support)
    m101_m, _ = apply_support_to_bias_df(m0_101_df, support)
    m202_m, _ = apply_support_to_bias_df(m0_202_df, support)

    cohort = {
        "arm": cohort_scalars_for_g5(arm_m, supported_bins=supported_bins),
        "m0_101": cohort_scalars_for_g5(m101_m, supported_bins=supported_bins),
        "m0_202": cohort_scalars_for_g5(m202_m, supported_bins=supported_bins),
    }

    # --- Decision 2: pairwise (arm ∩ M0_101) conditional comparison ---
    # M0 references must be scored on the SAME pairwise set as the arm.
    if "common_cond_mae_m0" in arm_df.columns:
        m0_pair = _mean_scalar(arm_df, "common_cond_mae_m0")
        if np_isfinite(m0_pair):
            cohort["m0_101"]["common_cond_mae"] = m0_pair
    if "common_cond_mae_m0_202" in arm_df.columns:
        m202_pair = _mean_scalar(arm_df, "common_cond_mae_m0_202")
        if np_isfinite(m202_pair):
            cohort["m0_202"]["common_cond_mae"] = m202_pair

    descriptive = {
        "bias_500_1000_descriptive_only": {
            "arm": _mean_scalar(arm_df, "bias_500_1000"),
            "m0_101": _mean_scalar(m0_101_df, "bias_500_1000"),
            "m0_202": _mean_scalar(m0_202_df, "bias_500_1000"),
            "note": "Not used by the G5 signal-B support gate or bias triggers.",
        }
    }
    sig_b_status = "EVALUABLE" if supported_bins else NOT_EVALUABLE_HIGH_HU_REASON
    return {
        "arm_name": str(arm_name).upper(),
        "cohort_metrics": cohort,
        "meta": {
            "split": "validation",
            "protocol": "A",
            "epoch": PRIMARY_EPOCH,
            "cohort": "internal_exploratory_validation_n24",
        },
        "high_hu_support_rule_status": HIGH_HU_SUPPORT_RULE_STATUS,
        "high_hu_support": support,
        "high_hu_masked_cells": mask_log_arm,
        "intensity_signal_b_status": sig_b_status,
        "descriptive": descriptive,
        "note": (
            "Frozen Decision 1: bias triggers only for cohort-supported primary high-HU "
            "bins (500 voxels/patient; >=8 patients, >=3 Centre A, >=3 Centre C); "
            "unsupported bins are omitted (NaN-masked, never 0). If none supported, "
            f"signal B is {NOT_EVALUABLE_HIGH_HU_REASON}. Frozen Decision 2: conditional "
            "comparison on pairwise arm∩M0_101 detected-bone support; all-three "
            "M0∩A∩B is supplementary only; M0_202 is a seed-variance control."
        ),
    }


def run_g5_decision(g5_input: Mapping[str, Any], *, g4_tables: Mapping[str, Any] | None = None) -> dict[str, Any]:
    support = g5_input.get("high_hu_support")
    decision = evaluate_pilot_decision(
        arm_name=str(g5_input["arm_name"]),
        cohort_metrics=g5_input["cohort_metrics"],
        meta=g5_input["meta"],
        g4_tables=g4_tables,
        high_hu_support=support,
    )
    decision["high_hu_support_rule_status"] = HIGH_HU_SUPPORT_RULE_STATUS
    if support is not None:
        decision["high_hu_support_summary"] = {
            "status": support.get("status"),
            "supported_bins": support.get("supported_bins"),
            "primary_voxel_min": support.get("primary_voxel_min"),
        }
    # C eligibility still requires existing gate + separate auth beyond evaluation artefacts
    decision["evaluation_artefact_does_not_authorise_c"] = True
    return decision


def attach_common_support_to_arm(
    arm_df: pd.DataFrame,
    *,
    common_rows: list[Mapping[str, Any]],
) -> pd.DataFrame:
    """Merge per-patient common_cond_mae / support into arm table."""
    cdf = pd.DataFrame(common_rows)
    if cdf.empty:
        raise ProtocolAEvalSafetyError("common support rows empty")
    out = arm_df.merge(
        cdf[["patient_id", "common_cond_mae", "common_support_fraction"]],
        on="patient_id",
        how="left",
        suffixes=("", "_common"),
    )
    return out
