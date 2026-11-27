"""G4 documentation-only edge / through-plane warning (Option B G0).

Never controls C-gate, promotion, or hard pass/fail.
Accepts validation Protocol A patient-level metric tables only.
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import pandas as pd

# Metric -> harmful direction
HIGHER_IS_HARMFUL = {
    "edge_localisation_error",
    "edge_width_deviation",  # abs(width_ratio-1)
    "edge_strength_deviation",  # abs(strength_ratio-1)
    "through_plane_gradient_mae",
}
LOWER_IS_HARMFUL = {
    "through_plane_gradient_correlation",
}

EDGE_FAMILY = (
    "edge_localisation_error",
    "edge_width_deviation",
    "edge_strength_deviation",
)
THROUGH_PLANE_FAMILY = (
    "through_plane_gradient_mae",
    "through_plane_gradient_correlation",
)

REQUIRED_COLS = EDGE_FAMILY + THROUGH_PLANE_FAMILY + ("patient_id",)


class G4InputError(ValueError):
    pass


def _require_validation_protocol_a(meta: Mapping[str, Any]) -> None:
    split = str(meta.get("split", "")).lower()
    protocol = str(meta.get("protocol", "")).upper()
    if split in {"test", "internal_test", "heldout_test"}:
        raise G4InputError("G4 rejects test-labelled inputs")
    if "test" in str(meta.get("path", "")).lower():
        raise G4InputError("G4 rejects test path labels")
    if protocol and protocol not in {"A", "PROTOCOL_A", "PROTOCOL A"}:
        raise G4InputError(f"G4 accepts Protocol A only, got {protocol!r}")
    if str(meta.get("split", "validation")).lower() not in {"validation", "val", "dev", ""}:
        raise G4InputError(f"G4 accepts validation split only, got {meta.get('split')!r}")


def _patient_values(df: pd.DataFrame, col: str) -> np.ndarray:
    if col not in df.columns:
        return np.array([], dtype=float)
    return pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)


def _iqr_bounds(values: np.ndarray) -> tuple[float, float] | None:
    v = values[np.isfinite(values)]
    if v.size == 0:
        return None
    q1 = float(np.quantile(v, 0.25))
    q3 = float(np.quantile(v, 0.75))
    return q1, q3


def _flag_metric(
    arm_median: float,
    ref_bounds: tuple[float, float] | None,
    *,
    higher_is_harmful: bool,
) -> dict[str, Any]:
    if ref_bounds is None or not np.isfinite(arm_median):
        return {"flagged": None, "status": "NOT_EVALUABLE", "arm_median": arm_median}
    q1, q3 = ref_bounds
    if higher_is_harmful:
        # beyond harmful-side IQR boundary: above Q3
        flagged = bool(arm_median > q3)
        boundary = q3
        direction = "higher_is_harmful"
    else:
        flagged = bool(arm_median < q1)
        boundary = q1
        direction = "lower_is_harmful"
    return {
        "flagged": flagged,
        "status": "OK",
        "arm_median": float(arm_median),
        "boundary": float(boundary),
        "q1": float(q1),
        "q3": float(q3),
        "direction": direction,
    }


def evaluate_g4_warning(
    *,
    arm_patient_metrics: pd.DataFrame,
    m0_101_patient_metrics: pd.DataFrame,
    m0_202_patient_metrics: pd.DataFrame | None = None,
    meta: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute documentation-only G4 warning from validation Protocol A tables."""
    meta = dict(meta or {})
    meta.setdefault("split", "validation")
    meta.setdefault("protocol", "A")
    _require_validation_protocol_a(meta)

    for name, df in (
        ("arm", arm_patient_metrics),
        ("m0_101", m0_101_patient_metrics),
    ):
        if "patient_id" not in df.columns:
            raise G4InputError(f"{name} table missing patient_id")

    metric_flags: dict[str, Any] = {}
    missing_any = False
    for col in EDGE_FAMILY + THROUGH_PLANE_FAMILY:
        ref_vals = _patient_values(m0_101_patient_metrics, col)
        arm_vals = _patient_values(arm_patient_metrics, col)
        bounds = _iqr_bounds(ref_vals)
        if arm_vals.size == 0 or not np.isfinite(arm_vals).any():
            metric_flags[col] = {
                "flagged": None,
                "status": "NOT_EVALUABLE",
                "reason": "missing_arm_metric_or_patients",
            }
            missing_any = True
            continue
        if bounds is None:
            metric_flags[col] = {
                "flagged": None,
                "status": "NOT_EVALUABLE",
                "reason": "missing_m0_101_reference",
            }
            missing_any = True
            continue
        arm_med = float(np.nanmedian(arm_vals))
        higher = col in HIGHER_IS_HARMFUL
        metric_flags[col] = _flag_metric(arm_med, bounds, higher_is_harmful=higher)

    edge_flags = [metric_flags[c].get("flagged") for c in EDGE_FAMILY]
    dz_flags = [metric_flags[c].get("flagged") for c in THROUGH_PLANE_FAMILY]
    if any(f is None for f in edge_flags + dz_flags) or missing_any:
        overall = "NOT_EVALUABLE"
        combined_warning = None
        edge_family_flag = None
        dz_family_flag = None
    else:
        edge_family_flag = bool(any(bool(f) for f in edge_flags))
        dz_family_flag = bool(any(bool(f) for f in dz_flags))
        combined_warning = bool(edge_family_flag and dz_family_flag)
        overall = "WARNING" if combined_warning else "NO_WARNING"

    m0_202_summary = None
    if m0_202_patient_metrics is not None:
        m0_202_summary = {
            c: float(np.nanmedian(_patient_values(m0_202_patient_metrics, c)))
            if _patient_values(m0_202_patient_metrics, c).size
            else None
            for c in EDGE_FAMILY + THROUGH_PLANE_FAMILY
        }

    return {
        "evaluator": "g4_documentation_only",
        "controls_c_gate": False,
        "controls_promotion": False,
        "hard_fail": False,
        "overall_status": overall,
        "combined_warning": combined_warning,
        "edge_family_flag": edge_family_flag,
        "through_plane_family_flag": dz_family_flag,
        "metric_flags": metric_flags,
        "m0_101_reference": "patient_level_IQR",
        "m0_202_context_medians": m0_202_summary,
        "note": "G4 is documentation-only; never gates C or promotion",
    }
