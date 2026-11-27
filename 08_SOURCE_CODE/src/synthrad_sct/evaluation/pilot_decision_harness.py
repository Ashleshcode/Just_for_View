"""Validation-only epoch-12 Option B decision harness (implementation only).

Fail-closed against test splits/paths/Protocol B. Does not open patient arrays.
G4 is documentation-only and is NOT part of the C execution gate.
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from synthrad_sct.evaluation.g4_warning import evaluate_g4_warning

FORBIDDEN_SPLIT_TOKENS = ("test", "internal_test", "heldout")
ALLOWED_SPLITS = {"validation", "val", "dev"}
ALLOWED_PROTOCOLS = {"A", "PROTOCOL_A", "PROTOCOL A"}


class DecisionHarnessError(ValueError):
    pass


def _reject_test_and_protocol(meta: Mapping[str, Any]) -> None:
    blob = " ".join(
        str(meta.get(k, "")) for k in ("split", "path", "cohort", "protocol", "label")
    ).lower()
    for tok in FORBIDDEN_SPLIT_TOKENS:
        if tok in blob.replace(" ", "_"):
            # allow 'test' only if explicitly validation context without test token as split
            if tok == "test" and str(meta.get("split", "")).lower() in ALLOWED_SPLITS:
                if "test" in str(meta.get("split", "")).lower():
                    raise DecisionHarnessError("test split rejected")
                # path containing 'test' still forbidden
                if "test" in str(meta.get("path", "")).lower():
                    raise DecisionHarnessError("test path rejected")
                continue
            raise DecisionHarnessError(f"forbidden token {tok!r} in harness input metadata")
    split = str(meta.get("split", "validation")).lower()
    if split not in ALLOWED_SPLITS:
        raise DecisionHarnessError(f"split {split!r} not allowlisted")
    protocol = str(meta.get("protocol", "A")).upper()
    if protocol not in ALLOWED_PROTOCOLS:
        raise DecisionHarnessError(f"protocol {protocol!r} rejected (Protocol A only)")
    if int(meta.get("epoch", -1)) != 12:
        raise DecisionHarnessError("epoch-12-only: epoch must be 12")


def delta_m0(a: float, b: float) -> float:
    if not (np.isfinite(a) and np.isfinite(b)):
        return float("nan")
    return float(abs(a - b))


def primary_bone_mae_noninferior(
    arm_bone_mae: float,
    m0_101_bone_mae: float,
    m0_202_bone_mae: float,
) -> dict[str, Any]:
    d = delta_m0(m0_101_bone_mae, m0_202_bone_mae)
    if not np.isfinite(d):
        return {"pass": False, "reason": "delta_m0_nonfinite", "margin": None}
    margin = float(max(2.0, d))
    ok = bool(np.isfinite(arm_bone_mae) and arm_bone_mae <= m0_101_bone_mae + margin)
    return {
        "pass": ok,
        "arm": float(arm_bone_mae),
        "m0_101": float(m0_101_bone_mae),
        "delta_m0": d,
        "margin_hu": margin,
        "threshold": float(m0_101_bone_mae + margin),
        "label": "engineering_noninferiority_not_clinical",
    }


def guardrails_g1_g3(
    *,
    arm: Mapping[str, float],
    m0_101: Mapping[str, float],
) -> dict[str, Any]:
    """Hard engineering guardrails from decision_rules_amended.md."""
    soft = float(arm["soft_mae"]) - float(m0_101["soft_mae"])
    air = float(arm["air_mae"]) - float(m0_101["air_mae"])
    fp = float(arm["fp_bone_frac"]) - float(m0_101["fp_bone_frac"])
    g1 = soft <= 1.5
    g2 = air <= 3.0
    g3 = fp <= 0.005
    return {
        "G1_soft_mae": {"delta": soft, "limit": 1.5, "pass": bool(g1)},
        "G2_air_mae": {"delta": air, "limit": 3.0, "pass": bool(g2)},
        "G3_fp_bone_frac": {"delta": fp, "limit": 0.005, "pass": bool(g3)},
        "all_pass": bool(g1 and g2 and g3),
    }


def occupancy_signal_a(
    *,
    arm: Mapping[str, float],
    m0_101: Mapping[str, float],
    m0_202: Mapping[str, float],
) -> dict[str, Any]:
    triggers = []
    for key in ("auprc", "recall_200"):
        d = delta_m0(float(m0_101[key]), float(m0_202[key]))
        if not np.isfinite(d):
            triggers.append({"endpoint": key, "trigger": False, "reason": "delta_nonfinite"})
            continue
        improve = float(arm[key]) - float(m0_101[key])
        triggers.append(
            {
                "endpoint": key,
                "improvement": improve,
                "delta_m0": d,
                "trigger": bool(improve > d),
            }
        )
    return {"any_trigger": any(t.get("trigger") for t in triggers), "details": triggers}


def intensity_signal_b(
    *,
    arm: Mapping[str, float],
    m0_101: Mapping[str, float],
    m0_202: Mapping[str, float],
    high_hu_support: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """G5 signal B (common-support conditional MAE AND high-HU bias).

    ``high_hu_support`` (frozen Decision 1): when provided, only the primary
    cohort-supported bins ([1000,1500), [1500,3071]) may fire a bias trigger.
    If neither is supported the signal is NOT_EVALUABLE (never a pass; no
    synthetic zeros). ``None`` keeps the legacy permissive behaviour for
    callers that do not carry support information.
    """
    supported_bins: list[str] | None = None
    if high_hu_support is not None:
        supported_bins = [str(k) for k in high_hu_support.get("supported_bins", [])]
    d_cond = delta_m0(float(m0_101["common_cond_mae"]), float(m0_202["common_cond_mae"]))
    if not np.isfinite(d_cond):
        cond_ok = False
        cond_detail = {"trigger": False, "reason": "delta_nonfinite"}
    else:
        # improvement = lower MAE
        improve = float(m0_101["common_cond_mae"]) - float(arm["common_cond_mae"])
        cond_ok = bool(improve > d_cond)
        cond_detail = {
            "improvement": improve,
            "delta_m0": d_cond,
            "trigger": cond_ok,
            "support_fraction": arm.get("common_support_fraction"),
        }
    # high-HU signed bias: abs bias moves toward 0
    if supported_bins is not None and not supported_bins:
        return {
            "status": "NOT_EVALUABLE_INSUFFICIENT_HIGH_HU_PATIENT_SUPPORT",
            "evaluable": False,
            "common_cond": cond_detail,
            "bias": [],
            "both_required_pass": False,
            "coverage_reported": arm.get("common_support_fraction") is not None,
            "reason": "no primary high-HU bin is cohort-supported; signal B fails closed",
        }
    bias_triggers = []
    bias_keys = (
        ("bias_1000_1500", "bias_1500_3071", "bias_500_1000")
        if supported_bins is None
        else tuple(k for k in ("bias_1000_1500", "bias_1500_3071") if k in supported_bins)
    )
    for key in bias_keys:
        if key not in arm or key not in m0_101 or key not in m0_202:
            continue
        d = delta_m0(float(m0_101[key]), float(m0_202[key]))
        if not np.isfinite(d):
            bias_triggers.append({"bin": key, "trigger": False, "reason": "delta_nonfinite"})
            continue
        arm_abs = abs(float(arm[key]))
        m0_abs = abs(float(m0_101[key]))
        improve = m0_abs - arm_abs
        bias_triggers.append(
            {"bin": key, "improvement_abs": improve, "delta_m0": d, "trigger": bool(improve > d)}
        )
    bias_ok = any(t.get("trigger") for t in bias_triggers)
    return {
        "status": "EVALUABLE",
        "evaluable": True,
        "supported_bins": supported_bins,
        "common_cond": cond_detail,
        "bias": bias_triggers,
        "both_required_pass": bool(cond_ok and bias_ok),
        "coverage_reported": arm.get("common_support_fraction") is not None,
    }


def c_gate_decision(
    *,
    a_full_pass: bool,
    b_full_pass: bool,
) -> dict[str, Any]:
    """C runs only if A or B full gate passes. G4 excluded by design."""
    return {
        "run_c": bool(a_full_pass or b_full_pass),
        "a_full_pass": bool(a_full_pass),
        "b_full_pass": bool(b_full_pass),
        "g4_included_in_gate": False,
        "promotion_allowed": False,
    }


def evaluate_pilot_decision(
    *,
    arm_name: str,
    cohort_metrics: Mapping[str, Mapping[str, float]],
    meta: Mapping[str, Any],
    g4_tables: Mapping[str, Any] | None = None,
    high_hu_support: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """
    cohort_metrics keys: arm, m0_101, m0_202 with patient-equal scalar endpoints.
    Does not read files/arrays; caller supplies already-aggregated validation metrics.
    """
    _reject_test_and_protocol(meta)
    arm = cohort_metrics["arm"]
    m0_101 = cohort_metrics["m0_101"]
    m0_202 = cohort_metrics["m0_202"]

    ni = primary_bone_mae_noninferior(
        float(arm["bone_mae"]), float(m0_101["bone_mae"]), float(m0_202["bone_mae"])
    )
    g123 = guardrails_g1_g3(arm=arm, m0_101=m0_101)
    base_ok = bool(ni["pass"] and g123["all_pass"])

    a_sig = occupancy_signal_a(arm=arm, m0_101=m0_101, m0_202=m0_202)
    b_sig = intensity_signal_b(
        arm=arm, m0_101=m0_101, m0_202=m0_202, high_hu_support=high_hu_support
    )
    a_full = bool(base_ok and a_sig["any_trigger"])
    b_full = bool(
        base_ok and b_sig["both_required_pass"] and b_sig.get("coverage_reported", False)
    )
    gate = c_gate_decision(a_full_pass=a_full, b_full_pass=b_full)

    g4 = None
    if g4_tables is not None:
        g4 = evaluate_g4_warning(
            arm_patient_metrics=g4_tables["arm"],
            m0_101_patient_metrics=g4_tables["m0_101"],
            m0_202_patient_metrics=g4_tables.get("m0_202"),
            meta=meta,
        )

    return {
        "arm": arm_name,
        "cohort_label": "internal_exploratory_validation_n24",
        "not_external_validation": True,
        "not_clinical_evidence": True,
        "primary_ni": ni,
        "guardrails_g1_g3": g123,
        "occupancy_signal_a": a_sig,
        "intensity_signal_b": b_sig,
        "intensity_signal_b_status": b_sig.get("status"),
        "a_full_pass": a_full,
        "b_full_pass": b_full,
        "c_gate": gate,
        "g4_documentation_only": g4,
        "promotion": False,
    }
