"""Orchestration for Option B Protocol A validation evaluation.

Factories are injected so synthetic tests never touch real data/checkpoints.
The authorised entrypoint wires real factories only after fail-closed gates.
"""

from __future__ import annotations

import gc
import hashlib
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd
import torch

from synthrad_sct.data.normalization import normalize_mri
from synthrad_sct.evaluation.option_b_protocol_a.aggregation import (
    bootstrap_arm_minus_m0,
    centre_stratified_summaries,
)
from synthrad_sct.evaluation.option_b_protocol_a.artefacts import write_artefact_bundle
from synthrad_sct.evaluation.option_b_protocol_a.constants import (
    ARTEFACT_SCHEMA_VERSION,
    BOOTSTRAP_N,
    BOOTSTRAP_SEED,
    EXPECTED_CENTER_COUNTS,
    EXPECTED_N_VAL,
    HIGH_HU_SUPPORT_RULE_STATUS,
    METRIC_PROTOCOL_VERSION,
    PRIMARY_EPOCH,
)
from synthrad_sct.evaluation.option_b_protocol_a.g45_adapters import (
    build_g5_input,
    run_g4_for_arm,
    run_g5_decision,
)
from synthrad_sct.evaluation.option_b_protocol_a.geometry import assert_tile_coverage_complete
from synthrad_sct.evaluation.option_b_protocol_a.high_hu_support import (
    evaluate_cohort_support,
    support_rows_from_df,
)
from synthrad_sct.evaluation.option_b_protocol_a.occupancy_ext import (
    common_support_conditional_mae,
    mae_on_pairwise_set,
    three_way_common_support_conditional_mae,
)
from synthrad_sct.evaluation.option_b_protocol_a.patient_metrics import compute_patient_protocol_a_row
from synthrad_sct.evaluation.option_b_protocol_a.safety import ProtocolAEvalSafetyError
from synthrad_sct.inference.tiled_inference import (
    BLEND_EPS,
    infer_patient_volume_tiled,
    tile_weight_2d,
)
from synthrad_sct.data.patch_padding import DEFAULT_PATCH_SIZE, HALO, INFER_STRIDE, cover_starts


@dataclass
class EvalFactories:
    """Injected I/O — real path constructs these only after auth."""

    list_validation_patients: Callable[[], list[dict[str, Any]]]
    load_patient_arrays: Callable[[str], dict[str, Any]]
    load_generator: Callable[[], torch.nn.Module]
    get_device: Callable[[], torch.device]
    # optional second generator for common-support (M0_101) when evaluating an arm
    load_m0_generator: Callable[[], torch.nn.Module] | None = None
    # optional M0_202 generator: scored on the SAME pairwise set (seed-variance control;
    # never part of the pairwise denominator)
    load_m0_202_generator: Callable[[], torch.nn.Module] | None = None
    # optional peer arm (A<->B) generator for the SUPPLEMENTARY all-three support table
    load_peer_generator: Callable[[], torch.nn.Module] | None = None
    peer_arm_label: str | None = None


@dataclass
class PipelineResult:
    patient_df: pd.DataFrame
    cohort_summary: dict[str, Any]
    paired_effects: dict[str, Any] | None = None
    g4: dict[str, Any] | None = None
    g5_input: dict[str, Any] | None = None
    g5_decision: dict[str, Any] | None = None
    artefact_hashes: dict[str, str] = field(default_factory=dict)
    high_hu_support: dict[str, Any] | None = None
    pairwise_common_support_df: pd.DataFrame | None = None
    three_way_common_support_df: pd.DataFrame | None = None


def verify_tile_coverage_synthetic(h: int, w: int, *, patch: int = DEFAULT_PATCH_SIZE, stride: int = INFER_STRIDE, halo: int = HALO) -> None:
    """Assert flush-covering tiles accumulate positive weight on every canvas pixel."""
    hc, wc = h + 2 * halo, w + 2 * halo
    ys = cover_starts(hc, patch_size=patch, stride=stride)
    xs = cover_starts(wc, patch_size=patch, stride=stride)
    weight = tile_weight_2d(patch, eps=BLEND_EPS)
    wacc = np.zeros((hc, wc), dtype=np.float64)
    for yc in ys:
        for xc in xs:
            wacc[yc : yc + patch, xc : xc + patch] += weight
    assert_tile_coverage_complete(wacc)


def infer_and_score_patient(
    *,
    generator: torch.nn.Module,
    mr: np.ndarray,
    ct: np.ndarray,
    mask: np.ndarray,
    geometry: Mapping[str, Any],
    device: torch.device,
    patient_id: str,
    center: str,
    arm: str,
    seed: int,
) -> dict[str, Any]:
    mri_n, params = normalize_mri(mr, mask, method="robust_percentile")
    result = infer_patient_volume_tiled(
        generator,
        mri_n,
        mask,
        device,
        geometry=dict(geometry),
        mri_norm_params=params,
        ct=ct,
    )
    pred = np.asarray(result["sct_hu"], dtype=np.float32)
    return compute_patient_protocol_a_row(
        pred_hu=pred,
        gt_hu=ct,
        mask=mask,
        geometry=geometry,
        patient_id=patient_id,
        center=center,
        arm=arm,
        seed=seed,
        epoch=PRIMARY_EPOCH,
        ref_geometry=geometry,
    )


def _predict_hu(
    gen: torch.nn.Module,
    mri_n: np.ndarray,
    mask: np.ndarray,
    device: torch.device,
    geom: Mapping[str, Any],
    params: Mapping[str, Any],
) -> np.ndarray:
    res = infer_patient_volume_tiled(
        gen,
        mri_n,
        mask,
        device,
        geometry=dict(geom),
        mri_norm_params=dict(params),
    )
    return np.asarray(res["sct_hu"], dtype=np.float32)


def run_synthetic_or_authorised_eval(
    *,
    factories: EvalFactories,
    arm: str,
    seed: int,
    output_dir,
    m0_101_patient_df: pd.DataFrame | None = None,
    m0_202_patient_df: pd.DataFrame | None = None,
    run_g5: bool = False,
    expected_n: int | None = EXPECTED_N_VAL,
    center_counts: Mapping[str, int] | None = None,
    provenance_extra: Mapping[str, Any] | None = None,
) -> PipelineResult:
    """Evaluate one arm's validation cohort via injected factories."""
    patients = factories.list_validation_patients()
    if expected_n is not None and len(patients) != int(expected_n):
        raise ProtocolAEvalSafetyError(
            f"patient count {len(patients)} != expected {expected_n}"
        )
    if center_counts is not None:
        from collections import Counter

        counts = Counter(str(p["center"]).upper() for p in patients)
        if dict(counts) != dict(center_counts):
            raise ProtocolAEvalSafetyError(
                f"center composition {dict(counts)} != {dict(center_counts)}"
            )

    device = factories.get_device()
    gen = factories.load_generator()
    gen.eval()
    arm_u = str(arm).upper()
    m0_gen = None
    m0_202_gen = None
    peer_gen = None
    if factories.load_m0_generator is not None and arm_u != "M0":
        m0_gen = factories.load_m0_generator()
        m0_gen.eval()
        if factories.load_m0_202_generator is not None:
            m0_202_gen = factories.load_m0_202_generator()
            m0_202_gen.eval()
        if factories.load_peer_generator is not None and factories.peer_arm_label:
            peer_gen = factories.load_peer_generator()
            peer_gen.eval()
    rows: list[dict[str, Any]] = []
    for meta in patients:
        pid = str(meta["patient_id"])
        center = str(meta["center"]).upper()
        arrays = factories.load_patient_arrays(pid)
        mr = np.asarray(arrays["mr"])
        ct = np.asarray(arrays["ct"])
        mask = np.asarray(arrays["mask"])
        geom = arrays["geometry"]
        if arrays.get("mr_is_normalized"):
            # real path: cached volume-level robust-percentile normalised MRI
            mri_n, params = mr, dict(arrays.get("mri_norm_params") or {})
        else:
            mri_n, params = normalize_mri(mr, mask, method="robust_percentile")
        pred = _predict_hu(gen, mri_n, mask, device, geom, params)
        row = compute_patient_protocol_a_row(
            pred_hu=pred,
            gt_hu=ct,
            mask=mask,
            geometry=geom,
            patient_id=pid,
            center=center,
            arm=arm,
            seed=seed,
            epoch=PRIMARY_EPOCH,
            ref_geometry=geom,
        )
        # Hash the prediction instead of retaining full volumes across patients.
        row["prediction_sha256"] = hashlib.sha256(np.ascontiguousarray(pred).tobytes()).hexdigest()
        if m0_gen is not None:
            m0_pred = _predict_hu(m0_gen, mri_n, mask, device, geom, params)
            # PRIMARY: pairwise arm ∩ M0_101 detected-bone support (A∩M0_101 / B∩M0_101
            # separately). Also records M0_101's MAE on the same set.
            row.update(common_support_conditional_mae(pred, m0_pred, ct, mask))
            if m0_202_gen is not None:
                m202_pred = _predict_hu(m0_202_gen, mri_n, mask, device, geom, params)
                row["common_cond_mae_m0_202"] = mae_on_pairwise_set(
                    m202_pred, pred, m0_pred, ct, mask
                )
                del m202_pred
            if peer_gen is not None:
                peer_pred = _predict_hu(peer_gen, mri_n, mask, device, geom, params)
                pa, pb = (pred, peer_pred) if arm_u == "A" else (peer_pred, pred)
                # SUPPLEMENTARY only: all-three M0_101 ∩ A ∩ B.
                row.update(three_way_common_support_conditional_mae(m0_pred, pa, pb, ct, mask))
                del peer_pred, pa, pb
            del m0_pred
        del pred, mri_n, mr, ct, mask, arrays
        rows.append(row)
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    df = pd.DataFrame(rows)
    summary = centre_stratified_summaries(df)
    paired = None
    g4 = None
    g5_in = None
    g5_dec = None
    if m0_101_patient_df is not None:
        paired = bootstrap_arm_minus_m0(
            df,
            m0_101_patient_df,
            metrics=["bone_mae_hu", "mae_hu", "soft_mae_hu", "air_mae_hu"],
            n_boot=BOOTSTRAP_N,
            seed=BOOTSTRAP_SEED,
            expected_n=expected_n,
            center_counts=center_counts or EXPECTED_CENTER_COUNTS,
        )
        g4 = run_g4_for_arm(arm_df=df, m0_101_df=m0_101_patient_df, m0_202_df=m0_202_patient_df)
        if run_g5:
            if m0_202_patient_df is None:
                raise ProtocolAEvalSafetyError("G5 requires M0-202 patient table")
            # Ensure common support fields exist for intensity signal (may be NaN)
            if "common_cond_mae" not in df.columns:
                df["common_cond_mae"] = float("nan")
                df["common_support_fraction"] = None
            g5_in = build_g5_input(
                arm_name=arm,
                arm_df=df,
                m0_101_df=m0_101_patient_df,
                m0_202_df=m0_202_patient_df,
            )
            g5_dec = run_g5_decision(g5_in)

    # Frozen Decision 1: reference-CT + outline-only support (arm-independent).
    support = evaluate_cohort_support(support_rows_from_df(df))
    pairwise_cols = [
        c
        for c in (
            "patient_id",
            "center",
            "arm",
            "seed",
            "common_cond_mae",
            "common_cond_mae_m0",
            "common_cond_mae_m0_202",
            "common_support_fraction",
            "common_n_voxels",
            "support_label",
            "comparability",
        )
        if c in df.columns
    ]
    pairwise_df = df.loc[:, pairwise_cols].copy() if "common_cond_mae_m0" in df.columns else None
    three_cols = [c for c in df.columns if c.startswith("all3_")]
    three_df = (
        df.loc[:, ["patient_id", "center", "arm", "seed", *three_cols]].copy()
        if three_cols
        else None
    )

    report = _build_report(arm=arm, seed=seed, summary=summary, g4=g4, g5=g5_dec, support=support)
    provenance = {
        "schema": ARTEFACT_SCHEMA_VERSION,
        "metric_protocol_version": METRIC_PROTOCOL_VERSION,
        "arm": arm_u,
        "seed": int(seed),
        "epoch": PRIMARY_EPOCH,
        "split": "validation",
        "expected_n": expected_n,
        "expected_centers": dict(center_counts or EXPECTED_CENTER_COUNTS),
        "bootstrap": {"n": BOOTSTRAP_N, "seed": BOOTSTRAP_SEED, "stratified": True},
        "high_hu_support_rule_status": HIGH_HU_SUPPORT_RULE_STATUS,
        "high_hu_support_status": support["status"],
        "high_hu_supported_bins": support["supported_bins"],
        "primary_common_support": "pairwise_candidate_cap_M0_101",
        "supplementary_common_support": "all_three_M0_101_cap_A_cap_B",
        "not_clinical_evidence": True,
        "no_test_evaluation": True,
        **(dict(provenance_extra) if provenance_extra else {}),
    }
    hashes = write_artefact_bundle(
        output_dir,
        patient_df=df,
        cohort_summary=summary,
        paired_effects=paired,
        g4_result=g4,
        g5_input=g5_in,
        g5_decision=g5_dec,
        provenance=provenance,
        report_md=report,
        high_hu_support=support,
        pairwise_common_support_df=pairwise_df,
        three_way_common_support_df=three_df,
    )
    return PipelineResult(
        patient_df=df,
        cohort_summary=summary,
        paired_effects=paired,
        g4=g4,
        g5_input=g5_in,
        g5_decision=g5_dec,
        artefact_hashes=hashes,
        high_hu_support=support,
        pairwise_common_support_df=pairwise_df,
        three_way_common_support_df=three_df,
    )


def score_prediction_arrays(
    *,
    pred_hu: np.ndarray,
    gt_hu: np.ndarray,
    mask: np.ndarray,
    geometry: Mapping[str, Any],
    patient_id: str,
    center: str,
    arm: str,
    seed: int,
) -> dict[str, Any]:
    """Score a ready prediction without inference (synthetic identity tests)."""
    return compute_patient_protocol_a_row(
        pred_hu=pred_hu,
        gt_hu=gt_hu,
        mask=mask,
        geometry=geometry,
        patient_id=patient_id,
        center=center,
        arm=arm,
        seed=seed,
    )


def _build_report(
    *,
    arm: str,
    seed: int,
    summary: Mapping[str, Any],
    g4: Any,
    g5: Any,
    support: Mapping[str, Any] | None = None,
) -> str:
    lines = [
        f"# Option B Protocol A validation report ({arm}_{seed})",
        "",
        "Implementation artefact only. No clinical/dosimetric claim.",
        f"Epoch primary: {PRIMARY_EPOCH}. Aggregation: patient-equal.",
        f"High-HU support rule: {HIGH_HU_SUPPORT_RULE_STATUS}",
    ]
    if support is not None:
        lines.append(
            f"High-HU support status: {support['status']} supported_bins={support['supported_bins']}"
        )
    lines += [
        "",
        f"n_patients (combined): {summary.get('combined', {}).get('n_patients')}",
        "",
    ]
    if g4 is not None:
        lines.append(f"G4 overall_status={g4.get('overall_status')} (documentation only; not a C gate).")
    if g5 is not None:
        lines.append(
            f"G5 a_full_pass={g5.get('a_full_pass')} b_full_pass={g5.get('b_full_pass')} "
            f"signal_b_status={g5.get('intensity_signal_b_status')} "
            f"c_gate={g5.get('c_gate')} promotion={g5.get('promotion')}"
        )
        lines.append("Evaluation artefacts do not authorise C training.")
    return "\n".join(lines) + "\n"
