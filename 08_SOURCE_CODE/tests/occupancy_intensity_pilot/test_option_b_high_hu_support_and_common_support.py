"""Stage-2 tests: frozen high-HU support rule, pairwise/all-three common support,
real-data cohort listing, and entrypoint fail-closed behaviour (CPU, synthetic only)."""

from __future__ import annotations

import importlib.util
import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

os.environ["CUDA_VISIBLE_DEVICES"] = ""

from synthrad_sct.evaluation.option_b_protocol_a.artefacts import create_unique_output_dir
from synthrad_sct.evaluation.option_b_protocol_a.constants import (
    EVAL_AUTH_ENV,
    HIGH_HU_G5_BINS,
    HIGH_HU_SUPPORT_RULE_STATUS,
    MIN_SUPPORT_PATIENTS,
    MIN_SUPPORT_PER_CENTER,
    NOT_EVALUABLE_HIGH_HU_REASON,
    PRIMARY_VOXEL_MIN,
    SENSITIVITY_VOXEL_MINS,
)
from synthrad_sct.evaluation.option_b_protocol_a.g45_adapters import (
    build_g5_input,
    run_g5_decision,
)
from synthrad_sct.evaluation.option_b_protocol_a.high_hu_support import (
    apply_support_to_bias_df,
    apply_support_to_bias_values,
    evaluate_cohort_support,
    patient_bin_voxel_counts,
    patient_supports_bin,
)
from synthrad_sct.evaluation.option_b_protocol_a.occupancy_ext import (
    common_support_conditional_mae,
    mae_on_pairwise_set,
    three_way_common_support_conditional_mae,
)
from synthrad_sct.evaluation.option_b_protocol_a.pipeline import (
    EvalFactories,
    PipelineResult,
    run_synthetic_or_authorised_eval,
)
from synthrad_sct.evaluation.option_b_protocol_a.real_data import (
    list_validation_patients_from_files,
    load_option_b_generator,
)
from synthrad_sct.evaluation.option_b_protocol_a.safety import ProtocolAEvalSafetyError
from synthrad_sct.evaluation.pilot_decision_harness import intensity_signal_b
from synthrad_sct.inference.tiled_inference import IdentityGenerator

_REPO = Path(__file__).resolve().parents[2]
_ENTRY = _REPO / "scripts" / "eval_option_b_protocol_a_validation.py"
_spec = importlib.util.spec_from_file_location("eval_ob_pa_stage2", _ENTRY)
entry = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(entry)

K1, K2 = "bias_1000_1500", "bias_1500_3071"
C1, C2 = f"{K1}_n_voxels", f"{K2}_n_voxels"


def _rows(counts1, counts2, n_a=14, n_c=10):
    """Cohort rows; counts*: list (one per patient, A first then C) or scalar."""
    n = n_a + n_c
    c1 = counts1 if isinstance(counts1, (list, tuple)) else [counts1] * n
    c2 = counts2 if isinstance(counts2, (list, tuple)) else [counts2] * n
    rows = []
    for i in range(n):
        rows.append(
            {
                "patient_id": f"P{i:02d}",
                "center": "A" if i < n_a else "C",
                C1: c1[i],
                C2: c2[i],
            }
        )
    return rows


# ------------------------------------------------------------------ constants / bins


def test_frozen_constants_and_status():
    assert HIGH_HU_G5_BINS == ((1000, 1500), (1500, 3071))
    assert PRIMARY_VOXEL_MIN == 500
    assert SENSITIVITY_VOXEL_MINS == (250, 1000)
    assert MIN_SUPPORT_PATIENTS == 8 and MIN_SUPPORT_PER_CENTER == 3
    assert NOT_EVALUABLE_HIGH_HU_REASON == "NOT_EVALUABLE_INSUFFICIENT_HIGH_HU_PATIENT_SUPPORT"
    assert "UNDEFINED" not in HIGH_HU_SUPPORT_RULE_STATUS
    assert "500" in HIGH_HU_SUPPORT_RULE_STATUS and "8" in HIGH_HU_SUPPORT_RULE_STATUS


def test_patient_bin_voxel_counts_boundaries_and_mask():
    gt = np.zeros((1, 1, 12), np.float32)
    gt[0, 0, :] = [999.9, 1000.0, 1499.9, 1500.0, 3071.0, 3071.5, 500.0, 2000.0, 1200.0, 0, 0, 1300.0]
    mask = np.ones_like(gt)
    mask[0, 0, 11] = 0  # outside outline: ignored
    c = patient_bin_voxel_counts(gt, mask)
    # bin1 [1000,1500): 1000.0, 1499.9, 1200.0   (1300 masked out)
    assert c[C1] == 3
    # bin2 [1500,3071]: 1500.0, 3071.0, 2000.0   (3071.5 excluded)
    assert c[C2] == 3


def test_patient_supports_bin_threshold_and_nonfinite():
    assert patient_supports_bin(500, 500) is True
    assert patient_supports_bin(499, 500) is False
    assert patient_supports_bin(250, 250) and not patient_supports_bin(249, 250)
    assert patient_supports_bin(1000, 1000) and not patient_supports_bin(999, 1000)
    assert patient_supports_bin(float("nan"), 500) is False
    assert patient_supports_bin(None, 500) is False


# ------------------------------------------------------------------ cohort rule


def test_cohort_supported_8_with_3_per_centre():
    # exactly 5A + 3C support bin1 (>=500), nobody supports bin2
    c1 = [600] * 5 + [0] * 9 + [600] * 3 + [0] * 7
    res = evaluate_cohort_support(_rows(c1, 0))
    p1 = res["primary"][K1]
    assert p1["cohort_supported"] is True
    assert p1["n_supporting_patients"] == 8 and p1["n_centre_A"] == 5 and p1["n_centre_C"] == 3
    assert len(p1["supporting_patient_ids"]) == 8
    assert set(p1["supporting_patient_centers"].values()) == {"A", "C"}
    assert res["primary"][K2]["cohort_supported"] is False
    assert res["supported_bins"] == [K1]
    assert res["any_primary_bin_supported"] is True
    assert res["status"] == "EVALUABLE"


def test_cohort_unsupported_when_too_few_or_one_centre_short():
    # 7 total -> fail
    c1 = [600] * 4 + [0] * 10 + [600] * 3 + [0] * 7
    assert evaluate_cohort_support(_rows(c1, 0))["primary"][K1]["cohort_supported"] is False
    # 8 total but only 2 Centre C -> fail
    c1 = [600] * 6 + [0] * 8 + [600] * 2 + [0] * 8
    r = evaluate_cohort_support(_rows(c1, 0))["primary"][K1]
    assert r["n_supporting_patients"] == 8 and r["cohort_supported"] is False
    # 8 total but only 2 Centre A -> fail
    c1 = [600] * 2 + [0] * 12 + [600] * 6 + [0] * 4
    assert evaluate_cohort_support(_rows(c1, 0))["primary"][K1]["cohort_supported"] is False


def test_primary_500_boundary_inclusive_and_499_fails():
    c1 = [500] * 6 + [0] * 8 + [500] * 4 + [0] * 6
    assert evaluate_cohort_support(_rows(c1, 0))["primary"][K1]["cohort_supported"] is True
    c1 = [499] * 6 + [0] * 8 + [499] * 4 + [0] * 6
    assert evaluate_cohort_support(_rows(c1, 0))["primary"][K1]["cohort_supported"] is False


def test_sensitivity_250_and_1000_descriptive_only():
    # 300 voxels in 10 patients: unsupported at 500 (primary), supported at 250
    c1 = [300] * 6 + [0] * 8 + [300] * 4 + [0] * 6
    res = evaluate_cohort_support(_rows(c1, 0))
    assert res["primary"][K1]["cohort_supported"] is False  # primary unchanged
    assert res["supported_bins"] == []
    assert res["status"] == NOT_EVALUABLE_HIGH_HU_REASON
    sens = res["sensitivity_descriptive_only"]
    assert set(sens) == {"250", "1000"}
    assert sens["250"][K1]["cohort_supported"] is True
    assert sens["1000"][K1]["cohort_supported"] is False
    # 1500 voxels supported at every level
    res2 = evaluate_cohort_support(_rows([1500] * 24, 0))
    assert res2["sensitivity_descriptive_only"]["1000"][K1]["cohort_supported"] is True
    assert res2["primary"][K1]["cohort_supported"] is True


def test_support_is_reference_only_and_arm_independent():
    rows = _rows([700] * 24, 0)
    a = evaluate_cohort_support(rows)
    b = evaluate_cohort_support([dict(r, arm="B", pred_noise=123) for r in rows])
    assert a["primary"] == b["primary"]
    assert a["reference_only"] is True


@pytest.mark.parametrize(
    "mutate",
    [
        lambda rows: rows.append(dict(rows[0])),  # duplicate id
        lambda rows: rows[0].update(center="D"),  # centre D
        lambda rows: rows[0].pop(C1),  # missing count
        lambda rows: rows.clear(),  # empty
    ],
)
def test_support_rejects_bad_rows(mutate):
    rows = _rows(600, 600)
    mutate(rows)
    with pytest.raises(ProtocolAEvalSafetyError):
        evaluate_cohort_support(rows)


# ------------------------------------------------------------------ apply support


def test_apply_support_nan_never_zero():
    sup = evaluate_cohort_support(_rows([800] * 24, 100))  # bin1 ok, bin2 unsupported
    vals = {
        "patient_id": "P00",
        K1: -12.0,
        K2: -30.0,
        "bias_500_1000": -5.0,
        C1: 800,
        C2: 100,
    }
    out, reasons = apply_support_to_bias_values(vals, sup)
    assert out[K1] == -12.0
    assert math.isnan(out[K2]) and out[K2] != 0.0
    assert reasons[K2] == "bin_not_cohort_supported"
    assert out["bias_500_1000"] == -5.0  # descriptive only; untouched


def test_apply_support_patient_below_threshold_masked():
    c1 = [600] * 10 + [100] * 4 + [600] * 10  # P10..P13 below
    sup = evaluate_cohort_support(_rows(c1, 0))
    assert sup["primary"][K1]["cohort_supported"] is True
    df = pd.DataFrame(
        [
            {**r, K1: -10.0, K2: -10.0, "bias_500_1000": -1.0}
            for r in _rows(c1, 0)
        ]
    )
    masked, log = apply_support_to_bias_df(df, sup)
    low = masked.loc[masked.patient_id.isin([f"P{i}" for i in range(10, 14)]), K1]
    assert low.isna().all()
    assert masked.loc[masked.patient_id == "P00", K1].iloc[0] == -10.0
    assert masked[K2].isna().all()  # bin2 unsupported cohort-wide
    assert masked["bias_500_1000"].eq(-1.0).all()
    assert any(e["reason"] == "bin_not_cohort_supported" for e in log)
    # original untouched
    assert df[K1].eq(-10.0).all()


# ------------------------------------------------------------------ G5 wiring


def _g5_df(*, c1, c2, arm_bias=-5.0, base_bias=-50.0, pair=True, role="arm", n_a=14, n_c=10):
    rows = []
    n = n_a + n_c
    for i in range(n):
        r = {
            "patient_id": f"P{i:02d}",
            "center": "A" if i < n_a else "C",
            "bone_mae": 100.0,
            "soft_mae": 40.0,
            "air_mae": 20.0,
            "fp_bone_frac": 0.01,
            "auprc": 0.4,
            "recall_200": 0.4,
            "common_cond_mae": 30.0 if role == "arm" else 60.0,
            "common_support_fraction": 0.5,
            "bias_500_1000": -1.0,
            K1: arm_bias if role == "arm" else (base_bias if role == "m0_101" else base_bias + 2.0),
            K2: arm_bias if role == "arm" else (base_bias if role == "m0_101" else base_bias + 2.0),
            C1: c1,
            C2: c2,
        }
        if role == "arm" and pair:
            r["common_cond_mae_m0"] = 60.0
            r["common_cond_mae_m0_202"] = 61.0
        rows.append(r)
    return pd.DataFrame(rows)


def _g5_run(c1, c2, **kw):
    arm = _g5_df(c1=c1, c2=c2, role="arm", **kw)
    m101 = _g5_df(c1=c1, c2=c2, role="m0_101")
    m202 = _g5_df(c1=c1, c2=c2, role="m0_202")
    g5_in = build_g5_input(arm_name="A", arm_df=arm, m0_101_df=m101, m0_202_df=m202)
    return g5_in, run_g5_decision(g5_in)


def test_g5_not_evaluable_when_no_bin_supported_fails_closed():
    g5_in, dec = _g5_run(100, 100)  # <500 everywhere
    assert g5_in["intensity_signal_b_status"] == NOT_EVALUABLE_HIGH_HU_REASON
    for who in ("arm", "m0_101", "m0_202"):
        assert K1 not in g5_in["cohort_metrics"][who]
        assert K2 not in g5_in["cohort_metrics"][who]
        assert "bias_500_1000" not in g5_in["cohort_metrics"][who]
    sig = dec["intensity_signal_b"]
    assert sig["status"] == NOT_EVALUABLE_HIGH_HU_REASON
    assert sig["evaluable"] is False
    assert sig["both_required_pass"] is False
    assert sig["bias"] == []
    assert dec["b_full_pass"] is False
    assert dec["intensity_signal_b_status"] == NOT_EVALUABLE_HIGH_HU_REASON
    assert dec["evaluation_artefact_does_not_authorise_c"] is True


def test_g5_not_evaluable_even_when_500_1000_bin_is_great():
    # descriptive bias_500_1000 must never rescue signal B
    g5_in, dec = _g5_run(0, 0, arm_bias=-0.1)
    assert dec["b_full_pass"] is False
    assert g5_in["descriptive"]["bias_500_1000_descriptive_only"]["arm"] == pytest.approx(-1.0)


def test_g5_only_supported_bin_triggers_and_b_can_pass():
    g5_in, dec = _g5_run(800, 100)  # bin1 supported, bin2 not
    assert g5_in["high_hu_support"]["supported_bins"] == [K1]
    assert K1 in g5_in["cohort_metrics"]["arm"]
    assert K2 not in g5_in["cohort_metrics"]["arm"]
    sig = dec["intensity_signal_b"]
    assert sig["status"] == "EVALUABLE"
    assert [t["bin"] for t in sig["bias"]] == [K1]
    assert sig["bias"][0]["trigger"] is True
    assert sig["common_cond"]["trigger"] is True  # 60 - 30 > |60-61|
    assert sig["both_required_pass"] is True
    assert dec["b_full_pass"] is True


def test_g5_pairwise_reference_used_for_m0_conditional_mae():
    g5_in, _ = _g5_run(800, 800)
    cm = g5_in["cohort_metrics"]
    assert cm["arm"]["common_cond_mae"] == pytest.approx(30.0)
    assert cm["m0_101"]["common_cond_mae"] == pytest.approx(60.0)  # M0_101 on arm∩M0 set
    assert cm["m0_202"]["common_cond_mae"] == pytest.approx(61.0)


def test_g5_without_pairwise_m0_202_column_fails_closed_on_conditional():
    arm = _g5_df(c1=800, c2=800, role="arm", pair=False)
    m101 = _g5_df(c1=800, c2=800, role="m0_101")
    m202 = _g5_df(c1=800, c2=800, role="m0_202")
    m202["common_cond_mae"] = float("nan")
    g5_in = build_g5_input(arm_name="A", arm_df=arm, m0_101_df=m101, m0_202_df=m202)
    dec = run_g5_decision(g5_in)
    assert dec["intensity_signal_b"]["common_cond"]["trigger"] is False
    assert dec["intensity_signal_b"]["both_required_pass"] is False


def test_g5_reference_counts_must_match_across_arms():
    arm = _g5_df(c1=800, c2=800, role="arm")
    m101 = _g5_df(c1=800, c2=800, role="m0_101")
    m202 = _g5_df(c1=800, c2=800, role="m0_202")
    m101.loc[0, C1] = 1  # reference counts must be arm-independent
    with pytest.raises(ProtocolAEvalSafetyError):
        build_g5_input(arm_name="A", arm_df=arm, m0_101_df=m101, m0_202_df=m202)
    arm2 = arm.drop(columns=[C1])
    with pytest.raises(ProtocolAEvalSafetyError):
        build_g5_input(arm_name="A", arm_df=arm2, m0_101_df=_g5_df(c1=800, c2=800, role="m0_101"), m0_202_df=m202)


def test_harness_legacy_path_without_support_unchanged():
    arm = {"common_cond_mae": 30.0, "common_support_fraction": 0.5, "bias_500_1000": -1.0}
    m101 = {"common_cond_mae": 60.0, "bias_500_1000": -50.0}
    m202 = {"common_cond_mae": 61.0, "bias_500_1000": -48.0}
    legacy = intensity_signal_b(arm=arm, m0_101=m101, m0_202=m202)
    assert legacy["both_required_pass"] is True  # legacy: 500_1000 may fire
    gated = intensity_signal_b(
        arm=arm, m0_101=m101, m0_202=m202, high_hu_support={"supported_bins": []}
    )
    assert gated["both_required_pass"] is False
    assert gated["status"] == NOT_EVALUABLE_HIGH_HU_REASON


# ------------------------------------------------------------------ common support


def _pairwise_toy():
    gt = np.zeros((1, 1, 200), np.float32)
    gt[..., :100] = 400.0
    mask = np.ones_like(gt)
    m0 = np.zeros_like(gt)
    m0[..., :80] = 380.0
    a = np.zeros_like(gt)
    a[..., 20:100] = 390.0
    b = np.zeros_like(gt)
    b[..., 10:60] = 370.0
    b[..., 95:100] = 370.0
    return gt, mask, m0, a, b


def test_pairwise_primary_is_not_all_three():
    gt, mask, m0, a, b = _pairwise_toy()
    pa = common_support_conditional_mae(a, m0, gt, mask)
    pb = common_support_conditional_mae(b, m0, gt, mask)
    assert pa["common_n_voxels"] == 60  # idx 20..79
    assert pb["common_n_voxels"] == 50  # idx 10..59 (95..99 not detected by M0)
    assert pa["common_cond_mae"] == pytest.approx(10.0)
    assert pa["common_cond_mae_m0"] == pytest.approx(20.0)  # M0 on the SAME pairwise set
    assert pb["common_cond_mae"] == pytest.approx(30.0)
    assert pb["common_cond_mae_m0"] == pytest.approx(20.0)
    assert pa["common_support_fraction"] == pytest.approx(0.6)
    assert pa["comparability"] == "conditional_arm_m0_common_detection"

    t = three_way_common_support_conditional_mae(m0, a, b, gt, mask)
    assert t["all3_common_n_voxels"] == 40  # idx 20..59
    assert t["all3_common_n_voxels"] < pa["common_n_voxels"]
    assert t["all3_common_n_voxels"] < pb["common_n_voxels"]
    assert t["all3_mae_m0"] == pytest.approx(20.0)
    assert t["all3_mae_a"] == pytest.approx(10.0)
    assert t["all3_mae_b"] == pytest.approx(30.0)
    assert t["all3_comparability"] == "supplementary_all_three_common_detection"
    # pairwise results are unaffected by the third model
    assert common_support_conditional_mae(a, m0, gt, mask)["common_n_voxels"] == 60


def test_m0_202_scored_on_pairwise_set_but_does_not_shrink_it():
    gt, mask, m0, a, _b = _pairwise_toy()
    m202 = np.zeros_like(gt)  # detects NOTHING; would zero the set if it were in the denominator
    mae = mae_on_pairwise_set(m202, a, m0, gt, mask)
    assert mae == pytest.approx(400.0)  # |0-400| on the 60 pairwise voxels
    assert common_support_conditional_mae(a, m0, gt, mask)["common_n_voxels"] == 60


def test_three_way_empty_intersection_is_nan_not_zero():
    gt, mask, m0, a, _ = _pairwise_toy()
    b = np.zeros_like(gt)
    t = three_way_common_support_conditional_mae(m0, a, b, gt, mask)
    assert t["all3_common_n_voxels"] == 0
    assert math.isnan(t["all3_mae_a"])


def _toy_pipeline_store(n=2):
    patients = [{"patient_id": f"S{i}", "center": "A" if i == 0 else "C"} for i in range(n)]
    store = {}
    rng = np.random.default_rng(3)
    for i, p in enumerate(patients):
        shape = (2, 48, 48)
        mask = np.zeros(shape, np.float32)
        mask[:, 4:-4, 4:-4] = 1.0
        ct = np.where(mask > 0, 300.0, -1024.0).astype(np.float32)
        ct[:, 10:30, 10:30] = 1200.0
        mr = (rng.normal(100, 20, shape).astype(np.float32)) * mask
        store[p["patient_id"]] = {
            "mr": mr,
            "ct": ct,
            "mask": mask,
            "geometry": {
                "size": (48, 48, 2),
                "spacing": (1.0, 1.0, 3.0),
                "origin": (0.0, 0.0, 0.0),
                "direction": (1.0, 0, 0, 0, 1.0, 0, 0, 0, 1.0),
            },
        }
    return patients, store


def test_pipeline_writes_primary_pairwise_and_supplementary_three_way(tmp_path):
    patients, store = _toy_pipeline_store()
    fac = EvalFactories(
        list_validation_patients=lambda: patients,
        load_patient_arrays=lambda pid: store[pid],
        load_generator=lambda: IdentityGenerator(),
        get_device=lambda: torch.device("cpu"),
        load_m0_generator=lambda: IdentityGenerator(),
        load_m0_202_generator=lambda: IdentityGenerator(),
        load_peer_generator=lambda: IdentityGenerator(),
        peer_arm_label="B",
    )
    out = create_unique_output_dir(tmp_path, "pairwise_e2e")
    res = run_synthetic_or_authorised_eval(
        factories=fac,
        arm="A",
        seed=101,
        output_dir=out,
        expected_n=2,
        center_counts={"A": 1, "C": 1},
    )
    assert (out / "common_support_pairwise_primary.csv").is_file()
    assert (out / "common_support_all_three_supplementary.csv").is_file()
    assert (out / "high_hu_support.json").is_file()
    sup = json.loads((out / "high_hu_support.json").read_text())
    assert sup["status"] == NOT_EVALUABLE_HIGH_HU_REASON  # n=2 cannot meet 8/3/3
    assert "prediction_sha256" in res.patient_df.columns
    assert res.patient_df["prediction_sha256"].str.len().eq(64).all()
    assert "common_cond_mae_m0_202" in res.pairwise_common_support_df.columns
    assert any(c.startswith("all3_") for c in res.three_way_common_support_df.columns)

    # without a peer generator: pairwise only, no all-three table
    fac2 = EvalFactories(
        list_validation_patients=lambda: patients,
        load_patient_arrays=lambda pid: store[pid],
        load_generator=lambda: IdentityGenerator(),
        get_device=lambda: torch.device("cpu"),
        load_m0_generator=lambda: IdentityGenerator(),
    )
    out2 = create_unique_output_dir(tmp_path, "pairwise_only")
    run_synthetic_or_authorised_eval(
        factories=fac2, arm="B", seed=101, output_dir=out2, expected_n=2, center_counts={"A": 1, "C": 1}
    )
    assert (out2 / "common_support_pairwise_primary.csv").is_file()
    assert not (out2 / "common_support_all_three_supplementary.csv").exists()


def test_pipeline_m0_arm_has_no_common_support_artefacts(tmp_path):
    patients, store = _toy_pipeline_store()
    fac = EvalFactories(
        list_validation_patients=lambda: patients,
        load_patient_arrays=lambda pid: store[pid],
        load_generator=lambda: IdentityGenerator(),
        get_device=lambda: torch.device("cpu"),
        load_m0_generator=lambda: IdentityGenerator(),
    )
    out = create_unique_output_dir(tmp_path, "m0")
    run_synthetic_or_authorised_eval(
        factories=fac, arm="M0", seed=101, output_dir=out, expected_n=2, center_counts={"A": 1, "C": 1}
    )
    assert not (out / "common_support_pairwise_primary.csv").exists()
    assert (out / "high_hu_support.json").is_file()


# ------------------------------------------------------------------ real cohort listing


def _write_cohort(tmp_path, *, n_a=14, n_c=10, centre_d=0, dup=False, drop_manifest=None, overlap=False):
    val = [f"V{i:02d}" for i in range(n_a + n_c)]
    train = [f"T{i:02d}" for i in range(6)]
    test = [f"X{i:02d}" for i in range(4)]
    split = {"train": train, "val": val, "test": test, "meta": {}}
    if overlap:
        split["train"].append(val[0])
    if dup:
        split["val"] = val + [val[0]]
    sp = tmp_path / "split.json"
    sp.write_text(json.dumps(split))
    rows = []
    for i, pid in enumerate(val):
        c = "A" if i < n_a else "C"
        if centre_d and i >= len(val) - centre_d:
            c = "D"
        rows.append(
            {"patient_id": pid, "center": c, "validation_status": "valid", "ct_path": f"{pid}/ct.mha"}
        )
    for pid in train + test:
        rows.append({"patient_id": pid, "center": "A", "validation_status": "valid", "ct_path": "x"})
    if drop_manifest:
        rows = [r for r in rows if r["patient_id"] != drop_manifest]
    mp = tmp_path / "manifest.csv"
    pd.DataFrame(rows).to_csv(mp, index=False)
    idx = [
        {"patient_id": pid, "center": rows[i]["center"] if i < len(val) else "A", "split": "val"}
        for i, pid in enumerate(val)
    ]
    ip = tmp_path / "index.json"
    ip.write_text(json.dumps(idx))
    return sp, mp, ip, val, test


def test_list_validation_patients_exact_24_a14_c10_no_test(tmp_path):
    sp, mp, ip, val, test = _write_cohort(tmp_path)
    patients, cases = list_validation_patients_from_files(sp, mp, index_path=ip)
    assert [p["patient_id"] for p in patients] == val
    assert len(patients) == 24
    assert sum(p["center"] == "A" for p in patients) == 14
    assert sum(p["center"] == "C" for p in patients) == 10
    assert set(cases) == set(val)
    assert not (set(cases) & set(test))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"centre_d": 1},
        {"n_a": 13, "n_c": 9},  # sealed-test-like composition / wrong n
        {"n_a": 14, "n_c": 9},
        {"dup": True},
        {"drop_manifest": "V03"},
        {"overlap": True},
    ],
)
def test_list_validation_patients_fail_closed(tmp_path, kwargs):
    sp, mp, ip, *_ = _write_cohort(tmp_path, **kwargs)
    with pytest.raises(ProtocolAEvalSafetyError):
        list_validation_patients_from_files(sp, mp, index_path=ip)


def test_list_validation_patients_rejects_non_val_split_name(tmp_path):
    sp, mp, ip, *_ = _write_cohort(tmp_path)
    with pytest.raises(ProtocolAEvalSafetyError):
        list_validation_patients_from_files(sp, mp, index_path=ip, split_name="test")


def test_list_validation_patients_rejects_index_split_mismatch(tmp_path):
    sp, mp, ip, val, _ = _write_cohort(tmp_path)
    idx = json.loads(ip.read_text())
    idx[0]["split"] = "train"
    ip.write_text(json.dumps(idx))
    with pytest.raises(ProtocolAEvalSafetyError):
        list_validation_patients_from_files(sp, mp, index_path=ip)


def test_load_generator_rejects_non_primary_or_missing(tmp_path):
    with pytest.raises(ProtocolAEvalSafetyError):
        load_option_b_generator(tmp_path / "epoch_12_primary.pt", device=torch.device("cpu"))
    p = tmp_path / "epoch_08_intermediate.pt"
    p.write_bytes(b"x")
    with pytest.raises(ProtocolAEvalSafetyError):
        load_option_b_generator(p, device=torch.device("cpu"))


# ------------------------------------------------------------------ entrypoint


def _args(tmp_path, *, split="val", arm="A", seed="101", extra=()):
    return [
        "--split", split, "--arm", arm, "--seed", seed,
        "--run-dir", str(tmp_path / "run"),
        "--output-dir", str(tmp_path / "out"),
        *extra,
    ]


def _explode(monkeypatch, tag):
    called = {"n": 0}

    def boom(*a, **k):
        called["n"] += 1
        raise AssertionError(f"{tag} must not run")

    monkeypatch.setattr(entry, "build_real_eval_factories", boom)
    monkeypatch.setattr(entry, "run_synthetic_or_authorised_eval", boom)
    return called


def _write_run(tmp_path, arm="A", seed=101):
    run = tmp_path / "run"
    (run / "checkpoints").mkdir(parents=True, exist_ok=True)
    (run / "run_manifest.json").write_text(
        json.dumps({"arm": arm, "seed": seed, "run_identity": f"{arm}_{seed}", "primary_epoch": 12})
    )
    (run / "checkpoints" / "epoch_12_primary.pt").write_bytes(b"x")
    return run


def test_entrypoint_no_auth_never_builds_factories(tmp_path, monkeypatch):
    monkeypatch.delenv(EVAL_AUTH_ENV, raising=False)
    monkeypatch.setenv("OPTION_B_TRAINING_AUTHORISED", "1")  # unrelated; insufficient
    called = _explode(monkeypatch, "factories")
    _write_run(tmp_path)
    assert entry.main(_args(tmp_path)) == 4
    assert called["n"] == 0


@pytest.mark.parametrize("split", ["test", "internal_test", "unknown", "holdout", "train"])
def test_entrypoint_wrong_split_never_builds_factories_even_with_auth(tmp_path, monkeypatch, split):
    monkeypatch.setenv(EVAL_AUTH_ENV, "1")
    called = _explode(monkeypatch, "factories")
    _write_run(tmp_path)
    assert entry.main(_args(tmp_path, split=split)) == 3
    assert called["n"] == 0


def test_entrypoint_wrong_cohort_and_epoch_never_builds_factories(tmp_path, monkeypatch):
    monkeypatch.setenv(EVAL_AUTH_ENV, "1")
    called = _explode(monkeypatch, "factories")
    _write_run(tmp_path)
    assert entry.main(_args(tmp_path, extra=("--declared-n", "22", "--declared-centers", "A:13,C:9"))) == 3
    assert entry.main(_args(tmp_path, extra=("--declared-centers", "A:14,D:10"))) == 3
    assert entry.main(_args(tmp_path, extra=("--checkpoint-name", "best_mae.pt"))) == 3
    assert entry.main(_args(tmp_path, extra=("--checkpoint-name", "epoch_08_intermediate.pt"))) == 3
    assert called["n"] == 0


def test_entrypoint_dry_validate_never_builds_factories(tmp_path, monkeypatch):
    monkeypatch.setenv(EVAL_AUTH_ENV, "1")
    called = _explode(monkeypatch, "factories")
    _write_run(tmp_path)
    assert entry.main(_args(tmp_path, extra=("--dry-validate-only",))) == 0
    assert called["n"] == 0
    assert not (tmp_path / "out").exists()


def test_entrypoint_existing_output_dir_refused_before_factories(tmp_path, monkeypatch):
    monkeypatch.setenv(EVAL_AUTH_ENV, "1")
    called = _explode(monkeypatch, "factories")
    _write_run(tmp_path)
    (tmp_path / "out").mkdir()
    assert entry.main(_args(tmp_path)) == 3
    assert called["n"] == 0


def test_entrypoint_arm_requires_m0_101_run_dir_before_factories(tmp_path, monkeypatch):
    monkeypatch.setenv(EVAL_AUTH_ENV, "1")
    called = _explode(monkeypatch, "factories")
    _write_run(tmp_path)
    assert entry.main(_args(tmp_path)) == 6
    assert called["n"] == 0
    assert not (tmp_path / "out").exists()


def test_entrypoint_real_path_executes_when_authorised(tmp_path, monkeypatch):
    monkeypatch.setenv(EVAL_AUTH_ENV, "1")
    _write_run(tmp_path, arm="M0", seed=101)
    seen = {}

    def fake_build(**kw):
        seen["build"] = kw
        return object(), {"patient_ids": ["V00"], "device": "cpu"}

    def fake_run(**kw):
        seen["run"] = kw
        return PipelineResult(
            patient_df=pd.DataFrame({"patient_id": ["V00"]}),
            cohort_summary={},
            artefact_hashes={"REPORT.md": "x"},
            high_hu_support={"status": NOT_EVALUABLE_HIGH_HU_REASON},
        )

    monkeypatch.setattr(entry, "build_real_eval_factories", fake_build)
    monkeypatch.setattr(entry, "run_synthetic_or_authorised_eval", fake_run)
    for name in ("split.json", "manifest.csv", "index.json"):
        (tmp_path / name).write_text("{}")
    rc = entry.main(
        _args(
            tmp_path,
            arm="M0",
            extra=(
                "--split-path", str(tmp_path / "split.json"),
                "--manifest-path", str(tmp_path / "manifest.csv"),
                "--index-path", str(tmp_path / "index.json"),
                "--cache-root", str(tmp_path / "cache"),
            ),
        )
    )
    assert rc == 0
    assert (tmp_path / "out").is_dir()
    assert seen["run"]["arm"] == "M0" and seen["run"]["seed"] == 101
    assert seen["build"]["arm_checkpoint"].name == "epoch_12_primary.pt"
    assert seen["run"]["run_g5"] is False


def test_entrypoint_text_has_no_coding_boundary_and_no_training_auth():
    text = _ENTRY.read_text(encoding="utf-8")
    assert "AUTHORISED_PATH_NOT_EXECUTED" not in text
    assert "return 5" not in text
    assert "OPTION_B_TRAINING_AUTHORISED" not in text.replace(
        "``OPTION_B_TRAINING_AUTHORISED`` is never read", ""
    )
    assert "test_ids" not in text.lower()
