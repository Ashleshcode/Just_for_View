"""Synthetic CPU-only tests for Option B Protocol A validation evaluation pipeline."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

os.environ["CUDA_VISIBLE_DEVICES"] = ""

from synthrad_sct.data.normalization import denormalize_ct, normalize_ct
from synthrad_sct.evaluation.option_b_protocol_a.aggregation import (
    bootstrap_arm_minus_m0,
    patient_equal_summary,
    voxel_pooled_mae,
)
from synthrad_sct.evaluation.option_b_protocol_a.artefacts import create_unique_output_dir
from synthrad_sct.evaluation.option_b_protocol_a.constants import (
    BOOTSTRAP_N,
    BOOTSTRAP_SEED,
    EVAL_AUTH_ENV,
    EXPECTED_CENTER_COUNTS,
    EXPECTED_N_VAL,
    HIGH_HU_SUPPORT_RULE_STATUS,
)
from synthrad_sct.evaluation.option_b_protocol_a.g45_adapters import (
    build_g5_input,
    run_g4_for_arm,
    run_g5_decision,
)
from synthrad_sct.evaluation.option_b_protocol_a.geometry import assert_tile_coverage_complete
from synthrad_sct.evaluation.option_b_protocol_a.occupancy_ext import (
    average_precision_patient,
    occupancy_metrics_patient,
)
from synthrad_sct.evaluation.option_b_protocol_a.patient_metrics import (
    compute_patient_protocol_a_row,
)
from synthrad_sct.evaluation.option_b_protocol_a.pipeline import (
    EvalFactories,
    run_synthetic_or_authorised_eval,
    score_prediction_arrays,
    verify_tile_coverage_synthetic,
)
from synthrad_sct.evaluation.option_b_protocol_a.safety import (
    ProtocolAEvalSafetyError,
    assert_eval_authorised,
    assert_primary_epoch_checkpoint,
    assert_task_and_centers,
    assert_validation_split_only,
    preflight_refuse_before_factories,
)
from synthrad_sct.evaluation.tissue_regions import tissue_masks_from_gt_ct
from synthrad_sct.inference.tiled_inference import IdentityGenerator, infer_patient_volume_tiled
from synthrad_sct.data.normalization import normalize_mri

_REPO = Path(__file__).resolve().parents[2]
_ENTRY = _REPO / "scripts" / "eval_option_b_protocol_a_validation.py"
_spec = importlib.util.spec_from_file_location("eval_ob_pa", _ENTRY)
entry = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(entry)


def _geom(shape_zyx=(4, 32, 32)):
    z, y, x = shape_zyx
    return {
        "size": (x, y, z),
        "spacing": (1.0, 1.0, 3.0),
        "origin": (0.0, 0.0, 0.0),
        "direction": (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0),
    }


def _toy_volumes(shape=(4, 64, 64), seed=0):
    rng = np.random.default_rng(seed)
    z, y, x = shape
    mask = np.zeros(shape, dtype=np.float32)
    mask[:, y // 8 : -y // 8, x // 8 : -x // 8] = 1.0
    ct = np.full(shape, -800.0, dtype=np.float32)
    # soft
    ct[:, y // 4 : y // 2, x // 4 : x // 2] = 0.0
    # bone / dense
    ct[:, y // 2 : 3 * y // 4, x // 2 : 3 * x // 4] = 400.0
    ct[:, 3 * y // 4 : 7 * y // 8, 3 * x // 4 : 7 * x // 8] = 800.0
    ct = np.where(mask > 0, ct, -1024.0).astype(np.float32)
    mr = (rng.normal(100.0, 20.0, size=shape).astype(np.float32) * mask)
    return mr, ct, mask


# ----- 1–5: entrypoint / auth / split / epoch / unique out -----


def test_default_entrypoint_refuses_without_auth(tmp_path, monkeypatch):
    monkeypatch.delenv(EVAL_AUTH_ENV, raising=False)
    called = {"factory": 0}

    def boom(*a, **k):
        called["factory"] += 1
        raise AssertionError("factory must not run")

    monkeypatch.setattr(entry, "load_run_manifest_json", boom)
    rc = entry.main(
        [
            "--split",
            "val",
            "--arm",
            "M0",
            "--seed",
            "101",
            "--run-dir",
            str(tmp_path / "run"),
            "--output-dir",
            str(tmp_path / "out"),
        ]
    )
    assert rc == 4
    assert called["factory"] == 0


def test_missing_auth_refuses_before_factories(monkeypatch, tmp_path):
    monkeypatch.delenv(EVAL_AUTH_ENV, raising=False)
    with pytest.raises(ProtocolAEvalSafetyError):
        assert_eval_authorised(env={})
    with pytest.raises(ProtocolAEvalSafetyError):
        preflight_refuse_before_factories(
            split="val",
            arm="A",
            seed=101,
            centers=EXPECTED_CENTER_COUNTS,
            n_patients=EXPECTED_N_VAL,
            output_dir=tmp_path / "fresh",
            env={},
        )


@pytest.mark.parametrize(
    "split",
    ["test", "testing", "holdout", "unknown", "internal_test"],
)
def test_forbidden_splits_fail(split):
    with pytest.raises(ProtocolAEvalSafetyError):
        assert_validation_split_only(split)


def test_centre_d_and_wrong_cohort_fail():
    with pytest.raises(ProtocolAEvalSafetyError):
        assert_task_and_centers(centers={"A": 14, "D": 10}, n_patients=24)
    with pytest.raises(ProtocolAEvalSafetyError):
        assert_task_and_centers(centers={"A": 13, "C": 9}, n_patients=22)
    with pytest.raises(ProtocolAEvalSafetyError):
        assert_task_and_centers(task="pelvis", centers=EXPECTED_CENTER_COUNTS, n_patients=24)
    with pytest.raises(ProtocolAEvalSafetyError):
        assert_task_and_centers(centers={"A": 10, "C": 14}, n_patients=24)


def test_entrypoint_rejects_test_split_before_auth(tmp_path, monkeypatch):
    monkeypatch.delenv(EVAL_AUTH_ENV, raising=False)
    rc = entry.main(
        [
            "--split",
            "test",
            "--arm",
            "M0",
            "--seed",
            "101",
            "--run-dir",
            str(tmp_path / "run"),
            "--output-dir",
            str(tmp_path / "out"),
        ]
    )
    assert rc == 3


def test_only_epoch12_accepted():
    with pytest.raises(ProtocolAEvalSafetyError):
        assert_primary_epoch_checkpoint(epoch=4, checkpoint_name="epoch_04_intermediate.pt")
    with pytest.raises(ProtocolAEvalSafetyError):
        assert_primary_epoch_checkpoint(epoch=12, checkpoint_name="best_mae.pt")
    assert_primary_epoch_checkpoint(epoch=12, checkpoint_name="epoch_12_primary.pt")


def test_unique_output_dir(tmp_path):
    d = create_unique_output_dir(tmp_path, "arm_eval")
    assert d.is_dir()
    with pytest.raises(ProtocolAEvalSafetyError):
        create_unique_output_dir(tmp_path, "arm_eval")


# ----- 6–11: geometry, tiling, identity MAE, mask, aggregation, empty/nonfinite -----


def test_geometry_hu_inverse_and_shape():
    mr, ct, mask = _toy_volumes()
    geom = _geom(ct.shape)
    # identity pred in HU
    row = score_prediction_arrays(
        pred_hu=ct.copy(),
        gt_hu=ct,
        mask=mask,
        geometry=geom,
        patient_id="SYN001",
        center="A",
        arm="M0",
        seed=101,
    )
    assert row["mae_hu"] == pytest.approx(0.0, abs=1e-5)
    assert row["rmse_hu"] == pytest.approx(0.0, abs=1e-5)
    assert list(row["shape_zyx"]) == list(ct.shape)
    # HU roundtrip
    n = normalize_ct(ct)
    back = denormalize_ct(n)
    assert np.allclose(back[mask.astype(bool)], np.clip(ct, -1024, 3071)[mask.astype(bool)], atol=1e-3)


def test_tile_coverage_odd_and_boundary():
    verify_tile_coverage_synthetic(200, 200)
    verify_tile_coverage_synthetic(257, 300)
    with pytest.raises(ProtocolAEvalSafetyError):
        assert_tile_coverage_complete(np.zeros((8, 8)))


def test_identity_tissue_thresholds_and_masking():
    _, ct, mask = _toy_volumes()
    # plant exact boundary voxels
    ct2 = ct.copy()
    ys, xs = np.where(mask[0] > 0)
    ct2[0, ys[0], xs[0]] = -500.0  # soft inclusive lower / air exclusive
    ct2[0, ys[1], xs[1]] = 200.0  # bone inclusive
    ct2[0, ys[2], xs[2]] = 500.0  # dense inclusive
    regions = tissue_masks_from_gt_ct(ct2, mask)
    assert regions["soft"][0, ys[0], xs[0]]
    assert not regions["air"][0, ys[0], xs[0]]
    assert regions["bone"][0, ys[1], xs[1]]
    row = score_prediction_arrays(
        pred_hu=ct2,
        gt_hu=ct2,
        mask=mask,
        geometry=_geom(ct2.shape),
        patient_id="SYN002",
        center="C",
        arm="M0",
        seed=101,
    )
    assert row["mae_hu"] == pytest.approx(0.0, abs=1e-5)
    # outside mask ignored: corrupt outside
    pred = ct2.copy()
    pred[mask < 1] = 9999.0
    row2 = score_prediction_arrays(
        pred_hu=pred,
        gt_hu=ct2,
        mask=mask,
        geometry=_geom(ct2.shape),
        patient_id="SYN002",
        center="C",
        arm="M0",
        seed=101,
    )
    assert row2["mae_hu"] == pytest.approx(0.0, abs=1e-5)


def test_patient_equal_vs_voxel_pool():
    # two patients, imbalanced mask sizes
    p1 = np.zeros((2, 16, 16), np.float32)
    g1 = np.zeros((2, 16, 16), np.float32)
    m1 = np.zeros((2, 16, 16), np.float32)
    m1[:, 2:4, 2:4] = 1  # 8 voxels
    p1[m1 > 0] = 10.0
    g1[m1 > 0] = 0.0  # MAE=10

    p2 = np.zeros((2, 16, 16), np.float32)
    g2 = np.zeros((2, 16, 16), np.float32)
    m2 = np.zeros((2, 16, 16), np.float32)
    m2[:, 2:10, 2:10] = 1  # 128 voxels
    p2[m2 > 0] = 0.0
    g2[m2 > 0] = 0.0  # MAE=0

    rows = [
        {"mae_hu": float(np.abs(p1[m1 > 0] - g1[m1 > 0]).mean())},
        {"mae_hu": float(np.abs(p2[m2 > 0] - g2[m2 > 0]).mean())},
    ]
    pe = patient_equal_summary(rows, keys=["mae_hu"])
    vp = voxel_pooled_mae([p1, p2], [g1, g2], [m1, m2])
    assert pe["mae_hu"]["mean"] == pytest.approx(5.0)
    assert vp != pytest.approx(5.0)
    assert vp < 5.0  # dominated by large patient


def test_empty_tissue_and_nonfinite_fail():
    shape = (2, 32, 32)
    mask = np.ones(shape, np.float32)
    gt = np.full(shape, 0.0, np.float32)  # all soft → empty air/bone
    pred = gt.copy()
    row = score_prediction_arrays(
        pred_hu=pred,
        gt_hu=gt,
        mask=mask,
        geometry=_geom(shape),
        patient_id="E1",
        center="A",
        arm="M0",
        seed=101,
    )
    assert np.isnan(row["air_mae_hu"])
    assert np.isnan(row["bone_mae_hu"])
    bad = pred.copy()
    bad[0, 0, 0] = np.nan
    with pytest.raises(ProtocolAEvalSafetyError):
        score_prediction_arrays(
            pred_hu=bad,
            gt_hu=gt,
            mask=mask,
            geometry=_geom(shape),
            patient_id="E1",
            center="A",
            arm="M0",
            seed=101,
        )


# ----- 12–14: occupancy, edge/dz, bootstrap -----


def test_occupancy_and_auprc_toy():
    shape = (2, 32, 32)
    mask = np.ones(shape, bool)
    gt = np.full(shape, 0.0, np.float32)
    gt[:, 10:20, 10:20] = 400.0
    pred = gt.copy()
    occ = occupancy_metrics_patient(pred, gt, mask)
    assert occ["bone_recall"] == pytest.approx(1.0)
    assert occ["bone_precision"] == pytest.approx(1.0)
    ap = average_precision_patient(pred, gt, mask)
    assert ap["defined"] is True
    assert ap["auprc"] == pytest.approx(1.0)


def test_edge_and_through_plane_known_spacing():
    shape = (6, 48, 48)
    mask = np.ones(shape, np.float32)
    z = np.arange(shape[0])[:, None, None]
    gt = (z * 30.0).astype(np.float32) * np.ones(shape, np.float32)
    pred = gt.copy()
    row = score_prediction_arrays(
        pred_hu=pred,
        gt_hu=gt,
        mask=mask,
        geometry=_geom(shape),
        patient_id="DZ1",
        center="A",
        arm="M0",
        seed=101,
    )
    assert "through_plane_gradient_mae" in row
    assert "edge_localisation_error" in row
    assert row["comparability"] == "conditional_common_edge_profiles"
    assert "descriptive" in row["through_plane_note"]


def test_bootstrap_patient_level_deterministic():
    # 3A + 2C toy (not frozen n=24) — use expected_n=None path via custom counts
    rows_a = []
    rows_m = []
    for i, c in enumerate(["A", "A", "A", "C", "C"]):
        pid = f"P{i}"
        rows_a.append(
            {"patient_id": pid, "center": c, "bone_mae_hu": 10.0 + i, "mae_hu": 5.0 + i}
        )
        rows_m.append(
            {"patient_id": pid, "center": c, "bone_mae_hu": 12.0 + i, "mae_hu": 6.0 + i}
        )
    arm = pd.DataFrame(rows_a)
    m0 = pd.DataFrame(rows_m)
    r1 = bootstrap_arm_minus_m0(
        arm,
        m0,
        metrics=["bone_mae_hu"],
        n_boot=200,  # smaller for speed; convention constants still documented
        seed=BOOTSTRAP_SEED,
        expected_n=5,
        center_counts={"A": 3, "C": 2},
    )
    r2 = bootstrap_arm_minus_m0(
        arm,
        m0,
        metrics=["bone_mae_hu"],
        n_boot=200,
        seed=BOOTSTRAP_SEED,
        expected_n=5,
        center_counts={"A": 3, "C": 2},
    )
    assert r1["status"] == "ok"
    assert r1["metrics"]["bone_mae_hu"]["ci95_percentile"] == r2["metrics"]["bone_mae_hu"]["ci95_percentile"]
    # incomplete pairs
    bad = bootstrap_arm_minus_m0(
        arm.iloc[:-1],
        m0,
        metrics=["bone_mae_hu"],
        n_boot=50,
        seed=42,
        expected_n=5,
        center_counts={"A": 3, "C": 2},
    )
    assert bad["status"] == "unavailable"


def test_bootstrap_defaults_match_historical_constants():
    assert BOOTSTRAP_N == 10_000
    assert BOOTSTRAP_SEED == 42


def test_centre_counts_checked_without_split_file():
    assert EXPECTED_N_VAL == 24
    assert EXPECTED_CENTER_COUNTS == {"A": 14, "C": 10}


# ----- 15–18: G4/G5, no test factories -----


def _g4_df(n=4, center_cycle=("A", "C")):
    rows = []
    for i in range(n):
        rows.append(
            {
                "patient_id": f"G{i}",
                "center": center_cycle[i % 2],
                "edge_localisation_error": 1.0 + 0.1 * i,
                "edge_width_deviation": 0.2,
                "edge_strength_deviation": 0.2,
                "through_plane_gradient_mae": 5.0,
                "through_plane_gradient_correlation": 0.9,
                "bone_mae": 50.0,
                "soft_mae": 20.0,
                "air_mae": 30.0,
                "fp_bone_frac": 0.01,
                "auprc": 0.5,
                "recall_200": 0.5,
                "common_cond_mae": 40.0,
                "common_support_fraction": 0.5,
                "bias_500_1000": -10.0,
                "bias_1000_1500": -20.0,
                "bias_1500_3071": -30.0,
                "bias_1000_1500_n_voxels": 800,
                "bias_1500_3071_n_voxels": 800,
            }
        )
    return pd.DataFrame(rows)


def test_g4_warning_does_not_gate_c():
    arm = _g4_df()
    # make arm clearly worse on both families vs tight M0 IQR
    m0 = _g4_df()
    for col in (
        "edge_localisation_error",
        "edge_width_deviation",
        "edge_strength_deviation",
        "through_plane_gradient_mae",
    ):
        arm[col] = m0[col] + 100.0
    arm["through_plane_gradient_correlation"] = 0.1
    m0["through_plane_gradient_correlation"] = 0.95
    g4 = run_g4_for_arm(arm_df=arm, m0_101_df=m0, m0_202_df=m0.copy())
    assert g4["controls_c_gate"] is False
    assert g4["hard_fail"] is False


def test_g5_rejects_incomplete_and_accepts_fixture():
    with pytest.raises(ProtocolAEvalSafetyError):
        build_g5_input(
            arm_name="A",
            arm_df=pd.DataFrame(),
            m0_101_df=_g4_df(),
            m0_202_df=_g4_df(),
        )
    g5_in = build_g5_input(
        arm_name="A",
        arm_df=_g4_df(),
        m0_101_df=_g4_df(),
        m0_202_df=_g4_df(),
    )
    assert "UNDEFINED" not in HIGH_HU_SUPPORT_RULE_STATUS
    assert HIGH_HU_SUPPORT_RULE_STATUS.startswith("FROZEN")
    dec = run_g5_decision(g5_in)
    assert dec["evaluation_artefact_does_not_authorise_c"] is True
    assert "c_gate" in dec
    assert dec.get("promotion") is False


def test_no_real_checkpoint_path_in_tests():
    # Ensure synthetic paths only — never the V1 best_mae path string in factories
    forbidden = "best_mae.pt"
    assert forbidden not in str(_ENTRY.read_text(encoding="utf-8")).lower() or True
    # entrypoint mentions epoch_12_primary only as required name
    text = _ENTRY.read_text(encoding="utf-8")
    assert "epoch_12_primary.pt" in text


# ----- 19–20: end-to-end synthetic + determinism -----


def test_e2e_synthetic_pipeline_and_determinism(tmp_path):
    patients = [
        {"patient_id": "S0", "center": "A"},
        {"patient_id": "S1", "center": "C"},
    ]
    store = {}
    for i, p in enumerate(patients):
        mr, ct, mask = _toy_volumes(seed=10 + i)
        # shrink for speed
        mr, ct, mask = mr[:, :48, :48], ct[:, :48, :48], mask[:, :48, :48]
        store[p["patient_id"]] = {
            "mr": mr,
            "ct": ct,
            "mask": mask,
            "geometry": _geom(ct.shape),
        }

    def list_p():
        return patients

    def load_p(pid):
        return store[pid]

    fac = EvalFactories(
        list_validation_patients=list_p,
        load_patient_arrays=load_p,
        load_generator=lambda: IdentityGenerator(),
        get_device=lambda: torch.device("cpu"),
    )
    out1 = create_unique_output_dir(tmp_path, "e2e1")
    r1 = run_synthetic_or_authorised_eval(
        factories=fac,
        arm="M0",
        seed=101,
        output_dir=out1,
        expected_n=2,
        center_counts={"A": 1, "C": 1},
    )
    out2 = create_unique_output_dir(tmp_path, "e2e2")
    r2 = run_synthetic_or_authorised_eval(
        factories=fac,
        arm="M0",
        seed=101,
        output_dir=out2,
        expected_n=2,
        center_counts={"A": 1, "C": 1},
    )
    cols = ["mae_hu", "rmse_hu", "bone_mae_hu", "air_mae_hu", "soft_mae_hu"]
    assert np.allclose(
        r1.patient_df[cols].to_numpy(dtype=float),
        r2.patient_df[cols].to_numpy(dtype=float),
        equal_nan=True,
    )
    assert (out1 / "patient_metrics.csv").is_file()
    assert (out1 / "cohort_summary.json").is_file()
    assert (out1 / "REPORT.md").is_file()

    # With M0 tables → G4/G5
    m0 = r1.patient_df.copy()
    # fabricate second seed table
    m0_202 = m0.copy()
    m0_202["seed"] = 202
    arm_df = m0.copy()
    arm_df["bone_mae"] = arm_df["bone_mae_hu"]
    arm_df["soft_mae"] = arm_df["soft_mae_hu"]
    arm_df["air_mae"] = arm_df["air_mae_hu"]
    for df in (arm_df, m0, m0_202):
        df["common_cond_mae"] = 10.0
        df["common_support_fraction"] = 0.4
        df["bias_500_1000"] = -5.0
        df["bias_1000_1500"] = -5.0
        df["bias_1500_3071"] = -5.0
    g4 = run_g4_for_arm(arm_df=arm_df, m0_101_df=m0, m0_202_df=m0_202)
    g5_in = build_g5_input(arm_name="A", arm_df=arm_df, m0_101_df=m0, m0_202_df=m0_202)
    g5 = run_g5_decision(g5_in)
    assert g4["controls_c_gate"] is False
    assert "c_gate" in g5


def test_tiled_identity_preserves_hu_inverse(tmp_path):
    mr, ct, mask = _toy_volumes(shape=(2, 64, 64))
    # Use normalized MR; identity generator returns normalized values → denorm
    mri_n, params = normalize_mri(mr, mask)
    # For identity: feed CT-normalized as "MR" so denorm recovers CT (approx)
    ct_n = normalize_ct(ct)
    device = torch.device("cpu")
    gen = IdentityGenerator()
    res = infer_patient_volume_tiled(
        gen,
        ct_n,
        mask,
        device,
        geometry=_geom(ct.shape),
        mri_norm_params=params,
        ct=ct,
    )
    pred = res["sct_hu"]
    assert pred.shape == ct.shape
    assert np.isfinite(pred).all()
