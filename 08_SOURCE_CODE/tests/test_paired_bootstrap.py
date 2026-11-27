"""Tests for patient-level paired bootstrap utilities."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from synthrad_sct.evaluation.paired_bootstrap import (
    bootstrap_paired_differences,
    build_paired_table,
    validate_paired_patient_metrics,
)


def _toy_df() -> pd.DataFrame:
    """14 A + 10 C matched patients with deterministic deltas."""
    rows = []
    for i in range(14):
        pid = f"1HNA{i:03d}"
        rows.append(
            {
                "model": "baseline",
                "patient_id": pid,
                "center": "A",
                "mae_hu": 100.0 + i,
                "rmse_hu": 200.0,
                "bone_mae_hu": 300.0,
                "bone_signed_mean_hu": -200.0,
                "soft_mae_hu": 80.0,
                "air_mae_hu": 150.0,
            }
        )
        rows.append(
            {
                "model": "bone_weighted",
                "patient_id": pid,
                "center": "A",
                "mae_hu": 105.0 + i,  # worse overall
                "rmse_hu": 205.0,
                "bone_mae_hu": 290.0,  # better bone
                "bone_signed_mean_hu": -180.0,
                "soft_mae_hu": 85.0,
                "air_mae_hu": 160.0,
            }
        )
    for i in range(10):
        pid = f"1HNC{i:03d}"
        rows.append(
            {
                "model": "baseline",
                "patient_id": pid,
                "center": "C",
                "mae_hu": 160.0 + i,
                "rmse_hu": 260.0,
                "bone_mae_hu": 360.0,
                "bone_signed_mean_hu": -260.0,
                "soft_mae_hu": 110.0,
                "air_mae_hu": 170.0,
            }
        )
        rows.append(
            {
                "model": "bone_weighted",
                "patient_id": pid,
                "center": "C",
                "mae_hu": 165.0 + i,
                "rmse_hu": 265.0,
                "bone_mae_hu": 350.0,
                "bone_signed_mean_hu": -230.0,
                "soft_mae_hu": 115.0,
                "air_mae_hu": 180.0,
            }
        )
    return pd.DataFrame(rows)


def test_validate_accepts_matched_cohort():
    df = _toy_df()
    val = set(df.loc[df.model == "baseline", "patient_id"])
    checks = validate_paired_patient_metrics(
        df, val_ids=val, train_ids=set(), test_ids={"1HNZ999"}
    )
    assert checks["n_patients"] == 24
    assert checks["center_counts"] == {"A": 14, "C": 10}


def test_validate_rejects_test_leakage():
    df = _toy_df()
    val = set(df.loc[df.model == "baseline", "patient_id"]) - {"REDACTED_CASE_ID"}
    with pytest.raises(ValueError, match="test patients"):
        validate_paired_patient_metrics(
            df, val_ids=val, train_ids=set(), test_ids={"REDACTED_CASE_ID"}
        )


def test_validate_rejects_missing_pair():
    df = _toy_df()
    df = df[~((df.model == "bone_weighted") & (df.patient_id == "REDACTED_CASE_ID"))]
    val = set(df.loc[df.model == "baseline", "patient_id"])
    with pytest.raises(ValueError):
        validate_paired_patient_metrics(df, val_ids=val, train_ids=set(), test_ids=set())


def test_build_paired_table_deltas():
    paired = build_paired_table(_toy_df())
    assert len(paired) == 24
    assert np.allclose(paired["delta_bone_mae_hu"], -10.0)
    assert np.allclose(paired["delta_mae_hu"], 5.0)
    # |-180| - |-200| = -20 for A; |-230| - |-260| = -30 for C
    assert paired.loc[paired.center == "A", "delta_abs_bone_signed_mean_hu"].iloc[0] == pytest.approx(-20.0)
    assert paired.loc[paired.center == "C", "delta_abs_bone_signed_mean_hu"].iloc[0] == pytest.approx(-30.0)


def test_bootstrap_reproducible_and_stratified_shape():
    paired = build_paired_table(_toy_df())
    a = bootstrap_paired_differences(
        paired,
        metrics=["mae_hu", "bone_mae_hu"],
        n_boot=200,
        seed=42,
        stratify_centers=True,
        center_counts={"A": 14, "C": 10},
    )
    b = bootstrap_paired_differences(
        paired,
        metrics=["mae_hu", "bone_mae_hu"],
        n_boot=200,
        seed=42,
        stratify_centers=True,
        center_counts={"A": 14, "C": 10},
    )
    assert a["metrics"]["mae_hu"]["ci95_percentile"] == b["metrics"]["mae_hu"]["ci95_percentile"]
    assert a["metrics"]["mae_hu"]["delta_mean_bone_minus_baseline"] == pytest.approx(5.0)
    assert a["metrics"]["bone_mae_hu"]["delta_mean_bone_minus_baseline"] == pytest.approx(-10.0)
    # Constant negative bone delta => all replicates improve
    assert a["metrics"]["bone_mae_hu"]["bootstrap_improvement_proportion"] == pytest.approx(1.0)
    assert a["resampling"]["mode"] == "center_stratified"


def test_within_center_bootstrap():
    paired = build_paired_table(_toy_df())
    res = bootstrap_paired_differences(
        paired,
        metrics=["bone_signed_mean_hu"],
        n_boot=100,
        seed=0,
        center_filter="A",
    )
    assert res["resampling"]["mode"] == "within_center"
    assert res["metrics"]["bone_signed_mean_hu"]["n_patients"] == 14
    # A: -180 - (-200) = +20
    assert res["metrics"]["bone_signed_mean_hu"]["delta_mean_bone_minus_baseline"] == pytest.approx(20.0)
    assert res["metrics"]["bone_signed_mean_hu"]["bootstrap_improvement_proportion"] == pytest.approx(1.0)
