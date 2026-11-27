"""CPU tests for scripts/analyze_tissue_breakdown.py (no GPU, no real patients)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from synthrad_sct.constants import CT_HU_RANGE
from synthrad_sct.data.mha_io import write_mha

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "analyze_tissue_breakdown.py"


def _load_script():
    spec = importlib.util.spec_from_file_location("analyze_tissue_breakdown", SCRIPT)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


mod = _load_script()


def _meta(
    *,
    spacing=(1.0, 1.0, 1.0),
    origin=(0.0, 0.0, 0.0),
    direction=(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0),
) -> dict:
    return {"spacing": spacing, "origin": origin, "direction": direction}


def _independent_protocol_a_reference(
    pred: np.ndarray,
    gt: np.ndarray,
    patient_mask: np.ndarray,
) -> dict[str, dict[str, float]]:
    """Independent NumPy Protocol A reference (no project helpers / script masks)."""
    inside = np.asarray(patient_mask) > 0
    gt_a = np.asarray(gt, dtype=np.float64)
    pred_a = np.asarray(pred, dtype=np.float64)
    regions = {
        "air": inside & (gt_a < -500.0),
        "soft": inside & (gt_a >= -500.0) & (gt_a < 200.0),
        "bone": inside & (gt_a >= 200.0),
    }
    out: dict[str, dict[str, float]] = {}
    for name, region in regions.items():
        n = int(region.sum())
        if n == 0:
            out[name] = {
                "n_voxels": 0,
                "mae_hu": float("nan"),
                "rmse_hu": float("nan"),
                "signed_mean_hu": float("nan"),
            }
            continue
        diff = pred_a[region] - gt_a[region]
        out[name] = {
            "n_voxels": n,
            "mae_hu": float(np.abs(diff).mean()),
            "rmse_hu": float(np.sqrt(np.mean(diff * diff))),
            "signed_mean_hu": float(diff.mean()),
        }
    return out


def test_protocol_a_boundary_thresholds_at_minus500_200_and_300():
    gt = np.array(
        [[-500.1, -500.0, -100.0], [199.9, 200.0, 300.0]],
        dtype=np.float32,
    )
    mask = np.ones_like(gt)
    masks = mod.tissue_masks_from_gt_hu(gt, mask, tissue_bins=mod.TISSUE_BINS_PROTOCOL_A)
    assert masks["air"].tolist() == [[True, False, False], [False, False, False]]
    assert masks["soft"].tolist() == [[False, True, True], [True, False, False]]
    assert masks["bone"].tolist() == [[False, False, False], [False, True, True]]
    assert int(masks["unclassified"].sum()) == 0


def test_exploratory_bins_leave_gaps_at_minus100_and_300_band():
    gt = np.array(
        [
            [-800.0, -400.0, -50.0],
            [0.0, 250.0, 400.0],
        ],
        dtype=np.float32,
    )
    masks = mod.tissue_masks_from_gt_hu(gt, tissue_bins=mod.TISSUE_BINS_EXPLORATORY)
    assert masks["air"].tolist() == [[True, False, False], [False, False, False]]
    assert masks["soft"].tolist() == [[False, False, True], [True, False, False]]
    assert masks["bone"].tolist() == [[False, False, False], [False, False, True]]
    assert masks["unclassified"].tolist() == [[False, True, False], [False, True, False]]


def test_protocol_a_requires_mask_for_masks_and_breakdown():
    gt = np.zeros((2, 2), dtype=np.float32)
    pred = np.zeros_like(gt)
    with pytest.raises(ValueError, match="require a patient outline mask"):
        mod.tissue_masks_from_gt_hu(gt, None, tissue_bins=mod.TISSUE_BINS_PROTOCOL_A)
    with pytest.raises(ValueError, match="requires a patient outline mask"):
        mod.tissue_breakdown(pred, gt, None, tissue_bins=mod.TISSUE_BINS_PROTOCOL_A)


def test_cli_protocol_a_fails_without_mask(tmp_path: Path):
    pred = np.full((1, 4, 4), 0.0, dtype=np.float32)
    gt = np.full((1, 4, 4), 0.0, dtype=np.float32)
    pred_path = tmp_path / "sct.mha"
    gt_path = tmp_path / "gt_ct.mha"
    write_mha(pred, pred_path, _meta())
    write_mha(gt, gt_path, _meta())
    rc = mod.main(
        [
            "--pred",
            str(pred_path),
            "--gt",
            str(gt_path),
            "--output",
            str(tmp_path / "out.csv"),
        ]
    )
    assert rc == 1


def test_batch_mode_rejects_global_mask_and_uses_per_patient_masks(tmp_path: Path):
    root = tmp_path / "predictions"
    shared = tmp_path / "shared_mask.mha"
    write_mha(np.ones((1, 4, 4), dtype=np.float32), shared, _meta())
    masks_used: list[str] = []
    for pid, fill in (("REDACTED_CASE_ID", 0.0), ("REDACTED_CASE_ID", 100.0)):
        pdir = root / pid
        pdir.mkdir(parents=True)
        vol = np.full((1, 4, 4), fill, dtype=np.float32)
        write_mha(vol + 1.0, pdir / "sct.mha", _meta())
        write_mha(vol, pdir / "gt_ct.mha", _meta())
        write_mha(np.ones_like(vol), pdir / "mask.mha", _meta())
        masks_used.append(str((pdir / "mask.mha").resolve()))

    with pytest.raises(ValueError, match="global --mask"):
        mod.discover_cases(
            pred=None,
            gt=None,
            pred_root=root,
            gt_root=None,
            mask=shared,
            require_mask=True,
        )

    discovery = mod.discover_cases(
        pred=None,
        gt=None,
        pred_root=root,
        gt_root=None,
        mask=None,
        require_mask=True,
    )
    assert len(discovery.cases) == 2
    assert discovery.skipped_patient_ids == []
    resolved = sorted(str(Path(str(c["mask"])).resolve()) for c in discovery.cases)
    assert resolved == sorted(masks_used)
    assert len(set(resolved)) == 2


def test_batch_protocol_a_fails_if_any_patient_lacks_mask(tmp_path: Path):
    root = tmp_path / "predictions"
    for pid, with_mask in (("REDACTED_CASE_ID", True), ("REDACTED_CASE_ID", False)):
        pdir = root / pid
        pdir.mkdir(parents=True)
        vol = np.full((1, 4, 4), 0.0, dtype=np.float32)
        write_mha(vol + 1.0, pdir / "sct.mha", _meta())
        write_mha(vol, pdir / "gt_ct.mha", _meta())
        if with_mask:
            write_mha(np.ones_like(vol), pdir / "mask.mha", _meta())
    with pytest.raises(ValueError, match="patient-specific mask for REDACTED_CASE_ID"):
        mod.discover_cases(
            pred=None,
            gt=None,
            pred_root=root,
            gt_root=None,
            mask=None,
            require_mask=True,
        )


def test_geometry_pred_gt_mismatch_rejected(tmp_path: Path):
    vol = np.zeros((2, 4, 4), dtype=np.float32)
    pred_path = tmp_path / "sct.mha"
    gt_path = tmp_path / "gt_ct.mha"
    mask_path = tmp_path / "mask.mha"
    write_mha(vol, pred_path, _meta(spacing=(1.0, 1.0, 1.0)))
    write_mha(vol, gt_path, _meta(spacing=(1.0, 1.0, 2.0)))
    write_mha(np.ones_like(vol), mask_path, _meta(spacing=(1.0, 1.0, 1.0)))
    with pytest.raises(ValueError, match="Geometry mismatch"):
        mod.analyze_cases(
            [{"patient_id": "badgeo", "pred": pred_path, "gt": gt_path, "mask": mask_path}],
            tissue_bins=mod.TISSUE_BINS_PROTOCOL_A,
        )


def test_geometry_mask_mismatch_rejected(tmp_path: Path):
    vol = np.zeros((2, 4, 4), dtype=np.float32)
    pred_path = tmp_path / "sct.mha"
    gt_path = tmp_path / "gt_ct.mha"
    mask_path = tmp_path / "mask.mha"
    write_mha(vol, pred_path, _meta(origin=(0.0, 0.0, 0.0)))
    write_mha(vol, gt_path, _meta(origin=(0.0, 0.0, 0.0)))
    write_mha(np.ones_like(vol), mask_path, _meta(origin=(5.0, 0.0, 0.0)))
    with pytest.raises(ValueError, match="Geometry mismatch"):
        mod.analyze_cases(
            [{"patient_id": "badmask", "pred": pred_path, "gt": gt_path, "mask": mask_path}],
            tissue_bins=mod.TISSUE_BINS_PROTOCOL_A,
        )


def test_geometry_mixed_metadata_fails_closed(tmp_path: Path):
    vol = np.full((1, 4, 4), 50.0, dtype=np.float32)
    pred_path = tmp_path / "sct.mha"
    gt_path = tmp_path / "gt.npy"
    mask_path = tmp_path / "mask.mha"
    write_mha(vol + 1.0, pred_path, _meta())
    np.save(gt_path, vol)
    write_mha(np.ones_like(vol), mask_path, _meta())
    with pytest.raises(ValueError, match="Geometry metadata incomplete"):
        mod.analyze_cases(
            [{"patient_id": "mixed", "pred": pred_path, "gt": gt_path, "mask": mask_path}],
            tissue_bins=mod.TISSUE_BINS_PROTOCOL_A,
        )


def test_geometry_all_mha_verified(tmp_path: Path):
    vol = np.full((1, 8, 8), 50.0, dtype=np.float32)
    pred_path = tmp_path / "sct.mha"
    gt_path = tmp_path / "gt_ct.mha"
    mask_path = tmp_path / "mask.mha"
    write_mha(vol + 2.0, pred_path, _meta())
    write_mha(vol, gt_path, _meta())
    write_mha(np.ones_like(vol), mask_path, _meta())
    df = mod.analyze_cases(
        [{"patient_id": "ok", "pred": pred_path, "gt": gt_path, "mask": mask_path}],
        tissue_bins=mod.TISSUE_BINS_PROTOCOL_A,
    )
    assert df.iloc[0]["geometry_verification"] == mod.GEOMETRY_VERIFIED


def test_geometry_all_array_shape_only_unverified(tmp_path: Path):
    vol = np.full((1, 8, 8), 25.0, dtype=np.float32)
    pred_path = tmp_path / "sct.npy"
    gt_path = tmp_path / "gt.npy"
    mask_path = tmp_path / "mask.npy"
    np.save(pred_path, vol + 3.0)
    np.save(gt_path, vol)
    np.save(mask_path, np.ones_like(vol))
    df = mod.analyze_cases(
        [{"patient_id": "arr", "pred": pred_path, "gt": gt_path, "mask": mask_path}],
        tissue_bins=mod.TISSUE_BINS_PROTOCOL_A,
    )
    assert df.iloc[0]["geometry_verification"] == mod.GEOMETRY_SHAPE_ONLY


@pytest.mark.parametrize("role", ("pred", "gt", "mask"))
def test_nonfinite_inputs_rejected(role: str):
    pred = np.full((2, 8, 8), 10.0, dtype=np.float32)
    gt = np.full((2, 8, 8), 0.0, dtype=np.float32)
    mask = np.ones((2, 8, 8), dtype=np.float32)
    if role == "pred":
        pred[0, 0, 0] = np.nan
    elif role == "gt":
        gt[0, 0, 0] = np.inf
    else:
        mask[0, 0, 0] = -np.inf
    with pytest.raises(ValueError, match=rf"{role} contains non-finite"):
        mod.tissue_breakdown(pred, gt, mask, tissue_bins=mod.TISSUE_BINS_PROTOCOL_A)


def test_normalized_input_rejected():
    pred = np.linspace(-1.0, 1.0, 128, dtype=np.float32).reshape(2, 8, 8)
    gt = np.linspace(-0.5, 0.5, 128, dtype=np.float32).reshape(2, 8, 8)
    mask = np.ones_like(pred)
    with pytest.raises(ValueError, match="normalized CT"):
        mod.tissue_breakdown(pred, gt, mask, tissue_bins=mod.TISSUE_BINS_PROTOCOL_A)


def test_empty_tissue_is_nan_and_counted():
    pred = np.zeros((2, 2), dtype=np.float32)
    gt = np.full((2, 2), 0.0, dtype=np.float32)
    mask = np.ones((2, 2), dtype=np.float32)
    stats = mod.tissue_breakdown(pred, gt, mask, tissue_bins=mod.TISSUE_BINS_PROTOCOL_A)
    assert stats["air"]["n_voxels"] == 0
    assert np.isnan(stats["air"]["mae_hu"])
    assert np.isnan(stats["air"]["psnr"])
    assert stats["soft"]["n_voxels"] == 4
    assert stats["n_unclassified"] == 0
    assert stats["unclassified_fraction"] == 0.0


def test_cohort_mean_uses_finite_denominators_only():
    rows = [
        {
            "patient_id": "p1",
            "geometry_verification": mod.GEOMETRY_VERIFIED,
            "n_inside_mask": 10,
            "n_unclassified": 0,
            "unclassified_fraction": 0.0,
            "n_air": 0,
            "mae_air_hu": float("nan"),
            "rmse_air_hu": float("nan"),
            "psnr_air": float("nan"),
            "n_soft": 10,
            "mae_soft_hu": 5.0,
            "rmse_soft_hu": 6.0,
            "psnr_soft": 40.0,
            "n_bone": 0,
            "mae_bone_hu": float("nan"),
            "rmse_bone_hu": float("nan"),
            "psnr_bone": float("nan"),
        },
        {
            "patient_id": "p2",
            "geometry_verification": mod.GEOMETRY_VERIFIED,
            "n_inside_mask": 20,
            "n_unclassified": 0,
            "unclassified_fraction": 0.0,
            "n_air": 4,
            "mae_air_hu": 10.0,
            "rmse_air_hu": 12.0,
            "psnr_air": 30.0,
            "n_soft": 16,
            "mae_soft_hu": 7.0,
            "rmse_soft_hu": 8.0,
            "psnr_soft": 38.0,
            "n_bone": 0,
            "mae_bone_hu": float("nan"),
            "rmse_bone_hu": float("nan"),
            "psnr_bone": float("nan"),
        },
    ]
    mean_row = mod.cohort_mean_row(rows, tissue_bins=mod.TISSUE_BINS_PROTOCOL_A)
    assert mean_row["patient_id"] == "COHORT_MEAN"
    assert mean_row["mae_soft_hu"] == pytest.approx(6.0)
    assert mean_row["n_patients_in_mean_mae_soft_hu"] == 2
    assert mean_row["mae_air_hu"] == pytest.approx(10.0)
    assert mean_row["n_patients_in_mean_mae_air_hu"] == 1
    assert np.isnan(mean_row["mae_bone_hu"])
    assert mean_row["n_patients_in_mean_mae_bone_hu"] == 0
    assert mean_row["protocol_label"] == "protocol_a"


def test_protocol_a_matches_independent_numpy_reference_with_boundaries():
    # Include exact boundaries -500 (soft) and 200 (bone).
    gt = np.array(
        [
            [[-800.0, -500.0, -100.0], [0.0, 199.9, 200.0]],
            [[250.0, 300.0, 500.0], [-500.1, 50.0, 150.0]],
        ],
        dtype=np.float32,
    )
    pred = gt + np.array(
        [
            [[10.0, -5.0, 2.0], [1.0, 3.0, -4.0]],
            [[6.0, -2.0, 8.0], [7.0, -1.0, 0.5]],
        ],
        dtype=np.float32,
    )
    mask = np.ones_like(gt, dtype=np.float32)
    mask[1, 0, 0] = 0  # exclude one bone voxel from patient outline
    stats = mod.tissue_breakdown(pred, gt, mask, tissue_bins=mod.TISSUE_BINS_PROTOCOL_A)
    ref = _independent_protocol_a_reference(pred, gt, mask)
    for tissue in ("air", "soft", "bone"):
        assert stats[tissue]["n_voxels"] == ref[tissue]["n_voxels"]
        if ref[tissue]["n_voxels"] == 0:
            assert np.isnan(stats[tissue]["mae_hu"])
            assert np.isnan(stats[tissue]["rmse_hu"])
            assert np.isnan(stats[tissue]["signed_mean_hu"])
        else:
            assert stats[tissue]["mae_hu"] == pytest.approx(ref[tissue]["mae_hu"])
            assert stats[tissue]["rmse_hu"] == pytest.approx(ref[tissue]["rmse_hu"])
            assert stats[tissue]["signed_mean_hu"] == pytest.approx(ref[tissue]["signed_mean_hu"])
    assert stats["n_unclassified"] == 0
    assert stats["protocol_label"] == "protocol_a"


def test_region_metrics_mae_rmse_psnr():
    pred = np.array([10.0, 20.0], dtype=np.float64)
    gt = np.array([0.0, 0.0], dtype=np.float64)
    region = np.array([True, True])
    stats = mod.region_metrics(pred, gt, region, data_range=CT_HU_RANGE)
    assert stats["n_voxels"] == 2
    assert stats["mae_hu"] == pytest.approx(15.0)
    assert stats["rmse_hu"] == pytest.approx(np.sqrt((100.0 + 400.0) / 2.0))
    mse = (100.0 + 400.0) / 2.0
    expected_psnr = 10.0 * np.log10((CT_HU_RANGE**2) / mse)
    assert stats["psnr"] == pytest.approx(expected_psnr)


def test_cli_writes_protocol_a_csv(tmp_path: Path):
    gt = np.zeros((2, 8, 8), dtype=np.float32)
    pred = np.zeros_like(gt)
    mask = np.ones_like(gt)
    gt[:, :3, :] = -800.0
    pred[:, :3, :] = -790.0
    gt[:, 3:6, :] = 0.0
    pred[:, 3:6, :] = 5.0
    gt[:, 6:, :] = 500.0
    pred[:, 6:, :] = 520.0

    pred_path = tmp_path / "sct.mha"
    gt_path = tmp_path / "gt_ct.mha"
    mask_path = tmp_path / "mask.mha"
    write_mha(pred, pred_path, _meta())
    write_mha(gt, gt_path, _meta())
    write_mha(mask, mask_path, _meta())
    out_csv = tmp_path / "results_breakdown.csv"

    rc = mod.main(
        [
            "--pred",
            str(pred_path),
            "--gt",
            str(gt_path),
            "--mask",
            str(mask_path),
            "--tissue-bins",
            "protocol_a",
            "--output",
            str(out_csv),
        ]
    )
    assert rc == 0
    df = pd.read_csv(out_csv)
    row = df.iloc[0]
    assert row["mae_air_hu"] == pytest.approx(10.0)
    assert row["mae_soft_hu"] == pytest.approx(5.0)
    assert row["mae_bone_hu"] == pytest.approx(20.0)
    assert row["n_unclassified"] == 0
    assert row["protocol_label"] == "protocol_a"
    assert row["geometry_verification"] == mod.GEOMETRY_VERIFIED
    assert row["hu_soft"] == "-500 <= gt_hu < 200"
    assert row["hu_bone"] == "gt_hu >= 200"


def test_discover_prediction_bundle_requires_mask_for_protocol_a(tmp_path: Path):
    patient = tmp_path / "outputs" / "predictions" / "val" / "REDACTED_CASE_ID"
    patient.mkdir(parents=True)
    vol = np.full((1, 4, 4), -50.0, dtype=np.float32)
    write_mha(vol + 3.0, patient / "sct.mha", _meta())
    write_mha(vol, patient / "gt_ct.mha", _meta())
    with pytest.raises(ValueError, match="patient-specific mask"):
        mod.discover_cases(
            pred=None,
            gt=None,
            pred_root=tmp_path / "outputs" / "predictions",
            gt_root=None,
            mask=None,
            require_mask=True,
        )
    write_mha(np.ones_like(vol), patient / "mask.mha", _meta())
    discovery = mod.discover_cases(
        pred=None,
        gt=None,
        pred_root=tmp_path / "outputs" / "predictions",
        gt_root=None,
        mask=None,
        require_mask=True,
    )
    assert len(discovery.cases) == 1
    assert discovery.skipped_patient_ids == []
    assert discovery.cases[0]["patient_id"] == "REDACTED_CASE_ID"
    assert discovery.cases[0]["mask"] is not None


def test_batch_skips_missing_gt_and_excludes_from_cohort(tmp_path: Path, capsys):
    """One evaluated patient + one missing-GT skip; cohort uses evaluated only."""
    root = tmp_path / "predictions"
    for pid, with_gt, soft_hu, pred_delta in (
        ("REDACTED_CASE_ID", True, 50.0, 5.0),
        ("REDACTED_CASE_ID", False, 50.0, 0.0),
    ):
        pdir = root / pid
        pdir.mkdir(parents=True)
        vol = np.full((1, 8, 8), soft_hu, dtype=np.float32)
        write_mha(vol + pred_delta, pdir / "sct.mha", _meta())
        write_mha(np.ones_like(vol), pdir / "mask.mha", _meta())
        if with_gt:
            write_mha(vol, pdir / "gt_ct.mha", _meta())

    discovery = mod.discover_cases(
        pred=None,
        gt=None,
        pred_root=root,
        gt_root=None,
        mask=None,
        require_mask=True,
    )
    assert [c["patient_id"] for c in discovery.cases] == ["REDACTED_CASE_ID"]
    assert discovery.skipped_patient_ids == ["REDACTED_CASE_ID"]

    table = mod.analyze_cases(discovery.cases, tissue_bins=mod.TISSUE_BINS_PROTOCOL_A)
    evaluated = table[table["patient_id"] != "COHORT_MEAN"]
    assert list(evaluated["patient_id"]) == ["REDACTED_CASE_ID"]
    assert "REDACTED_CASE_ID" not in set(table["patient_id"])
    # Single evaluated patient → no COHORT_MEAN row; mean would equal that patient.
    assert "COHORT_MEAN" not in set(table["patient_id"])
    assert evaluated.iloc[0]["mae_soft_hu"] == pytest.approx(5.0)

    # Add a second evaluated patient so cohort mean exists and still excludes skip.
    pdir3 = root / "REDACTED_CASE_ID"
    pdir3.mkdir(parents=True)
    vol3 = np.full((1, 8, 8), 50.0, dtype=np.float32)
    write_mha(vol3 + 15.0, pdir3 / "sct.mha", _meta())
    write_mha(vol3, pdir3 / "gt_ct.mha", _meta())
    write_mha(np.ones_like(vol3), pdir3 / "mask.mha", _meta())

    discovery2 = mod.discover_cases(
        pred=None,
        gt=None,
        pred_root=root,
        gt_root=None,
        mask=None,
        require_mask=True,
    )
    assert sorted(c["patient_id"] for c in discovery2.cases) == ["REDACTED_CASE_ID", "REDACTED_CASE_ID"]
    assert discovery2.skipped_patient_ids == ["REDACTED_CASE_ID"]

    table2 = mod.analyze_cases(discovery2.cases, tissue_bins=mod.TISSUE_BINS_PROTOCOL_A)
    patient_ids = set(table2["patient_id"])
    assert "REDACTED_CASE_ID" not in patient_ids
    assert {"REDACTED_CASE_ID", "REDACTED_CASE_ID", "COHORT_MEAN"} <= patient_ids
    cohort = table2[table2["patient_id"] == "COHORT_MEAN"].iloc[0]
    assert cohort["n_patients_listed"] == 2
    assert cohort["mae_soft_hu"] == pytest.approx(10.0)  # mean of 5 and 15
    assert cohort["n_patients_in_mean_mae_soft_hu"] == 2

    out_csv = tmp_path / "out.csv"
    rc = mod.main(
        [
            "--pred-root",
            str(root),
            "--tissue-bins",
            "protocol_a",
            "--output",
            str(out_csv),
        ]
    )
    assert rc == 0
    captured = capsys.readouterr()
    start = captured.out.index("{")
    meta, _ = json.JSONDecoder().raw_decode(captured.out[start:])
    assert meta["n_patients"] == 2
    assert meta["n_patients_skipped_missing_gt"] == 1
    assert meta["skipped_patient_ids"] == ["REDACTED_CASE_ID"]
    assert "excluded" in meta["cohort_aggregation"]
    csv_ids = set(pd.read_csv(out_csv)["patient_id"])
    assert "REDACTED_CASE_ID" not in csv_ids
    assert "REDACTED_CASE_ID" in csv_ids and "REDACTED_CASE_ID" in csv_ids


def test_exploratory_cli_label_is_not_protocol_a(tmp_path: Path):
    gt = np.full((1, 8, 8), 250.0, dtype=np.float32)
    pred = gt + 10.0
    mask = np.ones_like(gt)
    pred_path = tmp_path / "sct.mha"
    gt_path = tmp_path / "gt_ct.mha"
    mask_path = tmp_path / "mask.mha"
    out_csv = tmp_path / "expl.csv"
    write_mha(pred, pred_path, _meta())
    write_mha(gt, gt_path, _meta())
    write_mha(mask, mask_path, _meta())
    rc = mod.main(
        [
            "--pred",
            str(pred_path),
            "--gt",
            str(gt_path),
            "--mask",
            str(mask_path),
            "--tissue-bins",
            "exploratory_m100_b300",
            "--output",
            str(out_csv),
        ]
    )
    assert rc == 0
    row = pd.read_csv(out_csv).iloc[0]
    assert row["protocol_label"] == "exploratory_not_protocol_a"
    assert row["n_unclassified"] == 64
    assert row["unclassified_fraction"] == pytest.approx(1.0)
