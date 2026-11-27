import numpy as np

from synthrad_sct.evaluation.tissue_regions import region_error_stats, tissue_masks_from_gt_ct


def test_tissue_masks_partition_patient_voxels():
    gt = np.array([[[-1000.0, 0.0], [400.0, 50.0]]], dtype=np.float32)
    mask = np.ones_like(gt)
    regions = tissue_masks_from_gt_ct(gt, mask)
    assert regions["air"].sum() == 1
    assert regions["soft"].sum() == 2
    assert regions["bone"].sum() == 1
    assert regions["patient"].sum() == 4
    # Mutually exclusive air/soft/bone
    overlap = regions["air"] & regions["soft"] | regions["air"] & regions["bone"] | regions["soft"] & regions["bone"]
    assert not overlap.any()


def test_region_error_stats_signed_and_mae():
    gt = np.full((1, 2, 2), 400.0, dtype=np.float32)  # bone
    pred = np.full((1, 2, 2), 100.0, dtype=np.float32)
    mask = np.ones_like(gt)
    stats = region_error_stats(pred, gt, mask)
    assert stats["bone"]["n_voxels"] == 4
    assert abs(stats["bone"]["mae_hu"] - 300.0) < 1e-6
    assert abs(stats["bone"]["signed_mean_hu"] - (-300.0)) < 1e-6
    assert stats["air"]["n_voxels"] == 0
