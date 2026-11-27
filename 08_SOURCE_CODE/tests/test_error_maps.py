import numpy as np

from synthrad_sct.evaluation.error_maps import spatial_error_map


def test_perfect_prediction_zero_error():
    ct = np.random.randn(4, 16, 16).astype(np.float32) * 100
    mask = np.ones_like(ct)
    err, summary = spatial_error_map(ct, ct, mask)
    assert err.max() == 0
    assert summary["mean_error_hu"] == 0


def test_known_difference():
    gt = np.zeros((2, 8, 8), np.float32)
    pred = np.full_like(gt, 10.0)
    mask = np.ones_like(gt)
    err, summary = spatial_error_map(pred, gt, mask)
    assert np.allclose(err, 10.0)
    assert abs(summary["mean_error_hu"] - 10.0) < 1e-5
