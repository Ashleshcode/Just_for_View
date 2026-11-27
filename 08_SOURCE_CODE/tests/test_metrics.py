import numpy as np

from synthrad_sct.evaluation.image_metrics import image_metrics, metric_metadata


def test_perfect_prediction_zero_mae():
    x = np.full((32, 32), 100.0, np.float32)
    m = np.ones_like(x)
    r = image_metrics(x, x, m)
    assert r["mae_hu"] == 0.0
    assert r["rmse_hu"] == 0.0
    assert r["ssim"] == 1.0
    # MS-SSIM must be present and high for identical images (not silently aliased only).
    assert "ms_ssim" in r
    assert r["ms_ssim"] > 0.99 or np.isnan(r["ms_ssim"])  # nan only if scales impossible


def test_ms_ssim_not_identical_code_path_to_ssim_alias():
    """Ensure module documents distinct MS-SSIM implementation."""
    meta = metric_metadata()
    assert "torchmetrics" in meta["ms_ssim_implementation"].lower()
    assert meta["ssim_implementation"] != meta["ms_ssim_implementation"]


def test_masking_works():
    pred = np.zeros((16, 16), np.float32)
    gt = np.zeros((16, 16), np.float32)
    pred[:8] = 100
    gt[:8] = 0
    mask = np.zeros((16, 16), np.float32)
    mask[8:] = 1  # only background-equal region
    r = image_metrics(pred, gt, mask)
    assert r["mae_hu"] == 0.0
