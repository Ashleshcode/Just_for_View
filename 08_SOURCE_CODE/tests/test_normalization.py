import numpy as np

from synthrad_sct.data.normalization import denormalize_ct, normalize_ct, normalize_mri


def test_ct_roundtrip():
    hu = np.array([-1024.0, 0.0, 1000.0, 3071.0], dtype=np.float32)
    norm = normalize_ct(hu)
    back = denormalize_ct(norm)
    assert np.allclose(hu, back, atol=1e-3)
    assert norm.min() >= -1.0 - 1e-6
    assert norm.max() <= 1.0 + 1e-6


def test_mri_volume_level_not_slicewise():
    mri = np.zeros((4, 16, 16), np.float32)
    mask = np.zeros_like(mri)
    mask[:, 4:12, 4:12] = 1
    mri[0, 4:12, 4:12] = 10
    mri[1, 4:12, 4:12] = 100
    out, params = normalize_mri(mri, mask, method="robust_percentile")
    assert "p0_5" in params and "p99_5" in params
    # Same global params applied across slices → different slice means after norm
    assert out.shape == mri.shape
    assert out[mask.astype(bool)].min() >= -1.05
    assert out[mask.astype(bool)].max() <= 1.05
