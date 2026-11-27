import numpy as np

from synthrad_sct.inference.volume_inference import stack_slices_to_volume


def test_slice_stacking_restores_volume():
    vol = np.arange(3 * 4 * 5, dtype=np.float32).reshape(3, 4, 5)
    preds = {z: vol[z] for z in range(3)}
    out = stack_slices_to_volume(preds, vol.shape)
    assert np.allclose(out, vol)
