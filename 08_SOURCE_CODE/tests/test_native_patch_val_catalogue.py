"""Phase 5: fixed validation catalogue tests (synthetic volumes)."""

from __future__ import annotations

import numpy as np

from synthrad_sct.data.native_patch_val_catalogue import build_val_catalogue, catalogue_hash
from synthrad_sct.data.native_volume_store import NativeVolumeRecord


def _fake_vol(pid: str, h: int = 280, w: int = 260) -> NativeVolumeRecord:
    z = 6
    mr = np.zeros((z, h, w), np.float32)
    ct = np.zeros((z, h, w), np.float32)
    mask = np.zeros((z, h, w), np.float32)
    mask[:, h // 5 : 4 * h // 5, w // 5 : 4 * w // 5] = 1
    return NativeVolumeRecord(
        patient_id=pid,
        mr=mr,
        ct=ct,
        mask=mask,
        geometry={"spacing": (1, 1, 3)},
        normalization={"method": "robust_percentile", "p0_5": 0, "p99_5": 1},
        retained_indices=list(range(z)),
        original_volume_shape=(z, h, w),
        spacing_xyz=(1.0, 1.0, 3.0),
    )


def test_catalogue_determinism_and_counts():
    ids = [f"V{i:02d}" for i in range(3)]
    store = {pid: _fake_vol(pid) for pid in ids}

    def get(pid):
        return store[pid]

    a = build_val_catalogue(ids, get, base_seed=42, n_patches=32)
    b = build_val_catalogue(ids, get, base_seed=42, n_patches=32)
    assert a["catalogue_sha256"] == b["catalogue_sha256"]
    assert a["n_patches_total"] == 3 * 32
    assert catalogue_hash(a["entries"]) == a["catalogue_sha256"]
    # No leakage of other IDs
    assert {e["patient_id"] for e in a["entries"]} == set(ids)
