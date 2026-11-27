"""Phase 3: native volume store / spacing / LRU tests."""

from __future__ import annotations

import numpy as np
import pytest

from synthrad_sct.data.native_volume_store import (
    NativeVolumeLRU,
    NativeVolumeRecord,
    assert_inplane_spacing_1mm,
    sitk_spacing_xyz,
)


def test_spacing_guard_fail_closed():
    geo = {"spacing": (0.977, 1.0, 3.0)}
    with pytest.raises(ValueError, match="in-plane spacing"):
        assert_inplane_spacing_1mm(geo)
    geo_ok = {"spacing": (1.0, 1.0, 3.0)}
    assert_inplane_spacing_1mm(geo_ok)
    assert sitk_spacing_xyz(geo_ok) == (1.0, 1.0, 3.0)


def test_spacing_atol():
    geo = {"spacing": (1.0 + 5e-5, 1.0 - 5e-5, 3.0)}
    assert_inplane_spacing_1mm(geo)
    geo_bad = {"spacing": (1.0 + 2e-4, 1.0, 3.0)}
    with pytest.raises(ValueError):
        assert_inplane_spacing_1mm(geo_bad)


def test_lru_eviction_and_stats(tmp_path):
    created = []

    def loader(pid: str):
        created.append(pid)
        return NativeVolumeRecord(
            patient_id=pid,
            mr=np.zeros((2, 8, 8), np.float32),
            ct=np.zeros((2, 8, 8), np.float32),
            mask=np.ones((2, 8, 8), np.float32),
            geometry={"spacing": (1, 1, 3)},
            normalization={"method": "robust_percentile"},
            retained_indices=[0, 1],
            original_volume_shape=(2, 8, 8),
            spacing_xyz=(1.0, 1.0, 3.0),
        )

    lru = NativeVolumeLRU(2, loader=loader)
    lru.get("A")
    lru.get("B")
    lru.get("C")  # evicts A
    assert lru.stats()["evictions"] == 1
    lru.get("A")  # miss again
    assert "A" in created
    assert lru.stats()["misses"] >= 3
