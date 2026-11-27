"""Phase 4 + host-RAM repair: patient-balanced / memory-bounded sampler tests."""

from __future__ import annotations

import tracemalloc

import numpy as np
import pytest

from synthrad_sct.data.patch_padding import (
    DEFAULT_PATCH_SIZE,
    HALO,
    MIN_PATCH_BODY_FRACTION,
    legal_origin_bounds,
)
from synthrad_sct.data.patch_sampling import (
    DRAWS_PER_EPOCH,
    N_QUOTA_79,
    N_QUOTA_80,
    EligibleOriginIndex,
    build_eligible_origin_index,
    build_epoch_patient_sequence,
    epoch_rng,
    exhaustive_eligible_origins_reference,
    legal_origins_for_slice,
    sample_uniform_origin,
    stream_seed,
    verify_train_slice_count,
)


def test_stream_seed_and_quotas():
    assert stream_seed(42) == 42 ^ 0x4E415450
    ids = [f"P{i:03d}" for i in range(110)]
    seq, quota = build_epoch_patient_sequence(ids, epoch=0, base_seed=42)
    assert len(seq) == DRAWS_PER_EPOCH
    assert sum(1 for v in quota.values() if v == 80) == N_QUOTA_80
    assert sum(1 for v in quota.values() if v == 79) == N_QUOTA_79
    assert sum(quota.values()) == DRAWS_PER_EPOCH
    seq2, quota2 = build_epoch_patient_sequence(ids, epoch=0, base_seed=42)
    assert seq == seq2
    assert quota == quota2
    seq3, _ = build_epoch_patient_sequence(ids, epoch=1, base_seed=42)
    assert seq != seq3


def test_verify_train_slice_count_gate():
    train = [f"P{i}" for i in range(110)]
    idx = [{"patient_id": pid, "slice_index": j} for pid in train for j in range(79)]
    with pytest.raises(ValueError, match="8750"):
        verify_train_slice_count(idx, train)
    extra = 8750 - len(idx)
    for k in range(extra):
        idx.append({"patient_id": train[k % 110], "slice_index": 1000 + k})
    assert verify_train_slice_count(idx, train) == 8750


def test_legal_origins_include_halo_overhang_and_body_frac():
    body = np.zeros((300, 300), dtype=np.float32)
    body[50:250, 50:250] = 1
    elig = legal_origins_for_slice(body)
    assert any(y0 < 0 or x0 < 0 for y0, x0 in elig)
    (ymin, ymax), (xmin, xmax) = legal_origin_bounds(300, 300)
    assert all(ymin <= y0 <= ymax and xmin <= x0 <= xmax for y0, x0 in elig)
    assert legal_origins_for_slice(np.zeros((300, 300), np.float32)) == []


def test_no_val_test_in_sequence():
    ids = [f"P{i:03d}" for i in range(110)]
    seq, _ = build_epoch_patient_sequence(ids, 0)
    assert set(seq) <= set(ids)


def _small_body(h: int = 40, w: int = 48) -> np.ndarray:
    """Synthetic body small enough for exhaustive O(HW) reference."""
    body = np.zeros((h, w), dtype=np.float32)
    body[8:32, 10:38] = 1.0
    return body


def test_compact_index_matches_exhaustive_reference():
    body = _small_body()
    # Use smaller patch so many origins fit on tiny FOV.
    idx = build_eligible_origin_index(body, patch_size=16, halo=8, min_body_fraction=0.05)
    ref = exhaustive_eligible_origins_reference(
        body, patch_size=16, halo=8, min_body_fraction=0.05
    )
    assert idx.to_list() == ref
    assert set(idx.to_list()) == set(ref)
    (ymin, ymax), (xmin, xmax) = legal_origin_bounds(body.shape[0], body.shape[1], patch_size=16, halo=8)
    assert all(ymin <= y <= ymax and xmin <= x <= xmax for y, x in ref)


def test_legal_ranges_and_boundary_overhang_compact():
    body = np.zeros((64, 80), dtype=np.float32)
    body[:, :] = 1.0
    idx = build_eligible_origin_index(body, patch_size=32, halo=16, min_body_fraction=0.05)
    elig = idx.to_list()
    assert elig
    assert any(y0 < 0 or x0 < 0 for y0, x0 in elig)
    (ymin, ymax), (xmin, xmax) = legal_origin_bounds(64, 80, patch_size=32, halo=16)
    assert all(ymin <= y <= ymax and xmin <= x <= xmax for y, x in elig)
    # Overhang past far edge also possible
    assert any(y0 + 32 > 64 or x0 + 32 > 80 for y0, x0 in elig)


def test_body_fraction_denominator_65536_for_patch_256():
    assert DEFAULT_PATCH_SIZE == 256
    assert abs(MIN_PATCH_BODY_FRACTION * (256 * 256) - 0.05 * 65536) < 1e-9
    body = np.zeros((300, 300), dtype=np.float32)
    body[100:180, 100:180] = 1.0
    idx = build_eligible_origin_index(body)
    assert idx.denominator == 65536
    # Spot-check: every listed origin meets threshold with denom 65536
    for y0, x0 in idx.to_list()[:: max(1, idx.total // 20)]:
        ys0, ys1 = max(0, y0), min(300, y0 + 256)
        xs0, xs1 = max(0, x0), min(300, x0 + 256)
        s = float(body[ys0:ys1, xs0:xs1].sum())
        assert s / 65536.0 >= MIN_PATCH_BODY_FRACTION - 1e-12


def test_same_seed_same_origin_sequence_and_with_replacement():
    body = _small_body(50, 60)
    idx = build_eligible_origin_index(body, patch_size=16, halo=8, min_body_fraction=0.05)
    assert idx.total > 5
    rng_a = epoch_rng(42, 0)
    rng_b = epoch_rng(42, 0)
    seq_a = [sample_uniform_origin(idx, rng_a) for _ in range(40)]
    seq_b = [sample_uniform_origin(idx, rng_b) for _ in range(40)]
    assert seq_a == seq_b
    # With replacement: many draws into a small eligible set must collide.
    rng_c = np.random.default_rng(7)
    many = [sample_uniform_origin(idx, rng_c) for _ in range(idx.total * 3)]
    assert len(many) > len(set(many))


def test_empirical_uniformity_small_mask():
    # Hand-built CSR index with a known small eligible set.
    row_counts = np.array([2, 0, 3], dtype=np.int32)
    flat_x = np.array([0, 1, 5, 6, 7], dtype=np.int32)
    row_ends = np.cumsum(row_counts, dtype=np.int64)
    idx = EligibleOriginIndex(
        y_min=0,
        x_min=0,
        n_y=3,
        n_x=8,
        row_counts=row_counts,
        row_ends=row_ends,
        flat_x=flat_x,
        total=5,
        patch_size=16,
        min_body_fraction=0.05,
    )
    assert idx.to_list() == [(0, 0), (0, 1), (2, 5), (2, 6), (2, 7)]
    rng = np.random.default_rng(0)
    n = 20_000
    counts = {o: 0 for o in idx.to_list()}
    for _ in range(n):
        o = sample_uniform_origin(idx, rng)
        assert o is not None
        counts[o] += 1
    freqs = np.array(list(counts.values()), dtype=np.float64) / n
    expected = 1.0 / idx.total
    assert np.all(np.abs(freqs - expected) < 0.02)


def test_slice_below_256_and_few_or_no_eligible():
    tiny = np.zeros((120, 90), dtype=np.float32)
    tiny[40:80, 30:60] = 1.0
    idx = build_eligible_origin_index(tiny)  # patch 256 on FOV < 256
    (ymin, ymax), (xmin, xmax) = legal_origin_bounds(120, 90)
    assert ymin == -HALO
    assert all(ymin <= y <= ymax and xmin <= x <= xmax for y, x in idx.to_list())
    # Few eligible: thin body
    thin = np.zeros((200, 200), dtype=np.float32)
    thin[90:100, 90:100] = 1.0
    few = build_eligible_origin_index(thin, patch_size=64, halo=16, min_body_fraction=0.05)
    assert few.total >= 0
    # None eligible
    empty = build_eligible_origin_index(np.zeros((200, 200), np.float32), patch_size=64, halo=16)
    assert empty.total == 0
    assert sample_uniform_origin(empty, np.random.default_rng(0)) is None
    assert empty.to_list() == []


def test_memory_not_linear_in_draw_count():
    """Sampling many times from one index must not allocate O(draws) origin lists."""
    body = np.zeros((180, 220), dtype=np.float32)
    body[20:160, 30:190] = 1.0
    idx = build_eligible_origin_index(body, patch_size=64, halo=16, min_body_fraction=0.05)
    assert idx.total > 100
    rng = np.random.default_rng(1)
    tracemalloc.start()
    baseline = tracemalloc.get_traced_memory()[1]
    for n_draws in (500, 5000):
        for _ in range(n_draws):
            sample_uniform_origin(idx, rng)
        peak = tracemalloc.get_traced_memory()[1]
        # Peak growth vs baseline should stay well below storing n_draws coordinate pairs.
        growth = peak - baseline
        assert growth < 2_000_000, f"unexpected growth {growth} bytes after {n_draws} draws"
    tracemalloc.stop()


def test_index_sample_covers_only_eligible_set():
    body = _small_body(45, 55)
    idx = build_eligible_origin_index(body, patch_size=16, halo=8, min_body_fraction=0.05)
    elig = set(idx.to_list())
    rng = np.random.default_rng(123)
    for _ in range(300):
        o = sample_uniform_origin(idx, rng)
        assert o in elig


def test_disk_backed_epoch_draws_production_path(tmp_path):
    """Production sampler path with memmap store (bounded draws, 110 fake patients)."""
    from synthrad_sct.data.native_volume_store import NativeVolumeRecord
    from synthrad_sct.data.native_patch_dataset import NativePatchTrainDataset
    from synthrad_sct.data.patch_sampling import NativePatchEpochSampler

    ids = [f"P{i:03d}" for i in range(110)]

    def get_volume(pid: str) -> NativeVolumeRecord:
        # FOV and body large enough that body_frac can exceed 0.05 for patch 256.
        z, y, x = 4, 320, 320
        mr = np.zeros((z, y, x), dtype=np.float32)
        ct = np.zeros((z, y, x), dtype=np.float32)
        mask = np.zeros((z, y, x), dtype=np.float32)
        mask[:, 40:280, 40:280] = 1.0
        return NativeVolumeRecord(
            patient_id=pid,
            mr=mr,
            ct=ct,
            mask=mask,
            geometry={},
            normalization={},
            retained_indices=list(range(z)),
            original_volume_shape=(z, y, x),
            spacing_xyz=(1.0, 1.0, 3.0),
        )

    sampler = NativePatchEpochSampler(
        train_patient_ids=ids,
        get_volume=get_volume,
        base_seed=42,
        augmentation={"enabled": False},
        draw_store_dir=tmp_path,
        keep_arrays_in_memory=False,
        origin_index_cache_size=8,
    )
    draws, stats = sampler.sample_epoch(0, max_draws=12)
    assert stats.n_draws == 12
    assert draws[0].store_path is not None
    assert draws[0].mr is None
    mr, ct, body, valid = draws[0].arrays()
    assert mr.shape == (256, 256) and ct.shape == body.shape == valid.shape
    ds = NativePatchTrainDataset(draws, allow_partial=True)
    item = ds[0]
    assert item["mr"].shape == (1, 256, 256)
