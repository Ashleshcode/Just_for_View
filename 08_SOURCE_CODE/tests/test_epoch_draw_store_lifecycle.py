"""Regression tests for native-patch epoch draw-store rotation + metrics."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from synthrad_sct.data.native_patch_dataset import NativePatchTrainDataset
from synthrad_sct.data.native_volume_store import NativeVolumeRecord
from synthrad_sct.data.patch_sampling import (
    DRAWS_PER_EPOCH,
    NativePatchEpochSampler,
    PatchDraw,
    build_epoch_patient_sequence,
)
from synthrad_sct.training.epoch_draw_store_lifecycle import (
    DrawStoreLifecycleError,
    append_epoch_metrics,
    assert_ready_for_new_epoch_store,
    close_memmap,
    create_write_memmap,
    delete_draw_store_file,
    draw_store_path,
    finalize_completed_epoch_draw_store,
    list_draw_stores,
    read_metric_epochs,
)


def _fake_volume(pid: str) -> NativeVolumeRecord:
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


def _ids() -> list[str]:
    return [f"P{i:03d}" for i in range(110)]


def test_frozen_8750_allocation_still_exact():
    seq, quota = build_epoch_patient_sequence(_ids(), epoch=0, base_seed=42)
    assert len(seq) == DRAWS_PER_EPOCH == 8750
    assert sum(1 for v in quota.values() if v == 80) == 60
    assert sum(1 for v in quota.values() if v == 79) == 50


def test_successful_cleanup_deletes_only_completed_store(tmp_path: Path):
    store_dir = tmp_path / "epoch_draw_store"
    unrelated = tmp_path / "checkpoints"
    unrelated.mkdir()
    keep = unrelated / "best_monitor.pt"
    keep.write_bytes(b"ckpt")

    ids = _ids()
    sampler = NativePatchEpochSampler(
        train_patient_ids=ids,
        get_volume=_fake_volume,
        base_seed=42,
        augmentation={"enabled": False},
        draw_store_dir=store_dir,
        keep_arrays_in_memory=False,
    )
    draws, stats = sampler.sample_epoch(0, max_draws=8)
    assert stats.draw_store_path is not None
    store = Path(stats.draw_store_path)
    assert store.is_file()
    ds = NativePatchTrainDataset(draws, allow_partial=True)
    # Touch one item to open reader path
    _ = ds[0]
    finalize_completed_epoch_draw_store(store_path=store, dataset=ds, loader=None)
    assert not store.exists()
    assert list_draw_stores(store_dir) == []
    assert keep.is_file()  # unrelated artifact untouched


def test_failed_epoch_retains_draw_store(tmp_path: Path):
    store_dir = tmp_path / "epoch_draw_store"
    sampler = NativePatchEpochSampler(
        train_patient_ids=_ids(),
        get_volume=_fake_volume,
        base_seed=42,
        augmentation={"enabled": False},
        draw_store_dir=store_dir,
        keep_arrays_in_memory=False,
    )
    draws, stats = sampler.sample_epoch(1, max_draws=6)
    store = Path(stats.draw_store_path)
    assert store.is_file()
    # Simulate interrupted epoch: do NOT call finalize.
    ds = NativePatchTrainDataset(draws, allow_partial=True)
    ds.close_draw_store()
    assert store.is_file()
    with pytest.raises(DrawStoreLifecycleError, match="prior store"):
        assert_ready_for_new_epoch_store(store_dir)


def test_memmap_released_before_deletion(tmp_path: Path):
    path = draw_store_path(tmp_path, 2)
    mm = create_write_memmap(path, 4)
    mm[0, 0] = 1.0
    close_memmap(mm)
    delete_draw_store_file(path)
    assert not path.exists()


def test_cleanup_failure_blocks_next_epoch(tmp_path: Path):
    store_dir = tmp_path / "epoch_draw_store"
    leftover = draw_store_path(store_dir, 0)
    leftover.parent.mkdir(parents=True, exist_ok=True)
    leftover.write_bytes(b"not-a-real-npy-but-present")
    with pytest.raises(DrawStoreLifecycleError, match="Refusing to create"):
        assert_ready_for_new_epoch_store(store_dir)
    with pytest.raises(DrawStoreLifecycleError):
        create_write_memmap(draw_store_path(store_dir, 1), 2)


def test_metrics_appended_flushed_once_per_epoch(tmp_path: Path):
    run_dir = tmp_path / "run"
    append_epoch_metrics(
        run_dir,
        {
            "epoch": 0,
            "train_loss_mean": 1.0,
            "native_patch_monitor_mae_hu": 50.0,
            "native_patch_monitor_ssim": 0.9,
            "sampler_digest": "abc",
        },
    )
    append_epoch_metrics(
        run_dir,
        {
            "epoch": 0,  # duplicate — should not double-write
            "train_loss_mean": 1.0,
            "native_patch_monitor_mae_hu": 50.0,
        },
    )
    append_epoch_metrics(
        run_dir,
        {
            "epoch": 1,
            "train_loss_mean": 0.9,
            "native_patch_monitor_mae_hu": 49.0,
            "sampler_digest": "def",
        },
    )
    assert read_metric_epochs(run_dir) == [0, 1]
    csv_text = (run_dir / "metrics" / "train_val_epoch.csv").read_text(encoding="utf-8")
    assert csv_text.count("\n") == 3  # header + 2 rows
    jsonl = (run_dir / "metrics" / "train_val_epoch.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(jsonl) == 2
    assert "native_patch_monitor_mae_hu" in csv_text
    assert "Protocol A" not in csv_text


def test_incomplete_epoch_has_no_metrics_record(tmp_path: Path):
    run_dir = tmp_path / "run"
    # No append → empty
    assert read_metric_epochs(run_dir) == []
    store_dir = run_dir / "epoch_draw_store"
    sampler = NativePatchEpochSampler(
        train_patient_ids=_ids(),
        get_volume=_fake_volume,
        base_seed=42,
        augmentation={"enabled": False},
        draw_store_dir=store_dir,
        keep_arrays_in_memory=False,
    )
    _draws, stats = sampler.sample_epoch(0, max_draws=4)
    assert Path(stats.draw_store_path).is_file()
    # Interrupted before append_epoch_metrics
    assert read_metric_epochs(run_dir) == []


def test_repeated_cleanup_does_not_delete_unrelated(tmp_path: Path):
    store_dir = tmp_path / "epoch_draw_store"
    other = tmp_path / "patient_quota_assignment_epoch_0000.json"
    other.write_text("{}", encoding="utf-8")
    path = draw_store_path(store_dir, 3)
    mm = create_write_memmap(path, 2)
    close_memmap(mm)
    draw = PatchDraw(
        patient_id="P000",
        z=0,
        y0=0,
        x0=0,
        body_frac=0.1,
        padded=False,
        store_path=str(path),
        store_index=0,
    )
    # Fill slot 0 so dataset can open
    mm2 = np.load(path, mmap_mode="r+")
    mm2[0] = 0
    close_memmap(mm2)
    ds = NativePatchTrainDataset([draw], allow_partial=True)
    finalize_completed_epoch_draw_store(store_path=path, dataset=ds, loader=None)
    # Idempotent second cleanup
    finalize_completed_epoch_draw_store(store_path=path, dataset=None, loader=None)
    assert not path.exists()
    assert other.is_file()


def test_dataset_close_releases_handle_for_delete(tmp_path: Path):
    store_dir = tmp_path / "epoch_draw_store"
    sampler = NativePatchEpochSampler(
        train_patient_ids=_ids(),
        get_volume=_fake_volume,
        base_seed=42,
        augmentation={"enabled": False},
        draw_store_dir=store_dir,
        keep_arrays_in_memory=False,
    )
    draws, stats = sampler.sample_epoch(0, max_draws=4)
    path = Path(stats.draw_store_path)
    ds = NativePatchTrainDataset(draws, allow_partial=True)
    assert ds._store_mm is not None
    ds.close_draw_store()
    assert ds._store_mm is None
    delete_draw_store_file(path)
    assert not path.exists()
