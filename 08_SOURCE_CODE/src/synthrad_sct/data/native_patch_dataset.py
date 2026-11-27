"""Torch datasets for native-patch training / fixed-val monitoring."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from synthrad_sct.data.patch_padding import extract_native_patch
from synthrad_sct.data.patch_sampling import (
    DRAWS_PER_EPOCH,
    NativePatchEpochSampler,
    PatchDraw,
)


class NativePatchTrainDataset(Dataset):
    """One epoch of draws for DataLoader consumption.

    Patch tensors may be disk-backed via a single shared read memmap so a full
    8750-draw epoch does not retain ~8 GiB of float32 patches in RSS. Call
    :meth:`close_draw_store` before deleting the underlying ``.npy`` on Windows.
    """

    def __init__(self, draws: Sequence[PatchDraw], *, allow_partial: bool = False):
        if not allow_partial and len(draws) != DRAWS_PER_EPOCH:
            raise ValueError(f"expected {DRAWS_PER_EPOCH} draws, got {len(draws)}")
        if len(draws) == 0:
            raise ValueError("empty draw list")
        self.draws = list(draws)
        self._store_mm: np.ndarray | None = None
        self.draw_store_path: Path | None = None
        store_paths = {d.store_path for d in self.draws if d.store_path}
        if len(store_paths) > 1:
            raise ValueError(f"draws reference multiple store paths: {store_paths}")
        if len(store_paths) == 1:
            self.draw_store_path = Path(next(iter(store_paths)))
            self._store_mm = np.load(self.draw_store_path, mmap_mode="r")

    def close_draw_store(self) -> None:
        """Release the shared read memmap and clear per-draw store references."""
        from synthrad_sct.training.epoch_draw_store_lifecycle import close_memmap

        if self._store_mm is not None:
            close_memmap(self._store_mm)
            self._store_mm = None
        for d in self.draws:
            d.store_path = None
            d.store_index = -1

    def __len__(self) -> int:
        return len(self.draws)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        d = self.draws[idx]
        mr, ct, body, valid = d.arrays(store_mm=self._store_mm)
        return {
            "mr": torch.from_numpy(np.asarray(mr, dtype=np.float32)[None].copy()),
            "ct": torch.from_numpy(np.asarray(ct, dtype=np.float32)[None].copy()),
            "mask": torch.from_numpy(np.asarray(body, dtype=np.float32)[None].copy()),
            "valid_mask": torch.from_numpy(np.asarray(valid, dtype=np.float32)[None].copy()),
            "patient_id": d.patient_id,
            "slice_index": int(d.z),
            "y0": int(d.y0),
            "x0": int(d.x0),
            "body_frac": float(d.body_frac),
            "padded": bool(d.padded),
        }


def build_train_epoch_dataset(
    *,
    train_patient_ids: Sequence[str],
    get_volume: Callable[[str], Any],
    epoch: int,
    base_seed: int = 42,
    augmentation: dict[str, Any] | None = None,
    forbidden_ids: set[str] | None = None,
    max_draws: int | None = None,
    draw_store_dir: str | Path | None = None,
    keep_arrays_in_memory: bool = False,
) -> tuple[NativePatchTrainDataset, Any]:
    sampler = NativePatchEpochSampler(
        train_patient_ids=train_patient_ids,
        get_volume=get_volume,
        base_seed=base_seed,
        augmentation=augmentation,
        forbidden_ids=forbidden_ids,
        draw_store_dir=draw_store_dir,
        keep_arrays_in_memory=keep_arrays_in_memory,
    )
    draws, stats = sampler.sample_epoch(epoch, max_draws=max_draws)
    return NativePatchTrainDataset(draws, allow_partial=max_draws is not None), stats


class NativePatchValDataset(Dataset):
    """Fixed catalogue patches; no augmentation."""

    def __init__(
        self,
        catalogue: dict[str, Any],
        get_volume: Callable[[str], Any],
    ):
        self.entries = list(catalogue["entries"])
        self.get_volume = get_volume
        if not self.entries:
            raise ValueError("empty validation catalogue")

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        e = self.entries[idx]
        vol = self.get_volume(str(e["patient_id"]))
        z = int(e["z"])
        out = extract_native_patch(
            np.asarray(vol.mr[z]),
            np.asarray(vol.ct[z]),
            np.asarray(vol.mask[z]),
            (int(e["y0"]), int(e["x0"])),
            patch_size=int(e.get("patch_size", 256)),
        )
        return {
            "mr": torch.from_numpy(out["mr"][None].copy()),
            "ct": torch.from_numpy(out["ct"][None].copy()),
            "mask": torch.from_numpy(out["body_mask"][None].copy()),
            "valid_mask": torch.from_numpy(out["valid_mask"][None].copy()),
            "patient_id": str(e["patient_id"]),
            "slice_index": z,
            "y0": int(e["y0"]),
            "x0": int(e["x0"]),
        }
