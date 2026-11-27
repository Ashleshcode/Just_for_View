"""Training-slice data for the refinement heads (frozen V1 256x256 NPZ slices).

Same NPZ slices, normalisation and paired augmentation settings as the V1
training protocol. Augmentation randomness is derived per item from
``(seed, epoch, index)`` so it is reproducible and independent of DataLoader
worker scheduling. No bone-centred oversampling: every epoch visits every
training slice exactly once in a seed-specific order.
"""

from __future__ import annotations

import hashlib
from typing import Any, Iterator, Mapping, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from synthrad_sct.data.dataset import SliceDataset
from synthrad_sct.data.transforms import PairedAugmentor
from synthrad_sct.final_refinement.safety import assert_patient_id_allowed, assert_path_allowed


class RefinementSliceDataset(Dataset):
    """Items are addressed by ``key = epoch * N + index``."""

    def __init__(self, records: Sequence[Mapping[str, Any]], *, augmentation: Mapping[str, Any], seed: int):
        self.records = [dict(r) for r in records]
        for r in self.records:
            assert_patient_id_allowed(r["patient_id"])
            assert_path_allowed(r["path"], role="slice")
        self.n = len(self.records)
        self.augmentation = dict(augmentation)
        self.seed = int(seed)

    def __len__(self) -> int:
        return self.n

    def item_rng(self, epoch: int, index: int) -> np.random.Generator:
        return np.random.default_rng([self.seed, int(epoch), int(index)])

    def load(self, index: int, epoch: int | None) -> dict[str, Any]:
        row = self.records[index]
        mr, ct, mask = SliceDataset._load_npz_arrays(row["path"])
        if epoch is not None and self.augmentation.get("enabled", False):
            aug = PairedAugmentor(self.augmentation, rng=self.item_rng(epoch, index))
            mr, ct, mask = aug(mr, ct, mask)
        return {
            "mr": torch.from_numpy(np.ascontiguousarray(mr, dtype=np.float32)[None]),
            "ct": torch.from_numpy(np.ascontiguousarray(ct, dtype=np.float32)[None]),
            "mask": torch.from_numpy(np.ascontiguousarray(mask, dtype=np.float32)[None]),
            "patient_id": str(row["patient_id"]),
            "slice_index": int(row["slice_index"]),
            "index": int(index),
        }

    def __getitem__(self, key: int) -> dict[str, Any]:
        epoch, index = divmod(int(key), self.n)
        return self.load(index, epoch)


class EpochOrderSampler(Sampler[int]):
    """Seed-specific permutation of all slices for one epoch (full draw budget)."""

    def __init__(self, n: int, *, seed: int):
        self.n = int(n)
        self.seed = int(seed)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def order(self, epoch: int | None = None) -> np.ndarray:
        e = self.epoch if epoch is None else int(epoch)
        return np.random.default_rng([self.seed, e, 7]).permutation(self.n)

    def __iter__(self) -> Iterator[int]:
        for i in self.order():
            yield int(self.epoch * self.n + int(i))

    def __len__(self) -> int:
        return self.n


def order_digest(order: np.ndarray, records: Sequence[Mapping[str, Any]]) -> str:
    h = hashlib.sha256()
    for i in order:
        r = records[int(i)]
        h.update(f"{r['patient_id']}:{int(r['slice_index'])};".encode("utf-8"))
    return h.hexdigest()


def collate(batch: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "mr": torch.stack([b["mr"] for b in batch]),
        "ct": torch.stack([b["ct"] for b in batch]),
        "mask": torch.stack([b["mask"] for b in batch]),
        "patient_id": [b["patient_id"] for b in batch],
        "slice_index": [b["slice_index"] for b in batch],
        "index": [b["index"] for b in batch],
    }
