"""Training-slice data for the refinement heads (frozen V1 256x256 NPZ slices).

Same NPZ slices, normalisation and paired augmentation settings as the V1
training protocol. Augmentation randomness is derived per item from
``(seed, epoch, index)`` so it is reproducible and independent of DataLoader
worker scheduling. No bone-centred oversampling: every epoch visits every
training slice exactly once in a seed-specific order.

Bone-core target
----------------
Each item also carries ``core`` [1, H, W]: the *native* reference bone-core
slice ``core[z]`` (``z`` = NPZ ``slice_index``) nearest-resized to the NPZ
slice shape and warped with exactly the same sampled geometric augmentation
as MRI/CT/outline (nearest interpolation). Cores are precomputed once by the
Stage-1 mask audit (training patients only) and read through a
:class:`CoreTargetStore`.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

import numpy as np
import torch
from skimage.transform import resize
from torch.utils.data import Dataset, Sampler

from synthrad_sct.bone_core_refinement.safety import assert_patient_id_allowed, assert_path_allowed
from synthrad_sct.data.dataset import SliceDataset
from synthrad_sct.data.transforms import PairedAugmentor


def nearest_resize_2d(arr: np.ndarray, shape_yx: tuple[int, int]) -> np.ndarray:
    """Nearest-neighbour resize of a 2D bool/float array (centre-aligned, no anti-aliasing)."""
    a = np.asarray(arr)
    if tuple(a.shape) == tuple(shape_yx):
        return a.astype(np.float32)
    out = resize(a.astype(np.float32), tuple(shape_yx), order=0, preserve_range=True, anti_aliasing=False)
    return (out > 0.5).astype(np.float32)


class CoreTargetStore:
    """Native bone-core targets keyed by patient id.

    ``source`` is either a mapping ``pid -> bool array [z, y, x]`` (tests / small
    data) or a directory holding ``<pid>.npy`` files (opened memory-mapped, so
    the store is cheap to pickle into DataLoader workers).
    """

    def __init__(self, source: Mapping[str, np.ndarray] | str | Path):
        if isinstance(source, (str, Path)):
            self._dir: Path | None = Path(source)
            self._mem: dict[str, np.ndarray] | None = None
        else:
            self._dir = None
            self._mem = {str(k): np.asarray(v) for k, v in source.items()}
        self._open: dict[str, np.ndarray] = {}

    def __getstate__(self):  # never ship opened memmaps to workers
        d = dict(self.__dict__)
        d["_open"] = {}
        return d

    def patient_ids(self) -> list[str]:
        if self._mem is not None:
            return sorted(self._mem)
        return sorted(p.stem for p in self._dir.glob("*.npy"))  # type: ignore[union-attr]

    def get(self, pid: str) -> np.ndarray:
        pid = assert_patient_id_allowed(str(pid))
        if self._mem is not None:
            if pid not in self._mem:
                raise KeyError(f"no native core target for patient {pid}")
            return self._mem[pid]
        if pid not in self._open:
            f = self._dir / f"{pid}.npy"  # type: ignore[operator]
            if not f.is_file():
                raise KeyError(f"no native core target file for patient {pid}: {f}")
            self._open[pid] = np.load(f, mmap_mode="r")
        return self._open[pid]

    def slice(self, pid: str, z: int) -> np.ndarray:
        vol = self.get(pid)
        if not (0 <= int(z) < vol.shape[0]):
            raise IndexError(f"{pid}: slice_index {z} outside native core volume {vol.shape}")
        return np.asarray(vol[int(z)])


class RefinementSliceDataset(Dataset):
    """Items are addressed by ``key = epoch * N + index``."""

    def __init__(
        self,
        records: Sequence[Mapping[str, Any]],
        *,
        augmentation: Mapping[str, Any],
        seed: int,
        core_store: CoreTargetStore | None = None,
    ):
        self.records = [dict(r) for r in records]
        for r in self.records:
            assert_patient_id_allowed(r["patient_id"])
            assert_path_allowed(r["path"], role="slice")
        self.n = len(self.records)
        self.augmentation = dict(augmentation)
        self.seed = int(seed)
        self.core_store = core_store

    def __len__(self) -> int:
        return self.n

    def item_rng(self, epoch: int, index: int) -> np.random.Generator:
        return np.random.default_rng([self.seed, int(epoch), int(index)])

    def load(self, index: int, epoch: int | None) -> dict[str, Any]:
        row = self.records[index]
        mr, ct, mask = SliceDataset._load_npz_arrays(row["path"])
        core = None
        if self.core_store is not None:
            core = nearest_resize_2d(self.core_store.slice(row["patient_id"], int(row["slice_index"])), mr.shape)
        if epoch is not None and self.augmentation.get("enabled", False):
            aug = PairedAugmentor(self.augmentation, rng=self.item_rng(epoch, index))
            geom = aug._sample_geom(mr.shape[0], mr.shape[1])  # one draw, same stream order as PairedAugmentor.__call__
            mr, ct, mask = aug._apply_geom_2d(mr, ct, mask, geom)
            if core is not None:
                _, _, core = aug._apply_geom_2d(core, core, core, geom)  # third plane is nearest-interpolated
                core = (core > 0.5).astype(np.float32)
        item = {
            "mr": torch.from_numpy(np.ascontiguousarray(mr, dtype=np.float32)[None]),
            "ct": torch.from_numpy(np.ascontiguousarray(ct, dtype=np.float32)[None]),
            "mask": torch.from_numpy(np.ascontiguousarray(mask, dtype=np.float32)[None]),
            "patient_id": str(row["patient_id"]),
            "slice_index": int(row["slice_index"]),
            "index": int(index),
        }
        if core is not None:
            item["core"] = torch.from_numpy(np.ascontiguousarray(core, dtype=np.float32)[None])
        return item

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
    out = {
        "mr": torch.stack([b["mr"] for b in batch]),
        "ct": torch.stack([b["ct"] for b in batch]),
        "mask": torch.stack([b["mask"] for b in batch]),
        "patient_id": [b["patient_id"] for b in batch],
        "slice_index": [b["slice_index"] for b in batch],
        "index": [b["index"] for b in batch],
    }
    if all("core" in b for b in batch):
        out["core"] = torch.stack([b["core"] for b in batch])
    return out
