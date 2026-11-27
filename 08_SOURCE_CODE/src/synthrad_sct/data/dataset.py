"""Paired NPZ slice dataset for Pix2Pix training / validation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from synthrad_sct.data.neighbour_mri import neighbour_offsets, resolve_neighbour_z
from synthrad_sct.data.transforms import PairedAugmentor


class SliceDataset(Dataset):
    """Lossless paired NPZ slice dataset. MRI/CT/mask are never shuffled separately.

    Parameters
    ----------
    mri_neighbour_radius:
        ``0`` (default) — single-slice MRI ``[1, H, W]`` (frozen V1 behaviour).
        ``1`` — three-channel stack ``[z-1, z, z+1]`` as ``[3, H, W]``.
    """

    def __init__(
        self,
        index_path: str | Path,
        *,
        patient_ids: set[str] | list[str] | None = None,
        augmentation: dict[str, Any] | None = None,
        seed: int = 42,
        mri_neighbour_radius: int = 0,
    ):
        records = json.loads(Path(index_path).read_text(encoding="utf-8"))
        if patient_ids is not None:
            allowed = set(patient_ids)
            records = [r for r in records if r["patient_id"] in allowed]
        self.records = records
        self.mri_neighbour_radius = int(mri_neighbour_radius)
        if self.mri_neighbour_radius < 0:
            raise ValueError(f"mri_neighbour_radius must be >= 0, got {self.mri_neighbour_radius}")
        self._offsets = neighbour_offsets(self.mri_neighbour_radius)
        self.mri_input_channels = len(self._offsets)

        # (patient_id, slice_index) → index row. Built only from eligible records.
        self._rec_by_pz: dict[tuple[str, int], dict[str, Any]] = {}
        self._zs_by_patient: dict[str, list[int]] = {}
        for row in self.records:
            pid = str(row["patient_id"])
            z = int(row["slice_index"])
            key = (pid, z)
            if key in self._rec_by_pz:
                raise ValueError(f"duplicate index entry for patient_id={pid!r} slice_index={z}")
            self._rec_by_pz[key] = row
            self._zs_by_patient.setdefault(pid, []).append(z)
        for pid, zs in self._zs_by_patient.items():
            self._zs_by_patient[pid] = sorted(zs)

        self.augmentor = PairedAugmentor(augmentation or {"enabled": False}, rng=np.random.default_rng(seed))

    def __len__(self) -> int:
        return len(self.records)

    @staticmethod
    def _load_npz_arrays(path: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"NPZ slice file not found: {path}")
        try:
            data = np.load(path)
            mr = data["mr"].astype(np.float32)
            ct = data["ct"].astype(np.float32)
            mask = data["mask"].astype(np.float32)
        except Exception as exc:  # noqa: BLE001 — surface corrupt/missing keys clearly
            raise RuntimeError(f"failed to read NPZ slice arrays from {path}: {exc}") from exc
        return mr, ct, mask

    def _resolve_row(self, patient_id: str, z: int, *, role: str) -> dict[str, Any]:
        key = (patient_id, int(z))
        row = self._rec_by_pz.get(key)
        if row is None:
            raise KeyError(
                f"no index record for {role}: patient_id={patient_id!r} slice_index={z}. "
                "Refusing to substitute another patient or list neighbour."
            )
        if str(row["patient_id"]) != patient_id:
            raise RuntimeError(
                f"patient_id mismatch for {role}: expected {patient_id!r}, "
                f"got {row['patient_id']!r} at slice_index={z}"
            )
        return row

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.records[idx]
        patient_id = str(row["patient_id"])
        z_center = int(row["slice_index"])
        retained = self._zs_by_patient[patient_id]

        central_row = self._resolve_row(patient_id, z_center, role="central")
        _, ct, mask = self._load_npz_arrays(central_row["path"])

        mr_planes: list[np.ndarray] = []
        for delta in self._offsets:
            z_src = resolve_neighbour_z(z_center, delta, retained)
            src_row = self._resolve_row(patient_id, z_src, role=f"mri_delta_{delta}")
            mr_plane, _, _ = self._load_npz_arrays(src_row["path"])
            mr_planes.append(mr_plane)

        if self.mri_neighbour_radius == 0:
            mr_2d, ct, mask = self.augmentor(mr_planes[0], ct, mask)
            mr = mr_2d[None].copy()
        else:
            planes, ct, mask = self.augmentor.apply_synced(mr_planes, ct, mask)
            mr = np.stack(planes, axis=0).copy()

        return {
            "mr": torch.from_numpy(mr.astype(np.float32, copy=False)),
            "ct": torch.from_numpy(ct[None].copy()),
            "mask": torch.from_numpy(mask[None].copy()),
            "patient_id": patient_id,
            "slice_index": z_center,
        }

    @property
    def patient_ids(self) -> list[str]:
        return sorted({r["patient_id"] for r in self.records})
