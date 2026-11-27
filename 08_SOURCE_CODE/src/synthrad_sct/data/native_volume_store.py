"""Native volume loading with spacing guard, memmap cache, and LRU.

Freeze §A — no whole-FOV resize; volume-level MRI norm once per patient.
"""

from __future__ import annotations

import json
import logging
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from synthrad_sct.data.manifest import resolve_data_path
from synthrad_sct.data.mha_io import geometries_match, read_mha, resample_to_reference
from synthrad_sct.data.normalization import normalize_ct, normalize_mri
from synthrad_sct.data.slicing import retained_indices

logger = logging.getLogger(__name__)

INPLANE_SPACING_MM = 1.0
INPLANE_SPACING_ATOL = 1e-4


@dataclass
class NativeVolumeRecord:
    patient_id: str
    mr: np.ndarray
    ct: np.ndarray
    mask: np.ndarray
    geometry: dict[str, Any]
    normalization: dict[str, Any]
    retained_indices: list[int]
    original_volume_shape: tuple[int, int, int]
    spacing_xyz: tuple[float, float, float]
    resampled: bool = False
    cache_path: Path | None = None
    meta: dict[str, Any] = field(default_factory=dict)


def sitk_spacing_xyz(geometry: dict[str, Any]) -> tuple[float, float, float]:
    """SimpleITK spacing is XYZ order."""
    sp = geometry["spacing"]
    if len(sp) != 3:
        raise ValueError(f"spacing must be length 3 XYZ, got {sp}")
    return float(sp[0]), float(sp[1]), float(sp[2])


def assert_inplane_spacing_1mm(geometry: dict[str, Any], *, atol: float = INPLANE_SPACING_ATOL) -> None:
    sx, sy, _sz = sitk_spacing_xyz(geometry)
    if abs(sx - INPLANE_SPACING_MM) > atol or abs(sy - INPLANE_SPACING_MM) > atol:
        raise ValueError(
            f"in-plane spacing must be {INPLANE_SPACING_MM}±{atol} mm (XYZ sx,sy); "
            f"got sx={sx}, sy={sy}. Fail closed — refusing FOV resample."
        )


def load_aligned_native_case(case: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any], bool]:
    """Load MR/CT/mask aligned to CT geometry without in-plane resize."""
    mr, mr_meta = read_mha(resolve_data_path(case["mr_path"]))
    ct, ct_meta = read_mha(resolve_data_path(case["ct_path"]))
    mask, mask_meta = read_mha(resolve_data_path(case["mask_path"]))
    resampled = False
    if mr.shape != ct.shape or mask.shape != ct.shape or not (
        geometries_match(mr_meta, ct_meta) and geometries_match(mask_meta, ct_meta)
    ):
        logger.info("Resampling %s MRI/mask to CT reference geometry", case.get("patient_id"))
        mr, _ = resample_to_reference(mr, mr_meta, ct_meta, is_label=False)
        mask, _ = resample_to_reference(mask, mask_meta, ct_meta, is_label=True)
        resampled = True
    if mr.shape != ct.shape or mask.shape != ct.shape:
        raise ValueError(
            f"Patient {case.get('patient_id')}: shapes still mismatch "
            f"MR{mr.shape} CT{ct.shape} mask{mask.shape}"
        )
    # Arrays are ZYX; spacing check uses CT geometry XYZ.
    assert_inplane_spacing_1mm(ct_meta)
    return mr, ct, mask, ct_meta, resampled


def build_native_volume_record(
    case: dict[str, Any],
    *,
    ct_min_hu: float = -1024.0,
    ct_max_hu: float = 3071.0,
    mri_normalization: str = "robust_percentile",
    min_mask_fraction: float = 0.01,
) -> NativeVolumeRecord:
    patient_id = str(case["patient_id"])
    mr, ct, mask, meta, resampled = load_aligned_native_case(case)
    mr_n, norm = normalize_mri(mr, mask, method=mri_normalization)
    ct_n = normalize_ct(ct, ct_min_hu, ct_max_hu)
    keep = retained_indices(mask, min_mask_fraction)
    shape = tuple(int(x) for x in mr_n.shape)
    if len(shape) != 3:
        raise ValueError(f"expected ZYX volume, got {shape}")
    return NativeVolumeRecord(
        patient_id=patient_id,
        mr=np.asarray(mr_n, dtype=np.float32),
        ct=np.asarray(ct_n, dtype=np.float32),
        mask=(np.asarray(mask) > 0).astype(np.float32),
        geometry=meta,
        normalization=norm,
        retained_indices=list(keep),
        original_volume_shape=(shape[0], shape[1], shape[2]),
        spacing_xyz=sitk_spacing_xyz(meta),
        resampled=resampled,
        meta={
            "ct_min_hu": float(ct_min_hu),
            "ct_max_hu": float(ct_max_hu),
            "mri_normalization": mri_normalization,
            "min_mask_fraction": float(min_mask_fraction),
        },
    )


def save_volume_memmap(record: NativeVolumeRecord, out_dir: str | Path) -> Path:
    """Write memmap-friendly ``.npy`` arrays + JSON meta under ``out_dir/patient_id``."""
    out = Path(out_dir) / record.patient_id
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "mr.npy", record.mr)
    np.save(out / "ct.npy", record.ct)
    np.save(out / "mask.npy", record.mask)
    meta = {
        "patient_id": record.patient_id,
        "geometry": record.geometry,
        "normalization": record.normalization,
        "retained_indices": record.retained_indices,
        "original_volume_shape": list(record.original_volume_shape),
        "spacing_xyz": list(record.spacing_xyz),
        "resampled": record.resampled,
        "meta": record.meta,
        "array_order": "ZYX",
        "spacing_meta_order": "XYZ",
    }
    (out / "native_volume_meta.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    record.cache_path = out
    return out


def load_volume_memmap(patient_dir: str | Path, *, mmap_mode: str | None = "r") -> NativeVolumeRecord:
    patient_dir = Path(patient_dir)
    meta = json.loads((patient_dir / "native_volume_meta.json").read_text(encoding="utf-8"))
    mr = np.load(patient_dir / "mr.npy", mmap_mode=mmap_mode)
    ct = np.load(patient_dir / "ct.npy", mmap_mode=mmap_mode)
    mask = np.load(patient_dir / "mask.npy", mmap_mode=mmap_mode)
    shape = tuple(int(x) for x in meta["original_volume_shape"])
    return NativeVolumeRecord(
        patient_id=str(meta["patient_id"]),
        mr=mr,
        ct=ct,
        mask=mask,
        geometry=meta["geometry"],
        normalization=meta["normalization"],
        retained_indices=list(meta["retained_indices"]),
        original_volume_shape=(shape[0], shape[1], shape[2]),
        spacing_xyz=tuple(float(x) for x in meta["spacing_xyz"]),  # type: ignore[arg-type]
        resampled=bool(meta.get("resampled", False)),
        cache_path=patient_dir,
        meta=dict(meta.get("meta") or {}),
    )


class NativeVolumeLRU:
    """Bounded LRU of ``NativeVolumeRecord`` keyed by patient_id."""

    def __init__(self, capacity: int = 4, *, loader):
        if int(capacity) < 1:
            raise ValueError("capacity must be >= 1")
        self.capacity = int(capacity)
        self._loader = loader
        self._cache: OrderedDict[str, NativeVolumeRecord] = OrderedDict()
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    def get(self, patient_id: str) -> NativeVolumeRecord:
        pid = str(patient_id)
        if pid in self._cache:
            self.hits += 1
            self._cache.move_to_end(pid)
            return self._cache[pid]
        self.misses += 1
        rec = self._loader(pid)
        self._cache[pid] = rec
        self._cache.move_to_end(pid)
        while len(self._cache) > self.capacity:
            self._cache.popitem(last=False)
            self.evictions += 1
        return rec

    def clear(self) -> None:
        self._cache.clear()

    def stats(self) -> dict[str, int]:
        return {
            "capacity": self.capacity,
            "size": len(self._cache),
            "hits": self.hits,
            "misses": self.misses,
            "evictions": self.evictions,
        }
