"""Read-only native-volume access for the bone-core experiment (train / validation patients only).

Provides, per patient:
* raw MRI / raw CT / provided outline aligned to the CT geometry (exact HU; used for the MRI body mask,
  the bone-core target and metrics);
* the historical V1 input (volume-level normalised MRI + retained slices) from the existing native cache,
  opened read-only (``mmap_mode='r'``). The cache is never written.

The provided outline is used (a) for historical V1 MRI normalisation / slice retention so V1 stays
bit-stable, and (b) as the *training/evaluation* domain. It is NOT the correction gate; the MRI-only body mask is.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from synthrad_sct.bone_core_refinement import constants as K
from synthrad_sct.bone_core_refinement.safety import BoneCoreSafetyError, assert_patient_id_allowed
from synthrad_sct.data.manifest import resolve_data_path
from synthrad_sct.data.mha_io import geometries_match, read_mha, resample_to_reference
from synthrad_sct.data.native_volume_store import load_volume_memmap


def spacing_zyx_from_geometry(geometry: dict[str, Any]) -> tuple[float, float, float]:
    sx, sy, sz = (float(v) for v in geometry["spacing"])  # SimpleITK order XYZ
    return sz, sy, sx


class PatientVolumeLoader:
    """Loads only patients in ``allowed_ids`` (never the test cohort / Centre D)."""

    def __init__(
        self,
        allowed_ids: Iterable[str],
        *,
        manifest_path: str | Path = K.MANIFEST_PATH,
        cache_root: str | Path = K.NATIVE_CACHE,
        data_root: str | Path = K.MAIN_REPO_ROOT,
    ):
        self.allowed = {assert_patient_id_allowed(str(p)) for p in allowed_ids}
        man = pd.read_csv(manifest_path)
        man["patient_id"] = man["patient_id"].astype(str)
        sub = man[man["patient_id"].isin(self.allowed)]
        if sub["patient_id"].duplicated().any() or set(sub["patient_id"]) != self.allowed:
            raise BoneCoreSafetyError("manifest rows missing/duplicated for allowed patients")
        self.cases = {r["patient_id"]: r for r in sub.to_dict(orient="records")}
        self.cache_root = Path(cache_root)
        self.data_root = Path(data_root)

    def centre(self, pid: str) -> str:
        return str(self.cases[str(pid)]["center"]).upper()

    def _check(self, pid: str) -> str:
        pid = assert_patient_id_allowed(str(pid))
        if pid not in self.allowed:
            raise BoneCoreSafetyError(f"refusing patient outside the allowed cohort: {pid}")
        return pid

    def load_raw(self, pid: str) -> dict[str, Any]:
        """Raw MRI, raw CT (HU) and provided outline, aligned to the CT geometry (same rule as the V1 cache)."""
        pid = self._check(pid)
        case = self.cases[pid]
        rd = lambda key: resolve_data_path(case[key], self.data_root)  # noqa: E731
        mr, mr_meta = read_mha(rd("mr_path"))
        ct, ct_meta = read_mha(rd("ct_path"))
        mask, mask_meta = read_mha(rd("mask_path"))
        if mr.shape != ct.shape or mask.shape != ct.shape or not (
            geometries_match(mr_meta, ct_meta) and geometries_match(mask_meta, ct_meta)
        ):
            mr, _ = resample_to_reference(mr, mr_meta, ct_meta, is_label=False)
            mask, _ = resample_to_reference(mask, mask_meta, ct_meta, is_label=True)
        if mr.shape != ct.shape or mask.shape != ct.shape:
            raise BoneCoreSafetyError(f"{pid}: shape mismatch after alignment")
        return {
            "patient_id": pid,
            "center": self.centre(pid),
            "mri_raw": np.asarray(mr, dtype=np.float32),
            "ct_hu": np.asarray(ct, dtype=np.float32),
            "outline": np.asarray(mask) > 0,
            "geometry": ct_meta,
            "spacing_zyx": spacing_zyx_from_geometry(ct_meta),
        }

    def load_v1_input(self, pid: str) -> dict[str, Any]:
        """Historical V1 input (normalised MRI + retained z) from the read-only native cache."""
        pid = self._check(pid)
        d = self.cache_root / pid
        if not (d / "native_volume_meta.json").is_file():
            raise BoneCoreSafetyError(f"native cache missing for {pid}; the experiment never writes the shared cache")
        rec = load_volume_memmap(d, mmap_mode="r")
        return {
            "mri_n": rec.mr,
            "outline_f": rec.mask,
            "retained": [int(z) for z in rec.retained_indices],
            "geometry": rec.geometry,
            "spacing_zyx": spacing_zyx_from_geometry(rec.geometry),
        }
