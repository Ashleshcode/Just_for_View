"""Patient preprocessing into lossless paired NPZ axial slices."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
from skimage.transform import resize

from synthrad_sct.data.manifest import resolve_data_path
from synthrad_sct.data.mha_io import geometries_match, read_mha, resample_to_reference
from synthrad_sct.data.normalization import normalize_ct, normalize_mri
from synthrad_sct.data.slicing import retained_indices

logger = logging.getLogger(__name__)


def _resize_slice(arr: np.ndarray, size: tuple[int, int], *, order: int) -> np.ndarray:
    if arr.shape == size:
        return arr.astype(np.float32)
    return resize(
        arr,
        size,
        order=order,
        preserve_range=True,
        anti_aliasing=order > 0,
    ).astype(np.float32)


def load_aligned_case(
    case: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any], bool]:
    """Load MRI/CT/mask aligned to CT geometry. Returns arrays + CT meta + resampled flag."""
    mr, mr_meta = read_mha(resolve_data_path(case["mr_path"]))
    ct, ct_meta = read_mha(resolve_data_path(case["ct_path"]))
    mask, mask_meta = read_mha(resolve_data_path(case["mask_path"]))
    resampled = False
    if mr.shape != ct.shape or mask.shape != ct.shape or not (
        geometries_match(mr_meta, ct_meta) and geometries_match(mask_meta, ct_meta)
    ):
        logger.info("Resampling %s MRI/mask to CT reference geometry", case["patient_id"])
        mr, _ = resample_to_reference(mr, mr_meta, ct_meta, is_label=False)
        mask, _ = resample_to_reference(mask, mask_meta, ct_meta, is_label=True)
        resampled = True
    if mr.shape != ct.shape or mask.shape != ct.shape:
        raise ValueError(
            f"Patient {case['patient_id']}: shapes still mismatch after resampling "
            f"MR{mr.shape} CT{ct.shape} mask{mask.shape}"
        )
    return mr, ct, mask, ct_meta, resampled


def preprocess_case(case: dict[str, Any], output: str | Path, config: dict[str, Any]) -> list[dict]:
    """Normalize a patient volume and export retained axial slices as NPZ."""
    patient_id = case["patient_id"]
    mr, ct, mask, meta, resampled = load_aligned_case(case)
    original_shape = tuple(int(x) for x in mr.shape)

    mri_method = config.get("mri_normalization", "robust_percentile")
    mr_n, norm = normalize_mri(mr, mask, method=mri_method)
    ct_n = normalize_ct(ct, config["ct_min_hu"], config["ct_max_hu"])

    out = Path(output) / patient_id
    out.mkdir(parents=True, exist_ok=True)

    image_size = tuple(config.get("image_size", [256, 256]))
    if len(image_size) != 2:
        raise ValueError(f"image_size must be [H, W], got {image_size}")
    min_frac = float(config.get("min_mask_fraction", 0.01))
    keep = retained_indices(mask, min_frac)
    split_name = config.get("split_name")
    center = case.get("center")

    records: list[dict] = []
    for z in keep:
        mr_s = _resize_slice(mr_n[z], image_size, order=1)
        ct_s = _resize_slice(ct_n[z], image_size, order=1)
        mask_s = (_resize_slice((mask[z] > 0).astype(np.float32), image_size, order=0) > 0.5).astype(
            np.float32
        )
        path = out / f"slice_{z:04d}.npz"
        np.savez_compressed(
            path,
            mr=mr_s,
            ct=ct_s,
            mask=mask_s,
        )
        records.append(
            {
                "patient_id": patient_id,
                "center": center,
                "split": split_name,
                "slice_index": int(z),
                "path": path.as_posix(),
                "geometry": meta,
                "normalization": norm,
                "original_volume_shape": original_shape,
                "image_size": list(image_size),
                "resampled": resampled,
                "ct_min_hu": float(config["ct_min_hu"]),
                "ct_max_hu": float(config["ct_max_hu"]),
            }
        )

    summary = {
        "patient_id": patient_id,
        "total_slices": int(mask.shape[0]),
        "retained_slices": len(keep),
        "excluded_slices": int(mask.shape[0]) - len(keep),
        "retained_indices": keep,
        "normalization": norm,
        "geometry": meta,
        "original_volume_shape": original_shape,
        "image_size": list(image_size),
        "resampled": resampled,
    }
    (out / "preprocess_meta.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    logger.info(
        "%s: retained %d / %d slices (min_mask_fraction=%.4f)",
        patient_id,
        len(keep),
        mask.shape[0],
        min_frac,
    )
    return records


def write_index(records: list[dict], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(records, indent=2, default=str), encoding="utf-8")
