"""Volume reconstruction from axial slice predictions."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch
from skimage.transform import resize

from synthrad_sct.data.mha_io import read_mha, write_mha
from synthrad_sct.data.neighbour_mri import neighbour_offsets, resolve_neighbour_z
from synthrad_sct.data.normalization import (
    apply_mri_normalization,
    denormalize_ct,
    normalize_mri,
)
from synthrad_sct.data.slicing import retained_indices
from synthrad_sct.evaluation.error_maps import spatial_error_map
from synthrad_sct.inference.slice_inference import predict_slice

logger = logging.getLogger(__name__)


def stack_slices_to_volume(
    slice_preds: dict[int, np.ndarray],
    volume_shape: tuple[int, int, int],
    fill_value: float = 0.0,
) -> np.ndarray:
    """Stack predicted axial slices into a ``[z, y, x]`` volume."""
    vol = np.full(volume_shape, fill_value, dtype=np.float32)
    for z, arr in slice_preds.items():
        if arr.shape != volume_shape[1:]:
            arr = resize(arr, volume_shape[1:], order=1, preserve_range=True, anti_aliasing=True).astype(
                np.float32
            )
        vol[z] = arr
    return vol


def build_mri_network_input(
    mr_norm: np.ndarray,
    z_center: int,
    retained_zs: list[int],
    *,
    in_channels: int,
    image_size: tuple[int, int],
) -> np.ndarray:
    """Build generator MRI input for one central retained slice.

    Uses the same retained-only neighbour policy as ``SliceDataset``:
    channel order ``[z-radius, …, z, …, z+radius]`` with edge replication.
    Excluded (non-retained) physical slices are never read.
    """
    if in_channels < 1:
        raise ValueError(f"in_channels must be >= 1, got {in_channels}")
    if in_channels % 2 != 1:
        raise ValueError(
            f"in_channels must be odd (symmetric neighbours + center), got {in_channels}"
        )
    radius = (in_channels - 1) // 2
    offsets = neighbour_offsets(radius)
    planes: list[np.ndarray] = []
    for delta in offsets:
        z_src = resolve_neighbour_z(z_center, delta, retained_zs)
        sl = resize(
            mr_norm[z_src],
            image_size,
            order=1,
            preserve_range=True,
            anti_aliasing=True,
        ).astype(np.float32)
        planes.append(sl)
    if in_channels == 1:
        return planes[0]
    return np.stack(planes, axis=0)


def predict_retained_slices_from_volume(
    generator,
    mr_norm: np.ndarray,
    retained_zs: list[int],
    device: torch.device,
    *,
    image_size: tuple[int, int] = (256, 256),
) -> dict[int, np.ndarray]:
    """Predict normalized sCT for each retained z from an in-memory MRI volume.

    Intended for unit tests with synthetic arrays and for ``infer_patient_volume``.
    Does not read MHA files.
    """
    in_channels = int(getattr(generator, "in_channels", 1))
    preds_norm: dict[int, np.ndarray] = {}
    native_yx = mr_norm.shape[1:]
    for z in retained_zs:
        mr_in = build_mri_network_input(
            mr_norm,
            int(z),
            retained_zs,
            in_channels=in_channels,
            image_size=image_size,
        )
        pred = predict_slice(generator, mr_in, device)
        native = resize(pred, native_yx, order=1, preserve_range=True, anti_aliasing=True).astype(
            np.float32
        )
        preds_norm[int(z)] = native
    return preds_norm


@torch.no_grad()
def infer_patient_volume(
    generator,
    mr_path: str | Path,
    mask_path: str | Path,
    device: torch.device,
    *,
    ct_path: str | Path | None = None,
    image_size: tuple[int, int] = (256, 256),
    min_mask_fraction: float = 0.01,
    mri_normalization: str = "robust_percentile",
    ct_min_hu: float = -1024.0,
    ct_max_hu: float = 3071.0,
    mri_norm_params: dict[str, Any] | None = None,
    inference_backend: str = "legacy_resize",
) -> dict[str, Any]:
    """Run MRI→sCT for one patient and optionally compute GT error maps.

    If ``ct_path`` is None, this is MRI-only inference: no error map is produced.
    Neighbour stacking follows ``generator.in_channels`` with retained-only edges.

    ``inference_backend``:
      - ``legacy_resize`` (default): V1 whole-slice resize ↔ 256 path (unchanged).
      - ``tiled_native_patch``: overlapping native 256 tiles with 128 halo (new).
    """
    mr, meta = read_mha(mr_path)
    mask, _ = read_mha(mask_path)
    if mr.shape != mask.shape:
        raise ValueError(f"MRI/mask shape mismatch: {mr.shape} vs {mask.shape}")

    if mri_norm_params is None:
        mr_n, mri_norm_params = normalize_mri(mr, mask, method=mri_normalization)
    else:
        mr_n = apply_mri_normalization(mr, mri_norm_params)

    if str(inference_backend) == "tiled_native_patch":
        from synthrad_sct.inference.tiled_inference import infer_patient_volume_tiled

        ct_arr = None
        if ct_path is not None:
            ct_arr, _ = read_mha(ct_path)
        return infer_patient_volume_tiled(
            generator,
            mr_n,
            mask,
            device,
            geometry=meta,
            mri_norm_params=mri_norm_params,
            ct=ct_arr,
            min_mask_fraction=min_mask_fraction,
            ct_min_hu=ct_min_hu,
            ct_max_hu=ct_max_hu,
        )

    keep = retained_indices(mask, min_mask_fraction)
    preds_norm = predict_retained_slices_from_volume(
        generator,
        mr_n,
        keep,
        device,
        image_size=image_size,
    )

    sct_norm = stack_slices_to_volume(preds_norm, mr.shape, fill_value=-1.0)
    # Outside retained anatomy, keep air-like HU after denorm by filling with -1 (→ CT_MIN).
    sct_hu = denormalize_ct(sct_norm, ct_min_hu, ct_max_hu)

    result: dict[str, Any] = {
        "sct_hu": sct_hu,
        "geometry": meta,
        "mri_normalization": mri_norm_params,
        "retained_indices": keep,
        "has_ground_truth": ct_path is not None,
        "generator_in_channels": int(getattr(generator, "in_channels", 1)),
    }

    if ct_path is not None:
        ct, _ = read_mha(ct_path)
        if ct.shape != sct_hu.shape:
            raise ValueError(f"CT/sCT shape mismatch: {ct.shape} vs {sct_hu.shape}")
        error, summary = spatial_error_map(sct_hu, ct, mask)
        result.update({"gt_ct_hu": ct, "error_map_hu": error, "error_summary": summary, "mask": mask})
    else:
        result["mask"] = mask
        result["note"] = (
            "MRI-only inference: ground-truth-based spatial error map is unavailable. "
            "Do not confuse future uncertainty estimates with true error."
        )
    return result


def save_prediction_bundle(result: dict[str, Any], out_dir: str | Path, patient_id: str) -> Path:
    out_dir = Path(out_dir) / patient_id
    out_dir.mkdir(parents=True, exist_ok=True)
    write_mha(result["sct_hu"], out_dir / "sct.mha", result["geometry"])
    meta = {
        "patient_id": patient_id,
        "has_ground_truth": result.get("has_ground_truth", False),
        "mri_normalization": result.get("mri_normalization"),
        "retained_indices": result.get("retained_indices"),
        "generator_in_channels": result.get("generator_in_channels"),
        "note": result.get("note"),
        "error_summary": result.get("error_summary"),
    }
    if result.get("has_ground_truth"):
        write_mha(result["gt_ct_hu"], out_dir / "gt_ct.mha", result["geometry"])
        write_mha(result["error_map_hu"], out_dir / "error_map.mha", result["geometry"])
        meta["error_map_type"] = "ground-truth-based spatial error map |CT_HU - sCT_HU|"
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    logger.info("Wrote prediction bundle to %s", out_dir)
    return out_dir
