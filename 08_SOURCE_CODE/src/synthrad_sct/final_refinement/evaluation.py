"""Native-volume inference and extra metrics for the one-time validation evaluation.

V1 path is the historical legacy full-slice resize path
(``volume_inference.predict_retained_slices_from_volume`` semantics):
volume-level MRI norm -> per retained slice resize to 256 -> V1 -> resize back
(order 1, anti-aliasing) -> stack with -1 fill -> denormalise.

Refinement correction: the 256x256 gated correction is resized to native
in-plane size (order 1, no anti-aliasing) and multiplied by the nearest-
neighbour-resized gate-active indicator, so the native correction is exactly
zero wherever the (nearest) gate is off. final = clip(V1_native + corr).
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import torch
from scipy.ndimage import distance_transform_edt
from skimage.transform import resize

from synthrad_sct.data.normalization import denormalize_ct
from synthrad_sct.data.slicing import retained_indices
from synthrad_sct.final_refinement import constants as K
from synthrad_sct.final_refinement.model import FrozenV1, RefinementHeads
from synthrad_sct.inference.slice_inference import predict_slice
from synthrad_sct.inference.volume_inference import build_mri_network_input, stack_slices_to_volume


def resize_correction_to_native(gated_256: np.ndarray, gate_open_256: np.ndarray, native_yx: tuple[int, int]) -> np.ndarray:
    corr = resize(gated_256.astype(np.float32), native_yx, order=1, preserve_range=True, anti_aliasing=False).astype(np.float32)
    active = resize(gate_open_256.astype(np.float32), native_yx, order=0, preserve_range=True, anti_aliasing=False) > 0.5
    corr = np.where(active, corr, np.float32(0.0)).astype(np.float32)
    return corr


@torch.no_grad()
def infer_patient(
    *,
    v1: FrozenV1,
    heads: Mapping[str, RefinementHeads],
    mri_n: np.ndarray,
    mask: np.ndarray,
    device: torch.device,
    image_size: tuple[int, int] = K.V1_IMAGE_SIZE,
) -> dict[str, Any]:
    """Return V1 native HU and, per head set, native final HU + correction stats."""
    keep = retained_indices(mask, K.V1_MIN_MASK_FRACTION)
    native_yx = tuple(int(s) for s in mri_n.shape[1:])
    preds_norm: dict[int, np.ndarray] = {}
    corr_vols = {name: np.zeros(mri_n.shape, dtype=np.float32) for name in heads}
    max_v1_wrapper_diff = 0.0
    gate_open_256 = {name: 0 for name in heads}
    n_px_256 = 0
    for z in keep:
        mr_in = build_mri_network_input(mri_n, int(z), keep, in_channels=v1.in_channels, image_size=image_size)
        pred = predict_slice(v1.generator, mr_in, device)
        preds_norm[int(z)] = resize(pred, native_yx, order=1, preserve_range=True, anti_aliasing=True).astype(np.float32)
        x = torch.from_numpy(np.asarray(mr_in, dtype=np.float32))[None, None].to(device)
        v1_norm, feat = v1(x)
        max_v1_wrapper_diff = max(max_v1_wrapper_diff, float(np.abs(v1_norm.cpu().numpy()[0, 0] - pred).max()))
        n_px_256 += int(np.prod(image_size))
        for name, h in heads.items():
            out = h(feat, v1_norm, x)
            g = out["gated_delta_hu"].cpu().numpy()[0, 0]
            open_ = out["gate"].cpu().numpy()[0, 0] > 0
            gate_open_256[name] += int(open_.sum())
            corr_vols[name][int(z)] = resize_correction_to_native(g, open_, native_yx)
    sct_norm = stack_slices_to_volume(preds_norm, tuple(mri_n.shape), fill_value=-1.0)
    v1_hu = denormalize_ct(sct_norm, K.CT_MIN_HU, K.CT_MAX_HU)
    finals = {
        name: np.clip(v1_hu + corr_vols[name], K.CT_MIN_HU, K.CT_MAX_HU).astype(np.float32) for name in heads
    }
    return {
        "v1_hu": v1_hu,
        "final_hu": finals,
        "correction_native": corr_vols,
        "retained_indices": keep,
        "max_abs_v1_wrapper_vs_historical_norm": max_v1_wrapper_diff,
        "gate_open_frac_256": {n: gate_open_256[n] / max(n_px_256, 1) for n in heads},
    }


def _stats(diff: np.ndarray) -> tuple[float, float]:
    if diff.size == 0:
        return float("nan"), float("nan")
    d = diff.astype(np.float64)
    return float(np.abs(d).mean()), float(d.mean())


def distance_to_reference_bone_mm(gt: np.ndarray, mask: np.ndarray, spacing_xyz: Sequence[float]) -> np.ndarray:
    bone = mask.astype(bool) & (gt >= K.BONE_HU)
    sx, sy, sz = (float(s) for s in spacing_xyz)
    if not bone.any():
        return np.full(gt.shape, np.inf, dtype=np.float32)
    return distance_transform_edt(~bone, sampling=(sz, sy, sx)).astype(np.float32)


def extra_metrics(
    *,
    pred: np.ndarray,
    gt: np.ndarray,
    mask: np.ndarray,
    v1_hu: np.ndarray | None,
    dist_mm: np.ndarray | None,
) -> dict[str, Any]:
    valid = mask.astype(bool)
    soft = valid & (gt >= K.AIR_HU_MAX) & (gt < K.BONE_HU)
    air = valid & (gt < K.AIR_HU_MAX)
    bone = valid & (gt >= K.BONE_HU)
    dense = valid & (gt >= K.DENSE_BONE_HU)
    nonbone = valid & (gt < K.BONE_HU)
    out: dict[str, Any] = {}
    out["soft_mae_check_hu"], out["soft_signed_mean_hu"] = _stats(pred[soft] - gt[soft])
    out["air_mae_check_hu"], out["air_signed_mean_hu"] = _stats(pred[air] - gt[air])
    _, out["bone_signed_check_hu"] = _stats(pred[bone] - gt[bone])
    _, out["dense_bone_signed_mean_hu"] = _stats(pred[dense] - gt[dense])
    for lo, hi in K.HU_BINS:
        key = f"bin_{int(lo)}_{int(hi)}"
        reg = valid & (gt >= lo) & ((gt <= hi) if hi >= K.CT_MAX_HU else (gt < hi))
        n = int(reg.sum())
        out[f"{key}_n_voxels"] = n
        if n:
            d = pred[reg].astype(np.float64) - gt[reg].astype(np.float64)
            out[f"{key}_mae_hu"] = float(np.abs(d).mean())
            out[f"{key}_signed_hu"] = float(d.mean())
            out[f"{key}_recall_200"] = float((pred[reg] >= K.BONE_HU).mean())
        else:
            out[f"{key}_mae_hu"] = out[f"{key}_signed_hu"] = out[f"{key}_recall_200"] = float("nan")
    if v1_hu is None:
        return out
    corr = pred.astype(np.float64) - v1_hu.astype(np.float64)
    changed = valid & (corr != 0)
    nv = max(int(valid.sum()), 1)
    out["corr_max_abs_hu"] = float(np.abs(corr[valid]).max()) if valid.any() else float("nan")
    out["corr_max_abs_hu_whole_volume"] = float(np.abs(corr).max())
    out["corr_changed_frac_valid"] = float(changed.sum() / nv)
    out["corr_exact_zero_frac_valid"] = float(1.0 - changed.sum() / nv)
    out["corr_mean_abs_hu_valid"] = float(np.abs(corr[valid]).mean())
    out["corr_outside_mask_changed_voxels"] = int(((~valid) & (corr != 0)).sum())
    for name, reg in (("bone", bone), ("dense", dense), ("soft", soft), ("air", air), ("nonbone", nonbone)):
        n = int(reg.sum())
        out[f"corr_changed_frac_{name}"] = float((changed & reg).sum() / n) if n else float("nan")
        out[f"corr_mean_signed_hu_{name}"] = float(corr[reg].mean()) if n else float("nan")
        out[f"corr_mean_abs_hu_{name}"] = float(np.abs(corr[reg]).mean()) if n else float("nan")
    fp = changed & nonbone
    n_fp = int(fp.sum())
    out["fp_corr_n_voxels"] = n_fp
    out["fp_corr_frac_of_valid"] = float(n_fp / nv)
    out["fp_corr_soft_share"] = float((fp & soft).sum() / n_fp) if n_fp else float("nan")
    out["fp_corr_air_share"] = float((fp & air).sum() / n_fp) if n_fp else float("nan")
    out["fp_corr_mean_abs_hu"] = float(np.abs(corr[fp]).mean()) if n_fp else float("nan")
    if dist_mm is not None and n_fp:
        d = dist_mm[fp]
        out["fp_corr_dist_to_ref_bone_median_mm"] = float(np.median(d))
        out["fp_corr_dist_to_ref_bone_p90_mm"] = float(np.percentile(d, 90))
        out["fp_corr_dist_to_ref_bone_max_mm"] = float(d.max())
        for t in (1.0, 2.0, 5.0, 10.0):
            out[f"fp_corr_within_{int(t)}mm_share"] = float((d <= t).mean())
    else:
        for k in ("median", "p90", "max"):
            out[f"fp_corr_dist_to_ref_bone_{k}_mm"] = float("nan")
        for t in (1, 2, 5, 10):
            out[f"fp_corr_within_{t}mm_share"] = float("nan")
    return out
