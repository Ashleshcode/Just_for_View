"""Native-volume inference and extra metrics for the bone-core refinement.

V1 path is the historical legacy full-slice resize path
(``volume_inference.predict_retained_slices_from_volume`` semantics):
volume-level MRI norm -> per retained slice resize to 256 -> V1 -> resize back
(order 1, anti-aliasing) -> stack with -1 fill -> denormalise.

NOTE ON THE PROVIDED OUTLINE: V1's volume-level MRI normalisation and slice retention
(``retained``) still come from the provided SynthRAD outline, exactly as in the historical
V1 path, so V1 outputs stay bit-stable. The provided outline is NOT the correction gate.
The refinement gate is built ONLY from (a) the occupancy-head probability ``p_core`` and
(b) the MRI-only body mask (raw MRI + spacing). Neither the reference CT, the reference
bone/core, nor the provided outline enter ``compose_final`` / ``infer_patient``.

Native composition:
    p_native      = resize(p_core_256, native_yx, order=1)
    gate          = (p_native >= frozen_threshold) & mri_body_mask
    delta_native  = resize(bounded_delta_256, native_yx, order=1)
    delta_applied = where(gate, delta_native, 0)          # exactly 0 outside gate / MRI body
    final         = clip(v1_native + delta_applied, -1024, 3071)
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import torch
from scipy.ndimage import distance_transform_edt
from skimage.transform import resize

from synthrad_sct.bone_core_refinement import constants as K
from synthrad_sct.bone_core_refinement.model import FrozenV1, RefinementHeads
from synthrad_sct.bone_core_refinement.safety import BoneCoreSafetyError
from synthrad_sct.data.normalization import denormalize_ct
from synthrad_sct.evaluation.option_b_protocol_a.occupancy_ext import occupancy_metrics_patient
from synthrad_sct.inference.slice_inference import predict_slice
from synthrad_sct.inference.volume_inference import build_mri_network_input, stack_slices_to_volume


def resize_plane_to_native(plane_256: np.ndarray, native_yx: tuple[int, int]) -> np.ndarray:
    """Bilinear (order 1, no anti-aliasing) resize of a 256-domain plane to native in-plane size."""
    return resize(plane_256.astype(np.float32), native_yx, order=1, preserve_range=True, anti_aliasing=False).astype(np.float32)


@torch.no_grad()
def predict_core_fields(
    *,
    v1: FrozenV1,
    heads: Mapping[str, RefinementHeads],
    mri_n: np.ndarray,
    retained: Sequence[int],
    device: torch.device,
    image_size: tuple[int, int] = K.V1_IMAGE_SIZE,
) -> dict[str, Any]:
    """V1 native HU plus, per head set, native p_core and bounded delta volumes (zero off retained slices).

    ``retained`` is the historical V1 retained-slice list (computed by the caller with the V1 rule). No gate and no
    threshold is applied here, so the same fields serve the OOF threshold sweep and the final inference.
    """
    native_yx = tuple(int(s) for s in mri_n.shape[1:])
    preds_norm: dict[int, np.ndarray] = {}
    p_vols = {name: np.zeros(mri_n.shape, dtype=np.float32) for name in heads}
    d_vols = {name: np.zeros(mri_n.shape, dtype=np.float32) for name in heads}
    max_v1_wrapper_diff = 0.0
    for z in retained:
        mr_in = build_mri_network_input(mri_n, int(z), list(retained), in_channels=v1.in_channels, image_size=image_size)
        pred = predict_slice(v1.generator, mr_in, device)
        preds_norm[int(z)] = resize(pred, native_yx, order=1, preserve_range=True, anti_aliasing=True).astype(np.float32)
        x = torch.from_numpy(np.asarray(mr_in, dtype=np.float32))[None, None].to(device)
        v1_norm, feat = v1(x)
        max_v1_wrapper_diff = max(max_v1_wrapper_diff, float(np.abs(v1_norm.cpu().numpy()[0, 0] - pred).max()))
        for name, h in heads.items():
            out = h(feat, v1_norm, x)
            p_vols[name][int(z)] = resize_plane_to_native(out["occupancy_probability"].cpu().numpy()[0, 0], native_yx)
            d_vols[name][int(z)] = resize_plane_to_native(out["bounded_delta_hu"].cpu().numpy()[0, 0], native_yx)
    sct_norm = stack_slices_to_volume(preds_norm, tuple(mri_n.shape), fill_value=-1.0)
    v1_hu = denormalize_ct(sct_norm, K.CT_MIN_HU, K.CT_MAX_HU)
    return {
        "v1_hu": v1_hu,
        "p_core_native": p_vols,
        "bounded_delta_native": d_vols,
        "retained_indices": list(retained),
        "max_abs_v1_wrapper_vs_historical_norm": max_v1_wrapper_diff,
    }


def compose_final(
    v1_hu: np.ndarray,
    p_core_native: np.ndarray,
    bounded_delta_native: np.ndarray,
    mri_body: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    """Hard-gated native composition. Inputs: V1 HU, p_core, bounded delta, MRI body mask, frozen threshold ONLY."""
    thr = float(threshold)
    if not (0.0 < thr < 1.0):
        raise BoneCoreSafetyError(f"invalid gate threshold {thr}")
    if not (v1_hu.shape == p_core_native.shape == bounded_delta_native.shape == mri_body.shape):
        raise BoneCoreSafetyError("compose_final: shape mismatch between V1 / p_core / delta / MRI body")
    body = mri_body.astype(bool)
    gate = (p_core_native >= np.float32(thr)) & body
    delta_applied = np.where(gate, bounded_delta_native, np.float32(0.0)).astype(np.float32)
    final = np.clip(v1_hu + delta_applied, K.CT_MIN_HU, K.CT_MAX_HU).astype(np.float32)
    assert_exact_zero_outside_gate(v1_hu, final, delta_applied, gate, body)
    return {"final_hu": final, "gate": gate, "delta_applied": delta_applied}


def assert_exact_zero_outside_gate(
    v1_hu: np.ndarray, final_hu: np.ndarray, delta_applied: np.ndarray, gate: np.ndarray, mri_body: np.ndarray
) -> None:
    off = ~gate
    if np.any(delta_applied[off] != 0):
        raise BoneCoreSafetyError("non-zero correction outside the gate")
    if np.any(delta_applied[~mri_body.astype(bool)] != 0):
        raise BoneCoreSafetyError("non-zero correction outside the MRI body mask")
    v1_clipped = np.clip(v1_hu, K.CT_MIN_HU, K.CT_MAX_HU).astype(np.float32)
    if not np.array_equal(final_hu[off], v1_clipped[off]):
        raise BoneCoreSafetyError("final differs from V1 where the gate is false (not bit-identical)")


def infer_patient(
    *,
    v1: FrozenV1,
    heads: Mapping[str, RefinementHeads],
    mri_n: np.ndarray,
    retained: Sequence[int],
    mri_body: np.ndarray,
    device: torch.device,
    image_size: tuple[int, int] = K.V1_IMAGE_SIZE,
) -> dict[str, Any]:
    """Return V1 native HU and, per head set, native final HU composed with that head's frozen threshold.

    Signature deliberately has NO reference CT / bone / core / outline argument: the gate is built from
    p_core (head output) and the MRI-only body mask alone.
    """
    for name, h in heads.items():
        if h.inference_threshold is None:
            raise BoneCoreSafetyError(f"head {name!r} has no frozen inference threshold")
    f = predict_core_fields(v1=v1, heads=heads, mri_n=mri_n, retained=retained, device=device, image_size=image_size)
    finals, gates, deltas = {}, {}, {}
    for name, h in heads.items():
        c = compose_final(f["v1_hu"], f["p_core_native"][name], f["bounded_delta_native"][name], mri_body, h.inference_threshold)
        finals[name], gates[name], deltas[name] = c["final_hu"], c["gate"], c["delta_applied"]
    return {
        "v1_hu": f["v1_hu"],
        "final_hu": finals,
        "gate": gates,
        "correction_native": deltas,
        "retained_indices": f["retained_indices"],
        "max_abs_v1_wrapper_vs_historical_norm": f["max_abs_v1_wrapper_vs_historical_norm"],
        "p_core_native": f["p_core_native"],
    }


# --------------------------------------------------------------------------- metrics


def fp_bone_frac_exact(pred: np.ndarray, gt: np.ndarray, mask: np.ndarray) -> float:
    """Exact existing definition: (pred bone & ~ref bone) / n_valid outline voxels (occupancy_ext)."""
    return float(occupancy_metrics_patient(pred, gt, mask)["fp_bone_frac"])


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
    core: np.ndarray | None = None,
    gate: np.ndarray | None = None,
    mri_body: np.ndarray | None = None,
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
    if core is not None:
        c = core.astype(bool) & valid
        n = int(c.sum())
        out["core_n_voxels"] = n
        out["core_mae_hu"] = float(np.abs(pred[c].astype(np.float64) - gt[c]).mean()) if n else float("nan")
        out["core_signed_hu"] = float((pred[c].astype(np.float64) - gt[c]).mean()) if n else float("nan")
        shell = bone & ~c
        ns = int(shell.sum())
        out["bone_boundary_shell_mae_hu"] = float(np.abs(pred[shell].astype(np.float64) - gt[shell]).mean()) if ns else float("nan")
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
    if mri_body is not None:
        out["corr_outside_mri_body_changed_voxels"] = int(((~mri_body.astype(bool)) & (corr != 0)).sum())
    for name, reg in (("bone", bone), ("dense", dense), ("soft", soft), ("air", air), ("nonbone", nonbone)):
        n = int(reg.sum())
        out[f"corr_changed_frac_{name}"] = float((changed & reg).sum() / n) if n else float("nan")
        out[f"corr_mean_signed_hu_{name}"] = float(corr[reg].mean()) if n else float("nan")
        out[f"corr_mean_abs_hu_{name}"] = float(np.abs(corr[reg]).mean()) if n else float("nan")
    if core is not None:
        c = core.astype(bool) & valid
        n = int(c.sum())
        out["corr_changed_frac_core"] = float((changed & c).sum() / n) if n else float("nan")
        out["corr_mean_abs_hu_core"] = float(np.abs(corr[c]).mean()) if n else float("nan")
        out["corr_changed_outside_core_voxels"] = int((changed & ~c).sum())
    if gate is not None:
        g = gate.astype(bool)
        ng = int(g.sum())
        out["gate_open_voxels"] = ng
        out["gate_open_frac_valid"] = float((g & valid).sum() / nv)
        if core is not None:
            c = core.astype(bool)
            out["gate_core_recall"] = float((g & c).sum() / max(int(c.sum()), 1)) if c.any() else float("nan")
            out["gate_precision_vs_core"] = float((g & c).sum() / ng) if ng else float("nan")
            out["gate_outside_core_voxels"] = int((g & ~c).sum())
        out["gate_nonbone_voxels"] = int((g & nonbone).sum())
        out["gate_soft_voxels"] = int((g & soft).sum())
        out["gate_air_voxels"] = int((g & air).sum())
    fp = changed & nonbone
    n_fp = int(fp.sum())
    out["fp_corr_n_voxels"] = n_fp
    out["fp_corr_frac_of_valid"] = float(n_fp / nv)
    out["fp_corr_soft_share"] = float((fp & soft).sum() / n_fp) if n_fp else float("nan")
    out["fp_corr_air_share"] = float((fp & air).sum() / n_fp) if n_fp else float("nan")
    out["fp_corr_mean_abs_hu"] = float(np.abs(corr[fp]).mean()) if n_fp else float("nan")
    # new false-positive bone voxels created by the correction: pred>=200 & ref<200 & V1<200
    newly_fp = valid & (pred >= K.BONE_HU) & (gt < K.BONE_HU) & (v1_hu < K.BONE_HU)
    out["new_fp_bone_voxels_vs_v1"] = int(newly_fp.sum())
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
