"""Separated objective for the refinement heads (HU domain, V1 256x256 FOV).

Every regional term is a per-slice masked mean averaged over evaluable slices
in the batch, so large slices / common bins do not silently dominate. A term
with no evaluable slice is returned as ``None`` (non-evaluable), never as 0.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

import torch
import torch.nn.functional as F

from synthrad_sct.final_refinement import constants as K
from synthrad_sct.final_refinement.model import denormalize_ct_torch


@dataclass
class LossBreakdown:
    total: torch.Tensor | None
    terms: dict[str, torch.Tensor | None]
    evaluable: dict[str, int]
    logs: dict[str, float] = field(default_factory=dict)


def region_masks(ct_norm: torch.Tensor, mask: torch.Tensor) -> dict[str, torch.Tensor]:
    ct_hu = denormalize_ct_torch(ct_norm)
    valid = mask > 0.5
    return {
        "ct_hu": ct_hu,
        "valid": valid,
        "bone": valid & (ct_hu >= K.BONE_HU),
        "nonbone": valid & (ct_hu < K.BONE_HU),
        "soft": valid & (ct_hu >= K.AIR_HU_MAX) & (ct_hu < K.BONE_HU),
        "air": valid & (ct_hu < K.AIR_HU_MAX),
    }


def per_slice_masked_mean(values: torch.Tensor, region: torch.Tensor) -> tuple[torch.Tensor | None, int]:
    """Mean over region voxels per slice, then mean over slices with >=1 voxel."""
    r = region.to(values.dtype)
    n = r.sum(dim=(1, 2, 3))
    ok = n > 0
    n_ok = int(ok.sum().item())
    if n_ok == 0:
        return None, 0
    s = (values * r).sum(dim=(1, 2, 3))
    return (s[ok] / n[ok]).mean(), n_ok


def bone_reconstruction_loss(final_hu: torch.Tensor, ct_hu: torch.Tensor, bone: torch.Tensor):
    err = F.smooth_l1_loss(final_hu / K.HUBER_SCALE_HU, ct_hu / K.HUBER_SCALE_HU, reduction="none", beta=K.HUBER_BETA)
    return per_slice_masked_mean(err, bone)


def preservation_loss(gated_delta_hu: torch.Tensor, region: torch.Tensor):
    return per_slice_masked_mean(gated_delta_hu.abs() / K.HUBER_SCALE_HU, region)


def occupancy_loss(logits: torch.Tensor, bone: torch.Tensor, valid: torch.Tensor):
    """BCE (per-slice masked mean) + batch-level SoftDice on reference bone."""
    target = bone.to(logits.dtype)
    bce_map = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    bce, n_bce = per_slice_masked_mean(bce_map, valid)
    if bce is None:
        return None, None, None, 0, 0
    p = torch.sigmoid(logits) * valid.to(logits.dtype)
    y = target * valid.to(logits.dtype)
    ysum = y.sum()
    if float(ysum.item()) <= 0:
        return bce, bce, None, n_bce, 0
    dice = (2.0 * (p * y).sum() + 1.0) / (p.sum() + ysum + 1.0)
    soft_dice_loss = 1.0 - dice
    return bce + soft_dice_loss, bce, soft_dice_loss, n_bce, 1


def compute_losses(
    out: Mapping[str, torch.Tensor],
    ct_norm: torch.Tensor,
    mask: torch.Tensor,
    coefficients: Mapping[str, float],
) -> LossBreakdown:
    m = region_masks(ct_norm, mask)
    l_bone, n_bone = bone_reconstruction_loss(out["final_hu"], m["ct_hu"], m["bone"])
    l_occ, l_bce, l_dice, n_occ, n_dice = occupancy_loss(out["occupancy_logits"], m["bone"], m["valid"])
    l_pres, n_pres = preservation_loss(out["gated_delta_hu"], m["nonbone"])
    l_soft, n_soft = preservation_loss(out["gated_delta_hu"], m["soft"])
    l_air, n_air = preservation_loss(out["gated_delta_hu"], m["air"])

    parts = []
    if l_bone is not None:
        parts.append(l_bone)
    if l_occ is not None:
        parts.append(float(coefficients["lambda_occ"]) * l_occ)
    if l_pres is not None:
        parts.append(float(coefficients["lambda_preserve"]) * l_pres)
    total = torch.stack(parts).sum() if parts else None

    terms = {
        "L_bone": l_bone,
        "L_occ": l_occ,
        "L_occ_bce": l_bce,
        "L_occ_softdice": l_dice,
        "L_preserve": l_pres,
        "L_preserve_soft": l_soft,
        "L_preserve_air": l_air,
    }
    evaluable = {
        "L_bone": n_bone,
        "L_occ": n_occ,
        "L_occ_softdice": n_dice,
        "L_preserve": n_pres,
        "L_preserve_soft": n_soft,
        "L_preserve_air": n_air,
    }
    with torch.no_grad():
        gate = out["gate"]
        valid = m["valid"]
        nv = max(int(valid.sum().item()), 1)
        logs: dict[str, Any] = {
            "gate_open_frac_valid": float(((gate > 0) & valid).sum().item() / nv),
            "gate_open_frac_nonbone": float(((gate > 0) & m["nonbone"]).sum().item() / max(int(m["nonbone"].sum().item()), 1)),
            "gate_open_frac_bone": float(((gate > 0) & m["bone"]).sum().item() / max(int(m["bone"].sum().item()), 1)),
            "max_abs_correction_hu": float(out["gated_delta_hu"].abs().max().item()),
        }
    return LossBreakdown(total=total, terms=terms, evaluable=evaluable, logs=logs)
