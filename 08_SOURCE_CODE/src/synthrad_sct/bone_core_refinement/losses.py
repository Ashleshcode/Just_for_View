"""Objective for the bone-core refinement heads (HU domain, V1 256x256 FOV).

    L_total = L_core + lambda_occ * L_occ          (NO preservation term)

* L_core: Huber(V1_hu + tanh(raw)*delta_max, CT) evaluated ONLY inside the
  reference bone-core mask (eroded bone ∩ valid body). Boundary and non-bone
  voxels receive no residual-loss gradient.
* L_occ: BCE + batch SoftDice of the occupancy logits against the same core
  target, over the valid body domain (the provided outline is acceptable as
  the *training* domain only).

Every regional term is a per-slice masked mean averaged over evaluable slices
in the batch. A term with no evaluable slice is ``None`` (non-evaluable),
never 0.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

import torch
import torch.nn.functional as F

from synthrad_sct.bone_core_refinement import constants as K
from synthrad_sct.bone_core_refinement.model import denormalize_ct_torch


@dataclass
class LossBreakdown:
    total: torch.Tensor | None
    terms: dict[str, torch.Tensor | None]
    evaluable: dict[str, int]
    logs: dict[str, float] = field(default_factory=dict)


def region_masks(ct_norm: torch.Tensor, mask: torch.Tensor, core: torch.Tensor) -> dict[str, torch.Tensor]:
    ct_hu = denormalize_ct_torch(ct_norm)
    valid = mask > 0.5
    return {
        "ct_hu": ct_hu,
        "valid": valid,
        "core": valid & (core > 0.5),  # core is always a subset of the valid training domain
        "bone": valid & (ct_hu >= K.BONE_HU),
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


def core_reconstruction_loss(final_hu: torch.Tensor, ct_hu: torch.Tensor, core: torch.Tensor):
    """Huber (beta=50 HU on HU/1000) of the ungated training composition, core voxels only."""
    err = F.smooth_l1_loss(final_hu / K.HUBER_SCALE_HU, ct_hu / K.HUBER_SCALE_HU, reduction="none", beta=K.HUBER_BETA)
    return per_slice_masked_mean(err, core)


def occupancy_loss(logits: torch.Tensor, core: torch.Tensor, valid: torch.Tensor):
    """BCE (per-slice masked mean over valid) + batch-level SoftDice against the core target."""
    target = core.to(logits.dtype)
    bce_map = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    bce, n_bce = per_slice_masked_mean(bce_map, valid)
    if bce is None:
        return None, None, None, 0, 0
    p = torch.sigmoid(logits) * valid.to(logits.dtype)
    y = target * valid.to(logits.dtype)
    ysum = y.sum()
    if float(ysum.item()) <= 0:
        # empty core: BCE is still evaluable, SoftDice is not (never silently 0)
        return bce, bce, None, n_bce, 0
    dice = (2.0 * (p * y).sum() + 1.0) / (p.sum() + ysum + 1.0)
    soft_dice_loss = 1.0 - dice
    return bce + soft_dice_loss, bce, soft_dice_loss, n_bce, 1


def compute_losses(
    out: Mapping[str, torch.Tensor],
    ct_norm: torch.Tensor,
    mask: torch.Tensor,
    core: torch.Tensor,
    coefficients: Mapping[str, float],
) -> LossBreakdown:
    m = region_masks(ct_norm, mask, core)
    l_core, n_core = core_reconstruction_loss(out["train_final_hu"], m["ct_hu"], m["core"])
    l_occ, l_bce, l_dice, n_occ, n_dice = occupancy_loss(out["occupancy_logits"], m["core"], m["valid"])

    parts = []
    if l_core is not None:
        parts.append(l_core)
    if l_occ is not None:
        parts.append(float(coefficients["lambda_occ"]) * l_occ)
    total = torch.stack(parts).sum() if parts else None

    terms = {
        "L_core": l_core,
        "L_occ": l_occ,
        "L_occ_bce": l_bce,
        "L_occ_softdice": l_dice,
    }
    evaluable = {"L_core": n_core, "L_occ": n_occ, "L_occ_softdice": n_dice}
    with torch.no_grad():
        p = out["occupancy_probability"]
        valid = m["valid"]
        core_b = m["core"]
        nv = max(int(valid.sum().item()), 1)
        ncore = max(int(core_b.sum().item()), 1)
        logs: dict[str, Any] = {
            "p_core_ge_half_frac_valid": float(((p >= 0.5) & valid).sum().item() / nv),
            "p_core_ge_half_frac_core": float(((p >= 0.5) & core_b).sum().item() / ncore),
            "core_frac_valid": float(core_b.sum().item() / nv),
            "max_abs_bounded_delta_in_core_hu": float(out["bounded_delta_hu"].abs()[core_b].max().item()) if core_b.any() else 0.0,
        }
    return LossBreakdown(total=total, terms=terms, evaluable=evaluable, logs=logs)
