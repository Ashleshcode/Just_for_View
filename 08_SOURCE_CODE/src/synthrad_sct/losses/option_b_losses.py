"""Option B nested objective: occupancy SoftDice/BCE + conditional HU-stratum L1.

L_total = 100 * (L1_valid + alpha * L_occ + beta * L_cond) + 50 * (1 - SSIM_valid)

When alpha==0 or beta==0, the corresponding term is omitted from the graph
(not multiplied by zero). Historical dense-aux nesting is untouched.
"""

from __future__ import annotations

from typing import Any

import torch
from torch.nn import functional as F

from synthrad_sct.constants import CT_MAX_HU, CT_MIN_HU
from synthrad_sct.losses.native_patch_losses import (
    DEFAULT_L1_WEIGHT,
    DEFAULT_SSIM_WEIGHT,
    valid_region_l1,
    valid_region_ssim_loss,
)
from synthrad_sct.losses.pix2pix_losses import hu_threshold_to_normalized

SOFT_DICE_EPS: float = 1e-6
OCC_HU_THRESHOLD: float = 200.0

# Frozen Option B coefficients / weights (authoritative freeze)
FROZEN_ALPHA: float = 14.199217784778483
FROZEN_BETA: float = 0.04717660999999788
FROZEN_W_K: tuple[float, float, float, float] = (
    0.8037741267728652,
    0.9474377531243,
    1.3609796302632735,
    4.703675551284539,
)
BIN_HU_EDGES: tuple[float, float, float, float, float] = (200.0, 500.0, 1000.0, 1500.0, 3071.0)
BIN_LABELS: tuple[str, str, str, str] = (
    "[200,500)",
    "[500,1000)",
    "[1000,1500)",
    "[1500,3071]",
)


def _graph_zero(ref: torch.Tensor) -> torch.Tensor:
    return ref.sum() * 0.0


def soft_dice_loss(
    logits: torch.Tensor,
    y: torch.Tensor,
    domain: torch.Tensor,
    *,
    eps: float = SOFT_DICE_EPS,
) -> torch.Tensor:
    """Per-item SoftDice on domain; caller handles zero-positive / empty."""
    p = torch.sigmoid(logits)
    d = domain.to(dtype=p.dtype)
    num = 2.0 * (p * y * d).sum() + float(eps)
    den = (p * d).sum() + (y * d).sum() + float(eps)
    return 1.0 - num / den


def occupancy_loss(
    logits: torch.Tensor,
    ct: torch.Tensor,
    body_mask: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    bone_hu: float = OCC_HU_THRESHOLD,
    ct_min_hu: float = CT_MIN_HU,
    ct_max_hu: float = CT_MAX_HU,
    eps: float = SOFT_DICE_EPS,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Batch-mean L_occ = 0.5 BCE + 0.5 SoftDice with amended empty rules."""
    t200 = hu_threshold_to_normalized(bone_hu, ct_min_hu, ct_max_hu)
    stats: dict[str, Any] = {
        "n_items": 0,
        "n_zero_pos": 0,
        "n_empty_domain": 0,
        "n_positives": 0,
        "bce_sum": 0.0,
        "dice_sum": 0.0,
        "all_empty": 0.0,
    }
    losses: list[torch.Tensor] = []
    bce_parts: list[torch.Tensor] = []
    dice_parts: list[torch.Tensor] = []
    for i in range(int(logits.shape[0])):
        dom = (body_mask[i] > 0) & (valid_mask[i] > 0)
        if int(dom.sum()) == 0:
            stats["n_empty_domain"] += 1
            continue
        y = (ct[i].clamp(-1, 1) >= t200) & dom
        yf = y.to(dtype=logits.dtype)
        bce = F.binary_cross_entropy_with_logits(logits[i][dom], yf[dom])
        n_pos = int(y.sum())
        stats["n_positives"] += n_pos
        if n_pos == 0:
            stats["n_zero_pos"] += 1
            ld = _graph_zero(logits[i])
        else:
            ld = soft_dice_loss(logits[i], yf, dom, eps=eps)
        item = 0.5 * bce + 0.5 * ld
        losses.append(item)
        bce_parts.append(bce.detach())
        dice_parts.append(ld.detach())
        stats["n_items"] += 1
    if not losses:
        return _graph_zero(logits), {**stats, "all_empty": 1.0, "L_occ_bce": 0.0, "L_occ_dice": 0.0}
    locc = torch.stack(losses).mean()
    stats["L_occ_bce"] = float(torch.stack(bce_parts).mean().item()) if bce_parts else 0.0
    stats["L_occ_dice"] = float(torch.stack(dice_parts).mean().item()) if dice_parts else 0.0
    stats["all_empty"] = 0.0
    return locc, stats


def _bin_index_map(
    ct: torch.Tensor,
    *,
    ct_min_hu: float,
    ct_max_hu: float,
) -> torch.Tensor:
    """Bin ids 0..3 from reference CT; -1 elsewhere. Inclusive upper at 3071."""
    x = ct.clamp(-1, 1)
    edges = [hu_threshold_to_normalized(h, ct_min_hu, ct_max_hu) for h in BIN_HU_EDGES]
    bi = torch.full_like(x, -1, dtype=torch.long)
    bi = torch.where((x >= edges[0]) & (x < edges[1]), torch.zeros_like(bi), bi)
    bi = torch.where((x >= edges[1]) & (x < edges[2]), torch.ones_like(bi), bi)
    bi = torch.where((x >= edges[2]) & (x < edges[3]), torch.full_like(bi, 2), bi)
    # inclusive upper endpoint for last bin
    bi = torch.where((x >= edges[3]) & (x <= edges[4] + 1e-6), torch.full_like(bi, 3), bi)
    return bi


def conditional_intensity_loss(
    pred: torch.Tensor,
    ct: torch.Tensor,
    body_mask: torch.Tensor,
    valid_mask: torch.Tensor,
    w_k: tuple[float, ...] | list[float] | torch.Tensor = FROZEN_W_K,
    *,
    ct_min_hu: float = CT_MIN_HU,
    ct_max_hu: float = CT_MAX_HU,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Minibatch voxelwise weighted L1 over reference-bone domain (no per-bin means)."""
    w = torch.as_tensor(w_k, dtype=pred.dtype, device=pred.device)
    if w.numel() != 4:
        raise ValueError(f"expected 4 frozen bin weights, got {int(w.numel())}")
    dom = (body_mask > 0) & (valid_mask > 0)
    t200 = hu_threshold_to_normalized(OCC_HU_THRESHOLD, ct_min_hu, ct_max_hu)
    bone = dom & (ct.clamp(-1, 1) >= t200)
    stats: dict[str, Any] = {
        "n_bone": float(bone.sum().item()),
        "empty": 0.0,
        "bin_counts": {lab: 0.0 for lab in BIN_LABELS},
        "bin_weighted_ae_mass": {lab: 0.0 for lab in BIN_LABELS},
    }
    if int(bone.sum()) == 0:
        stats["empty"] = 1.0
        return _graph_zero(pred), stats
    bi = _bin_index_map(ct, ct_min_hu=ct_min_hu, ct_max_hu=ct_max_hu)
    wmap = torch.zeros_like(pred)
    ae = (pred - ct).abs()
    for k, lab in enumerate(BIN_LABELS):
        m = bone & (bi == k)
        wk = w[k]
        wmap = torch.where(m, wk, wmap)
        n_k = float(m.sum().item())
        stats["bin_counts"][lab] = n_k
        if n_k > 0:
            stats["bin_weighted_ae_mass"][lab] = float((wk * ae[m]).sum().item())
    # voxels with bone but failed bin assignment should not occur for valid HU; exclude w=0
    wmap = wmap * bone.to(dtype=pred.dtype)
    den = wmap.sum().clamp_min(1e-12)
    num = (wmap * ae).sum()
    return num / den, stats


def option_b_total_loss(
    pred: torch.Tensor,
    ct: torch.Tensor,
    valid_mask: torch.Tensor,
    body_mask: torch.Tensor,
    occupancy_logits: torch.Tensor | None,
    *,
    alpha: float,
    beta: float,
    w_k: tuple[float, ...] | list[float] = FROZEN_W_K,
    l1_weight: float = DEFAULT_L1_WEIGHT,
    ssim_weight: float = DEFAULT_SSIM_WEIGHT,
    ssim_data_range: float = 2.0,
    ct_min_hu: float = CT_MIN_HU,
    ct_max_hu: float = CT_MAX_HU,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Canonical Option B assembler used by all arms via config coefficients."""
    if float(l1_weight) != 100.0 or float(ssim_weight) != 50.0:
        # Pilot configs must use frozen 100/50; allow override only if explicit (still log).
        pass
    l1 = valid_region_l1(pred, ct, valid_mask)
    ssim_raw, ssim_stats = valid_region_ssim_loss(
        pred, ct, valid_mask, data_range=float(ssim_data_range)
    )

    a = float(alpha)
    b = float(beta)
    locc = pred.new_zeros(())
    lcond = pred.new_zeros(())
    occ_stats: dict[str, Any] = {"omitted": True}
    cond_stats: dict[str, Any] = {"omitted": True}

    nested = l1
    if a != 0.0:
        if occupancy_logits is None:
            raise ValueError("alpha!=0 requires occupancy_logits")
        locc, occ_stats = occupancy_loss(
            occupancy_logits,
            ct,
            body_mask,
            valid_mask,
            ct_min_hu=ct_min_hu,
            ct_max_hu=ct_max_hu,
        )
        occ_stats["omitted"] = False
        nested = nested + a * locc
    if b != 0.0:
        lcond, cond_stats = conditional_intensity_loss(
            pred,
            ct,
            body_mask,
            valid_mask,
            w_k=w_k,
            ct_min_hu=ct_min_hu,
            ct_max_hu=ct_max_hu,
        )
        cond_stats["omitted"] = False
        nested = nested + b * lcond

    total = float(l1_weight) * nested + float(ssim_weight) * ssim_raw
    parts: dict[str, Any] = {
        "total": total.detach(),
        "l1_valid_raw": l1.detach(),
        "ssim_loss_raw": ssim_stats["ssim"],
        "L_occ": locc.detach() if a != 0.0 else pred.new_zeros(()),
        "L_cond": lcond.detach() if b != 0.0 else pred.new_zeros(()),
        "alpha": pred.new_tensor(a),
        "beta": pred.new_tensor(b),
        "contrib_100_L1": (float(l1_weight) * l1).detach(),
        "contrib_100_alpha_Locc": (float(l1_weight) * a * locc).detach() if a != 0.0 else pred.new_zeros(()),
        "contrib_100_beta_Lcond": (float(l1_weight) * b * lcond).detach() if b != 0.0 else pred.new_zeros(()),
        "contrib_50_ssim": (float(ssim_weight) * ssim_raw).detach(),
        "occ_stats": occ_stats,
        "cond_stats": cond_stats,
        "objective": "option_b_nested",
    }
    if a != 0.0:
        parts["L_occ_bce"] = pred.new_tensor(float(occ_stats.get("L_occ_bce", 0.0)))
        parts["L_occ_dice"] = pred.new_tensor(float(occ_stats.get("L_occ_dice", 0.0)))
    return total, parts
