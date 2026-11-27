"""Native-patch L1 + SSIM losses (Phase 1).

Isolated from V1 ``pix2pix_losses`` — does not modify that module.

Freeze: ``L = 100 * L1_valid + 50 * (1 - SSIM_valid)`` with
``docs/NATIVE_PATCH_IMPLEMENTATION_FREEZE.md`` §B.

V1 SSIM call site (``ssim_reconstruction_loss``) invokes::

    structural_similarity_index_measure(
        fake_ct.float(),
        real_ct.float(),
        data_range=...,
        reduction=\"elementwise_mean\",
    )

All other TorchMetrics kwargs therefore use library defaults. Those defaults are
**pinned explicitly** below after verification against the installed torchmetrics
API (``gaussian_kernel=True``, ``sigma=1.5``, ``kernel_size=11``, ``k1=0.01``,
``k2=0.03``). When ``gaussian_kernel=True``, torchmetrics sizes the Gaussian from
``sigma`` (for ``sigma=1.5`` → support 11); ``kernel_size`` is still pinned for
documentation and for the valid-window support test.
"""

from __future__ import annotations

from typing import Any

import torch
from torch.nn import functional as F

from synthrad_sct.constants import CT_MAX_HU, CT_MIN_HU
from synthrad_sct.losses.pix2pix_losses import hu_threshold_to_normalized, ssim_reconstruction_loss

# --- Pinned V1 TorchMetrics SSIM parameters (do not drift) ---
V1_SSIM_GAUSSIAN_KERNEL: bool = True
V1_SSIM_SIGMA: float = 1.5
V1_SSIM_KERNEL_SIZE: int = 11
V1_SSIM_K1: float = 0.01
V1_SSIM_K2: float = 0.03
V1_SSIM_REDUCTION: str = "elementwise_mean"
V1_SSIM_DATA_RANGE: float = 2.0

# Effective spatial support for “window fully inside M_valid”.
# Matches torchmetrics gaussian size for sigma=1.5: int(3.5*1.5+0.5)*2+1 = 11.
V1_SSIM_EFFECTIVE_KERNEL: int = 11

DEFAULT_L1_WEIGHT: float = 100.0
DEFAULT_SSIM_WEIGHT: float = 50.0
DEFAULT_DENSE_LAMBDA: float = 0.015
DEFAULT_DENSE_HU_THRESHOLD: float = 500.0


def v1_ssim_torchmetrics_kwargs(data_range: float = V1_SSIM_DATA_RANGE) -> dict[str, Any]:
    """Exact kwargs matching V1 ``ssim_reconstruction_loss`` + library defaults."""
    return {
        "gaussian_kernel": V1_SSIM_GAUSSIAN_KERNEL,
        "sigma": V1_SSIM_SIGMA,
        "kernel_size": V1_SSIM_KERNEL_SIZE,
        "reduction": V1_SSIM_REDUCTION,
        "data_range": float(data_range),
        "k1": V1_SSIM_K1,
        "k2": V1_SSIM_K2,
    }


def _assert_nchw(name: str, t: torch.Tensor) -> None:
    if not isinstance(t, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(t)!r}")
    if t.ndim != 4:
        raise ValueError(f"{name} must be NCHW (4D), got shape {tuple(t.shape)}")
    if t.shape[1] != 1:
        raise ValueError(f"{name} must have C=1, got shape {tuple(t.shape)}")


def _assert_binary_mask(name: str, m: torch.Tensor) -> None:
    _assert_nchw(name, m)
    uniq = torch.unique(m.detach())
    if uniq.numel() > 2:
        raise ValueError(f"{name} must be binary {{0,1}}, found >2 unique values")
    bad = (uniq != 0) & (uniq != 1)
    if bool(bad.any().item()):
        raise ValueError(f"{name} must be binary {{0,1}}, got values {uniq.tolist()}")


def valid_region_l1(
    pred: torch.Tensor,
    target: torch.Tensor,
    valid_mask: torch.Tensor,
) -> torch.Tensor:
    """Mean absolute error over ``M_valid=1`` pixels (includes real background).

    Empty valid mask raises ``ValueError``.
    """
    _assert_nchw("pred", pred)
    _assert_nchw("target", target)
    _assert_binary_mask("valid_mask", valid_mask)
    if pred.shape != target.shape or pred.shape != valid_mask.shape:
        raise ValueError(
            f"shape mismatch pred{tuple(pred.shape)} target{tuple(target.shape)} "
            f"valid{tuple(valid_mask.shape)}"
        )
    if not torch.isfinite(pred).all() or not torch.isfinite(target).all():
        raise ValueError("pred and target must be finite")

    valid = valid_mask.to(dtype=pred.dtype)
    n_valid = valid.sum()
    if float(n_valid.item()) <= 0:
        raise ValueError("valid_mask has no valid pixels (empty M_valid)")
    return (pred - target).abs().mul(valid).sum() / n_valid


def _ssim_full_map(
    pred: torch.Tensor,
    target: torch.Tensor,
    *,
    data_range: float,
) -> torch.Tensor:
    """Full SSIM image ``(N,1,H,W)`` with pinned V1 TorchMetrics parameters."""
    from torchmetrics.functional.image import structural_similarity_index_measure

    kwargs = v1_ssim_torchmetrics_kwargs(data_range)
    # ``return_full_image`` returns ``(per_sample_mean, full_map)``.
    _per_sample, full = structural_similarity_index_measure(
        pred.float(),
        target.float(),
        gaussian_kernel=kwargs["gaussian_kernel"],
        sigma=kwargs["sigma"],
        kernel_size=kwargs["kernel_size"],
        data_range=kwargs["data_range"],
        k1=kwargs["k1"],
        k2=kwargs["k2"],
        reduction=None,
        return_full_image=True,
        return_contrast_sensitivity=False,
    )
    if full.ndim == 3:
        full = full.unsqueeze(1)
    if full.shape != pred.shape:
        raise RuntimeError(
            f"SSIM map shape {tuple(full.shape)} != pred shape {tuple(pred.shape)}"
        )
    return full


def _eligible_ssim_window_mask(valid_mask: torch.Tensor, kernel_size: int) -> torch.Tensor:
    """``(N,1,H,W)`` bool: kernel support fully inside ``M_valid`` and inside the tensor."""
    if kernel_size % 2 != 1:
        raise ValueError(f"kernel_size must be odd, got {kernel_size}")
    _n, _c, h, w = valid_mask.shape
    r = kernel_size // 2
    if h < kernel_size or w < kernel_size:
        return torch.zeros_like(valid_mask, dtype=torch.bool)

    # Pad invalid (=1) around the border so centres near the tensor edge whose
    # TorchMetrics support would leave the image are not eligible.
    inv = 1.0 - valid_mask.float()
    inv_pad = F.pad(inv, (r, r, r, r), mode="constant", value=1.0)
    pooled_inv = F.max_pool2d(inv_pad, kernel_size=kernel_size, stride=1, padding=0)
    if pooled_inv.shape[-2:] != (h, w):
        raise RuntimeError(
            f"eligible pool shape {tuple(pooled_inv.shape)} != valid {tuple(valid_mask.shape)}"
        )
    return pooled_inv <= 0


def valid_region_ssim_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    data_range: float = V1_SSIM_DATA_RANGE,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Batch-mean ``1 - SSIM`` with per-sample valid-window rules.

    - If a sample's ``M_valid`` is identically one → exact V1 ``ssim_reconstruction_loss``.
    - Else → TorchMetrics full SSIM map (pinned V1 params); average only over windows
      whose entire support lies inside valid geometry; if none, that sample's term is 0
      and ``ssim_skipped_no_valid_window`` increments.

    Returns scalar loss = mean over batch of per-sample ``1-SSIM`` terms.
    """
    _assert_nchw("pred", pred)
    _assert_nchw("target", target)
    _assert_binary_mask("valid_mask", valid_mask)
    if pred.shape != target.shape or pred.shape != valid_mask.shape:
        raise ValueError(
            f"shape mismatch pred{tuple(pred.shape)} target{tuple(target.shape)} "
            f"valid{tuple(valid_mask.shape)}"
        )
    if float(data_range) <= 0:
        raise ValueError(f"data_range must be positive, got {data_range}")
    if not torch.isfinite(pred).all() or not torch.isfinite(target).all():
        raise ValueError("pred and target must be finite")

    n = pred.shape[0]
    per_sample: list[torch.Tensor] = []
    n_eligible_total = 0
    n_skipped = 0

    # Fast path: entire batch unpadded → single V1 call (exact parity).
    if bool((valid_mask > 0).all().item()):
        raw = ssim_reconstruction_loss(pred, target, data_range=float(data_range))
        stats = {
            "ssim": raw.detach(),
            "ssim_mean": (1.0 - raw).detach(),
            "n_eligible_windows": pred.new_tensor(
                float(n * pred.shape[2] * pred.shape[3])
            ),
            "ssim_skipped_no_valid_window": pred.new_zeros(()),
        }
        return raw, stats

    ssim_map = _ssim_full_map(pred, target, data_range=float(data_range))
    eligible = _eligible_ssim_window_mask(valid_mask, V1_SSIM_EFFECTIVE_KERNEL)

    for i in range(n):
        v_i = valid_mask[i : i + 1]
        if bool((v_i > 0).all().item()):
            # Unpadded sample inside a mixed batch: exact V1 on this item.
            term = ssim_reconstruction_loss(
                pred[i : i + 1], target[i : i + 1], data_range=float(data_range)
            )
            per_sample.append(term)
            n_eligible_total += int(pred.shape[2] * pred.shape[3])
            continue

        elig_i = eligible[i]
        n_elig = int(elig_i.sum().item())
        if n_elig <= 0:
            per_sample.append(pred.new_zeros(()))
            n_skipped += 1
            continue
        ssim_i = ssim_map[i][elig_i].mean()
        per_sample.append(1.0 - ssim_i)
        n_eligible_total += n_elig

    stacked = torch.stack([t.reshape(()) for t in per_sample], dim=0)
    raw = stacked.mean()
    # ssim_mean: batch mean of per-sample SSIM (= 1 - term), NaN if all skipped
    if n_skipped == n:
        ssim_mean_t = pred.new_tensor(float("nan"))
    else:
        ssim_mean_t = (1.0 - stacked).mean().detach()
    stats = {
        "ssim": raw.detach(),
        "ssim_mean": ssim_mean_t,
        "n_eligible_windows": pred.new_tensor(float(n_eligible_total)),
        "ssim_skipped_no_valid_window": pred.new_tensor(float(n_skipped)),
    }
    return raw, stats


def dense_bone_mask_native(
    target: torch.Tensor,
    body_mask: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    dense_hu_threshold: float = DEFAULT_DENSE_HU_THRESHOLD,
    ct_min_hu: float = CT_MIN_HU,
    ct_max_hu: float = CT_MAX_HU,
) -> torch.Tensor:
    """Boolean dense mask: ref CT ≥ thr ∩ body ∩ valid (A1 threshold helper).

    Thresholding matches A1 ``dense_bone_l1_loss``: clamp target to ``[-1, 1]``,
    compare to ``hu_threshold_to_normalized(dense_hu_threshold)``. Reference CT
    only — never predictions.
    """
    _assert_nchw("target", target)
    _assert_binary_mask("body_mask", body_mask)
    _assert_binary_mask("valid_mask", valid_mask)
    if target.shape != body_mask.shape or target.shape != valid_mask.shape:
        raise ValueError(
            f"shape mismatch target{tuple(target.shape)} body{tuple(body_mask.shape)} "
            f"valid{tuple(valid_mask.shape)}"
        )
    x = target.float().clamp(-1.0, 1.0)
    t_dense = hu_threshold_to_normalized(float(dense_hu_threshold), ct_min_hu, ct_max_hu)
    inside = body_mask > 0
    valid = valid_mask > 0
    return inside & valid & (x >= t_dense)


def dense_bone_l1_native(
    pred: torch.Tensor,
    target: torch.Tensor,
    body_mask: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    dense_hu_threshold: float = DEFAULT_DENSE_HU_THRESHOLD,
    ct_min_hu: float = CT_MIN_HU,
    ct_max_hu: float = CT_MAX_HU,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """A1-compatible dense L1: **global** mean over selected dense voxels in the batch.

    Matches ``dense_bone_l1_loss`` reduction (not per-sample-then-average):

    ``L_dense = sum(|pred-gt| * M_dense) / n_dense`` if ``n_dense > 0`` else ``0``.

    ``M_dense = (GT_norm >= t_500) ∩ M_body ∩ M_valid``.
    """
    _assert_nchw("pred", pred)
    _assert_nchw("target", target)
    if pred.shape != target.shape:
        raise ValueError(f"shape mismatch pred{tuple(pred.shape)} target{tuple(target.shape)}")
    if not torch.isfinite(pred).all() or not torch.isfinite(target).all():
        raise ValueError("pred and target must be finite")

    dense = dense_bone_mask_native(
        target,
        body_mask,
        valid_mask,
        dense_hu_threshold=dense_hu_threshold,
        ct_min_hu=ct_min_hu,
        ct_max_hu=ct_max_hu,
    )
    abs_err = (pred - target).abs()
    n_dense_t = dense.sum().to(dtype=abs_err.dtype)
    has_dense = (n_dense_t > 0).to(dtype=abs_err.dtype)
    denom = n_dense_t.clamp_min(1.0)
    # Same gating pattern as A1: finite zero when empty; grads only on dense voxels.
    l_dense = (abs_err * dense.to(dtype=abs_err.dtype)).sum() / denom * has_dense
    stats = {
        "dense_l1_raw": l_dense.detach(),
        "n_dense": n_dense_t.detach(),
        "dense_fraction_of_batch": (n_dense_t / float(pred.numel())).detach(),
        "dense_hu_threshold": pred.new_tensor(float(dense_hu_threshold)),
    }
    return l_dense, stats


def native_patch_reconstruction_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    body_mask: torch.Tensor | None = None,
    l1_weight: float = DEFAULT_L1_WEIGHT,
    ssim_weight: float = DEFAULT_SSIM_WEIGHT,
    ssim_data_range: float = V1_SSIM_DATA_RANGE,
    dense_bone_l1: dict[str, Any] | None = None,
    ct_min_hu: float = CT_MIN_HU,
    ct_max_hu: float = CT_MAX_HU,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Native-patch objective with optional nested dense-bone auxiliary L1.

    Baseline (dense disabled or ``lambda_dense=0``)::

        L = 100 * L1_valid + 50 * (1 - SSIM_valid)

    Dense enabled (approved nesting, matching A1 algebra)::

        L = 100 * (L1_valid + lambda_dense * L_dense) + 50 * (1 - SSIM_valid)

    with effective dense contribution ``(l1_weight * lambda_dense) * L_dense``
    (``1.5 * L_dense`` when l1_weight=100 and lambda_dense=0.015).

    Component keys (normalized intensity, not HU):
    ``l1_valid_raw``, ``dense_l1_raw``, ``dense_l1_weighted``, ``ssim_loss_raw``,
    ``ssim_weighted``, ``total_loss``. Legacy aliases ``l1`` / ``ssim`` / ``total``
    remain for existing callers.
    """
    db = dense_bone_l1 or {}
    dense_enabled = bool(db.get("enabled", False))
    lambda_dense = float(db.get("lambda_dense", DEFAULT_DENSE_LAMBDA))
    dense_thr = float(db.get("dense_hu_threshold", DEFAULT_DENSE_HU_THRESHOLD))
    if dense_enabled and body_mask is None:
        raise ValueError("body_mask is required when dense_bone_l1.enabled is true")

    l1 = valid_region_l1(pred, target, valid_mask)
    ssim_raw, ssim_stats = valid_region_ssim_loss(
        pred, target, valid_mask, data_range=float(ssim_data_range)
    )

    if dense_enabled and float(lambda_dense) != 0.0:
        l_dense, dense_stats = dense_bone_l1_native(
            pred,
            target,
            body_mask,  # type: ignore[arg-type]
            valid_mask,
            dense_hu_threshold=dense_thr,
            ct_min_hu=float(db.get("ct_min_hu", ct_min_hu)),
            ct_max_hu=float(db.get("ct_max_hu", ct_max_hu)),
        )
    else:
        l_dense = pred.new_zeros(())
        dense_stats = {
            "dense_l1_raw": l_dense.detach(),
            "n_dense": pred.new_zeros(()),
            "dense_fraction_of_batch": pred.new_zeros(()),
            "dense_hu_threshold": pred.new_tensor(dense_thr),
        }

    # Nested form: l1_weight * (L1_valid + lambda * L_dense) + ssim_weight * (1-SSIM)
    l1_nested = l1 + float(lambda_dense) * l_dense
    total = float(l1_weight) * l1_nested + float(ssim_weight) * ssim_raw
    dense_weighted = (float(l1_weight) * float(lambda_dense) * l_dense).detach()

    parts: dict[str, torch.Tensor] = {
        # Documented component names
        "l1_valid_raw": l1.detach(),
        "dense_l1_raw": dense_stats["dense_l1_raw"],
        "dense_l1_weighted": dense_weighted,
        "ssim_loss_raw": ssim_stats["ssim"],
        "ssim_weighted": (float(ssim_weight) * ssim_raw).detach(),
        "total_loss": total.detach(),
        # Legacy aliases (existing tests / train logging)
        "l1": l1.detach(),
        "ssim": ssim_stats["ssim"],
        "ssim_mean": ssim_stats["ssim_mean"],
        "l1_weighted": (float(l1_weight) * l1).detach(),
        "total": total.detach(),
        "n_eligible_windows": ssim_stats["n_eligible_windows"],
        "ssim_skipped_no_valid_window": ssim_stats["ssim_skipped_no_valid_window"],
        "n_valid_pixels": valid_mask.to(dtype=pred.dtype).sum().detach(),
        "n_dense": dense_stats["n_dense"],
        "dense_fraction_of_batch": dense_stats["dense_fraction_of_batch"],
        "lambda_dense": pred.new_tensor(float(lambda_dense) if dense_enabled else 0.0),
        "dense_bone_l1_enabled": pred.new_tensor(1.0 if dense_enabled else 0.0),
        "dense_hu_threshold": dense_stats["dense_hu_threshold"],
    }
    return total, parts
