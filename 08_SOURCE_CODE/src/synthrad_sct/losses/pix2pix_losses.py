"""Pix2Pix losses with separable logging terms.

Optional differentiable SSIM reconstruction (``1 - SSIM``) is supported via
``ssim_weight`` in :func:`generator_loss` (default 0 = disabled / baseline).

Bone-weighted L1 is optional and disabled by default so the baseline Pix2Pix
run remains unchanged.
"""

from __future__ import annotations

from typing import Any

import torch
from torch.nn import functional as F

from synthrad_sct.constants import CT_MAX_HU, CT_MIN_HU


def gan_loss_d(real_logits: torch.Tensor, fake_logits: torch.Tensor) -> torch.Tensor:
    loss_real = F.binary_cross_entropy_with_logits(real_logits, torch.ones_like(real_logits))
    loss_fake = F.binary_cross_entropy_with_logits(fake_logits, torch.zeros_like(fake_logits))
    return 0.5 * (loss_real + loss_fake)


def gan_loss_g(fake_logits: torch.Tensor) -> torch.Tensor:
    return F.binary_cross_entropy_with_logits(fake_logits, torch.ones_like(fake_logits))


def normalized_ct_to_hu(
    value: torch.Tensor,
    ct_min_hu: float = CT_MIN_HU,
    ct_max_hu: float = CT_MAX_HU,
) -> torch.Tensor:
    """Inverse of training CT normalization: clipped [-1, 1] → HU."""
    if ct_max_hu <= ct_min_hu:
        raise ValueError(f"Invalid CT range: [{ct_min_hu}, {ct_max_hu}]")
    x = value.clamp(-1.0, 1.0)
    return ((x + 1.0) * 0.5 * (ct_max_hu - ct_min_hu)) + ct_min_hu


def hu_threshold_to_normalized(
    hu: float,
    ct_min_hu: float = CT_MIN_HU,
    ct_max_hu: float = CT_MAX_HU,
) -> float:
    """Map a HU threshold into the network's normalized CT space."""
    if ct_max_hu <= ct_min_hu:
        raise ValueError(f"Invalid CT range: [{ct_min_hu}, {ct_max_hu}]")
    return float((hu - ct_min_hu) / (ct_max_hu - ct_min_hu) * 2.0 - 1.0)


def bone_mask_from_normalized_ct(
    real_ct_norm: torch.Tensor,
    *,
    bone_hu_threshold: float = 200.0,
    ct_min_hu: float = CT_MIN_HU,
    ct_max_hu: float = CT_MAX_HU,
) -> torch.Tensor:
    """Boolean bone mask from ground-truth CT in normalized [-1, 1] space.

    Bone is defined as GT CT HU ≥ ``bone_hu_threshold`` after correct inverse
    mapping of the training normalization.
    """
    gt_hu = normalized_ct_to_hu(real_ct_norm, ct_min_hu=ct_min_hu, ct_max_hu=ct_max_hu)
    return gt_hu >= float(bone_hu_threshold)


def tissue_masks_from_normalized_ct(
    real_ct_norm: torch.Tensor,
    patient_mask: torch.Tensor | None = None,
    *,
    air_hu_max: float = -500.0,
    soft_hu_min: float = -500.0,
    soft_hu_max: float = 200.0,
    bone_hu_min: float = 200.0,
    ct_min_hu: float = CT_MIN_HU,
    ct_max_hu: float = CT_MAX_HU,
) -> dict[str, torch.Tensor]:
    """Boolean tissue masks inside the patient outline (reference CT HU).

    Thresholds match evaluation diagnostics:
      air:  GT HU < -500
      soft: -500 ≤ GT HU < 200
      bone: GT HU ≥ 200

    Outside-mask voxels are False in all tissue masks. Mask construction uses
    float32 HU for stable thresholding under AMP.
    """
    if patient_mask is None:
        inside = torch.ones_like(real_ct_norm, dtype=torch.bool)
    else:
        if patient_mask.shape != real_ct_norm.shape:
            raise ValueError(f"Mask shape {patient_mask.shape} != CT {real_ct_norm.shape}")
        inside = patient_mask > 0

    # Threshold in normalized space via the same affine HU mapping used for
    # training CT scaling. This preserves exact inclusive/exclusive boundaries
    # at -500 / 200 HU without float round-trip drift from norm→HU→compare.
    x = real_ct_norm.float().clamp(-1.0, 1.0)
    t_air = hu_threshold_to_normalized(air_hu_max, ct_min_hu, ct_max_hu)
    t_soft_lo = hu_threshold_to_normalized(soft_hu_min, ct_min_hu, ct_max_hu)
    t_soft_hi = hu_threshold_to_normalized(soft_hu_max, ct_min_hu, ct_max_hu)
    t_bone = hu_threshold_to_normalized(bone_hu_min, ct_min_hu, ct_max_hu)
    air = inside & (x < t_air)
    soft = inside & (x >= t_soft_lo) & (x < t_soft_hi)
    bone = inside & (x >= t_bone)
    return {"air": air, "soft": soft, "bone": bone, "inside": inside}


def adaptive_tissue_l1_loss(
    fake_ct: torch.Tensor,
    real_ct: torch.Tensor,
    patient_mask: torch.Tensor | None = None,
    *,
    tissue_weights: dict[str, float] | None = None,
    air_hu_max: float = -500.0,
    soft_hu_min: float = -500.0,
    soft_hu_max: float = 200.0,
    bone_hu_min: float = 200.0,
    ct_min_hu: float = CT_MIN_HU,
    ct_max_hu: float = CT_MAX_HU,
    normalize_weights: bool = True,
    eps: float = 1e-8,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Unmasked-domain L1 with adaptive in-mask tissue coefficients.

    Weight map before normalization:
      - outside patient mask: 1
      - inside air / soft / bone: corresponding relative coefficients

    With ``normalize_weights=True``, divide by the mean over **all** pixels so
    ``E[w] = 1`` on the baseline L1 reduction domain. When all tissue
    coefficients equal 1, this recovers ``F.l1_loss`` (within float tolerance).
    """
    if fake_ct.shape != real_ct.shape:
        raise ValueError(f"Shape mismatch fake{fake_ct.shape} real{real_ct.shape}")

    tw = tissue_weights or {"air": 1.0, "soft": 1.0, "bone": 1.0}
    w_air = float(tw.get("air", 1.0))
    w_soft = float(tw.get("soft", 1.0))
    w_bone = float(tw.get("bone", 1.0))

    masks = tissue_masks_from_normalized_ct(
        real_ct,
        patient_mask,
        air_hu_max=air_hu_max,
        soft_hu_min=soft_hu_min,
        soft_hu_max=soft_hu_max,
        bone_hu_min=bone_hu_min,
        ct_min_hu=ct_min_hu,
        ct_max_hu=ct_max_hu,
    )
    inside = masks["inside"]
    air, soft, bone = masks["air"], masks["soft"], masks["bone"]

    weights = torch.ones_like(real_ct)
    weights = torch.where(air, fake_ct.new_full((), w_air), weights)
    weights = torch.where(soft, fake_ct.new_full((), w_soft), weights)
    weights = torch.where(bone, fake_ct.new_full((), w_bone), weights)
    # Outside-mask voxels remain 1 (already ones_like).

    mean_w = weights.mean()
    if normalize_weights:
        weights = weights / mean_w.clamp_min(eps)

    abs_err = (fake_ct - real_ct).abs()
    # Weighted L1 (training objective) stays in autocast dtype; diagnostic
    # tissue sums/counts use float32 so 256²×batch tallies do not overflow fp16.
    l1 = (abs_err * weights).mean()
    abs_err_f32 = abs_err.detach().float()
    weights_f32 = weights.detach().float()

    def _region_abs_stats(region: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Empty regions yield sum 0 / count 0 without host sync (.item()).
        n = region.sum().to(dtype=torch.float32)
        s = abs_err_f32[region].sum()
        return s, n

    air_sum, air_n = _region_abs_stats(air)
    soft_sum, soft_n = _region_abs_stats(soft)
    bone_sum, bone_n = _region_abs_stats(bone)

    def _safe_mean_w(region: torch.Tensor) -> torch.Tensor:
        n = region.sum().to(dtype=torch.float32)
        # Avoid .item(): empty → NaN, else mean over region.
        total = weights_f32[region].sum()
        return torch.where(
            n > 0,
            total / n.clamp_min(eps),
            weights_f32.new_tensor(float("nan")),
        )

    stats = {
        "l1": l1.detach(),
        "mean_weight_before_norm": mean_w.detach(),
        "n_pixels": torch.tensor(float(fake_ct.numel()), device=fake_ct.device, dtype=torch.float32),
        "n_inside_mask": inside.sum().to(dtype=torch.float32).detach(),
        "n_air": air_n.detach(),
        "n_soft": soft_n.detach(),
        "n_bone": bone_n.detach(),
        "abs_sum_air": air_sum,
        "abs_sum_soft": soft_sum,
        "abs_sum_bone": bone_sum,
        "eff_w_air": _safe_mean_w(air),
        "eff_w_soft": _safe_mean_w(soft),
        "eff_w_bone": _safe_mean_w(bone),
        "eff_w_outside": _safe_mean_w(~inside),
        "coeff_air": fake_ct.new_tensor(w_air),
        "coeff_soft": fake_ct.new_tensor(w_soft),
        "coeff_bone": fake_ct.new_tensor(w_bone),
    }
    return l1, stats


def bone_weighted_l1_loss(
    fake_ct: torch.Tensor,
    real_ct: torch.Tensor,
    patient_mask: torch.Tensor | None = None,
    *,
    bone_hu_threshold: float = 200.0,
    bone_weight: float = 2.0,
    base_weight: float = 1.0,
    ct_min_hu: float = CT_MIN_HU,
    ct_max_hu: float = CT_MAX_HU,
    normalize_weights: bool = True,
    eps: float = 1e-8,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Unmasked-domain L1 with 2× weight only on in-mask GT bone voxels.

    Reduction domain matches baseline ``F.l1_loss``: mean over **all** pixels.

    Per-pixel weights before normalization:
      - ``bone_weight`` if ``patient_mask > 0`` and GT HU ≥ threshold
      - ``base_weight`` otherwise (background and non-bone anatomy)

    With ``normalize_weights=True``, weights are divided by their mean over the
    full tensor so ``E[w] = 1`` on the same domain as baseline L1, keeping the
    reconstruction-loss scale comparable.
    """
    if fake_ct.shape != real_ct.shape:
        raise ValueError(f"Shape mismatch fake{fake_ct.shape} real{real_ct.shape}")

    if patient_mask is None:
        inside = torch.ones_like(real_ct, dtype=torch.bool)
    else:
        if patient_mask.shape != real_ct.shape:
            raise ValueError(f"Mask shape {patient_mask.shape} != CT {real_ct.shape}")
        inside = patient_mask > 0

    bone_hu = bone_mask_from_normalized_ct(
        real_ct,
        bone_hu_threshold=bone_hu_threshold,
        ct_min_hu=ct_min_hu,
        ct_max_hu=ct_max_hu,
    )
    # Bone boost only inside the patient outline AND above the HU threshold.
    bone = bone_hu & inside

    weights = torch.where(
        bone,
        fake_ct.new_full((), float(bone_weight)),
        fake_ct.new_full((), float(base_weight)),
    )

    n_all = fake_ct.numel()
    mean_w = weights.mean()
    if normalize_weights:
        weights = weights / mean_w.clamp_min(eps)

    abs_err = (fake_ct - real_ct).abs()
    # Same reduction as F.l1_loss: mean over every element.
    l1 = (abs_err * weights).mean()

    bone_frac = bone.sum().to(weights.dtype) / float(n_all)
    stats = {
        "l1": l1.detach(),
        "bone_fraction": bone_frac.detach(),
        "mean_weight_before_norm": mean_w.detach(),
        "n_pixels": fake_ct.new_tensor(float(n_all)),
        "n_bone_weighted": bone.sum().to(weights.dtype).detach(),
        "n_inside_mask": inside.sum().to(weights.dtype).detach(),
    }
    return l1, stats


def dense_bone_l1_loss(
    fake_ct: torch.Tensor,
    real_ct: torch.Tensor,
    patient_mask: torch.Tensor | None = None,
    *,
    dense_hu_threshold: float = 500.0,
    lambda_dense: float = 0.05,
    ct_min_hu: float = CT_MIN_HU,
    ct_max_hu: float = CT_MAX_HU,
    eps: float = 1e-8,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Baseline global L1 plus separately normalized dense-bone auxiliary L1.

    ``L_recon = L_global + lambda_dense * L_dense`` where:

    - ``L_global`` is exactly ``F.l1_loss`` over the full tensor (baseline domain).
    - ``L_dense`` is the mean absolute error in normalized CT space over reference
      GT voxels with HU ≥ ``dense_hu_threshold`` **and** patient mask > 0.
    - If the dense set is empty, ``L_dense = 0`` (no NaNs; safe for autograd).

    The dense mask is built from **reference CT only**, never from predictions.
    Thresholding uses the same HU↔norm helpers as bone-weighted L1 for AMP-stable
    boundaries.
    """
    if fake_ct.shape != real_ct.shape:
        raise ValueError(f"Shape mismatch fake{fake_ct.shape} real{real_ct.shape}")

    if patient_mask is None:
        inside = torch.ones_like(real_ct, dtype=torch.bool)
    else:
        if patient_mask.shape != real_ct.shape:
            raise ValueError(f"Mask shape {patient_mask.shape} != CT {real_ct.shape}")
        inside = patient_mask > 0

    # Threshold in normalized space (same affine as training CT scaling).
    x = real_ct.float().clamp(-1.0, 1.0)
    t_dense = hu_threshold_to_normalized(dense_hu_threshold, ct_min_hu, ct_max_hu)
    dense = inside & (x >= t_dense)

    l_global = F.l1_loss(fake_ct, real_ct)
    abs_err = (fake_ct - real_ct).abs()
    n_dense_t = dense.sum().to(dtype=abs_err.dtype)
    # Mean over dense voxels when nonempty; explicit zero otherwise.
    # Using clamp_min(1) * has keeps the graph differentiable and finite.
    has_dense = (n_dense_t > 0).to(dtype=abs_err.dtype)
    denom = n_dense_t.clamp_min(1.0)
    l_dense = (abs_err * dense.to(dtype=abs_err.dtype)).sum() / denom * has_dense

    lam = float(lambda_dense)
    l_recon = l_global + lam * l_dense

    n_global = float(fake_ct.numel())
    n_dense = n_dense_t.detach()
    dense_frac = n_dense / max(n_global, 1.0)
    l_dense_weighted = (lam * l_dense).detach()
    # Safe ratio: 0 when global is ~0.
    ratio = l_dense_weighted / l_global.detach().clamp_min(eps)

    stats = {
        "l1": l_recon.detach(),
        "l1_global": l_global.detach(),
        "l1_dense": l_dense.detach(),
        "l1_dense_weighted": l_dense_weighted,
        "l1_dense_to_global_ratio": ratio,
        "n_dense": n_dense,
        "n_pixels": fake_ct.new_tensor(n_global),
        "dense_fraction": dense_frac,
        "lambda_dense": fake_ct.new_tensor(lam),
        "mean_weight_before_norm": fake_ct.new_tensor(1.0),
        "n_bone_weighted": fake_ct.new_tensor(0.0),
        "n_inside_mask": inside.sum().to(dtype=abs_err.dtype).detach(),
        "dense_hu_threshold": fake_ct.new_tensor(float(dense_hu_threshold)),
    }
    return l_recon, stats


def ssim_reconstruction_loss(
    fake_ct: torch.Tensor,
    real_ct: torch.Tensor,
    *,
    data_range: float = 2.0,
) -> torch.Tensor:
    """Differentiable ``1 - SSIM`` on normalized CT tensors (typically [-1, 1]).

    Uses ``torchmetrics.functional.image.structural_similarity_index_measure``.
    ``data_range`` must match the training CT scale (default 2.0 for [-1, 1]).
    Reduction is the batch mean SSIM; the returned loss is ``1 - SSIM`` so that
    minimizing it improves structural similarity.

    This training loss is **not** identical to evaluation SSIM in HU
    (``evaluation.image_metrics`` / skimage) — different domain and library.
    """
    if fake_ct.shape != real_ct.shape:
        raise ValueError(f"Shape mismatch fake{fake_ct.shape} real{real_ct.shape}")
    if float(data_range) <= 0:
        raise ValueError(f"data_range must be positive, got {data_range}")
    from torchmetrics.functional.image import structural_similarity_index_measure

    # torchmetrics expects floating tensors; keep compute graph for backprop.
    ssim = structural_similarity_index_measure(
        fake_ct.float(),
        real_ct.float(),
        data_range=float(data_range),
        reduction="elementwise_mean",
    )
    return 1.0 - ssim


def generator_loss(
    fake_logits: torch.Tensor | None,
    fake_ct: torch.Tensor,
    real_ct: torch.Tensor,
    adversarial_weight: float = 1.0,
    l1_weight: float = 100.0,
    *,
    patient_mask: torch.Tensor | None = None,
    bone_weighted_l1: dict[str, Any] | None = None,
    adaptive_tissue_l1: dict[str, Any] | None = None,
    dense_bone_l1: dict[str, Any] | None = None,
    tissue_weights: dict[str, float] | None = None,
    ct_min_hu: float = CT_MIN_HU,
    ct_max_hu: float = CT_MAX_HU,
    adversarial_training: bool = True,
    ssim_weight: float = 0.0,
    ssim_data_range: float = 2.0,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Generator objective: optional GAN + λ_L1 · L1 + λ_SSIM · (1 − SSIM).

    When ``adversarial_training`` is False, the GAN term is omitted entirely
    (``fake_logits`` may be None). Zeroing ``adversarial_weight`` while keeping
    ``adversarial_training=True`` still requires discriminator logits and does
    not skip D training — use ``training.adversarial_training: false``.

    When bone weighting, adaptive tissue weighting, and dense-bone aux are all
    disabled, reconstruction L1 is the original unmasked ``F.l1_loss``. At most
    one of those three reconstruction variants may be enabled.

    ``ssim_weight`` defaults to 0 (disabled) so existing Pix2Pix configs are
    unchanged. When > 0, SSIM is computed on the same normalized CT tensors as
    L1 (unmasked), with ``ssim_data_range`` matching the CT normalize scale.
    """
    if adversarial_training:
        if fake_logits is None:
            raise ValueError("fake_logits is required when adversarial_training=True")
        gan = gan_loss_g(fake_logits)
        gan_term = float(adversarial_weight) * gan
    else:
        gan = fake_ct.new_zeros(())
        gan_term = fake_ct.new_zeros(())
    bw = bone_weighted_l1 or {}
    at = adaptive_tissue_l1 or {}
    db = dense_bone_l1 or {}
    bone_enabled = bool(bw.get("enabled", False))
    adaptive_enabled = bool(at.get("enabled", False))
    dense_enabled = bool(db.get("enabled", False))
    n_special = int(bone_enabled) + int(adaptive_enabled) + int(dense_enabled)
    if n_special > 1:
        raise ValueError(
            "At most one of bone_weighted_l1, adaptive_tissue_l1, or dense_bone_l1 "
            "may be enabled; disable the others for a controlled ablation."
        )

    if adaptive_enabled:
        l1, l1_stats = adaptive_tissue_l1_loss(
            fake_ct,
            real_ct,
            patient_mask,
            tissue_weights=tissue_weights or at.get("initial_weights"),
            air_hu_max=float(at.get("air_hu_max", -500.0)),
            soft_hu_min=float(at.get("soft_hu_min", -500.0)),
            soft_hu_max=float(at.get("soft_hu_max", 200.0)),
            bone_hu_min=float(at.get("bone_hu_min", 200.0)),
            ct_min_hu=float(at.get("ct_min_hu", ct_min_hu)),
            ct_max_hu=float(at.get("ct_max_hu", ct_max_hu)),
            normalize_weights=bool(at.get("normalize_weights", True)),
        )
        bone_fraction = l1_stats["n_bone"] / l1_stats["n_pixels"].clamp_min(1.0)
    elif bone_enabled:
        l1, l1_stats = bone_weighted_l1_loss(
            fake_ct,
            real_ct,
            patient_mask,
            bone_hu_threshold=float(bw.get("bone_hu_threshold", 200.0)),
            bone_weight=float(bw.get("bone_weight", 2.0)),
            base_weight=float(bw.get("base_weight", 1.0)),
            ct_min_hu=float(bw.get("ct_min_hu", ct_min_hu)),
            ct_max_hu=float(bw.get("ct_max_hu", ct_max_hu)),
            normalize_weights=bool(bw.get("normalize_weights", True)),
        )
        bone_fraction = l1_stats["bone_fraction"]
    elif dense_enabled:
        l1, l1_stats = dense_bone_l1_loss(
            fake_ct,
            real_ct,
            patient_mask,
            dense_hu_threshold=float(db.get("dense_hu_threshold", 500.0)),
            lambda_dense=float(db.get("lambda_dense", 0.05)),
            ct_min_hu=float(db.get("ct_min_hu", ct_min_hu)),
            ct_max_hu=float(db.get("ct_max_hu", ct_max_hu)),
        )
        bone_fraction = fake_ct.new_tensor(float("nan"))
    else:
        # Exact baseline Pix2Pix reconstruction term (unmasked).
        l1 = F.l1_loss(fake_ct, real_ct)
        l1_stats = {
            "l1": l1.detach(),
            "mean_weight_before_norm": fake_ct.new_tensor(1.0),
            "n_pixels": fake_ct.new_tensor(float(fake_ct.numel())),
            "n_bone_weighted": fake_ct.new_tensor(0.0),
            "n_inside_mask": fake_ct.new_tensor(float("nan")),
        }
        bone_fraction = fake_ct.new_tensor(float("nan"))

    ssim_w = float(ssim_weight)
    if ssim_w != 0.0:
        ssim_raw = ssim_reconstruction_loss(
            fake_ct, real_ct, data_range=float(ssim_data_range)
        )
        ssim_term = ssim_w * ssim_raw
    else:
        ssim_raw = fake_ct.new_zeros(())
        ssim_term = fake_ct.new_zeros(())

    total = gan_term + float(l1_weight) * l1 + ssim_term
    parts: dict[str, torch.Tensor] = {
        "gan": gan.detach(),
        "l1": l1_stats["l1"],
        "ssim": ssim_raw.detach(),
        "ssim_weighted": ssim_term.detach(),
        "total": total.detach(),
        "adversarial_training": fake_ct.new_tensor(1.0 if adversarial_training else 0.0),
        "bone_fraction": bone_fraction.detach()
        if torch.is_tensor(bone_fraction)
        else fake_ct.new_tensor(float(bone_fraction)),
        "mean_weight_before_norm": l1_stats["mean_weight_before_norm"],
        "bone_weighted_l1_enabled": fake_ct.new_tensor(1.0 if bone_enabled else 0.0),
        "adaptive_tissue_l1_enabled": fake_ct.new_tensor(1.0 if adaptive_enabled else 0.0),
        "dense_bone_l1_enabled": fake_ct.new_tensor(1.0 if dense_enabled else 0.0),
    }
    for key in (
        "n_air",
        "n_soft",
        "n_bone",
        "abs_sum_air",
        "abs_sum_soft",
        "abs_sum_bone",
        "eff_w_air",
        "eff_w_soft",
        "eff_w_bone",
        "eff_w_outside",
        "coeff_air",
        "coeff_soft",
        "coeff_bone",
        "l1_global",
        "l1_dense",
        "l1_dense_weighted",
        "l1_dense_to_global_ratio",
        "n_dense",
        "dense_fraction",
        "lambda_dense",
        "dense_hu_threshold",
        "n_pixels",
        "n_inside_mask",
    ):
        if key in l1_stats:
            parts[key] = l1_stats[key]
    return total, parts


def discriminator_loss(real_logits: torch.Tensor, fake_logits: torch.Tensor) -> torch.Tensor:
    return gan_loss_d(real_logits, fake_logits)


def optional_extra_losses(
    fake_ct: torch.Tensor,
    real_ct: torch.Tensor,
    cfg: dict[str, Any] | None = None,
) -> dict[str, torch.Tensor]:
    """Legacy hook. SSIM is now applied inside :func:`generator_loss` via ``ssim_weight``.

    Setting ``ssim_weight`` here raises to prevent double-counting if a caller
    still uses this hook. Gradient / perceptual remain unimplemented.
    """
    cfg = cfg or {}
    extras: dict[str, torch.Tensor] = {}
    if cfg.get("ssim_weight", 0):
        raise NotImplementedError(
            "SSIM is applied in generator_loss(ssim_weight=...); "
            "do not also pass ssim_weight through optional_extra_losses"
        )
    if cfg.get("gradient_weight", 0):
        raise NotImplementedError("Gradient loss not enabled in the Pix2Pix baseline")
    if cfg.get("perceptual_weight", 0):
        raise NotImplementedError("Perceptual loss not enabled in the Pix2Pix baseline")
    _ = (fake_ct, real_ct)
    return extras
