"""Slice-level validation during training (HU-space metrics)."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from synthrad_sct.data.normalization import denormalize_ct
from synthrad_sct.evaluation.image_metrics import image_metrics
from synthrad_sct.evaluation.visualization import save_error_panel


def _denormalize_ct_torch(
    value: torch.Tensor,
    ct_min_hu: float,
    ct_max_hu: float,
) -> torch.Tensor:
    x = value.clamp(-1.0, 1.0)
    return ((x + 1.0) * 0.5 * (ct_max_hu - ct_min_hu)) + ct_min_hu


@torch.no_grad()
def validate_slices_fast(
    generator,
    loader,
    device,
    *,
    ct_min_hu: float = -1024.0,
    ct_max_hu: float = 3071.0,
    max_batches: int | None = None,
) -> dict[str, float]:
    """GPU MAE/RMSE/PSNR for frequent training validation (no SSIM/MS-SSIM).

    Primary ``mae_hu`` / ``rmse_hu`` / ``psnr`` use **slice-equal** aggregation:
    per-slice masked metrics are averaged with equal weight per non-empty slice,
    matching :func:`validate_slices` (``nanmean`` of per-slice MAE/RMSE/PSNR).

    Also returns voxel-weighted diagnostics (``mae_hu_voxel``, …) for audits.
    Host syncs are deferred to the end of the loader pass.
    """
    generator.eval()
    data_range = float(ct_max_hu - ct_min_hu)
    # On-device accumulators (avoid per-batch .item()/.float() sync).
    slice_mae_sum = torch.zeros((), device=device, dtype=torch.float64)
    slice_rmse_sum = torch.zeros((), device=device, dtype=torch.float64)
    slice_psnr_sum = torch.zeros((), device=device, dtype=torch.float64)
    n_slices = torch.zeros((), device=device, dtype=torch.float64)
    n_psnr = torch.zeros((), device=device, dtype=torch.float64)
    vox_abs_sum = torch.zeros((), device=device, dtype=torch.float64)
    vox_sq_sum = torch.zeros((), device=device, dtype=torch.float64)
    n_vox = torch.zeros((), device=device, dtype=torch.float64)

    for bi, batch in enumerate(loader):
        if max_batches is not None and bi >= max_batches:
            break
        mr = batch["mr"].to(device, non_blocking=True)
        ct = batch["ct"].to(device, non_blocking=True)
        mask = batch["mask"].to(device, non_blocking=True)
        pred = generator(mr)
        pred_hu = _denormalize_ct_torch(pred, ct_min_hu, ct_max_hu)
        gt_hu = _denormalize_ct_torch(ct, ct_min_hu, ct_max_hu)
        # Per-image loop keeps slice-equal semantics identical to validate_slices.
        bsz = pred_hu.shape[0]
        for i in range(bsz):
            valid = mask[i] > 0
            # Keep mask check on-device; skip empty slices without host sync of values.
            n_valid = valid.sum()
            # Use where to avoid Python bool sync on empty masks: scale by 0/1.
            # If n_valid==0, contribution is zero and n_slices unchanged.
            has = (n_valid > 0).to(dtype=torch.float64)
            # Safe mean: when empty, clamp denom and multiply by has→0.
            diff = pred_hu[i] - gt_hu[i]
            abs_masked = diff.abs() * valid.to(diff.dtype)
            sq_masked = (diff * diff) * valid.to(diff.dtype)
            denom = n_valid.clamp_min(1).to(dtype=torch.float64)
            slice_mae = abs_masked.sum().to(torch.float64) / denom
            slice_mse = sq_masked.sum().to(torch.float64) / denom
            slice_rmse = torch.sqrt(slice_mse)
            # Match image_metrics / skimage PSNR: inf when rmse==0.
            slice_psnr = torch.where(
                slice_mse <= 0,
                torch.tensor(float("inf"), device=device, dtype=torch.float64),
                10.0 * torch.log10((data_range**2) / (slice_mse + 1e-12)),
            )
            slice_mae_sum = slice_mae_sum + slice_mae * has
            slice_rmse_sum = slice_rmse_sum + slice_rmse * has
            # Skip non-finite PSNR (perfect slices) so the mean matches typical nanmean usage.
            finite_psnr = torch.isfinite(slice_psnr).to(dtype=torch.float64) * has
            slice_psnr_sum = slice_psnr_sum + torch.nan_to_num(slice_psnr, nan=0.0, posinf=0.0) * finite_psnr
            n_psnr = n_psnr + finite_psnr
            n_slices = n_slices + has
            vox_abs_sum = vox_abs_sum + abs_masked.sum().to(torch.float64)
            vox_sq_sum = vox_sq_sum + sq_masked.sum().to(torch.float64)
            n_vox = n_vox + n_valid.to(torch.float64)

    # Single host sync at end.
    n_s = float(n_slices.item())
    n_v = float(n_vox.item())
    n_p = float(n_psnr.item())
    if n_s <= 0 or n_v <= 0:
        return {}
    mae = float(slice_mae_sum.item()) / n_s
    rmse = float(slice_rmse_sum.item()) / n_s
    psnr = float(slice_psnr_sum.item()) / n_p if n_p > 0 else float("nan")
    mae_voxel = float(vox_abs_sum.item()) / n_v
    mse_voxel = float(vox_sq_sum.item()) / n_v
    rmse_voxel = float(mse_voxel**0.5)
    psnr_voxel = float(10.0 * np.log10((data_range**2) / (mse_voxel + 1e-12)))
    return {
        "mae_hu": mae,
        "rmse_hu": rmse,
        "psnr": psnr,
        "mae_hu_voxel": mae_voxel,
        "rmse_hu_voxel": rmse_voxel,
        "psnr_voxel": psnr_voxel,
        "n_slices_scored": n_s,
        "n_voxels_scored": n_v,
    }


@torch.no_grad()
def validate_slices(
    generator,
    loader,
    device,
    *,
    ct_min_hu: float = -1024.0,
    ct_max_hu: float = 3071.0,
    max_batches: int | None = None,
    metrics: list[str] | None = None,
    skip_ms_ssim: bool = False,
) -> dict[str, float]:
    """Full per-slice metric validation (CPU structural metrics).

    ``metrics`` defaults to all keys returned by :func:`image_metrics`.
    Set ``skip_ms_ssim=True`` to avoid the expensive MS-SSIM path during training.
    """
    generator.eval()
    wanted = set(metrics) if metrics is not None else None
    rows: list[dict[str, float]] = []
    for bi, batch in enumerate(loader):
        if max_batches is not None and bi >= max_batches:
            break
        mr = batch["mr"].to(device, non_blocking=True)
        pred = generator(mr).cpu().numpy()
        gt = batch["ct"].numpy()
        mask = batch["mask"].numpy()
        for i in range(pred.shape[0]):
            row = image_metrics(
                denormalize_ct(pred[i, 0], ct_min_hu, ct_max_hu),
                denormalize_ct(gt[i, 0], ct_min_hu, ct_max_hu),
                mask[i, 0],
            )
            # Deliberate skip: omit the key entirely (do not store NaN as if compute failed).
            if skip_ms_ssim:
                row.pop("ms_ssim", None)
            if wanted is not None:
                row = {k: v for k, v in row.items() if k in wanted}
            rows.append(row)
    if not rows:
        return {}
    keys = rows[0].keys()
    return {k: float(np.nanmean([r[k] for r in rows])) for k in keys}


@torch.no_grad()
def save_fixed_sample_panel(
    generator,
    batch: dict[str, Any],
    device,
    path,
    *,
    ct_min_hu: float = -1024.0,
    ct_max_hu: float = 3071.0,
) -> None:
    """Save MRI | GT CT | sCT | error for a fixed validation batch item."""
    generator.eval()
    mr = batch["mr"][:1].to(device)
    pred = generator(mr).cpu().numpy()[0, 0]
    gt = batch["ct"][0, 0].numpy()
    mask = batch["mask"][0, 0].numpy()
    mr_np = batch["mr"][0, 0].numpy()
    pred_hu = denormalize_ct(pred, ct_min_hu, ct_max_hu)
    gt_hu = denormalize_ct(gt, ct_min_hu, ct_max_hu)
    error = np.abs(pred_hu - gt_hu) * (mask > 0)
    save_error_panel(
        mr_np,
        gt_hu,
        pred_hu,
        error,
        path,
        patient_id=str(batch["patient_id"][0])
        if isinstance(batch["patient_id"], (list, tuple))
        else str(batch["patient_id"]),
        slice_index=int(batch["slice_index"][0])
        if hasattr(batch["slice_index"], "__getitem__")
        else int(batch["slice_index"]),
    )
