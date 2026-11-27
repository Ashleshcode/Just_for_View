"""Native-patch validation monitor (NOT Protocol A / NOT Protocol B)."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np
import torch

from synthrad_sct.data.normalization import denormalize_ct
from synthrad_sct.losses.native_patch_losses import valid_region_ssim_loss
from synthrad_sct.training.native_patch_bone_diagnostics import (
    aggregate_patient_equal_bone_diagnostics,
    patch_bone_diagnostics,
)

METRIC_LABEL = "native_patch_monitor"


@torch.no_grad()
def monitor_native_patches(
    generator,
    loader,
    device,
    *,
    ct_min_hu: float = -1024.0,
    ct_max_hu: float = 3071.0,
    compute_bone_diagnostics: bool = True,
) -> dict[str, Any]:
    """Patient-equal valid-region MAE in HU on the fixed catalogue.

    Aggregation: mean over patches within patient, then equal mean over patients.
    SSIM logged separately; not used for checkpoint selection.

    Optional secondary ``native_patch_bone_diagnostic_*`` metrics use body ∩ valid
    and reference CT thresholds; they never select checkpoints.
    """
    generator.eval()
    per_patient_mae: dict[str, list[float]] = defaultdict(list)
    per_patient_ssim: dict[str, list[float]] = defaultdict(list)
    per_patient_bone: dict[str, list[dict[str, Any]]] = defaultdict(list)
    n_patches = 0

    for batch in loader:
        mr = batch["mr"].to(device, non_blocking=True)
        pred = generator(mr)
        pred_hu = denormalize_ct(pred.detach().cpu().numpy(), ct_min_hu, ct_max_hu)
        gt_hu = denormalize_ct(batch["ct"].numpy(), ct_min_hu, ct_max_hu)
        valid = batch["valid_mask"].numpy()
        body = batch["mask"].numpy() if "mask" in batch else np.ones_like(valid)
        pids = batch["patient_id"]
        # SSIM on normalized tensors (training scale), valid windows only.
        ssim_raw, ssim_stats = valid_region_ssim_loss(
            pred.detach().cpu(), batch["ct"], batch["valid_mask"], data_range=2.0
        )
        # Per-item MAE
        bsz = pred_hu.shape[0]
        for i in range(bsz):
            pid = str(pids[i])
            v = valid[i, 0] > 0
            if not np.any(v):
                continue
            mae = float(np.abs(pred_hu[i, 0][v] - gt_hu[i, 0][v]).mean())
            per_patient_mae[pid].append(mae)
            n_patches += 1
            if compute_bone_diagnostics:
                per_patient_bone[pid].append(
                    patch_bone_diagnostics(
                        pred_hu[i, 0],
                        gt_hu[i, 0],
                        body[i, 0],
                        valid[i, 0],
                    )
                )
        # Attach batch-level ssim only as diagnostic; per-patient optional
        _ = ssim_raw
        for i in range(bsz):
            per_patient_ssim[str(pids[i])].append(float(1.0 - float(ssim_stats["ssim"])))

    if not per_patient_mae:
        return {"native_patch_monitor_mae_hu": float("nan"), "n_patients": 0, "n_patches": 0}

    patient_means = [float(np.mean(v)) for v in per_patient_mae.values()]
    patient_ssim = [
        float(np.mean(per_patient_ssim[pid])) for pid in per_patient_mae if per_patient_ssim[pid]
    ]
    out: dict[str, Any] = {
        "metric_label": METRIC_LABEL,
        "native_patch_monitor_mae_hu": float(np.mean(patient_means)),
        "native_patch_monitor_mae_hu_median": float(np.median(patient_means)),
        "native_patch_monitor_ssim": float(np.mean(patient_ssim)) if patient_ssim else float("nan"),
        "n_patients": len(patient_means),
        "n_patches": n_patches,
        "protocol": "native_patch_monitor",
        "not_protocol_a": True,
        "not_protocol_b": True,
    }
    if compute_bone_diagnostics:
        out.update(aggregate_patient_equal_bone_diagnostics(per_patient_bone))
    return out
