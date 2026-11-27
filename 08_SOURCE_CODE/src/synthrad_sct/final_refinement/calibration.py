"""Training-only calibration: residual cap (delta_max_hu) and loss coefficients.

Both functions refuse any record that is not a training-split record of a
training patient. Results are deterministic for fixed inputs.
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch

from synthrad_sct.final_refinement import constants as K
from synthrad_sct.final_refinement.data import RefinementSliceDataset, collate
from synthrad_sct.final_refinement.losses import (
    bone_reconstruction_loss,
    occupancy_loss,
    preservation_loss,
    region_masks,
)
from synthrad_sct.final_refinement.model import V1PreservingBoneRefiner, denormalize_ct_torch
from synthrad_sct.final_refinement.safety import FinalRefinementSafetyError, assert_records_train_only


def _sig3(x: float) -> float:
    if not np.isfinite(x) or x <= 0:
        raise FinalRefinementSafetyError(f"non-positive / non-finite calibration ratio {x}")
    return float(f"{x:.3g}")


def histogram_percentile(hist: np.ndarray, edges: np.ndarray, q: float) -> float:
    """Upper edge of the first bin whose cumulative fraction reaches q/100."""
    total = hist.sum()
    if total <= 0:
        raise FinalRefinementSafetyError("empty histogram")
    cdf = np.cumsum(hist) / total
    idx = int(np.searchsorted(cdf, q / 100.0, side="left"))
    return float(edges[min(idx + 1, len(edges) - 1)])


@torch.no_grad()
def calibrate_delta_cap(
    generator: torch.nn.Module,
    records: Sequence[Mapping[str, Any]],
    train_ids: Iterable[str],
    *,
    device: torch.device,
    batch_size: int = 16,
) -> dict[str, Any]:
    """99.5th percentile of |V1 - CT| (HU) in reference bone (CT>=200, inside mask), train only."""
    train_ids = list(train_ids)
    assert_records_train_only(records, train_ids)
    ordered = sorted(records, key=lambda r: (str(r["patient_id"]), int(r["slice_index"])))
    ds = RefinementSliceDataset(ordered, augmentation={"enabled": False}, seed=0)
    edges = np.arange(0.0, K.CAP_HIST_MAX_HU + K.CAP_HIST_BIN_HU, K.CAP_HIST_BIN_HU)
    hist = np.zeros(len(edges) - 1, dtype=np.int64)
    per_patient: dict[str, np.ndarray] = {}
    generator.eval()
    n_slices = 0
    for start in range(0, len(ds), batch_size):
        items = [ds.load(i, None) for i in range(start, min(start + batch_size, len(ds)))]
        b = collate(items)
        x = b["mr"].to(device)
        v1_hu = denormalize_ct_torch(generator(x)).cpu()
        m = region_masks(b["ct"], b["mask"])
        err = (v1_hu - m["ct_hu"]).abs()
        for j, pid in enumerate(b["patient_id"]):
            e = err[j][m["bone"][j]].numpy().astype(np.float64)
            if e.size == 0:
                continue
            h, _ = np.histogram(np.clip(e, 0, K.CAP_HIST_MAX_HU - 1e-6), bins=edges)
            hist += h
            per_patient.setdefault(pid, np.zeros_like(hist))
            per_patient[pid] += h
        n_slices += len(items)
    unclamped = histogram_percentile(hist, edges, K.CAP_PERCENTILE)
    lo, hi = K.CAP_CLAMP_HU
    final = float(min(max(unclamped, lo), hi))
    pp = np.array([histogram_percentile(h, edges, K.CAP_PERCENTILE) for h in per_patient.values() if h.sum() > 0])
    return {
        "rule": f"pooled-voxel p{K.CAP_PERCENTILE} of |V1_HU - CT_HU| in reference bone (CT>=200 HU) inside outline, "
        f"training patients only, V1 256x256 slice domain, no augmentation; clamp to {list(K.CAP_CLAMP_HU)}",
        "histogram_bin_hu": K.CAP_HIST_BIN_HU,
        "n_train_patients": len(set(str(r["patient_id"]) for r in ordered)),
        "n_train_slices": n_slices,
        "n_bone_voxels": int(hist.sum()),
        "unclamped_percentile_hu": unclamped,
        "clamp_hu": list(K.CAP_CLAMP_HU),
        "delta_max_hu": final,
        "was_clamped": bool(final != unclamped),
        "supplementary_patient_p995_median_hu": float(np.median(pp)) if pp.size else float("nan"),
        "supplementary_patient_p995_min_max_hu": [float(pp.min()), float(pp.max())] if pp.size else None,
        "pooled_median_abs_error_hu": histogram_percentile(hist, edges, 50.0),
    }


def _grad_norm(loss: torch.Tensor, params: Sequence[torch.nn.Parameter]) -> float:
    grads = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
    sq = sum(float((g.detach() ** 2).sum().item()) for g in grads if g is not None)
    return float(np.sqrt(sq))


def calibrate_coefficients(
    model: V1PreservingBoneRefiner,
    records: Sequence[Mapping[str, Any]],
    train_ids: Iterable[str],
    *,
    device: torch.device,
    augmentation: Mapping[str, Any],
    seed: int = K.CALIBRATION_SEED,
    n_batches: int = K.CALIBRATION_N_BATCHES,
    batch_size: int = K.BATCH_SIZE,
    min_evaluable: int = K.CALIBRATION_MIN_EVALUABLE,
) -> dict[str, Any]:
    """Gradient-ratio calibration on training-only probe batches at initialisation.

    The residual-loss probes use a documented forced-open gate (g == 1) because
    the frozen initialisation closes the gate (p < 0.5), which would make the
    residual-head gradients identically zero at initialisation.
    """
    train_ids = list(train_ids)
    assert_records_train_only(records, train_ids)
    ds = RefinementSliceDataset(records, augmentation=augmentation, seed=seed)
    rng = np.random.default_rng(seed)
    picks = rng.choice(len(ds), size=n_batches * batch_size, replace=False)
    res_params = list(model.heads.residual.parameters())
    occ_params = list(model.heads.occupancy.parameters())
    model.train()
    g_bone, g_pres, g_occ = [], [], []
    skipped = 0
    for b_i in range(n_batches):
        idx = picks[b_i * batch_size : (b_i + 1) * batch_size]
        b = collate([ds.load(int(i), 0) for i in idx])
        x, ct, mask = b["mr"].to(device), b["ct"].to(device), b["mask"].to(device)
        m = region_masks(ct, mask)
        out_open = model(x, _calibration_gate_open=True)
        lb, _ = bone_reconstruction_loss(out_open["final_hu"], m["ct_hu"], m["bone"])
        lp, _ = preservation_loss(out_open["gated_delta_hu"], m["nonbone"])
        out = model(x)
        lo, *_ = occupancy_loss(out["occupancy_logits"], m["bone"], m["valid"])
        if lb is None or lp is None or lo is None:
            skipped += 1
            continue
        g_bone.append(_grad_norm(lb, res_params))
        g_pres.append(_grad_norm(lp, res_params))
        g_occ.append(_grad_norm(lo, occ_params))
    model.zero_grad(set_to_none=True)
    if len(g_bone) < min_evaluable:
        raise FinalRefinementSafetyError(f"only {len(g_bone)} evaluable probe batches (< {min_evaluable})")
    mb, mp, mo = float(np.median(g_bone)), float(np.median(g_pres)), float(np.median(g_occ))
    return {
        "rule": (
            "target equal gradient magnitudes: lambda_preserve = median||grad_res L_bone|| / median||grad_res L_preserve|| "
            "(both with documented forced-open gate g=1 probe); lambda_occ = median||grad_res L_bone|| / "
            "median||grad_occ L_occ|| (normal gate). Heads at seed-"
            f"{seed} initialisation, {n_batches} training-only probe batches of {batch_size}, V1 augmentation. "
            "Rounded to 3 significant figures; frozen for all seeds."
        ),
        "calibration_seed": int(seed),
        "n_batches_requested": int(n_batches),
        "n_batches_evaluable": len(g_bone),
        "n_batches_skipped_non_evaluable": int(skipped),
        "median_grad_res_L_bone": mb,
        "median_grad_res_L_preserve": mp,
        "median_grad_occ_L_occ": mo,
        "grad_res_L_bone": g_bone,
        "grad_res_L_preserve": g_pres,
        "grad_occ_L_occ": g_occ,
        "lambda_preserve": _sig3(mb / mp),
        "lambda_occ": _sig3(mb / mo),
        "probe_indices_sha_order": [int(i) for i in picks],
    }
