"""Edge and through-plane fidelity for Protocol A / G4 (lifted historical definitions).

Edge profiles: 10–90% width, localisation, strength (Sobel-guided normals) from
``native_patch_slice_edge_fidelity_20261122/run_edge_fidelity.py``.

Through-plane: adjacent-slice HU gradient / spacing from
``posthoc_reconstruction_error_3d_audit_20261124``.

G4 column mapping (documentation-only evaluator):
- edge_localisation_error ← mean |pred_edge_t - ref_edge_t| (px along normal)
- edge_width_deviation ← abs(width_pred/width_ref - 1)
- edge_strength_deviation ← abs(strength_pred/strength_ref - 1)
- through_plane_gradient_mae ← dz_mae
- through_plane_gradient_correlation ← dz_corr
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import ndimage


def sobel_mag(img: np.ndarray) -> np.ndarray:
    gx = ndimage.sobel(img.astype(np.float64), axis=1)
    gy = ndimage.sobel(img.astype(np.float64), axis=0)
    return np.hypot(gx, gy)


def high_freq_energy(img: np.ndarray, mask: np.ndarray) -> float:
    m = mask.astype(bool)
    if m.sum() < 64:
        return float("nan")
    lap = ndimage.laplace(img.astype(np.float64))
    return float(np.mean(lap[m] ** 2))


def profile_metrics(
    img: np.ndarray,
    y: int,
    x: int,
    ux: float,
    uy: float,
    *,
    half_len: int = 12,
) -> dict[str, float] | None:
    """Sample intensity along edge-normal; 10–90% width and peak location."""
    h, w = img.shape
    ts = np.arange(-half_len, half_len + 1, dtype=np.float64)
    coords_y = y + uy * ts
    coords_x = x + ux * ts
    if (
        coords_y.min() < 1
        or coords_x.min() < 1
        or coords_y.max() > h - 2
        or coords_x.max() > w - 2
    ):
        return None
    prof = ndimage.map_coordinates(
        img.astype(np.float64), [coords_y, coords_x], order=1, mode="nearest"
    )
    lo, hi = float(np.min(prof)), float(np.max(prof))
    if hi - lo < 50.0:
        return None
    if prof[-1] < prof[0]:
        prof = prof[::-1]
        ts = -ts[::-1]
    p10 = lo + 0.10 * (hi - lo)
    p90 = lo + 0.90 * (hi - lo)
    above10 = np.where(prof >= p10)[0]
    above90 = np.where(prof >= p90)[0]
    if above10.size == 0 or above90.size == 0:
        return None
    i10 = int(above10[0])
    i90 = int(above90[0])
    if i90 <= i10:
        return None
    width_px = float(i90 - i10)
    edge_t = 0.5 * (ts[i10] + ts[i90])
    gprof = np.gradient(prof)
    peak_idx = int(np.argmax(np.abs(gprof)))
    peak_strength = float(np.abs(gprof[peak_idx]))
    return {
        "width_px": width_px,
        "edge_t": edge_t,
        "peak_strength": peak_strength,
        "contrast_hu": hi - lo,
    }


def _edge_candidates(ref_slice: np.ndarray, mask_slice: np.ndarray, *, max_pts: int = 64) -> list[tuple[int, int, float, float]]:
    m = mask_slice.astype(bool)
    if m.sum() < 64:
        return []
    g = sobel_mag(ref_slice)
    g = np.where(m, g, 0.0)
    thr = float(np.percentile(g[m], 90)) if m.any() else 0.0
    ys, xs = np.where(g >= thr)
    if ys.size == 0:
        return []
    # subsample deterministically
    step = max(1, ys.size // max_pts)
    out: list[tuple[int, int, float, float]] = []
    gx = ndimage.sobel(ref_slice.astype(np.float64), axis=1)
    gy = ndimage.sobel(ref_slice.astype(np.float64), axis=0)
    for y, x in zip(ys[::step], xs[::step]):
        vx, vy = float(gx[y, x]), float(gy[y, x])
        nrm = (vx * vx + vy * vy) ** 0.5
        if nrm < 1e-8:
            continue
        out.append((int(y), int(x), vx / nrm, vy / nrm))
        if len(out) >= max_pts:
            break
    return out


def compute_edge_fidelity_patient(
    pred: np.ndarray,
    gt: np.ndarray,
    mask: np.ndarray,
    *,
    max_slices: int = 8,
) -> dict[str, Any]:
    """Patient-level edge metrics + G4-mapped deviations (common-support profiles)."""
    zdim = pred.shape[0]
    zs = [z for z in range(zdim) if mask[z].astype(bool).sum() >= 256]
    if not zs:
        return _empty_edge()
    # evenly spaced slices
    if len(zs) > max_slices:
        idx = np.linspace(0, len(zs) - 1, max_slices).astype(int)
        zs = [zs[i] for i in idx]

    loc_errs: list[float] = []
    width_devs: list[float] = []
    strength_devs: list[float] = []
    width_ratios: list[float] = []
    strength_ratios: list[float] = []
    n_common = 0
    n_ref_only = 0
    slice_hu_maes: list[float] = []
    grad_maes: list[float] = []
    grad_corrs: list[float] = []

    for z in zs:
        ref_s = gt[z]
        pred_s = pred[z]
        m = mask[z].astype(bool)
        slice_hu_maes.append(float(np.abs(pred_s[m] - ref_s[m]).mean()))
        gr = sobel_mag(ref_s)
        gp = sobel_mag(pred_s)
        rv, pv = gr[m], gp[m]
        if rv.size >= 64:
            grad_maes.append(float(np.mean(np.abs(pv - rv))))
            if rv.std() > 1e-8 and pv.std() > 1e-8:
                grad_corrs.append(float(np.corrcoef(rv, pv)[0, 1]))
        for y, x, ux, uy in _edge_candidates(ref_s, m):
            pref = profile_metrics(ref_s, y, x, ux, uy)
            if pref is None:
                n_ref_only += 1
                continue
            ppred = profile_metrics(pred_s, y, x, ux, uy)
            if ppred is None:
                n_ref_only += 1
                continue
            n_common += 1
            loc_errs.append(abs(float(ppred["edge_t"]) - float(pref["edge_t"])))
            wr = float(ppred["width_px"]) / max(float(pref["width_px"]), 1e-8)
            sr = float(ppred["peak_strength"]) / max(float(pref["peak_strength"]), 1e-8)
            width_ratios.append(wr)
            strength_ratios.append(sr)
            width_devs.append(abs(wr - 1.0))
            strength_devs.append(abs(sr - 1.0))

    def _med(xs: list[float]) -> float:
        return float(np.median(xs)) if xs else float("nan")

    return {
        "edge_localisation_error": _med(loc_errs),
        "edge_width_deviation": _med(width_devs),
        "edge_strength_deviation": _med(strength_devs),
        "width_ratio_pred_over_ref": _med(width_ratios),
        "edge_strength_ratio": _med(strength_ratios),
        "edge_n_common_profiles": n_common,
        "edge_n_ref_only_profiles": n_ref_only,
        "edge_support_label": "common_accepted_profiles",
        "comparability": "conditional_common_edge_profiles",
        "slice_hu_mae_median": _med(slice_hu_maes),
        "grad_mae_median": _med(grad_maes),
        "grad_corr_median": _med(grad_corrs),
        "hf_energy_ratio": float("nan"),  # optional; not required for G4
    }


def _empty_edge() -> dict[str, Any]:
    return {
        "edge_localisation_error": float("nan"),
        "edge_width_deviation": float("nan"),
        "edge_strength_deviation": float("nan"),
        "width_ratio_pred_over_ref": float("nan"),
        "edge_strength_ratio": float("nan"),
        "edge_n_common_profiles": 0,
        "edge_n_ref_only_profiles": 0,
        "edge_support_label": "no_support",
        "comparability": "conditional_common_edge_profiles",
        "slice_hu_mae_median": float("nan"),
        "grad_mae_median": float("nan"),
        "grad_corr_median": float("nan"),
        "hf_energy_ratio": float("nan"),
    }


def compute_through_plane_patient(
    pred: np.ndarray,
    gt: np.ndarray,
    mask: np.ndarray,
    *,
    spacing_xyz: tuple[float, float, float],
    min_shared: int = 256,
) -> dict[str, Any]:
    """Patient-level through-plane gradient MAE / correlation (descriptive)."""
    sx, sy, sz = (float(spacing_xyz[0]), float(spacing_xyz[1]), float(spacing_xyz[2]))
    if sz <= 0:
        raise ValueError(f"invalid z spacing {sz}")
    zdim = gt.shape[0]
    valid_z = [z for z in range(zdim) if (mask[z] > 0).sum() >= 500]
    pairs = [(z, z + 1) for z in valid_z if (z + 1) in set(valid_z)]
    if not pairs:
        return {
            "through_plane_gradient_mae": float("nan"),
            "through_plane_gradient_correlation": float("nan"),
            "dz_mae": float("nan"),
            "dz_corr": float("nan"),
            "dz_n_pairs": 0,
            "spacing_z_mm": sz,
            "through_plane_note": "descriptive_fidelity_not_clinical",
        }
    dz_ref_all: list[np.ndarray] = []
    dz_pred_all: list[np.ndarray] = []
    err_all: list[np.ndarray] = []
    for z0, z1 in pairs:
        shared = mask[z0].astype(bool) & mask[z1].astype(bool)
        if int(shared.sum()) < min_shared:
            continue
        d_ref = (gt[z1][shared] - gt[z0][shared]) / sz
        d_pred = (pred[z1][shared] - pred[z0][shared]) / sz
        dz_ref_all.append(d_ref)
        dz_pred_all.append(d_pred)
        err_all.append(d_pred - d_ref)
    if not err_all:
        return {
            "through_plane_gradient_mae": float("nan"),
            "through_plane_gradient_correlation": float("nan"),
            "dz_mae": float("nan"),
            "dz_corr": float("nan"),
            "dz_n_pairs": 0,
            "spacing_z_mm": sz,
            "through_plane_note": "descriptive_fidelity_not_clinical",
        }
    d_ref = np.concatenate(dz_ref_all)
    d_pred = np.concatenate(dz_pred_all)
    err = np.concatenate(err_all)
    mae = float(np.mean(np.abs(err)))
    if d_ref.std() > 1e-8 and d_pred.std() > 1e-8:
        corr = float(np.corrcoef(d_ref, d_pred)[0, 1])
    else:
        corr = float("nan")
    return {
        "through_plane_gradient_mae": mae,
        "through_plane_gradient_correlation": corr,
        "dz_mae": mae,
        "dz_corr": corr,
        "dz_n_pairs": len(err_all),
        "spacing_z_mm": sz,
        "spacing_xy_mm": (sx, sy),
        "through_plane_note": "descriptive_fidelity_not_clinical",
    }
