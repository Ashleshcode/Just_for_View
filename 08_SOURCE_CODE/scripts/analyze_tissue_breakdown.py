#!/usr/bin/env python
"""Per-tissue MAE / RMSE / PSNR for predicted sCT vs ground-truth CT.

Default tissue contract is **Protocol A**, matching
``synthrad_sct.evaluation.tissue_regions``:

  Air:   gt_hu < -500
  Soft:  -500 <= gt_hu < 200
  Bone:  gt_hu >= 200

Protocol A evaluation **requires** a patient outline mask. MAE/RMSE for
Protocol A reuse ``region_error_stats``; PSNR is computed on the same masks
with data_range = CT_HU_RANGE (4095 HU).

Exploratory mode (``--tissue-bins exploratory_m100_b300``) keeps the original
alternate bins (soft [-100, 200], bone > 300) with unclassified gaps. Those
results are **never** labelled Protocol A.

Inputs:

  * Paired ``.mha`` / ``.mhd`` / ``.nii`` / ``.npy`` / ``.npz`` via ``--pred`` and ``--gt``.
  * Exported prediction folders under ``outputs/predictions/`` (or ``--pred-root``).

Geometry (shape, spacing, origin, direction) is checked when metadata is
available. Each patient row records ``geometry_verification``:

  * ``verified`` — all volumes have physical metadata and checks pass
  * ``shape_only_unverified`` — no physical metadata; only array shapes match

Mixed metadata availability fails closed. Non-finite values (NaN/Inf) in
pred, GT or mask are rejected. Volumes whose values lie entirely in
approximately [-1, 1] are rejected as likely normalized inputs (no silent
denormalization).

``--mask`` is allowed only with single-file ``--pred``. Batch ``--pred-root``
discovery resolves each patient's mask inside that patient's directory and
rejects a globally supplied ``--mask`` (avoids silently sharing one anatomy
mask across patients). Patients whose prediction directory lacks a ground-truth
CT are skipped (not scored); their IDs appear in CLI metadata as
``skipped_patient_ids`` / ``n_patients_skipped_missing_gt``. Skips are distinct
from evaluated patients that simply have empty tissue regions (NaN metrics).

Examples::

  # Protocol A (default): single patient with mask
  python scripts/analyze_tissue_breakdown.py \\
    --pred path/to/sct.mha --gt path/to/ct.mha --mask path/to/mask.mha \\
    --output docs/results_breakdown.csv

  # Batch discovery: each patient dir must contain its own mask.mha
  python scripts/analyze_tissue_breakdown.py \\
    --pred-root outputs/predictions/val \\
    --output docs/results_breakdown.csv

  # Exploratory bins (not Protocol A)
  python scripts/analyze_tissue_breakdown.py \\
    --tissue-bins exploratory_m100_b300 \\
    --pred path/to/sct.mha --gt path/to/ct.mha --mask path/to/mask.mha \\
    --output docs/results_breakdown_exploratory.csv

Default CSV: ``docs/results_breakdown.csv``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import pandas as pd

from synthrad_sct.constants import CT_HU_RANGE
from synthrad_sct.data.mha_io import geometries_match, read_mha
from synthrad_sct.evaluation.tissue_regions import (
    TISSUE_REGION_THRESHOLDS,
    region_error_stats,
    tissue_masks_from_gt_ct,
)

# ---------------------------------------------------------------------------
# Tissue contracts
# ---------------------------------------------------------------------------

TISSUE_BINS_PROTOCOL_A = "protocol_a"
TISSUE_BINS_EXPLORATORY = "exploratory_m100_b300"

PROTOCOL_A_RULES: dict[str, str] = {
    "air": str(TISSUE_REGION_THRESHOLDS["air"]["rule"]),
    "soft": str(TISSUE_REGION_THRESHOLDS["soft"]["rule"]),
    "bone": str(TISSUE_REGION_THRESHOLDS["bone"]["rule"]),
}

# Original alternate thresholds (preserved; never labelled Protocol A).
EXPLORATORY_AIR_HU_MAX_EXCLUSIVE = -500.0
EXPLORATORY_SOFT_HU_MIN_INCLUSIVE = -100.0
EXPLORATORY_SOFT_HU_MAX_INCLUSIVE = 200.0
EXPLORATORY_BONE_HU_MIN_EXCLUSIVE = 300.0

EXPLORATORY_RULES: dict[str, str] = {
    "air": "gt_hu < -500",
    "soft": "-100 <= gt_hu <= 200",
    "bone": "gt_hu > 300",
}

PRED_VOLUME_NAMES = ("sct.mha", "sct.npy", "sct.npz", "pred.mha", "pred.npy")
GT_VOLUME_NAMES = ("gt_ct.mha", "ct.mha", "gt.mha", "gt_ct.npy", "ct.npy", "gt.npy")
MASK_VOLUME_NAMES = ("mask.mha", "mask.npy")

DEFAULT_PRED_ROOT = Path("outputs/predictions")
DEFAULT_OUTPUT = Path("docs/results_breakdown.csv")

GEOMETRY_VERIFIED = "verified"
GEOMETRY_SHAPE_ONLY = "shape_only_unverified"

# Reject volumes that look like normalized CT [-1, 1] when interpreted as HU.
_NORMALIZED_ABS_MAX = 1.05
_NORMALIZED_MIN_VOXELS = 64


def tissue_rules_for_bins(tissue_bins: str) -> dict[str, str]:
    if tissue_bins == TISSUE_BINS_PROTOCOL_A:
        return dict(PROTOCOL_A_RULES)
    if tissue_bins == TISSUE_BINS_EXPLORATORY:
        return dict(EXPLORATORY_RULES)
    raise ValueError(
        f"Unknown tissue_bins={tissue_bins!r}; "
        f"expected {TISSUE_BINS_PROTOCOL_A!r} or {TISSUE_BINS_EXPLORATORY!r}"
    )


def is_protocol_a(tissue_bins: str) -> bool:
    return tissue_bins == TISSUE_BINS_PROTOCOL_A


def exploratory_tissue_masks_from_gt_hu(
    gt_hu: np.ndarray,
    patient_mask: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Alternate HU bins with unclassified gaps (not Protocol A)."""
    gt = np.asarray(gt_hu, dtype=np.float32)
    if patient_mask is None:
        inside = np.ones(gt.shape, dtype=bool)
    else:
        mask = np.asarray(patient_mask)
        if mask.shape != gt.shape:
            raise ValueError(f"Mask shape {mask.shape} != GT {gt.shape}")
        inside = mask > 0
    air = inside & (gt < EXPLORATORY_AIR_HU_MAX_EXCLUSIVE)
    soft = (
        inside
        & (gt >= EXPLORATORY_SOFT_HU_MIN_INCLUSIVE)
        & (gt <= EXPLORATORY_SOFT_HU_MAX_INCLUSIVE)
    )
    bone = inside & (gt > EXPLORATORY_BONE_HU_MIN_EXCLUSIVE)
    classified = air | soft | bone
    return {
        "air": air,
        "soft": soft,
        "bone": bone,
        "inside": inside,
        "unclassified": inside & ~classified,
    }


def tissue_masks_from_gt_hu(
    gt_hu: np.ndarray,
    patient_mask: np.ndarray | None = None,
    *,
    tissue_bins: str = TISSUE_BINS_PROTOCOL_A,
) -> dict[str, np.ndarray]:
    """Boolean tissue masks; Protocol A reuses ``tissue_masks_from_gt_ct``."""
    if tissue_bins == TISSUE_BINS_PROTOCOL_A:
        if patient_mask is None:
            raise ValueError(
                "Protocol A tissue masks require a patient outline mask "
                "(tissue_regions.tissue_masks_from_gt_ct)."
            )
        regions = tissue_masks_from_gt_ct(gt_hu, patient_mask)
        inside = regions["patient"]
        classified = regions["air"] | regions["soft"] | regions["bone"]
        return {
            "air": regions["air"],
            "soft": regions["soft"],
            "bone": regions["bone"],
            "inside": inside,
            "unclassified": inside & ~classified,
        }
    if tissue_bins == TISSUE_BINS_EXPLORATORY:
        return exploratory_tissue_masks_from_gt_hu(gt_hu, patient_mask)
    raise ValueError(f"Unknown tissue_bins={tissue_bins!r}")


def region_metrics(
    pred_hu: np.ndarray,
    gt_hu: np.ndarray,
    region: np.ndarray,
    *,
    data_range: float = CT_HU_RANGE,
) -> dict[str, float]:
    """Voxel-wise MAE / RMSE / PSNR on a boolean region (HU domain)."""
    n = int(np.asarray(region).sum())
    if n == 0:
        return {
            "n_voxels": 0,
            "mae_hu": float("nan"),
            "rmse_hu": float("nan"),
            "psnr": float("nan"),
        }
    diff = np.asarray(pred_hu, dtype=np.float64)[region] - np.asarray(gt_hu, dtype=np.float64)[region]
    mae = float(np.abs(diff).mean())
    mse = float(np.mean(diff * diff))
    rmse = float(np.sqrt(mse))
    psnr = float(10.0 * np.log10((float(data_range) ** 2) / (mse + 1e-12)))
    return {"n_voxels": n, "mae_hu": mae, "rmse_hu": rmse, "psnr": psnr}


def reject_if_looks_normalized(arr: np.ndarray, *, role: str) -> None:
    """Fail if a pred/GT volume looks like normalized CT [-1, 1], not HU."""
    if role == "mask":
        return
    a = np.asarray(arr, dtype=np.float64)
    if a.size < _NORMALIZED_MIN_VOXELS:
        return
    finite = a[np.isfinite(a)]
    if finite.size < _NORMALIZED_MIN_VOXELS:
        return
    amin = float(finite.min())
    amax = float(finite.max())
    if amin >= -_NORMALIZED_ABS_MAX and amax <= _NORMALIZED_ABS_MAX:
        raise ValueError(
            f"{role} values lie in [{amin:.4g}, {amax:.4g}], which looks like "
            "normalized CT in [-1, 1], not Hounsfield units. Refusing to score "
            "as HU. Pass true HU volumes (no silent denormalization)."
        )


def reject_if_nonfinite(arr: np.ndarray, *, role: str) -> None:
    """Fail if prediction, GT or mask contains NaN or ±Inf (no silent drop)."""
    a = np.asarray(arr)
    if not np.isfinite(a).all():
        n_nan = int(np.isnan(a).sum())
        n_pos = int(np.isposinf(a).sum())
        n_neg = int(np.isneginf(a).sum())
        raise ValueError(
            f"{role} contains non-finite values "
            f"(nan={n_nan}, +inf={n_pos}, -inf={n_neg}). "
            "Refusing to score; fix the volume instead of silently discarding voxels."
        )


def assert_volume_geometry_compatible(
    *,
    pred: np.ndarray,
    gt: np.ndarray,
    mask: np.ndarray | None,
    pred_meta: dict[str, Any] | None,
    gt_meta: dict[str, Any] | None,
    mask_meta: dict[str, Any] | None,
) -> str:
    """Require matching shape; return geometry verification status.

    Returns
    -------
    ``verified``
        All volumes have physical metadata and spacing/origin/direction/size match.
    ``shape_only_unverified``
        No volume has physical metadata; only array shapes were checked.
    """
    if pred.shape != gt.shape:
        raise ValueError(f"Shape mismatch pred{pred.shape} gt{gt.shape}")
    if mask is not None and mask.shape != gt.shape:
        raise ValueError(f"Shape mismatch mask{mask.shape} gt{gt.shape}")

    metas = [("pred", pred_meta), ("gt", gt_meta)]
    if mask is not None:
        metas.append(("mask", mask_meta))
    present = [(name, m) for name, m in metas if m is not None]
    missing = [name for name, m in metas if m is None]
    if missing and present:
        raise ValueError(
            "Geometry metadata incomplete: have "
            + ", ".join(n for n, _ in present)
            + "; missing "
            + ", ".join(missing)
            + ". Use MHA/NIfTI with geometry for all volumes, or provide matching "
            "array exports with geometry available for each."
        )
    if not present:
        return GEOMETRY_SHAPE_ONLY
    ref_name, ref_meta = present[0]
    for name, meta in present[1:]:
        if not geometries_match(ref_meta, meta):
            raise ValueError(
                f"Geometry mismatch between {ref_name} and {name}: "
                f"spacing/origin/direction/size must match "
                f"(project geometries_match)."
            )
    return GEOMETRY_VERIFIED


def tissue_breakdown(
    pred_hu: np.ndarray,
    gt_hu: np.ndarray,
    patient_mask: np.ndarray | None = None,
    *,
    tissue_bins: str = TISSUE_BINS_PROTOCOL_A,
    data_range: float = CT_HU_RANGE,
    check_normalized: bool = True,
) -> dict[str, Any]:
    """Compute per-tissue metrics for one volume pair."""
    pred = np.asarray(pred_hu)
    gt = np.asarray(gt_hu)
    if pred.shape != gt.shape:
        raise ValueError(f"Shape mismatch pred{pred.shape} gt{gt.shape}")
    if is_protocol_a(tissue_bins) and patient_mask is None:
        raise ValueError(
            "Protocol A evaluation requires a patient outline mask; got mask=None."
        )
    if patient_mask is not None and np.asarray(patient_mask).shape != gt.shape:
        raise ValueError(
            f"Shape mismatch mask{np.asarray(patient_mask).shape} gt{gt.shape}"
        )
    reject_if_nonfinite(pred, role="pred")
    reject_if_nonfinite(gt, role="gt")
    if patient_mask is not None:
        reject_if_nonfinite(patient_mask, role="mask")
    if check_normalized:
        reject_if_looks_normalized(pred, role="pred")
        reject_if_looks_normalized(gt, role="gt")

    rules = tissue_rules_for_bins(tissue_bins)
    masks = tissue_masks_from_gt_hu(gt, patient_mask, tissue_bins=tissue_bins)
    n_inside = int(masks["inside"].sum())
    n_unclassified = int(masks["unclassified"].sum())
    unclassified_fraction = float(n_unclassified / n_inside) if n_inside else float("nan")

    out: dict[str, Any] = {
        "shape": list(pred.shape),
        "tissue_bins": tissue_bins,
        "protocol_label": "protocol_a" if is_protocol_a(tissue_bins) else "exploratory_not_protocol_a",
        "used_patient_mask": patient_mask is not None,
        "n_inside_mask": n_inside,
        "n_unclassified": n_unclassified,
        "unclassified_fraction": unclassified_fraction,
        "hu_air": rules["air"],
        "hu_soft": rules["soft"],
        "hu_bone": rules["bone"],
        "psnr_data_range": float(data_range),
    }

    if is_protocol_a(tissue_bins):
        # Reuse established Protocol A MAE/RMSE (+ signed); add PSNR on same masks.
        assert patient_mask is not None
        pa = region_error_stats(pred, gt, patient_mask)
        for name in ("air", "soft", "bone"):
            psnr_block = region_metrics(pred, gt, masks[name], data_range=data_range)
            out[name] = {
                "n_voxels": int(pa[name]["n_voxels"]),
                "mae_hu": float(pa[name]["mae_hu"]),
                "rmse_hu": float(pa[name]["rmse_hu"]),
                "signed_mean_hu": float(pa[name]["signed_mean_hu"]),
                "psnr": float(psnr_block["psnr"]),
            }
    else:
        for name in ("air", "soft", "bone"):
            stats = region_metrics(pred, gt, masks[name], data_range=data_range)
            out[name] = stats
    return out


def _npz_volume(data: np.lib.npyio.NpzFile, keys: tuple[str, ...]) -> np.ndarray:
    for key in keys:
        if key in data:
            return np.asarray(data[key])
    raise KeyError(f"NPZ missing any of {keys}; found {list(data.files)}")


def load_volume(
    path: str | Path,
    *,
    role: str = "volume",
) -> tuple[np.ndarray, dict[str, Any] | None]:
    """Load a volume; return (array, geometry_meta_or_None)."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"{role} not found: {path}")
    suffix = path.suffix.lower()
    if suffix == ".gz":
        suffix = "".join(path.suffixes[-2:]).lower()
    if suffix in {".npy"}:
        arr = np.asarray(np.load(path), dtype=np.float32)
        return arr, None
    if suffix == ".npz":
        with np.load(path) as data:
            if role == "pred":
                arr = np.asarray(
                    _npz_volume(data, ("sct", "sct_hu", "pred", "prediction")),
                    dtype=np.float32,
                )
            elif role == "gt":
                arr = np.asarray(
                    _npz_volume(data, ("gt_ct", "gt", "ct", "gt_hu")),
                    dtype=np.float32,
                )
            elif role == "mask":
                arr = np.asarray(
                    _npz_volume(data, ("mask", "patient_mask")),
                    dtype=np.float32,
                )
            else:
                arr = np.asarray(data[data.files[0]], dtype=np.float32)
        return arr, None
    array, meta = read_mha(path)
    return array, meta


def _first_existing(directory: Path, names: tuple[str, ...]) -> Path | None:
    for name in names:
        candidate = directory / name
        if candidate.is_file():
            return candidate
    return None


class DiscoveryResult(NamedTuple):
    """Batch/single discovery outcome.

    ``skipped_patient_ids`` lists patients with a prediction directory but no
    ground-truth CT. They are not scored and are excluded from cohort means.
    This is distinct from evaluated patients whose tissue regions are empty
    (those remain in the CSV with NaN tissue metrics).
    """

    cases: list[dict[str, Path | str | None]]
    skipped_patient_ids: list[str]


def discover_cases(
    *,
    pred: Path | None,
    gt: Path | None,
    pred_root: Path | None,
    gt_root: Path | None,
    mask: Path | None,
    require_mask: bool,
) -> DiscoveryResult:
    """Resolve one or more (pred, gt, mask) cases from CLI paths."""
    cases: list[dict[str, Path | str | None]] = []
    skipped_patient_ids: list[str] = []
    if pred is not None:
        if gt is None:
            raise ValueError("--gt is required when --pred is a single file")
        if require_mask and mask is None:
            raise ValueError(
                "Protocol A requires --mask (patient outline). "
                "Mask was not provided for the single-file case."
            )
        pid = pred.parent.name if pred.parent.name not in {".", ""} else pred.stem
        cases.append({"patient_id": pid, "pred": pred, "gt": gt, "mask": mask})
        return DiscoveryResult(cases=cases, skipped_patient_ids=skipped_patient_ids)

    # Batch / directory discovery: never reuse one --mask across patients.
    if mask is not None:
        raise ValueError(
            "A global --mask path is only allowed with single-file --pred. "
            "For --pred-root batch discovery, place each patient's mask inside "
            "that patient's directory (e.g. mask.mha) so anatomies are not shared."
        )

    root = pred_root if pred_root is not None else DEFAULT_PRED_ROOT
    if not root.exists():
        raise FileNotFoundError(f"Prediction root not found: {root}")

    patient_dirs: list[Path] = []
    if root.is_file():
        raise ValueError(f"{root} is a file; pass it as --pred with --gt")
    if _first_existing(root, PRED_VOLUME_NAMES) is not None:
        patient_dirs = [root]
    else:
        for child in sorted(root.iterdir()):
            if not child.is_dir():
                continue
            if _first_existing(child, PRED_VOLUME_NAMES) is not None:
                patient_dirs.append(child)
                continue
            for grandchild in sorted(child.iterdir()):
                if grandchild.is_dir() and _first_existing(grandchild, PRED_VOLUME_NAMES) is not None:
                    patient_dirs.append(grandchild)

    if not patient_dirs:
        raise FileNotFoundError(
            f"No sCT volumes ({', '.join(PRED_VOLUME_NAMES)}) under {root}"
        )

    for pdir in patient_dirs:
        pred_path = _first_existing(pdir, PRED_VOLUME_NAMES)
        assert pred_path is not None
        gt_path = _first_existing(pdir, GT_VOLUME_NAMES)
        if gt_path is None and gt_root is not None:
            gt_path = _first_existing(gt_root / pdir.name, GT_VOLUME_NAMES)
            if gt_path is None:
                nested = gt_root / pdir.name
                if nested.is_dir():
                    gt_path = _first_existing(nested, GT_VOLUME_NAMES)
        if gt_path is None and gt is not None and gt.is_file() and len(patient_dirs) == 1:
            gt_path = gt
        if gt_path is None:
            skipped_patient_ids.append(pdir.name)
            print(
                f"Skip {pdir.name}: no ground-truth CT "
                f"(looked for {GT_VOLUME_NAMES} under {pdir})",
                file=sys.stderr,
            )
            continue
        mask_path = _first_existing(pdir, MASK_VOLUME_NAMES)
        if require_mask and mask_path is None:
            raise ValueError(
                f"Protocol A requires a patient-specific mask for {pdir.name}: "
                f"looked for {MASK_VOLUME_NAMES} inside {pdir}. "
                "Do not pass a global --mask in batch mode."
            )
        cases.append(
            {
                "patient_id": pdir.name,
                "pred": pred_path,
                "gt": gt_path,
                "mask": mask_path,
            }
        )
    if not cases:
        raise FileNotFoundError(f"No paired sCT/GT cases under {root}")
    return DiscoveryResult(cases=cases, skipped_patient_ids=skipped_patient_ids)


def breakdown_to_row(
    patient_id: str,
    case: dict[str, Path | str | None],
    stats: dict[str, Any],
    *,
    geometry_verification: str,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "patient_id": patient_id,
        "pred_path": str(case["pred"]),
        "gt_path": str(case["gt"]),
        "mask_path": "" if case.get("mask") is None else str(case["mask"]),
        "tissue_bins": stats["tissue_bins"],
        "protocol_label": stats["protocol_label"],
        "geometry_verification": geometry_verification,
        "used_patient_mask": bool(stats["used_patient_mask"]),
        "n_inside_mask": stats["n_inside_mask"],
        "n_unclassified": stats["n_unclassified"],
        "unclassified_fraction": stats["unclassified_fraction"],
        "hu_air": stats["hu_air"],
        "hu_soft": stats["hu_soft"],
        "hu_bone": stats["hu_bone"],
        "psnr_data_range": stats["psnr_data_range"],
    }
    for tissue in ("air", "soft", "bone"):
        block = stats[tissue]
        row[f"n_{tissue}"] = block["n_voxels"]
        row[f"mae_{tissue}_hu"] = block["mae_hu"]
        row[f"rmse_{tissue}_hu"] = block["rmse_hu"]
        row[f"psnr_{tissue}"] = block["psnr"]
        if "signed_mean_hu" in block:
            row[f"signed_mean_{tissue}_hu"] = block["signed_mean_hu"]
    return row


def _patient_equal_mean(series: pd.Series) -> tuple[float, int]:
    """Mean over finite values only; return (mean, n_finite_patients)."""
    vals = pd.to_numeric(series, errors="coerce")
    finite = vals[np.isfinite(vals.to_numpy(dtype=np.float64))]
    n = int(finite.shape[0])
    if n == 0:
        return float("nan"), 0
    return float(finite.mean()), n


def cohort_mean_row(rows: list[dict[str, Any]], *, tissue_bins: str) -> dict[str, Any]:
    """Patient-equal cohort mean with explicit finite denominators."""
    df = pd.DataFrame(rows)
    rules = tissue_rules_for_bins(tissue_bins)
    mean_inside, _ = _patient_equal_mean(df["n_inside_mask"])
    mean_uncls, _ = _patient_equal_mean(df["n_unclassified"])
    mean_frac, _ = _patient_equal_mean(df["unclassified_fraction"])
    geo_vals = sorted({str(v) for v in df.get("geometry_verification", pd.Series(dtype=str)).dropna().unique()})
    mean_row: dict[str, Any] = {
        "patient_id": "COHORT_MEAN",
        "pred_path": "",
        "gt_path": "",
        "mask_path": "",
        "tissue_bins": tissue_bins,
        "protocol_label": "protocol_a" if is_protocol_a(tissue_bins) else "exploratory_not_protocol_a",
        "geometry_verification": ";".join(geo_vals) if geo_vals else "",
        "used_patient_mask": "",
        "n_inside_mask": mean_inside,
        "n_unclassified": mean_uncls,
        "unclassified_fraction": mean_frac,
        "hu_air": rules["air"],
        "hu_soft": rules["soft"],
        "hu_bone": rules["bone"],
        "psnr_data_range": CT_HU_RANGE,
        "cohort_aggregation": "patient_equal_mean_of_finite_patient_metrics",
        "n_patients_listed": int(len(df)),
    }
    for tissue in ("air", "soft", "bone"):
        n_mean, _ = _patient_equal_mean(df[f"n_{tissue}"])
        mean_row[f"n_{tissue}"] = n_mean
        for metric in ("mae", "rmse"):
            col = f"{metric}_{tissue}_hu"
            val, n_fin = _patient_equal_mean(df[col])
            mean_row[col] = val
            mean_row[f"n_patients_in_mean_{col}"] = n_fin
        psnr_val, psnr_n = _patient_equal_mean(df[f"psnr_{tissue}"])
        mean_row[f"psnr_{tissue}"] = psnr_val
        mean_row[f"n_patients_in_mean_psnr_{tissue}"] = psnr_n
        signed_col = f"signed_mean_{tissue}_hu"
        if signed_col in df.columns:
            s_val, s_n = _patient_equal_mean(df[signed_col])
            mean_row[signed_col] = s_val
            mean_row[f"n_patients_in_mean_{signed_col}"] = s_n
    return mean_row


def analyze_cases(
    cases: list[dict[str, Path | str | None]],
    *,
    tissue_bins: str = TISSUE_BINS_PROTOCOL_A,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for case in cases:
        pred, pred_meta = load_volume(Path(str(case["pred"])), role="pred")
        gt, gt_meta = load_volume(Path(str(case["gt"])), role="gt")
        mask_arr = None
        mask_meta = None
        if case.get("mask"):
            mask_arr, mask_meta = load_volume(Path(str(case["mask"])), role="mask")
        elif is_protocol_a(tissue_bins):
            raise ValueError(
                f"Protocol A requires a mask for patient {case['patient_id']}; none resolved."
            )
        geometry_verification = assert_volume_geometry_compatible(
            pred=pred,
            gt=gt,
            mask=mask_arr,
            pred_meta=pred_meta,
            gt_meta=gt_meta,
            mask_meta=mask_meta,
        )
        stats = tissue_breakdown(pred, gt, mask_arr, tissue_bins=tissue_bins)
        rows.append(
            breakdown_to_row(
                str(case["patient_id"]),
                case,
                stats,
                geometry_verification=geometry_verification,
            )
        )
    if not rows:
        raise RuntimeError("No cases scored")
    out_rows = list(rows)
    if len(rows) > 1:
        out_rows.append(cohort_mean_row(rows, tissue_bins=tissue_bins))
    return pd.DataFrame(out_rows)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--pred", type=Path, default=None, help="Single predicted sCT volume (.mha/.npy/.npz)")
    p.add_argument("--gt", type=Path, default=None, help="Single ground-truth CT volume (HU)")
    p.add_argument(
        "--pred-root",
        type=Path,
        default=None,
        help="Folder of exported predictions (default: outputs/predictions)",
    )
    p.add_argument(
        "--gt-root",
        type=Path,
        default=None,
        help="Optional folder of GT CT volumes named by patient_id when bundles omit gt_ct.mha",
    )
    p.add_argument(
        "--mask",
        type=Path,
        default=None,
        help=(
            "Patient outline mask for single-file --pred only (required for Protocol A). "
            "Rejected with --pred-root; batch mode resolves mask.mha per patient directory."
        ),
    )
    p.add_argument(
        "--tissue-bins",
        choices=(TISSUE_BINS_PROTOCOL_A, TISSUE_BINS_EXPLORATORY),
        default=TISSUE_BINS_PROTOCOL_A,
        help=(
            f"Tissue HU contract (default: {TISSUE_BINS_PROTOCOL_A}). "
            f"{TISSUE_BINS_EXPLORATORY} is exploratory only and must not be reported as Protocol A."
        ),
    )
    p.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="CSV path (default: docs/results_breakdown.csv)",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    tissue_bins = str(args.tissue_bins)
    require_mask = is_protocol_a(tissue_bins)
    if args.pred is None and args.pred_root is None:
        pred_root = DEFAULT_PRED_ROOT
        pred = None
    else:
        pred_root = args.pred_root
        pred = args.pred
    try:
        discovery = discover_cases(
            pred=pred,
            gt=args.gt,
            pred_root=pred_root if pred is None else None,
            gt_root=args.gt_root,
            mask=args.mask,
            require_mask=require_mask,
        )
        table = analyze_cases(discovery.cases, tissue_bins=tissue_bins)
    except (FileNotFoundError, ValueError, RuntimeError, KeyError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    args.output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output, index=False, float_format="%.6f")
    rules = tissue_rules_for_bins(tissue_bins)
    n_evaluated = int((table["patient_id"] != "COHORT_MEAN").sum())
    skipped_ids = list(discovery.skipped_patient_ids)
    meta = {
        "n_patients": n_evaluated,
        "n_patients_skipped_missing_gt": len(skipped_ids),
        "skipped_patient_ids": skipped_ids,
        "output": str(args.output),
        "tissue_bins": tissue_bins,
        "protocol_label": "protocol_a" if is_protocol_a(tissue_bins) else "exploratory_not_protocol_a",
        "hu_rules": rules,
        "mask_required": require_mask,
        "psnr": "10*log10(data_range^2 / mse) with data_range=4095 HU",
        "geometry_verification_values": sorted(
            {
                str(v)
                for v in table.get("geometry_verification", pd.Series(dtype=str)).dropna().unique()
                if str(v) and str(v) != "nan"
            }
        ),
        "geometry_note": (
            f"{GEOMETRY_VERIFIED}=physical metadata checked; "
            f"{GEOMETRY_SHAPE_ONLY}=array shapes only (physical alignment unverified)."
        ),
        "cohort_aggregation": (
            "patient_equal_mean_of_finite_patient_metrics over evaluated patients only; "
            "skipped_patient_ids (missing GT) are excluded from the CSV and cohort mean; "
            "empty tissue regions on evaluated patients remain as NaN metrics, not skips"
        ),
        "note": (
            "Protocol A air/soft/bone MAE/RMSE reuse region_error_stats; "
            "unclassified_fraction should be 0 for Protocol A. "
            "Exploratory bins leave gaps [-500,-100) and (200,300] unclassified "
            "and must not be labelled Protocol A. "
            "Non-finite pred/GT/mask values are rejected. "
            "Batch --pred-root never accepts a global --mask. "
            "Patients skipped for missing GT are listed in skipped_patient_ids "
            "and are not cohort-averaged."
            if is_protocol_a(tissue_bins)
            else (
                "EXPLORATORY bins — not Protocol A. Gaps [-500,-100) and (200,300] unclassified. "
                "Patients skipped for missing GT are listed in skipped_patient_ids."
            )
        ),
    }
    print(json.dumps(meta, indent=2))
    print(table.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
