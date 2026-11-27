#!/usr/bin/env python
"""Systematic validation-only MR–CT registration QC for all 24 seed-42 val patients.

Read-only geometry audit + standardized visual montages. Does not train,
re-register, modify source volumes, or touch the test set.
Geometry PASS does NOT certify anatomical registration.

Anatomical superior/inferior labels are assigned from SimpleITK LPS physical
coordinates (higher physical Z = more superior/cranial), not from array-index
order assumptions.
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import ndimage

from synthrad_sct.config import load_config
from synthrad_sct.constants import DEFAULT_CT_WINDOW_LEVEL, DEFAULT_CT_WINDOW_WIDTH
from synthrad_sct.data.cohort import validate_split_cohort
from synthrad_sct.data.manifest import resolve_data_path
from synthrad_sct.data.mha_io import geometries_match, read_mha
from synthrad_sct.data.preprocessing import load_aligned_case
from synthrad_sct.data.splitting import assert_no_overlap, load_split
from synthrad_sct.evaluation.registration_qc_slices import slice_indices_physical
from synthrad_sct.evaluation.visualization import apply_ct_window
from synthrad_sct.utils.logging import setup_logging

# Corrected anatomical-label outputs (do not overwrite the historical audit dir).
OUT_DEFAULT = Path("outputs/reports/registration_qc_validation24_corrected")
HISTORICAL_AUDIT = Path("outputs/reports/registration_qc_validation24")


def _normalize01(x: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(x, (1, 99))
    if hi <= lo:
        hi = lo + 1.0
    return np.clip((x - lo) / (hi - lo), 0.0, 1.0)


def _edge_mag(x: np.ndarray) -> np.ndarray:
    gx = ndimage.sobel(x.astype(np.float32), axis=1)
    gy = ndimage.sobel(x.astype(np.float32), axis=0)
    mag = np.hypot(gx, gy)
    thr = float(np.percentile(mag, 90))
    return mag >= thr if thr > 0 else mag > 0


def _fov_mm(size_xyz: tuple[int, ...], spacing_xyz: tuple[float, ...]) -> list[float]:
    return [float(size_xyz[i] * spacing_xyz[i]) for i in range(3)]


def _audit_patient(case: dict[str, Any], cfg: dict[str, Any], out_img: Path) -> dict[str, Any]:
    pid = str(case["patient_id"])
    center = str(case["center"])
    mr_path = resolve_data_path(case["mr_path"])
    ct_path = resolve_data_path(case["ct_path"])
    mask_path = resolve_data_path(case["mask_path"])

    mr, mr_meta = read_mha(mr_path)
    ct, ct_meta = read_mha(ct_path)
    mask, mask_meta = read_mha(mask_path)

    flags: list[str] = []
    geom_mr_ct = geometries_match(mr_meta, ct_meta)
    geom_mask_ct = geometries_match(mask_meta, ct_meta)
    shape_ok = mr.shape == ct.shape == mask.shape

    if not shape_ok:
        flags.append("SHAPE_MISMATCH_SOURCE")
    if not geom_mr_ct:
        flags.append("GEOM_MR_CT_MISMATCH")
    if not geom_mask_ct:
        flags.append("GEOM_MASK_CT_MISMATCH")

    # Pipeline-aligned view (may resample MR/mask to CT) — read-only for QC
    mr_a, ct_a, mask_a, ct_meta_a, resampled = load_aligned_case(case)
    if resampled:
        flags.append("PIPELINE_RESAMPLE_TO_CT")

    finite_mr = bool(np.isfinite(mr).all())
    finite_ct = bool(np.isfinite(ct).all())
    finite_mask = bool(np.isfinite(mask).all())
    empty_mask = int((mask_a > 0).sum()) == 0
    if not finite_mr or not finite_ct or not finite_mask:
        flags.append("NONFINITE_VALUES")
    if empty_mask:
        flags.append("EMPTY_MASK")

    # Classify geometry status (not visual certification)
    if "SHAPE_MISMATCH_SOURCE" in flags or (
        ("GEOM_MR_CT_MISMATCH" in flags or "GEOM_MASK_CT_MISMATCH" in flags) and not resampled
    ):
        if mr_a.shape != ct_a.shape or mask_a.shape != ct_a.shape:
            geom_status = "FLAG_GEOMETRY_MISMATCH"
        else:
            geom_status = "PASS_GEOMETRY"
    elif not shape_ok or not (geom_mr_ct and geom_mask_ct):
        geom_status = "PASS_GEOMETRY" if mr_a.shape == ct_a.shape else "FLAG_GEOMETRY_MISMATCH"
    else:
        geom_status = "PASS_GEOMETRY"

    if empty_mask or not (finite_mr and finite_ct and finite_mask):
        if geom_status == "PASS_GEOMETRY":
            geom_status = "INCONCLUSIVE"

    origin = tuple(float(x) for x in ct_meta_a["origin"])
    spacing = tuple(float(x) for x in ct_meta_a["spacing"])
    direction = tuple(float(x) for x in ct_meta_a["direction"])

    orientation_ok = True
    orientation_error = ""
    labeled_slices: list[tuple[str, int, dict[str, Any]]] = []
    try:
        labeled_slices = slice_indices_physical(
            mask_a, origin=origin, spacing=spacing, direction=direction
        )
    except ValueError as exc:
        orientation_ok = False
        orientation_error = str(exc)
        flags.append("ORIENTATION_UNDETERMINED")
        if geom_status == "PASS_GEOMETRY":
            geom_status = "INCONCLUSIVE"

    wl = float(cfg.get("evaluation", {}).get("ct_window_level", DEFAULT_CT_WINDOW_LEVEL))
    ww = float(cfg.get("evaluation", {}).get("ct_window_width", DEFAULT_CT_WINDOW_WIDTH))
    montage_paths: list[str] = []
    slice_labels: list[dict[str, Any]] = []
    for lab, z, meta in labeled_slices:
        mr_n = _normalize01(mr_a[z])
        ct_n = _normalize01(apply_ct_window(ct_a[z], wl, ww))
        fig, axes = plt.subplots(1, 4, figsize=(14, 3.6))
        axes[0].imshow(mr_n, cmap="gray", aspect="equal")
        axes[0].set_title("MRI")
        axes[1].imshow(ct_n, cmap="gray", aspect="equal")
        axes[1].set_title(f"CT W/L {ww:.0f}/{wl:.0f}")
        axes[2].imshow(mr_n, cmap="gray", aspect="equal")
        axes[2].contour((mask_a[z] > 0).astype(float), levels=[0.5], colors="lime", linewidths=0.7)
        axes[2].set_title("MRI + mask")
        rgb = np.stack([mr_n, mr_n, mr_n], axis=-1)
        mr_e = _edge_mag(mr_n)
        ct_e = _edge_mag(ct_n)
        rgb[mr_e, 1] = 1.0
        rgb[mr_e, 0] *= 0.35
        rgb[mr_e, 2] *= 0.35
        rgb[ct_e, 0] = 1.0
        rgb[ct_e, 2] = 1.0
        rgb[ct_e, 1] *= 0.35
        axes[3].imshow(np.clip(rgb, 0, 1), aspect="equal")
        axes[3].set_title("Edges MR=green CT=magenta")
        for ax in axes:
            ax.axis("off")
        phys = float(meta["lps_superior_mm"])
        fig.suptitle(
            f"VAL {pid} | center {center} | {lab} z={z}/{mr_a.shape[0]} | "
            f"LPS_sup={phys:.1f}mm | spacing_xyz={spacing} | "
            f"geom={geom_status} | resampled={resampled}"
        )
        fname = f"{center}_{pid}_{lab}_z{z:04d}.png"
        path = out_img / fname
        fig.tight_layout()
        fig.savefig(path, dpi=120, bbox_inches="tight")
        plt.close(fig)
        montage_paths.append(str(path))
        slice_labels.append(
            {
                "label": lab,
                "z": int(z),
                "lps_superior_mm": phys,
                "empty_mask_fallback": bool(meta["empty_mask_fallback"]),
                "image_z_increases_superior": bool(meta["image_z_increases_superior"]),
                "path": str(path),
            }
        )

    by_lab = {s["label"]: s for s in slice_labels}
    superior_z = by_lab.get("superior", {}).get("z")
    inferior_z = by_lab.get("inferior", {}).get("z")
    central_z = by_lab.get("central", {}).get("z")
    superior_lps = by_lab.get("superior", {}).get("lps_superior_mm")
    inferior_lps = by_lab.get("inferior", {}).get("lps_superior_mm")
    central_lps = by_lab.get("central", {}).get("lps_superior_mm")
    label_order_ok = (
        superior_lps is not None
        and inferior_lps is not None
        and float(superior_lps) > float(inferior_lps)
    )
    if orientation_ok and not label_order_ok and superior_lps is not None:
        flags.append("SUPERIOR_NOT_CRANIAL_TO_INFERIOR")
        orientation_ok = False

    visual_status = "VISUAL_REVIEW_REQUIRED"
    if geom_status == "INCONCLUSIVE":
        visual_status = "INCONCLUSIVE"

    z_inc = None
    if slice_labels:
        z_inc = bool(slice_labels[0]["image_z_increases_superior"])

    row: dict[str, Any] = {
        "patient_id": pid,
        "center": center,
        "split": "val",
        "mr_shape_zyx": list(mr.shape),
        "ct_shape_zyx": list(ct.shape),
        "mask_shape_zyx": list(mask.shape),
        "aligned_shape_zyx": list(mr_a.shape),
        "ct_spacing_xyz": list(ct_meta["spacing"]),
        "ct_origin": list(ct_meta["origin"]),
        "ct_direction": list(ct_meta["direction"]),
        "ct_size_xyz": list(ct_meta["size"]),
        "ct_fov_mm_xyz": _fov_mm(tuple(ct_meta["size"]), tuple(float(x) for x in ct_meta["spacing"])),
        "mr_spacing_xyz": list(mr_meta["spacing"]),
        "mask_spacing_xyz": list(mask_meta["spacing"]),
        "geometries_match_mr_ct_source": geom_mr_ct,
        "geometries_match_mask_ct_source": geom_mask_ct,
        "source_shapes_equal": shape_ok,
        "pipeline_resampled_to_ct": resampled,
        "finite_mr": finite_mr,
        "finite_ct": finite_ct,
        "finite_mask": finite_mask,
        "mask_voxels_aligned": int((mask_a > 0).sum()),
        "geometry_status": geom_status,
        "visual_status": visual_status,
        "flags": ";".join(flags) if flags else "",
        "n_montage_pngs": len(montage_paths),
        "montage_paths": "|".join(montage_paths),
        "array_orientation": "[z,y,x] SimpleITK GetArrayFromImage",
        "certifies_registration": False,
        "anatomical_labels_corrected": True,
        "labeling_method": "lps_physical_superior_axis",
        "image_z_increases_superior": z_inc,
        "orientation_determined": orientation_ok,
        "orientation_error": orientation_error,
        "superior_z": superior_z,
        "central_z": central_z,
        "inferior_z": inferior_z,
        "superior_lps_mm": superior_lps,
        "central_lps_mm": central_lps,
        "inferior_lps_mm": inferior_lps,
        "superior_cranial_to_inferior": label_order_ok if orientation_ok else False,
    }
    row["_slice_labels"] = slice_labels
    return row


def _write_center_overview(rows: list[dict[str, Any]], out: Path) -> Path:
    """Text index image listing patient statuses."""
    fig, ax = plt.subplots(figsize=(12, max(6, 0.38 * len(rows))))
    ax.axis("off")
    lines = [
        "Registration QC validation-24 CORRECTED anatomical labels",
        "(geometry != registration certification; LPS superior axis)",
        "",
    ]
    for r in sorted(rows, key=lambda x: (x["center"], x["patient_id"])):
        lines.append(
            f"{r['patient_id']}  center={r['center']}  "
            f"geom={r['geometry_status']}  visual={r['visual_status']}  "
            f"sup_z={r.get('superior_z')}@LPS={r.get('superior_lps_mm')}  "
            f"inf_z={r.get('inferior_z')}@LPS={r.get('inferior_lps_mm')}  "
            f"z_inc_sup={r.get('image_z_increases_superior')}  "
            f"flags={r['flags'] or '-'}"
        )
    ax.text(0.01, 0.99, "\n".join(lines), va="top", ha="left", family="monospace", fontsize=7)
    path = out / "center_stratified_overview.png"
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return path


def _write_visual_contact_sheet(rows: list[dict[str, Any]], out: Path) -> Path:
    """Genuine visual overview: superior | inferior montage thumbnails per patient."""
    sorted_rows = sorted(rows, key=lambda x: (x["center"], x["patient_id"]))
    n = len(sorted_rows)
    cols = 2  # superior, inferior
    fig, axes = plt.subplots(n, cols, figsize=(14, 2.2 * n))
    if n == 1:
        axes = np.array([axes])
    for i, r in enumerate(sorted_rows):
        by_lab = {s["label"]: s for s in r.get("_slice_labels", [])}
        for j, lab in enumerate(("superior", "inferior")):
            ax = axes[i, j]
            info = by_lab.get(lab)
            if info is None:
                ax.set_title(f"{r['patient_id']} {lab}: MISSING", fontsize=8)
                ax.axis("off")
                continue
            img = plt.imread(info["path"])
            ax.imshow(img)
            ax.set_title(
                f"{r['patient_id']} {lab} z={info['z']} LPS={info['lps_superior_mm']:.1f}mm",
                fontsize=8,
            )
            ax.axis("off")
    fig.suptitle(
        "Corrected anatomical labels — superior (left) vs inferior (right) for all 24 val patients\n"
        "Superior must be more cranial (higher LPS superior mm) than inferior",
        fontsize=11,
    )
    fig.tight_layout()
    path = out / "visual_contact_sheet_superior_inferior.png"
    fig.savefig(path, dpi=100, bbox_inches="tight")
    plt.close(fig)
    return path


def _write_report(
    out: Path,
    summary: dict[str, Any],
    csv_rows: list[dict[str, Any]],
) -> Path:
    n_ok = int(summary["n_superior_cranial_to_inferior"])
    n_undetermined = int(summary["n_orientation_undetermined"])
    lines = [
        "# Registration / anatomical-alignment QC — validation-24 (CORRECTED labels)",
        "",
        f"**UTC:** {summary['generated_utc']}  ",
        "**Cohort:** seed-42 validation only (A=14, C=10). **Test set not used.**  ",
        "**Script:** `scripts/registration_qc_validation24.py`  ",
        "**Module:** `src/synthrad_sct/evaluation/registration_qc_slices.py`  ",
        "**Status policy:** geometry metadata checks ≠ anatomical registration certification.",
        "",
        "---",
        "",
        "## 0. Correction notice (label reversal fix)",
        "",
        "This directory is the **corrected anatomical-label** audit.",
        "",
        f"The original (historical) audit at `{HISTORICAL_AUDIT.as_posix()}/` and the",
        "uploaded ZIP `outputs/reports/registration_qc_validation24_review_bundle.zip`",
        "are **preserved unchanged** as evidence of the earlier superior/inferior reversal.",
        "",
        "**What was wrong:** `_slice_indices()` labelled the **low** end of the occupied",
        "array-z span as `superior` and the **high** end as `inferior`, without checking",
        "physical patient coordinates. In this cohort (identity direction matrices,",
        "spacing `(1,1,3)`), LPS superior increases with array z, so those labels were",
        "systematically reversed (e.g. `REDACTED_CASE_ID` superior@z=26 = lower neck; inferior@z=110 = brain).",
        "",
        "**What changed:** superior/inferior are now assigned by comparing SimpleITK LPS",
        "physical Z (superior axis) of the same span-end candidates. Central-slice",
        "selection (densest middle third) is **unchanged**. No volumes, masks,",
        "preprocessing, transforms, or models were modified.",
        "",
        "---",
        "",
        "## 1. Scope",
        "",
        "Geometry checks and standardized MR/reference-CT montages for **all 24**",
        "validation patients. No re-registration, no source edits, no training,",
        "no sCT used as registration proof.",
        "",
        "---",
        "",
        "## 2. Slice labeling method (corrected)",
        "",
        "- Arrays: `[z, y, x]` via SimpleITK `GetArrayFromImage`.",
        "- Metadata: CT origin / spacing / direction (SimpleITK `x,y,z`).",
        "- Physical point: `origin + direction @ (index * spacing)`; LPS superior = physical Z.",
        "- Occupied mask span ends at ~1/6 and ~5/6 of the span (same candidate indices as before).",
        "- **Superior** = candidate with **higher** LPS superior mm; **inferior** = lower.",
        "- **Central** = densest slice in the middle third of occupied indices (unchanged).",
        "- Empty-mask fallback uses `n/6`, `n/2`, `5n/6` then the same physical comparison.",
        "- If physical superior coords of the two ends are indistinguishable, the patient is",
        "  reported as `ORIENTATION_UNDETERMINED` (no guessing).",
        "",
        "---",
        "",
        "## 3. Geometric audit results",
        "",
        "| Quantity | Result |",
        "|----------|--------|",
        f"| Patients audited | **{summary['n_patients']} / 24** |",
        "| Center A / C | 14 / 10 |",
        f"| `PASS_GEOMETRY` | **{summary['geometry_status_counts']['PASS_GEOMETRY']}** |",
        f"| `FLAG_GEOMETRY_MISMATCH` | **{summary['geometry_status_counts']['FLAG_GEOMETRY_MISMATCH']}** |",
        f"| `INCONCLUSIVE` (geometry) | **{summary['geometry_status_counts']['INCONCLUSIVE']}** |",
        f"| Pipeline resample-to-CT | **{summary['pipeline_resampled_to_ct_n']}** |",
        f"| Superior cranial to inferior (LPS) | **{n_ok} / 24** |",
        f"| Orientation undetermined | **{n_undetermined}** |",
        "",
        "Patient-level CSV: `patient_geometry_and_qc.csv`  ",
        "Machine-readable summary: `registration_qc_summary.json`  ",
        "Index: `patient_index.md`  ",
        "Physical evidence table: `slice_physical_evidence.csv`",
        "",
        "---",
        "",
        "## 4. Visual inspection material",
        "",
        f"- **{summary['n_montages']}** montage PNGs under `montages/`.",
        "- Each panel: MRI | windowed reference CT | MRI+mask contour | MR/CT edge overlay.",
        "- Titles include LPS superior mm for the selected slice.",
        "- Text status sheet: `center_stratified_overview.png`.",
        "- **Visual contact sheet:** `visual_contact_sheet_superior_inferior.png`",
        "  (superior vs inferior montages for all 24 patients).",
        "",
        "**Visual status for all 24:** `VISUAL_REVIEW_REQUIRED` (or `INCONCLUSIVE` if flagged).",
        "",
        "---",
        "",
        "## 5. Per-patient superior / inferior physical evidence",
        "",
        "| Patient | Center | sup z | sup LPS mm | inf z | inf LPS mm | z↑=superior | OK |",
        "|---------|--------|-------|------------|-------|------------|-------------|----|",
    ]
    for r in sorted(csv_rows, key=lambda x: (x["center"], x["patient_id"])):
        ok = "yes" if r.get("superior_cranial_to_inferior") else "NO"
        lines.append(
            f"| {r['patient_id']} | {r['center']} | {r.get('superior_z')} | "
            f"{r.get('superior_lps_mm')} | {r.get('inferior_z')} | {r.get('inferior_lps_mm')} | "
            f"{r.get('image_z_increases_superior')} | {ok} |"
        )
    lines.extend(
        [
            "",
            "---",
            "",
            "## 6. Limitations",
            "",
            "- Cannot certify MRI–CT deformable registration quality.",
            "- Geometry pass ≠ visual pass ≠ clinical alignability.",
            "- Does not inspect train/test patients.",
            "- Does not modify transforms, preprocessing, or source volumes.",
            "",
            "---",
            "",
            "## Confirmations",
            "",
            "- No training / optimizer / test-set evaluation.",
            "- No source volume modification.",
            "- Original QC outputs and original review ZIP preserved.",
            "- No Git commit/push.",
            "",
        ]
    )
    path = out / "registration_qc_validation24_corrected_report.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/pix2pix_256.yaml")
    p.add_argument("--output", default=str(OUT_DEFAULT))
    args = p.parse_args()
    setup_logging("INFO")

    cfg = load_config(args.config)
    out = Path(args.output)
    if out.resolve() == HISTORICAL_AUDIT.resolve():
        raise RuntimeError(
            f"Refusing to write into historical audit directory {HISTORICAL_AUDIT}. "
            "Use registration_qc_validation24_corrected/ (or another new path)."
        )
    img_dir = out / "montages"
    img_dir.mkdir(parents=True, exist_ok=True)

    split = load_split(cfg["split"]["output"])
    assert_no_overlap(split)
    validate_split_cohort(split, allowed_centers=cfg["licensing"]["allowed_centers"])
    val_ids = list(split["val"])
    test_ids = set(split["test"])
    train_ids = set(split["train"])
    if set(val_ids) & test_ids or set(val_ids) & train_ids:
        raise RuntimeError("val overlap with train/test")
    if len(val_ids) != 24:
        raise RuntimeError(f"expected 24 val patients, got {len(val_ids)}")

    manifest = pd.read_csv(cfg["paths"]["manifest_csv"])
    centers = manifest.set_index("patient_id").loc[val_ids, "center"].astype(str)
    if (centers == "A").sum() != 14 or (centers == "C").sum() != 10:
        raise RuntimeError(f"unexpected center counts: {centers.value_counts().to_dict()}")
    if (centers == "D").any():
        raise RuntimeError("Center D present in validation")

    rows: list[dict[str, Any]] = []
    for pid in val_ids:
        if pid in test_ids:
            raise RuntimeError(f"refusing test patient {pid}")
        case = manifest.loc[manifest.patient_id == pid].iloc[0].to_dict()
        rows.append(_audit_patient(case, cfg, img_dir))

    csv_rows = []
    for r in rows:
        rr = {k: v for k, v in r.items() if not k.startswith("_")}
        csv_rows.append(rr)
    df = pd.DataFrame(csv_rows)
    df.to_csv(out / "patient_geometry_and_qc.csv", index=False)

    evidence = df[
        [
            "patient_id",
            "center",
            "superior_z",
            "superior_lps_mm",
            "central_z",
            "central_lps_mm",
            "inferior_z",
            "inferior_lps_mm",
            "image_z_increases_superior",
            "orientation_determined",
            "superior_cranial_to_inferior",
            "orientation_error",
            "ct_direction",
            "ct_spacing_xyz",
            "ct_origin",
        ]
    ]
    evidence.to_csv(out / "slice_physical_evidence.csv", index=False)

    overview = _write_center_overview(csv_rows, out)
    contact = _write_visual_contact_sheet(rows, out)

    n_pass = int((df["geometry_status"] == "PASS_GEOMETRY").sum())
    n_flag = int((df["geometry_status"] == "FLAG_GEOMETRY_MISMATCH").sum())
    n_inc = int((df["geometry_status"] == "INCONCLUSIVE").sum())
    n_resample = int(df["pipeline_resampled_to_ct"].sum())
    n_ok_lab = int(df["superior_cranial_to_inferior"].sum())
    n_undet = int((~df["orientation_determined"]).sum())

    by_center = {}
    for c in ("A", "C"):
        sub = df[df.center == c]
        by_center[c] = {
            "n": int(len(sub)),
            "pass_geometry": int((sub.geometry_status == "PASS_GEOMETRY").sum()),
            "flag_geometry": int((sub.geometry_status == "FLAG_GEOMETRY_MISMATCH").sum()),
            "inconclusive": int((sub.geometry_status == "INCONCLUSIVE").sum()),
            "pipeline_resampled": int(sub.pipeline_resampled_to_ct.sum()),
            "superior_cranial_to_inferior": int(sub.superior_cranial_to_inferior.sum()),
        }

    summary = {
        "generated_utc": datetime.now(UTC).isoformat(),
        "cohort": "seed42_validation_24",
        "anatomical_labels_corrected": True,
        "historical_audit_preserved": str(HISTORICAL_AUDIT),
        "n_patients": 24,
        "center_counts": {"A": 14, "C": 10},
        "test_set_used": False,
        "source_data_modified": False,
        "geometry_status_counts": {
            "PASS_GEOMETRY": n_pass,
            "FLAG_GEOMETRY_MISMATCH": n_flag,
            "INCONCLUSIVE": n_inc,
        },
        "pipeline_resampled_to_ct_n": n_resample,
        "n_superior_cranial_to_inferior": n_ok_lab,
        "n_orientation_undetermined": n_undet,
        "n_montages": int(df["n_montage_pngs"].sum()),
        "by_center": by_center,
        "visual_status_policy": (
            "All patients marked VISUAL_REVIEW_REQUIRED or INCONCLUSIVE; "
            "montages generated for human review. Geometry pass ≠ registration certification."
        ),
        "certifies_full_registration": False,
        "overview_png": str(overview),
        "visual_contact_sheet_png": str(contact),
        "patient_ids": val_ids,
        "slice_selection": (
            "Aligned mask occupancy span ends compared via SimpleITK LPS superior "
            "coordinate (physical Z); higher LPS superior mm = superior/cranial. "
            "Central = densest slice in middle third (unchanged). Arrays [z,y,x]."
        ),
        "label_bug_fixed": (
            "Previous version assumed low array-z = superior; that reversed labels "
            "when image_z_increases_superior is True (identity direction cohort)."
        ),
    }
    (out / "registration_qc_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out / "patient_geometry_and_qc.json").write_text(
        json.dumps({"patients": csv_rows, "summary": summary}, indent=2, default=str),
        encoding="utf-8",
    )

    index_lines = [
        "| Patient | Center | Geometry | Visual | sup z / LPS | inf z / LPS | OK | Flags |",
        "|---------|--------|----------|--------|-------------|-------------|----|-------|",
    ]
    for r in sorted(csv_rows, key=lambda x: (x["center"], x["patient_id"])):
        ok = "yes" if r.get("superior_cranial_to_inferior") else "NO"
        index_lines.append(
            f"| {r['patient_id']} | {r['center']} | {r['geometry_status']} | "
            f"{r['visual_status']} | {r.get('superior_z')} / {r.get('superior_lps_mm')} | "
            f"{r.get('inferior_z')} / {r.get('inferior_lps_mm')} | {ok} | "
            f"{r['flags'] or '—'} |"
        )
    (out / "patient_index.md").write_text("\n".join(index_lines) + "\n", encoding="utf-8")

    _write_report(out, summary, csv_rows)

    print(
        json.dumps(
            {
                "out": str(out),
                "n_pass_geometry": n_pass,
                "n_flag": n_flag,
                "n_inconclusive": n_inc,
                "n_montages": int(df["n_montage_pngs"].sum()),
                "n_superior_cranial_to_inferior": n_ok_lab,
                "n_orientation_undetermined": n_undet,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
