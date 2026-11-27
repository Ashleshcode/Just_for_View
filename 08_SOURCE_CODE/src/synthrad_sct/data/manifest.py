"""Canonical dataset manifest construction and validation."""

from __future__ import annotations

import hashlib
import json
import logging
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from synthrad_sct.constants import CENTER_D_RESTRICTED_NOTE, DEFAULT_ALLOWED_CENTERS
from synthrad_sct.data.mha_io import geometries_match, read_mha, resample_to_reference

logger = logging.getLogger(__name__)

# SynthRAD Task1 HN patient folders: e.g. REDACTED_CASE_ID, REDACTED_CASE_ID, 1HND010
_PATIENT_RE = re.compile(r"^\dHN([A-Z])\d+$")


def is_patient_directory(name: str) -> bool:
    """True for SynthRAD HN patient IDs; False for helpers like ``overviews``."""
    return bool(_PATIENT_RE.match(name))


def center_from_patient_id(patient_id: str) -> str:
    """Extract SynthRAD center letter from IDs like ``REDACTED_CASE_ID`` → ``A``."""
    match = _PATIENT_RE.match(patient_id)
    if match:
        return match.group(1)
    return "UNKNOWN"


def portable_path(path: str | Path, project_root: str | Path | None = None) -> str:
    """Return a project-relative POSIX path when the file lives under the project root."""
    path = Path(path).resolve()
    root = Path(project_root or Path.cwd()).resolve()
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return path.as_posix()


def resolve_data_path(path: str | Path, project_root: str | Path | None = None) -> Path:
    """Resolve a manifest path (relative or absolute) against the project root."""
    path = Path(path)
    if path.is_file() or path.is_absolute():
        return path
    root = Path(project_root or Path.cwd())
    return (root / path).resolve()


def validate_case(
    case: Path,
    names: dict[str, str],
    *,
    allow_resample: bool = True,
    project_root: str | Path | None = None,
) -> dict[str, Any]:
    """Validate one patient directory containing mr/ct/mask MHA files."""
    result: dict[str, Any] = {
        "patient_id": case.name,
        "task": "Task1",
        "anatomy": "HN",
        "center": center_from_patient_id(case.name),
        "validation_status": "valid",
        "reason": "",
        "resampled": False,
        "inclusion_status": "pending",
    }
    paths = {key: case / name for key, name in names.items()}
    result.update({f"{key}_path": portable_path(value, project_root) for key, value in paths.items()})

    missing = [k for k, p in paths.items() if not p.is_file()]
    if missing:
        result.update(
            validation_status="invalid",
            reason=f"missing files: {', '.join(missing)}",
            inclusion_status="excluded",
        )
        return result

    try:
        mr, mr_meta = read_mha(paths["mr"])
        ct, ct_meta = read_mha(paths["ct"])
        mask, mask_meta = read_mha(paths["mask"])

        if not np.isfinite(mr).all():
            result.update(
                validation_status="invalid",
                reason="non-finite MRI values",
                inclusion_status="excluded",
            )
            return result
        if not np.isfinite(ct).all():
            result.update(
                validation_status="invalid",
                reason="non-finite CT values",
                inclusion_status="excluded",
            )
            return result
        if not np.isfinite(mask).all():
            result.update(
                validation_status="invalid",
                reason="non-finite mask values",
                inclusion_status="excluded",
            )
            return result

        if mr.shape != ct.shape or mr.shape != mask.shape or not (
            geometries_match(mr_meta, ct_meta) and geometries_match(mask_meta, ct_meta)
        ):
            if not allow_resample:
                result.update(
                    validation_status="invalid",
                    reason="geometry mismatch; resampling disabled",
                    inclusion_status="excluded",
                )
                return result
            logger.warning(
                "Patient %s: geometry mismatch — resampling MRI/mask to CT reference",
                case.name,
            )
            mr, mr_meta = resample_to_reference(mr, mr_meta, ct_meta, is_label=False)
            mask, mask_meta = resample_to_reference(mask, mask_meta, ct_meta, is_label=True)
            result["resampled"] = True
            if mr.shape != ct.shape or mask.shape != ct.shape:
                result.update(
                    validation_status="invalid",
                    reason="geometry mismatch persists after resampling to CT",
                    inclusion_status="excluded",
                )
                return result

        inside = mask > 0
        result.update(
            dimensions="x".join(map(str, mr.shape)),
            spacing=json.dumps(ct_meta["spacing"]),
            origin=json.dumps(ct_meta["origin"]),
            direction=json.dumps(ct_meta["direction"]),
            voxel_count=int(np.prod(mr.shape)),
            slice_count=int(mr.shape[0]),
            mask_voxel_count=int(inside.sum()),
            mri_mean=float(mr[inside].mean()) if inside.any() else None,
            mri_std=float(mr[inside].std()) if inside.any() else None,
            mri_min=float(mr[inside].min()) if inside.any() else None,
            mri_max=float(mr[inside].max()) if inside.any() else None,
            ct_mean=float(ct[inside].mean()) if inside.any() else None,
            ct_std=float(ct[inside].std()) if inside.any() else None,
            ct_min_hu=float(ct.min()),
            ct_max_hu=float(ct.max()),
            data_valid=True,
        )
        if not inside.any():
            result.update(
                validation_status="invalid",
                reason="empty patient mask",
                inclusion_status="excluded",
            )
    except Exception as exc:  # noqa: BLE001 — record and continue for reports
        result.update(
            validation_status="invalid",
            reason=str(exc),
            data_valid=False,
            inclusion_status="excluded",
        )
    return result


def apply_licensing(
    frame: pd.DataFrame,
    allowed_centers: list[str] | None,
    excluded_centers: list[str] | None = None,
) -> pd.DataFrame:
    """Annotate licensing status; Center D requires explicit allow-list inclusion."""
    frame = frame.copy()
    allowed = list(allowed_centers) if allowed_centers is not None else list(DEFAULT_ALLOWED_CENTERS)
    excluded = set(excluded_centers or [])
    if "D" not in allowed:
        excluded.add("D")

    def _status(center: str) -> str:
        if center == "UNKNOWN":
            return "excluded_non_patient_or_unrecognized"
        if center in excluded or (allowed and center not in allowed):
            if center == "D":
                return "excluded_center_d_restricted"
            return "excluded_unapproved_center"
        return "allowed"

    frame["licensing_status"] = frame["center"].map(_status)

    def _inclusion(row: pd.Series) -> str:
        if row["validation_status"] != "valid":
            return "excluded"
        if row["licensing_status"] != "allowed":
            return "excluded"
        return "included"

    def _exclusion_reason(row: pd.Series) -> str:
        if row["validation_status"] != "valid":
            return str(row.get("reason") or "validation_failed")
        if row["licensing_status"] != "allowed":
            return str(row["licensing_status"])
        return ""

    frame["inclusion_status"] = frame.apply(_inclusion, axis=1)
    frame["exclusion_reason"] = frame.apply(_exclusion_reason, axis=1)
    frame.attrs["allowed_centers"] = allowed
    frame.attrs["excluded_centers"] = sorted(excluded)
    frame.attrs["center_d_note"] = CENTER_D_RESTRICTED_NOTE
    return frame


def build_manifest(
    root: str | Path,
    names: dict[str, str],
    allowed_centers: list[str] | None = None,
    excluded_centers: list[str] | None = None,
    project_root: str | Path | None = None,
) -> pd.DataFrame:
    root = Path(root)
    project_root = Path(project_root or Path.cwd())
    if not root.exists():
        logger.warning("Dataset root does not exist: %s", root)
        return pd.DataFrame()
    rows = [
        validate_case(case, names, project_root=project_root)
        for case in sorted(root.iterdir())
        if case.is_dir() and not case.name.startswith(".") and is_patient_directory(case.name)
    ]
    skipped = [
        case.name
        for case in sorted(root.iterdir())
        if case.is_dir() and not case.name.startswith(".") and not is_patient_directory(case.name)
    ]
    frame = pd.DataFrame(rows)
    if skipped:
        frame.attrs["skipped_non_patient_dirs"] = skipped
        logger.info("Skipped non-patient directories: %s", skipped)
    if frame.empty:
        return frame
    return apply_licensing(frame, allowed_centers, excluded_centers)


def save_manifest(frame: pd.DataFrame, csv_path: str | Path, json_path: str | Path) -> None:
    csv_path = Path(csv_path)
    json_path = Path(json_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(csv_path, index=False)
    payload = {
        "n_cases": int(len(frame)),
        "n_included": int((frame.get("inclusion_status") == "included").sum())
        if "inclusion_status" in frame.columns and len(frame)
        else 0,
        "allowed_centers": frame.attrs.get("allowed_centers", []),
        "excluded_centers": frame.attrs.get("excluded_centers", []),
        "skipped_non_patient_dirs": frame.attrs.get("skipped_non_patient_dirs", []),
        "center_d_note": frame.attrs.get("center_d_note", CENTER_D_RESTRICTED_NOTE),
        "center_counts": frame["center"].value_counts().sort_index().astype(int).to_dict()
        if len(frame)
        else {},
        "cases": frame.to_dict(orient="records"),
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def manifest_hash(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_manifest_csv(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path)
