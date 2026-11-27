"""Cohort guardrails: SynthRAD2025 Task 1 head & neck (Centers A+C by default)."""

from __future__ import annotations

from typing import Any, Iterable

from synthrad_sct.constants import DEFAULT_ALLOWED_CENTERS
from synthrad_sct.data.manifest import center_from_patient_id, is_patient_directory


class CohortValidationError(ValueError):
    """Raised when a patient or index record violates the HN A+C cohort policy."""


def validate_hn_patient_id(patient_id: str) -> str:
    """Validate Task 1 HN id format and return the center letter."""
    if not is_patient_directory(patient_id):
        raise CohortValidationError(
            f"Invalid SynthRAD HN patient id {patient_id!r}; expected pattern like REDACTED_CASE_ID."
        )
    if not patient_id.startswith("1HN"):
        raise CohortValidationError(
            f"Patient id {patient_id!r} is not Task 1 HN (must start with 1HN)."
        )
    center = center_from_patient_id(patient_id)
    if center == "UNKNOWN":
        raise CohortValidationError(f"Could not parse center from {patient_id!r}.")
    return center


def validate_patient_in_allowed_centers(
    patient_id: str,
    allowed_centers: Iterable[str] | None = None,
) -> str:
    center = validate_hn_patient_id(patient_id)
    allowed = tuple(allowed_centers) if allowed_centers is not None else DEFAULT_ALLOWED_CENTERS
    if center not in allowed:
        raise CohortValidationError(
            f"Patient {patient_id!r} (center {center}) not in allowed centers {list(allowed)}."
        )
    return center


def validate_split_cohort(
    split: dict[str, list[str]],
    *,
    allowed_centers: Iterable[str] | None = None,
) -> None:
    for split_name in ("train", "val", "test"):
        for pid in split.get(split_name, []):
            validate_patient_in_allowed_centers(pid, allowed_centers)


def validate_index_records_cohort(
    records: list[dict[str, Any]],
    *,
    allowed_centers: Iterable[str] | None = None,
    patient_ids: Iterable[str] | None = None,
) -> None:
    """Validate index rows (optionally restricted to ``patient_ids``)."""
    restrict = set(patient_ids) if patient_ids is not None else None
    for rec in records:
        pid = str(rec["patient_id"])
        if restrict is not None and pid not in restrict:
            continue
        center = validate_patient_in_allowed_centers(pid, allowed_centers)
        rec_center = rec.get("center")
        if rec_center is not None and str(rec_center) != center:
            raise CohortValidationError(
                f"Index center {rec_center!r} mismatches patient id {pid!r} (expected {center})."
            )
