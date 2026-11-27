import json
from pathlib import Path

import pytest

from synthrad_sct.data.cohort import (
    CohortValidationError,
    validate_hn_patient_id,
    validate_index_records_cohort,
    validate_patient_in_allowed_centers,
    validate_split_cohort,
)


def test_hn_patient_id_accepts_a_and_c():
    assert validate_hn_patient_id("REDACTED_CASE_ID") == "A"
    assert validate_hn_patient_id("REDACTED_CASE_ID") == "C"


def test_hn_patient_id_rejects_non_hn():
    with pytest.raises(CohortValidationError):
        validate_hn_patient_id("1ABA001")
    with pytest.raises(CohortValidationError):
        validate_hn_patient_id("overviews")


def test_center_d_rejected_by_default_policy():
    with pytest.raises(CohortValidationError):
        validate_patient_in_allowed_centers("1HND010", allowed_centers=["A", "C"])


def test_split_cohort_rejects_bad_patient():
    split = {"train": ["REDACTED_CASE_ID"], "val": ["1ABA001"], "test": []}
    with pytest.raises(CohortValidationError):
        validate_split_cohort(split, allowed_centers=["A", "C"])


def test_index_records_center_mismatch():
    records = [{"patient_id": "REDACTED_CASE_ID", "center": "C", "path": "x.npz"}]
    with pytest.raises(CohortValidationError):
        validate_index_records_cohort(records, allowed_centers=["A", "C"])


def test_local_processed_index_hn_ac_only():
    index_path = Path("data/processed/index.json")
    if not index_path.is_file():
        pytest.skip("local processed index not present")
    records = json.loads(index_path.read_text(encoding="utf-8"))
    validate_index_records_cohort(records, allowed_centers=["A", "C"])
    centers = {validate_hn_patient_id(r["patient_id"]) for r in records}
    assert centers <= {"A", "C"}
