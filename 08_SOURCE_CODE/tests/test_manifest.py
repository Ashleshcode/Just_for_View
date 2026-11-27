import numpy as np

from synthrad_sct.data.manifest import build_manifest, center_from_patient_id
from synthrad_sct.data.mha_io import write_mha


def test_center_from_patient_id():
    from synthrad_sct.data.manifest import is_patient_directory

    assert center_from_patient_id("REDACTED_CASE_ID") == "A"
    assert center_from_patient_id("REDACTED_CASE_ID") == "C"
    assert center_from_patient_id("1HND010") == "D"
    assert center_from_patient_id("overviews") == "UNKNOWN"
    assert is_patient_directory("REDACTED_CASE_ID")
    assert not is_patient_directory("overviews")


def test_manifest_schema(synthetic_hn_root):
    frame = build_manifest(
        synthetic_hn_root,
        {"mr": "mr.mha", "ct": "ct.mha", "mask": "mask.mha"},
        allowed_centers=["A", "C"],
    )
    assert len(frame) == 6
    assert set(frame.validation_status) == {"valid"}
    assert "patient_id" in frame.columns
    assert "center" in frame.columns
    assert "licensing_status" in frame.columns
    assert (frame.loc[frame.center == "A", "licensing_status"] == "allowed").all()


def test_center_d_excluded_by_default(synthetic_hn_root):
    case = synthetic_hn_root / "1HND099"
    case.mkdir()
    vol = np.ones((4, 16, 16), np.float32)
    meta = {
        "spacing": (1.0, 1.0, 1.0),
        "origin": (0.0, 0.0, 0.0),
        "direction": (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0),
    }
    write_mha(vol, case / "mr.mha", meta)
    write_mha(vol * 100, case / "ct.mha", meta)
    write_mha((vol > 0).astype(np.float32), case / "mask.mha", meta)
    frame = build_manifest(
        synthetic_hn_root,
        {"mr": "mr.mha", "ct": "ct.mha", "mask": "mask.mha"},
        allowed_centers=["A", "C"],
        excluded_centers=["D"],
    )
    drow = frame.loc[frame.patient_id == "1HND099"].iloc[0]
    assert drow.licensing_status == "excluded_center_d_restricted"
