"""Tests for extension-independent DICOM inventory scanner (synthetic files only)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))

from audit_dicom_inventory import (  # noqa: E402
    SOP_REG,
    SOP_RTDOSE,
    SOP_RTPLAN,
    SOP_RTSTRUCT,
    is_part10_dicom,
    scan_dicom_inventory,
)


def _minimal_part10(dataset_bytes: bytes) -> bytes:
    return b"\x00" * 128 + b"DICM" + dataset_bytes


def _write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def test_part10_marker_detection():
    assert is_part10_dicom(b"\x00" * 128 + b"DICM" + b"xxxx")
    assert not is_part10_dicom(b"\x00" * 100)
    assert not is_part10_dicom(b"NOTDICOM" * 20)


def test_rejects_unrelated_binary(tmp_path: Path):
    junk = tmp_path / "random.bin"
    junk.write_bytes(b"PNG\r\n" + b"\x00" * 200)
    result = scan_dicom_inventory([tmp_path], ["test_root"])
    assert result.n_files_examined == 1
    assert result.n_part10_dicom == 0
    public = result.to_public_dict()
    blob = json.dumps(public)
    assert str(tmp_path) not in blob
    assert junk.name not in blob


def test_missing_root_not_silently_ignored(tmp_path: Path):
    present = tmp_path / "present"
    present.mkdir()
    (present / "a.txt").write_text("x", encoding="utf-8")
    missing = tmp_path / "does_not_exist"
    result = scan_dicom_inventory(
        [present, missing],
        ["lab_present", "lab_missing"],
    )
    assert result.n_roots_requested == 2
    assert result.n_roots_missing == 1
    assert result.missing_root_labels == ["lab_missing"]
    assert result.scan_completed_successfully is False
    assert "one_or_more_scan_roots_missing" in (result.incomplete_reason or "")
    blob = json.dumps(result.to_public_dict())
    assert str(missing) not in blob
    assert "lab_missing" in blob


def test_extension_policy_counted_separately_not_as_not_dicom(tmp_path: Path):
    _write(tmp_path / "vol.mha", b"NOTDICOM" * 40)
    _write(tmp_path / "note.md", b"# hello\n")
    result = scan_dicom_inventory([tmp_path], ["lab"])
    # Without pydicom, .mha/.md are still extension-policy skipped when pydicom present;
    # when absent, non-part10 become not_dicom. Force pydicom path if available.
    pydicom = pytest.importorskip("pydicom")
    _ = pydicom
    result = scan_dicom_inventory([tmp_path], ["lab"])
    assert result.pydicom_available is True
    assert result.n_skipped_by_extension_policy >= 2
    assert result.n_unrecognized_or_not_dicom == 0
    assert result.force_read_attempted is False
    assert result.n_force_reads_attempted == 0


def test_successful_scan_requires_more_than_pydicom_import(tmp_path: Path):
    """pydicom alone must not mark success if a root is missing."""
    pytest.importorskip("pydicom")
    present = tmp_path / "ok"
    present.mkdir()
    result = scan_dicom_inventory(
        [present, tmp_path / "missing"],
        ["ok", "missing"],
    )
    assert result.pydicom_available is True
    assert result.scan_completed_successfully is False


def test_traversal_error_recorded_without_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    root = tmp_path / "root"
    root.mkdir()
    (root / "f.bin").write_bytes(b"x" * 10)

    real_walk = __import__("os").walk

    def boom(top, *args, **kwargs):
        onerror = kwargs.get("onerror")
        if onerror:
            onerror(PermissionError("denied"))
        # still yield nothing further
        return iter(())

    monkeypatch.setattr("audit_dicom_inventory.os.walk", boom)
    result = scan_dicom_inventory([root], ["lab"])
    assert result.n_traversal_errors >= 1
    assert "PermissionError" in result.traversal_error_kinds
    assert result.scan_completed_successfully is False
    blob = json.dumps(result.to_public_dict())
    assert "denied" not in blob  # message may vary; path must not appear
    assert str(root) not in blob


def test_part10_file_counted_without_requiring_pydicom(tmp_path: Path):
    part10 = tmp_path / "synth.part10"
    _write(part10, _minimal_part10(b"not-a-full-dataset"))
    result = scan_dicom_inventory([tmp_path], ["lab"])
    assert result.n_part10_dicom == 1
    public = result.to_public_dict()
    assert public["scan_root_labels"] == ["lab"]
    if not result.pydicom_available:
        assert result.scan_completed_successfully is False


@pytest.mark.skipif(
    __import__("importlib").util.find_spec("pydicom") is None,
    reason="pydicom not installed",
)
def test_pydicom_classifies_rt_objects(tmp_path: Path):
    import pydicom
    from pydicom.dataset import Dataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid

    def make(sop: str, modality: str, name: str) -> Path:
        file_meta = FileMetaDataset()
        file_meta.MediaStorageSOPClassUID = sop
        file_meta.MediaStorageSOPInstanceUID = generate_uid()
        file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
        file_meta.ImplementationClassUID = generate_uid()
        ds = Dataset()
        ds.file_meta = file_meta
        ds.is_little_endian = True
        ds.is_implicit_VR = False
        ds.SOPClassUID = sop
        ds.SOPInstanceUID = file_meta.MediaStorageSOPInstanceUID
        ds.Modality = modality
        ds.PatientName = "SHOULD_NOT_LEAK"
        ds.PatientID = "SHOULD_NOT_LEAK_ID"
        path = tmp_path / name
        pydicom.dcmwrite(str(path), ds, write_like_original=False)
        return path

    make(SOP_RTSTRUCT, "RTSTRUCT", "rtstruct.dcm")
    make(SOP_RTPLAN, "RTPLAN", "rtplan.dcm")
    make(SOP_RTDOSE, "RTDOSE", "rtdose.dcm")
    make(SOP_REG, "REG", "reg.dcm")

    result = scan_dicom_inventory([tmp_path], ["synth"])
    assert result.pydicom_available is True
    assert result.scan_completed_successfully is True
    assert result.force_read_attempted is True
    assert result.n_force_reads_attempted >= 4
    assert result.counts_by_class.get("RTSTRUCT", 0) >= 1
    assert result.counts_by_class.get("RTPLAN", 0) >= 1
    assert result.counts_by_class.get("RTDOSE", 0) >= 1
    assert result.counts_by_class.get("SpatialRegistration", 0) >= 1
    blob = json.dumps(result.to_public_dict())
    assert "SHOULD_NOT_LEAK" not in blob
    assert "PatientName" not in blob


@pytest.mark.skipif(
    __import__("importlib").util.find_spec("pydicom") is None,
    reason="pydicom not installed",
)
def test_non_part10_force_read(tmp_path: Path):
    import pydicom
    from pydicom.dataset import Dataset
    from pydicom.uid import generate_uid

    ds = Dataset()
    ds.is_little_endian = True
    ds.is_implicit_VR = True
    ds.SOPClassUID = SOP_RTSTRUCT
    ds.SOPInstanceUID = generate_uid()
    ds.Modality = "RTSTRUCT"
    ds.PatientName = "FORCE_READ_PHI"
    tmp = tmp_path / "_tmp.dcm"
    pydicom.dcmwrite(str(tmp), ds, write_like_original=False)
    data = tmp.read_bytes()
    if data[128:132] == b"DICM":
        data = data[132:]
    raw_path = tmp_path / "no_preamble.rawdicom"
    raw_path.write_bytes(data)
    assert not is_part10_dicom(raw_path.read_bytes()[:256])

    result = scan_dicom_inventory([tmp_path], ["force"])
    assert result.n_non_part10_valid_dataset >= 1
    assert result.force_read_attempted is True
    assert result.counts_by_class.get("RTSTRUCT", 0) >= 1
    assert "FORCE_READ_PHI" not in json.dumps(result.to_public_dict())


def test_public_output_has_no_path_or_filename_fields(tmp_path: Path):
    _write(tmp_path / "x.bin", b"hello world" * 20)
    result = scan_dicom_inventory([tmp_path], ["sanitised_label_only"])
    d = result.to_public_dict()
    forbidden = {"path", "filepath", "filename", "PatientName", "PatientID", "SOPInstanceUID"}
    assert forbidden.isdisjoint(d.keys())
    assert d["scan_root_labels"] == ["sanitised_label_only"]
