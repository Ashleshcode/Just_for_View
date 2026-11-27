from synthrad_sct.data.manifest import build_manifest
from synthrad_sct.data.splitting import assert_no_overlap, make_patient_split


def test_no_overlap_and_deterministic(synthetic_hn_root):
    frame = build_manifest(
        synthetic_hn_root,
        {"mr": "mr.mha", "ct": "ct.mha", "mask": "mask.mha"},
        allowed_centers=["A", "C"],
    )
    a = make_patient_split(frame, seed=42, ratios=(0.5, 0.25, 0.25))
    b = make_patient_split(frame, seed=42, ratios=(0.5, 0.25, 0.25))
    assert a["train"] == b["train"]
    assert a["val"] == b["val"]
    assert a["test"] == b["test"]
    assert_no_overlap(a)
    all_ids = set(a["train"]) | set(a["val"]) | set(a["test"])
    assert all_ids == set(frame.patient_id)
