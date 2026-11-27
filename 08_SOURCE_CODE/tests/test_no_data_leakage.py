from synthrad_sct.data.manifest import build_manifest
from synthrad_sct.data.splitting import assert_no_overlap, make_patient_split


def test_no_data_leakage(synthetic_hn_root):
    frame = build_manifest(
        synthetic_hn_root,
        {"mr": "mr.mha", "ct": "ct.mha", "mask": "mask.mha"},
        allowed_centers=["A", "C"],
    )
    split = make_patient_split(frame, seed=42, ratios=(0.5, 0.25, 0.25))
    assert_no_overlap(split)
    # Slice identity is patient_id + slice_index; patient disjoint ⇒ slice disjoint.
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        assert not (set(split[a]) & set(split[b]))
