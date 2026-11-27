from torch.utils.data import DataLoader

from synthrad_sct.data.dataset import SliceDataset
from synthrad_sct.data.manifest import build_manifest
from synthrad_sct.data.preprocessing import preprocess_case, write_index


def test_paired_shapes(synthetic_hn_root, tmp_path):
    frame = build_manifest(
        synthetic_hn_root,
        {"mr": "mr.mha", "ct": "ct.mha", "mask": "mask.mha"},
        allowed_centers=["A", "C"],
    )
    case = frame.iloc[0].to_dict()
    records = preprocess_case(
        case,
        tmp_path / "proc",
        {
            "ct_min_hu": -1024,
            "ct_max_hu": 3071,
            "min_mask_fraction": 0.01,
            "image_size": [32, 32],
            "mri_normalization": "robust_percentile",
        },
    )
    index = tmp_path / "index.json"
    write_index(records, index)
    ds = SliceDataset(index, augmentation={"enabled": False})
    item = ds[0]
    assert item["mr"].shape == item["ct"].shape == item["mask"].shape
    assert item["mr"].ndim == 3
    loader = DataLoader(ds, batch_size=2)
    batch = next(iter(loader))
    assert batch["mr"].shape[0] <= 2
