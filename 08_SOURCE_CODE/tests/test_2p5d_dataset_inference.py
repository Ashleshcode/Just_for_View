"""Lightweight 2.5D dataset / inference / checkpoint tests (synthetic only)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from synthrad_sct.data.dataset import SliceDataset
from synthrad_sct.data.transforms import PairedAugmentor
from synthrad_sct.inference.slice_inference import predict_slice
from synthrad_sct.inference.volume_inference import (
    build_mri_network_input,
    predict_retained_slices_from_volume,
)
from synthrad_sct.models.registry import build_model
from synthrad_sct.training.checkpoint import (
    CheckpointChannelMismatchError,
    assert_checkpoint_input_channels_compatible,
    save_checkpoint,
)
from synthrad_sct.utils.storage_guard import PreflightResult, gated_launch


def _write_npz(path: Path, mr: np.ndarray, ct: np.ndarray, mask: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, mr=mr.astype(np.float32), ct=ct.astype(np.float32), mask=mask.astype(np.float32))


def _build_two_patient_index(tmp_path: Path) -> Path:
    """Two patients with overlapping z indices to catch cross-patient bugs."""
    records: list[dict[str, Any]] = []
    for pid, base in (("P_A", 0.0), ("P_B", 100.0)):
        for z in (0, 1, 2, 3):
            mr = np.full((8, 8), base + z, dtype=np.float32)
            ct = np.full((8, 8), base + 10 + z, dtype=np.float32)
            mask = np.ones((8, 8), dtype=np.float32)
            path = tmp_path / pid / f"slice_{z:04d}.npz"
            _write_npz(path, mr, ct, mask)
            records.append(
                {
                    "patient_id": pid,
                    "slice_index": z,
                    "path": path.as_posix(),
                }
            )
    index = tmp_path / "index.json"
    index.write_text(json.dumps(records), encoding="utf-8")
    return index


def test_dataset_shapes_radius0_and_radius1(tmp_path: Path):
    index = _build_two_patient_index(tmp_path)
    ds0 = SliceDataset(index, patient_ids=["P_A"], augmentation={"enabled": False}, mri_neighbour_radius=0)
    item0 = ds0[1]
    assert item0["mr"].shape == (1, 8, 8)
    assert item0["ct"].shape == (1, 8, 8)
    assert ds0.mri_input_channels == 1

    ds1 = SliceDataset(index, patient_ids=["P_A"], augmentation={"enabled": False}, mri_neighbour_radius=1)
    # Central z=1 → channels values 0,1,2
    item = None
    for i in range(len(ds1)):
        if ds1.records[i]["slice_index"] == 1:
            item = ds1[i]
            break
    assert item is not None
    assert item["mr"].shape == (3, 8, 8)
    assert item["ct"].shape == (1, 8, 8)
    assert torch.allclose(item["mr"][0], torch.full((8, 8), 0.0))
    assert torch.allclose(item["mr"][1], torch.full((8, 8), 1.0))
    assert torch.allclose(item["mr"][2], torch.full((8, 8), 2.0))
    assert torch.allclose(item["ct"][0], torch.full((8, 8), 11.0))
    assert ds1.mri_input_channels == 3


def test_dataset_no_cross_patient_and_edge_replicate(tmp_path: Path):
    index = _build_two_patient_index(tmp_path)
    ds = SliceDataset(index, patient_ids=["P_A"], augmentation={"enabled": False}, mri_neighbour_radius=1)
    # z=0 edge: channels should be [0,0,1] (replicate low edge), never P_B values (>=100)
    item = None
    for i in range(len(ds)):
        if ds.records[i]["slice_index"] == 0:
            item = ds[i]
            break
    assert item is not None
    assert float(item["mr"].max()) < 50.0
    assert torch.allclose(item["mr"][0], item["mr"][1])
    assert torch.allclose(item["mr"][1], torch.zeros(8, 8))
    assert torch.allclose(item["mr"][2], torch.ones(8, 8))


def test_dataset_missing_central_fails(tmp_path: Path):
    index = _build_two_patient_index(tmp_path)
    ds = SliceDataset(index, patient_ids=["P_A"], augmentation={"enabled": False}, mri_neighbour_radius=0)
    # Point first record at a missing path
    ds.records[0]["path"] = (tmp_path / "missing.npz").as_posix()
    ds._rec_by_pz[("P_A", int(ds.records[0]["slice_index"]))] = ds.records[0]
    with pytest.raises((FileNotFoundError, RuntimeError)):
        _ = ds[0]


def test_synced_augmentation_identical_geometry():
    h, w = 32, 32
    yy, xx = np.mgrid[0:h, 0:w]
    base = (xx + 10 * yy).astype(np.float32)
    planes = [base + 0.0, base + 100.0, base + 200.0]
    ct = base + 50.0
    mask = np.ones((h, w), dtype=np.float32)

    # Flip-only preserves constant inter-plane offsets everywhere (no border fill).
    aug_flip = PairedAugmentor(
        {
            "enabled": True,
            "horizontal_flip": True,
            "rotation_deg": 0,
            "translation_fraction": 0.0,
            "scale_min": 1.0,
            "scale_max": 1.0,
        },
        rng=np.random.default_rng(1),
    )
    out_planes, ct_out, mask_out = aug_flip.apply_synced(planes, ct, mask)
    assert np.allclose(out_planes[1] - out_planes[0], 100.0)
    assert np.allclose(out_planes[2] - out_planes[1], 100.0)
    assert ct_out.shape == mask_out.shape == (h, w)

    # Richer geometry: apply_synced must match one shared _sample_geom draw.
    cfg = {
        "enabled": True,
        "horizontal_flip": True,
        "rotation_deg": 12,
        "translation_fraction": 0.03,
        "scale_min": 0.95,
        "scale_max": 1.05,
    }
    aug_a = PairedAugmentor(cfg, rng=np.random.default_rng(7))
    aug_b = PairedAugmentor(cfg, rng=np.random.default_rng(7))
    geom = aug_a._sample_geom(h, w)
    manual = [aug_a._apply_geom_2d(p, ct, mask, geom)[0] for p in planes]
    synced, ct_s, mask_s = aug_b.apply_synced(planes, ct, mask)
    for a, b in zip(manual, synced, strict=True):
        assert np.allclose(a, b)
    ct_m, mask_m = aug_a._apply_geom_2d(planes[0], ct, mask, geom)[1:]
    assert np.allclose(ct_s, ct_m)
    assert np.allclose(mask_s, mask_m)


def test_generator_three_channel_to_one():
    m = build_model(
        {
            "name": "pix2pix",
            "base_channels": 8,
            "num_downs": 4,
            "input_channels": 3,
            "output_channels": 1,
            "adversarial_training": False,
        }
    )
    assert m.discriminator is None
    x = torch.randn(2, 3, 32, 32)
    y = m.generator(x)
    assert y.shape == (2, 1, 32, 32)
    assert torch.isfinite(y).all()
    summary = m.summary(image_size=32)
    assert summary["generator"]["example_input"] == [1, 3, 32, 32]


def test_predict_slice_2d_and_3d_and_reject():
    device = torch.device("cpu")
    g1 = build_model(
        {
            "name": "pix2pix",
            "base_channels": 8,
            "num_downs": 4,
            "input_channels": 1,
            "adversarial_training": False,
        }
    ).generator
    g3 = build_model(
        {
            "name": "pix2pix",
            "base_channels": 8,
            "num_downs": 4,
            "input_channels": 3,
            "adversarial_training": False,
        }
    ).generator

    y1 = predict_slice(g1, np.zeros((32, 32), dtype=np.float32), device)
    assert y1.shape == (32, 32)
    y3 = predict_slice(g3, np.zeros((3, 32, 32), dtype=np.float32), device)
    assert y3.shape == (32, 32)

    with pytest.raises(ValueError, match="channel"):
        predict_slice(g3, np.zeros((32, 32), dtype=np.float32), device)
    with pytest.raises(ValueError, match="channel"):
        predict_slice(g1, np.zeros((3, 32, 32), dtype=np.float32), device)
    with pytest.raises(ValueError, match="2D"):
        predict_slice(g1, np.zeros((1, 1, 8, 8), dtype=np.float32), device)


class _MockGen(torch.nn.Module):
    def __init__(self, in_channels: int):
        super().__init__()
        self.in_channels = in_channels

    def eval(self):
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Mean over channels → single output channel (deterministic mock).
        return x.mean(dim=1, keepdim=True)


def test_volume_stack_matches_neighbour_policy():
    # Synthetic volume: plane z has constant value z.
    mr = np.stack([np.full((16, 16), float(z), dtype=np.float32) for z in range(5)], axis=0)
    keep = [1, 2, 3]  # exclude 0 and 4 from retained set
    # Edge of retained: z=1 → neighbours resolve to 1,1,2 (replicate low)
    stack = build_mri_network_input(mr, 1, keep, in_channels=3, image_size=(8, 8))
    assert stack.shape == (3, 8, 8)
    assert np.allclose(stack[0], 1.0)
    assert np.allclose(stack[1], 1.0)
    assert np.allclose(stack[2], 2.0)

    device = torch.device("cpu")
    preds = predict_retained_slices_from_volume(
        _MockGen(3), mr, keep, device, image_size=(8, 8)
    )
    assert set(preds.keys()) == {1, 2, 3}
    # Mock mean of [1,1,2] → 4/3
    assert preds[1].shape == (16, 16)
    assert abs(float(preds[1].mean()) - (4.0 / 3.0)) < 0.05


def test_checkpoint_channel_mismatch_rejected(tmp_path: Path):
    m1 = build_model(
        {
            "name": "pix2pix",
            "base_channels": 8,
            "num_downs": 4,
            "input_channels": 1,
            "adversarial_training": False,
        }
    )
    m3 = build_model(
        {
            "name": "pix2pix",
            "base_channels": 8,
            "num_downs": 4,
            "input_channels": 3,
            "adversarial_training": False,
        }
    )
    ckpt = tmp_path / "one_ch.pt"
    optim = torch.optim.Adam(m1.generator.parameters(), lr=1e-3)
    save_checkpoint(
        ckpt,
        model=m1,
        optim_g=optim,
        optim_d=None,
        epoch=0,
        config={"model": {"input_channels": 1}},
    )
    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    with pytest.raises(CheckpointChannelMismatchError):
        assert_checkpoint_input_channels_compatible(m3, state)
    # Compatible path does not raise.
    assert_checkpoint_input_channels_compatible(m1, state)


def test_storage_preflight_blocks_expensive_call():
    called = MagicMock()
    pf = PreflightResult(ok=False, level="critical", reasons=["mock block"], details={})
    with pytest.raises(RuntimeError, match="storage preflight blocked"):
        gated_launch(pf, called)
    called.assert_not_called()

    pf_ok = PreflightResult(ok=True, level="ok", reasons=[], details={})
    gated_launch(pf_ok, called)
    called.assert_called_once()
