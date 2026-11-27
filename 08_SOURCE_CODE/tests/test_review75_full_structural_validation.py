"""Future review75 config uses full validation with real SSIM/MS-SSIM."""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from synthrad_sct.config import load_config
from synthrad_sct.data.normalization import normalize_ct
from synthrad_sct.training.validation import validate_slices, validate_slices_fast


def test_review75_resolved_validation_is_full_with_ms_ssim():
    cfg = load_config("configs/pix2pix_256_hn_adaptive_tissue_review75.yaml")
    assert cfg["validation"]["mode"] == "full"
    assert cfg["validation"]["skip_ms_ssim"] is False


def test_fast_config_still_available_separately():
    cfg = load_config("configs/pix2pix_256_hn_adaptive_tissue_fast.yaml")
    assert cfg["validation"]["mode"] == "fast"
    assert cfg["validation"]["skip_ms_ssim"] is True


class _TinyDS(Dataset):
    def __init__(self, n: int = 4, h: int = 64, w: int = 64, seed: int = 1):
        rng = np.random.default_rng(seed)
        self.items = []
        self.pred_hu = []
        for _ in range(n):
            gt = rng.uniform(-600, 600, size=(1, h, w)).astype(np.float32)
            pred = gt + rng.normal(0, 25, size=gt.shape).astype(np.float32)
            self.items.append(
                {
                    "mr": torch.from_numpy(rng.normal(0, 1, size=(1, h, w)).astype(np.float32)),
                    "ct": torch.from_numpy(normalize_ct(gt)),
                    "mask": torch.ones(1, h, w),
                }
            )
            self.pred_hu.append(pred)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        return self.items[idx]


class _StubG(torch.nn.Module):
    def __init__(self, preds_norm: list[torch.Tensor]):
        super().__init__()
        self._preds = preds_norm
        self._i = 0

    def forward(self, mr: torch.Tensor) -> torch.Tensor:
        out = []
        for _ in range(mr.shape[0]):
            out.append(self._preds[self._i])
            self._i += 1
        return torch.stack(out, dim=0)


def test_full_validation_returns_finite_ssim_and_ms_ssim():
    ds = _TinyDS()
    ct_min, ct_max = -1024.0, 3071.0
    preds = [torch.from_numpy(normalize_ct(p, ct_min, ct_max)) for p in ds.pred_hu]
    loader = DataLoader(ds, batch_size=2, shuffle=False)
    out = validate_slices(
        _StubG(preds),
        loader,
        torch.device("cpu"),
        ct_min_hu=ct_min,
        ct_max_hu=ct_max,
        skip_ms_ssim=False,
    )
    assert "ssim" in out and "ms_ssim" in out
    assert np.isfinite(out["ssim"]) and np.isfinite(out["ms_ssim"])
    assert 0.0 <= out["ssim"] <= 1.0
    assert 0.0 <= out["ms_ssim"] <= 1.0


def test_skip_ms_ssim_omits_key_not_nan():
    ds = _TinyDS(n=2)
    ct_min, ct_max = -1024.0, 3071.0
    preds = [torch.from_numpy(normalize_ct(p, ct_min, ct_max)) for p in ds.pred_hu]
    loader = DataLoader(ds, batch_size=2, shuffle=False)
    out = validate_slices(
        _StubG(preds),
        loader,
        torch.device("cpu"),
        ct_min_hu=ct_min,
        ct_max_hu=ct_max,
        skip_ms_ssim=True,
    )
    assert "ssim" in out and np.isfinite(out["ssim"])
    assert "ms_ssim" not in out


def test_fast_still_omits_structural_keys_and_mae_matches_full():
    ds = _TinyDS()
    ct_min, ct_max = -1024.0, 3071.0
    preds = [torch.from_numpy(normalize_ct(p, ct_min, ct_max)) for p in ds.pred_hu]
    loader = DataLoader(ds, batch_size=2, shuffle=False)
    fast = validate_slices_fast(
        _StubG(preds), loader, torch.device("cpu"), ct_min_hu=ct_min, ct_max_hu=ct_max
    )
    full = validate_slices(
        _StubG(preds),
        loader,
        torch.device("cpu"),
        ct_min_hu=ct_min,
        ct_max_hu=ct_max,
        skip_ms_ssim=False,
    )
    assert "ssim" not in fast and "ms_ssim" not in fast
    assert abs(fast["mae_hu"] - full["mae_hu"]) <= 0.1
