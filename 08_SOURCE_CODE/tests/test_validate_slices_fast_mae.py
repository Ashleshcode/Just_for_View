"""Fast vs full validation: slice-equal MAE aggregation agreement."""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from synthrad_sct.data.normalization import normalize_ct
from synthrad_sct.training.validation import validate_slices, validate_slices_fast


class _TinyValDS(Dataset):
    def __init__(self, n: int = 6, h: int = 32, w: int = 32, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.items = []
        self.pred_hu = []
        for i in range(n):
            gt_hu = rng.uniform(-800, 800, size=(1, h, w)).astype(np.float32)
            pred_hu = gt_hu + rng.normal(0, 40, size=gt_hu.shape).astype(np.float32)
            mask = np.ones((1, h, w), dtype=np.float32)
            if i == 0:
                mask[:, :4, :] = 0.0  # partial empty border
            self.items.append(
                {
                    "mr": torch.from_numpy(rng.normal(0, 1, size=(1, h, w)).astype(np.float32)),
                    "ct": torch.from_numpy(normalize_ct(gt_hu)),
                    "mask": torch.from_numpy(mask),
                }
            )
            self.pred_hu.append(pred_hu)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        return self.items[idx]


class _StubG(torch.nn.Module):
    """Returns precomputed normalized predictions matching batch order."""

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


def test_fast_and_full_mae_slice_equal_agree_within_0_1_hu():
    ds = _TinyValDS()
    ct_min, ct_max = -1024.0, 3071.0
    preds_norm = [
        torch.from_numpy(normalize_ct(p, ct_min, ct_max)) for p in ds.pred_hu
    ]
    loader = DataLoader(ds, batch_size=2, shuffle=False)
    device = torch.device("cpu")

    g_fast = _StubG(preds_norm)
    fast = validate_slices_fast(g_fast, loader, device, ct_min_hu=ct_min, ct_max_hu=ct_max)

    g_full = _StubG(preds_norm)
    full = validate_slices(
        g_full,
        loader,
        device,
        ct_min_hu=ct_min,
        ct_max_hu=ct_max,
        metrics=["mae_hu", "rmse_hu", "psnr"],
        skip_ms_ssim=True,
    )

    assert "mae_hu" in fast and "mae_hu" in full
    assert abs(fast["mae_hu"] - full["mae_hu"]) <= 0.1
    assert fast["n_slices_scored"] == float(len(ds))
