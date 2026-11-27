"""Fast validation intentionally omits SSIM; logs must not imply a failed compute."""

from __future__ import annotations

from synthrad_sct.training.validation import validate_slices_fast


def test_validate_slices_fast_has_no_ssim_keys():
    import torch
    from torch.utils.data import DataLoader, Dataset

    class _DS(Dataset):
        def __len__(self) -> int:
            return 2

        def __getitem__(self, i: int):
            return {
                "mr": torch.zeros(1, 32, 32),
                "ct": torch.zeros(1, 32, 32),
                "mask": torch.ones(1, 32, 32),
            }

    class _G(torch.nn.Module):
        def forward(self, x):
            return x

    out = validate_slices_fast(_G(), DataLoader(_DS(), batch_size=2), torch.device("cpu"))
    assert "mae_hu" in out and "rmse_hu" in out and "psnr" in out
    assert "ssim" not in out
    assert "ms_ssim" not in out
