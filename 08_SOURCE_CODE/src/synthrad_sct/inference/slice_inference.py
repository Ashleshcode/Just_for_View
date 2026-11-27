"""Per-slice MRI → sCT inference."""

from __future__ import annotations

import numpy as np
import torch


@torch.no_grad()
def predict_slice(
    generator,
    mr_norm: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    """Predict normalized MRI → normalized sCT in [-1, 1].

    Accepts:
    - 2D ``[H, W]`` for single-channel (V1) generators
    - 3D ``[C, H, W]`` where ``C`` matches ``generator.in_channels``
    """
    generator.eval()
    arr = np.asarray(mr_norm, dtype=np.float32)
    expected_c = int(getattr(generator, "in_channels", 1))

    if arr.ndim == 2:
        if expected_c != 1:
            raise ValueError(
                f"2D MRI input has implicit 1 channel but generator.in_channels={expected_c}; "
                "pass a [C, H, W] stack for multi-channel generators"
            )
        x = torch.from_numpy(arr)[None, None].to(device)
    elif arr.ndim == 3:
        c, _h, _w = arr.shape
        if c != expected_c:
            raise ValueError(
                f"MRI channel count {c} does not match generator.in_channels={expected_c} "
                f"(array shape {tuple(arr.shape)})"
            )
        x = torch.from_numpy(arr)[None].to(device)
    else:
        raise ValueError(
            f"mr_norm must be 2D [H, W] or 3D [C, H, W], got shape {tuple(arr.shape)}"
        )

    y = generator(x)
    if y.ndim != 4 or y.shape[0] != 1 or y.shape[1] != 1:
        raise RuntimeError(
            f"generator output expected shape [1, 1, H, W], got {tuple(y.shape)}"
        )
    return y.cpu().numpy()[0, 0].astype(np.float32)
