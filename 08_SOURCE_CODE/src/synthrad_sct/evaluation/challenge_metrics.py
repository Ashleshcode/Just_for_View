"""Reserved module for SynthRAD2025 official-evaluator alignment.

Do NOT claim internal metrics are identical to the challenge evaluator until
verified against the official repository version/commit and license terms.
"""

from __future__ import annotations

from typing import Any

OFFICIAL_REFERENCE = {
    "challenge": "SynthRAD2025",
    "task": "Task1 MRI-to-CT",
    "status": "not_yet_mirrored",
    "note": (
        "Use this module to wrap or re-implement official metric conventions "
        "once the evaluator source and license are confirmed. Internal "
        "MAE/PSNR/SSIM/MS-SSIM in image_metrics.py remain the project default."
    ),
}


def challenge_aligned_metrics(*args: Any, **kwargs: Any) -> dict[str, Any]:
    raise NotImplementedError(
        "Official SynthRAD2025 challenge-aligned metrics are not yet wired. "
        f"See OFFICIAL_REFERENCE: {OFFICIAL_REFERENCE}"
    )
