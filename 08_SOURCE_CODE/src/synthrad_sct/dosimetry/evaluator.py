"""Dose evaluation interface for future radiotherapy validation."""

from __future__ import annotations

from typing import Any

import numpy as np


class DoseEvaluator:
    """Accepts GT CT, sCT, and treatment-plan / dose information.

    Planned metrics (future): dose MAE, gamma pass rate, DVH-related measures.
    Do not fabricate dose results.
    """

    def evaluate(
        self,
        gt_ct: np.ndarray,
        sct: np.ndarray,
        dose_or_plan: Any = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        raise NotImplementedError(
            "Dosimetric validation requires a validated radiotherapy integration "
            "and is not part of the image-domain Pix2Pix baseline."
        )
