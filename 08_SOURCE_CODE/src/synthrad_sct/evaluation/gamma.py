"""Radiotherapy gamma-analysis extension point.

Image-domain CT similarity is NOT the same as dose-domain gamma analysis.
Do not report fabricated gamma pass rates.
"""

from __future__ import annotations

from typing import Any


class GammaAnalyzer:
    """Future interface for dose/image gamma (e.g. 3%/3 mm via PyMedPhys)."""

    def __init__(self, dose_percent: float = 3.0, distance_mm: float = 3.0):
        self.dose_percent = dose_percent
        self.distance_mm = distance_mm

    def evaluate(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        raise NotImplementedError(
            "Gamma analysis requires dose maps / a validated radiotherapy toolkit "
            f"(configured {self.dose_percent}% / {self.distance_mm} mm). "
            "Not implemented in the image-domain baseline."
        )
