"""Dosimetric validation extension point (not implemented in the image baseline)."""

from .evaluator import DoseEvaluator

__all__ = ["DoseEvaluator"]
