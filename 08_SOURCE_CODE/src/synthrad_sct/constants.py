"""Project-wide scientific constants.

Axis convention
---------------
SimpleITK ``GetArrayFromImage`` returns NumPy arrays ordered as ``[z, y, x]``.
All volumetric arrays in this package follow that convention unless a function
docstring explicitly states otherwise. Axial slices are indexed along ``z``.
"""

from __future__ import annotations

CT_MIN_HU: float = -1024.0
CT_MAX_HU: float = 3071.0
CT_HU_RANGE: float = CT_MAX_HU - CT_MIN_HU  # 4095

AXIS_CONVENTION: str = "[z, y, x] after SimpleITK GetArrayFromImage"

# SynthRAD2025 Task-1 HN patient IDs look like ``REDACTED_CASE_ID`` (task + anatomy + center + index).
PATIENT_ID_CENTER_INDEX: int = 3

DEFAULT_ALLOWED_CENTERS: tuple[str, ...] = ("A", "C")
CENTER_D_RESTRICTED_NOTE: str = (
    "Center D has restricted challenge-only usage under SynthRAD2025 rules. "
    "It is excluded by default and must be explicitly enabled in configuration "
    "only when licensing permits."
)

# Display windows for visualization only (not used for HU metrics).
# Soft tissue: W/L 400/40 → display interval [-160, 240] HU.
DEFAULT_CT_WINDOW_LEVEL: float = 40.0
DEFAULT_CT_WINDOW_WIDTH: float = 400.0
# Bone: W/L 1500/300 → display interval [-450, 1050] HU.
BONE_CT_WINDOW_LEVEL: float = 300.0
BONE_CT_WINDOW_WIDTH: float = 1500.0
