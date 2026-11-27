"""Frozen Protocol A validation cohort / artefact constants (Option B)."""

from __future__ import annotations

EVAL_AUTH_ENV: str = "OPTION_B_VALIDATION_EVAL_AUTHORISED"
METRIC_PROTOCOL_VERSION: str = "option_b_protocol_a_validation_v1"
ARTEFACT_SCHEMA_VERSION: str = "option_b_protocol_a_artefacts_v1"

# Frozen exploratory validation cohort (seed-42 Head & Neck A/C).
EXPECTED_N_VAL: int = 24
EXPECTED_CENTER_COUNTS: dict[str, int] = {"A": 14, "C": 10}
ALLOWED_CENTERS: frozenset[str] = frozenset({"A", "C"})
EXCLUDED_CENTERS: frozenset[str] = frozenset({"D"})

# Sealed test cohort sizes (must never be accepted by this entrypoint).
SEALED_TEST_N: int = 22
SEALED_TEST_CENTER_COUNTS: dict[str, int] = {"A": 13, "C": 9}

PRIMARY_EPOCH: int = 12
ALLOWED_CHECKPOINT_EPOCHS: tuple[int, ...] = (4, 8, 12)
PRIMARY_CHECKPOINT_SUFFIX: str = "epoch_12_primary.pt"

ALLOWED_ARMS: frozenset[str] = frozenset({"M0", "A", "B", "C"})
ALLOWED_RUN_IDENTITIES: frozenset[str] = frozenset(
    {"M0_101", "M0_202", "A_101", "B_101", "C_101"}
)

# Historical paired bootstrap convention.
BOOTSTRAP_N: int = 10_000
BOOTSTRAP_SEED: int = 42

# Tissue / occupancy (canonical).
DENSE_BONE_HU_MIN: float = 500.0
BONE_OCC_THR_HU: float = 200.0

SPACING_ATOL_MM: float = 1e-4
INPLANE_SPACING_MM: float = 1.0

# High-HU bias bins. ``bias_500_1000`` stays available for descriptive reporting
# only; the G5 signal-B support gate and bias triggers use ONLY HIGH_HU_G5_BINS.
G5_BIAS_BIN_KEYS: tuple[str, ...] = (
    "bias_500_1000",
    "bias_1000_1500",
    "bias_1500_3071",
)
DESCRIPTIVE_ONLY_BIAS_KEYS: tuple[str, ...] = ("bias_500_1000",)

# --- Frozen high-HU patient-support rule (Decision 1; prespecified, not tuned) ---
# Primary G5 signal-B bins (reference-CT HU, half-open except the clip-edge top bin).
HIGH_HU_G5_BINS: tuple[tuple[int, int], ...] = ((1000, 1500), (1500, 3071))
HIGH_HU_G5_BIN_KEYS: tuple[str, ...] = ("bias_1000_1500", "bias_1500_3071")
PRIMARY_VOXEL_MIN: int = 500
SENSITIVITY_VOXEL_MINS: tuple[int, ...] = (250, 1000)
MIN_SUPPORT_PATIENTS: int = 8
MIN_SUPPORT_PER_CENTER: int = 3
NOT_EVALUABLE_HIGH_HU_REASON: str = "NOT_EVALUABLE_INSUFFICIENT_HIGH_HU_PATIENT_SUPPORT"

HIGH_HU_SUPPORT_RULE_STATUS: str = (
    "FROZEN — G5 signal B high-HU bins [1000,1500) and [1500,3071] only. A patient "
    f"supports a bin with >={PRIMARY_VOXEL_MIN} reference-CT voxels in that bin inside the "
    "Protocol A outline mask. A bin is cohort-supported when >=8 of 24 validation "
    "patients support it AND >=3 Centre A AND >=3 Centre C. Support uses reference CT + "
    "fixed outline only (arm-independent). Sensitivity (descriptive): 250 and 1000 "
    "voxels/patient with the same 8/3/3 cohort rule. If neither primary bin is "
    f"cohort-supported: {NOT_EVALUABLE_HIGH_HU_REASON} (signal B fails closed). "
    "Prespecified operational minimum for this internal pilot; not a universal "
    "medical or statistical standard."
)
