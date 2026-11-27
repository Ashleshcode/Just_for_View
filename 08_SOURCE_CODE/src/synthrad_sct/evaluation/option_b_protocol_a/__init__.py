"""Option B validation-only Protocol A evaluation pipeline (implementation only).

Real-data evaluation requires separate explicit authorisation via
``OPTION_B_VALIDATION_EVAL_AUTHORISED=1``. This package does not grant it.
"""

from __future__ import annotations

from synthrad_sct.evaluation.option_b_protocol_a.constants import (
    ARTEFACT_SCHEMA_VERSION,
    EVAL_AUTH_ENV,
    EXPECTED_CENTER_COUNTS,
    EXPECTED_N_VAL,
    METRIC_PROTOCOL_VERSION,
    PRIMARY_EPOCH,
)

__all__ = [
    "ARTEFACT_SCHEMA_VERSION",
    "EVAL_AUTH_ENV",
    "EXPECTED_CENTER_COUNTS",
    "EXPECTED_N_VAL",
    "METRIC_PROTOCOL_VERSION",
    "PRIMARY_EPOCH",
]
