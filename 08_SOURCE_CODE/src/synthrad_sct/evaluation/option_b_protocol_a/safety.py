"""Fail-closed gates for Option B Protocol A validation evaluation.

All checks here must run before dataset / checkpoint / model / CUDA factories.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Mapping

from synthrad_sct.evaluation.option_b_protocol_a.constants import (
    ALLOWED_ARMS,
    ALLOWED_CENTERS,
    ALLOWED_CHECKPOINT_EPOCHS,
    ALLOWED_RUN_IDENTITIES,
    EVAL_AUTH_ENV,
    EXCLUDED_CENTERS,
    EXPECTED_CENTER_COUNTS,
    EXPECTED_N_VAL,
    PRIMARY_CHECKPOINT_SUFFIX,
    PRIMARY_EPOCH,
    SEALED_TEST_CENTER_COUNTS,
    SEALED_TEST_N,
)


class ProtocolAEvalSafetyError(RuntimeError):
    """Raised when Protocol A validation evaluation is refused fail-closed."""


FORBIDDEN_SPLIT_NAMES = frozenset(
    {
        "test",
        "testing",
        "holdout",
        "heldout",
        "internal_test",
        "sealed_test",
        "unknown",
    }
)
ALLOWED_SPLIT_NAMES = frozenset({"val", "validation"})


def assert_eval_authorised(env: Mapping[str, str] | None = None) -> None:
    env = env if env is not None else os.environ
    if str(env.get(EVAL_AUTH_ENV, "")).strip() != "1":
        raise ProtocolAEvalSafetyError(
            f"refusing Protocol A validation evaluation: set {EVAL_AUTH_ENV}=1 "
            "(separate explicit authorisation; not granted by coding tasks)"
        )


def assert_validation_split_only(split: str) -> None:
    s = str(split).strip().lower()
    if s in FORBIDDEN_SPLIT_NAMES or "test" in s:
        raise ProtocolAEvalSafetyError(
            f"split {split!r} rejected: this entrypoint permanently refuses the "
            "sealed test split (already consumed for internal test Protocol A "
            "2026-11-24) and any non-validation split"
        )
    if s not in ALLOWED_SPLIT_NAMES:
        raise ProtocolAEvalSafetyError(f"unknown/unsupported split {split!r}; only val/validation")


def assert_task_and_centers(
    *,
    task: str = "head_neck",
    centers: Mapping[str, int] | None = None,
    n_patients: int | None = None,
) -> None:
    t = str(task).strip().lower().replace("-", "_").replace(" ", "_")
    if t not in {"head_neck", "hn", "head&neck", "head_and_neck"}:
        raise ProtocolAEvalSafetyError(f"task {task!r} rejected (Head & Neck only)")
    if centers is not None:
        keys = {str(k).upper() for k in centers}
        if keys & EXCLUDED_CENTERS or "D" in keys:
            raise ProtocolAEvalSafetyError("Centre D is excluded from Protocol A validation")
        if not keys <= ALLOWED_CENTERS:
            raise ProtocolAEvalSafetyError(f"centers {sorted(keys)} not subset of A/C")
        counts = {str(k).upper(): int(v) for k, v in centers.items()}
        if counts != dict(EXPECTED_CENTER_COUNTS):
            # also reject sealed-test composition
            if counts == dict(SEALED_TEST_CENTER_COUNTS) or int(sum(counts.values())) == SEALED_TEST_N:
                raise ProtocolAEvalSafetyError(
                    "cohort composition matches sealed test (13A+9C / n=22); rejected"
                )
            raise ProtocolAEvalSafetyError(
                f"center composition {counts} != frozen validation {EXPECTED_CENTER_COUNTS}"
            )
    if n_patients is not None and int(n_patients) != EXPECTED_N_VAL:
        if int(n_patients) == SEALED_TEST_N:
            raise ProtocolAEvalSafetyError("n=22 matches sealed test cohort; rejected")
        raise ProtocolAEvalSafetyError(
            f"n_patients={n_patients} != frozen validation n={EXPECTED_N_VAL}"
        )


def assert_run_identity(arm: str, seed: int, run_identity: str | None = None) -> str:
    arm_u = str(arm).upper()
    if arm_u not in ALLOWED_ARMS:
        raise ProtocolAEvalSafetyError(f"arm {arm!r} not allowed")
    seed_i = int(seed)
    rid = run_identity or f"{arm_u}_{seed_i}"
    if rid not in ALLOWED_RUN_IDENTITIES:
        raise ProtocolAEvalSafetyError(f"run_identity {rid!r} not in Option B allowlist")
    if rid != f"{arm_u}_{seed_i}":
        raise ProtocolAEvalSafetyError(
            f"run_identity {rid!r} mismatches arm/seed {arm_u}/{seed_i}"
        )
    return rid


def assert_primary_epoch_checkpoint(
    *,
    epoch: int,
    checkpoint_name: str | None = None,
    allow_best: bool = False,
) -> None:
    if allow_best:
        raise ProtocolAEvalSafetyError("best-epoch selection is forbidden for primary Protocol A")
    if int(epoch) != PRIMARY_EPOCH:
        raise ProtocolAEvalSafetyError(
            f"primary Protocol A requires epoch {PRIMARY_EPOCH}; got {epoch} "
            f"(epochs {ALLOWED_CHECKPOINT_EPOCHS} exist but only 12 is primary)"
        )
    if checkpoint_name is not None:
        name = Path(str(checkpoint_name)).name.lower()
        if "best" in name:
            raise ProtocolAEvalSafetyError(
                f"checkpoint name {checkpoint_name!r} implies best-monitor selection; refused"
            )
        if int(epoch) in (4, 8) or "epoch_04" in name or "epoch_08" in name:
            raise ProtocolAEvalSafetyError(
                f"intermediate checkpoint {checkpoint_name!r} refused for primary evaluation"
            )
        if PRIMARY_CHECKPOINT_SUFFIX.lower() not in name and "epoch_12" not in name:
            raise ProtocolAEvalSafetyError(
                f"checkpoint {checkpoint_name!r} is not the epoch-12 primary artefact"
            )


def assert_unique_output_dir(path: Path) -> Path:
    path = Path(path)
    if path.exists():
        raise ProtocolAEvalSafetyError(
            f"output directory already exists (refuse overwrite): {path}"
        )
    return path


def preflight_refuse_before_factories(
    *,
    split: str,
    arm: str,
    seed: int,
    epoch: int = PRIMARY_EPOCH,
    checkpoint_name: str | None = None,
    task: str = "head_neck",
    centers: Mapping[str, int] | None = None,
    n_patients: int | None = None,
    output_dir: Path | None = None,
    env: Mapping[str, str] | None = None,
    run_identity: str | None = None,
) -> dict[str, Any]:
    """Full pre-factory gate. Returns validated identity dict on success."""
    assert_eval_authorised(env)
    assert_validation_split_only(split)
    assert_task_and_centers(task=task, centers=centers, n_patients=n_patients)
    rid = assert_run_identity(arm, seed, run_identity)
    assert_primary_epoch_checkpoint(epoch=epoch, checkpoint_name=checkpoint_name)
    if output_dir is not None:
        assert_unique_output_dir(Path(output_dir))
    return {
        "split": "validation" if str(split).lower() in {"val", "validation"} else str(split),
        "arm": str(arm).upper(),
        "seed": int(seed),
        "run_identity": rid,
        "epoch": PRIMARY_EPOCH,
        "task": "head_neck",
        "expected_n": EXPECTED_N_VAL,
        "expected_centers": dict(EXPECTED_CENTER_COUNTS),
        "auth_env": EVAL_AUTH_ENV,
    }
