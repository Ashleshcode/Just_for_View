"""Validate Option B run metadata / epoch-12 checkpoint selection (path strings only)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

from synthrad_sct.evaluation.option_b_protocol_a.constants import (
    PRIMARY_CHECKPOINT_SUFFIX,
    PRIMARY_EPOCH,
)
from synthrad_sct.evaluation.option_b_protocol_a.safety import (
    ProtocolAEvalSafetyError,
    assert_primary_epoch_checkpoint,
    assert_run_identity,
)


def load_run_manifest_json(path: Path) -> dict[str, Any]:
    """Load run_manifest.json text. Does not open checkpoints or patient data."""
    path = Path(path)
    if not path.is_file():
        raise ProtocolAEvalSafetyError(f"run_manifest missing: {path}")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ProtocolAEvalSafetyError(f"run_manifest malformed JSON: {exc}") from exc
    if not isinstance(raw, dict):
        raise ProtocolAEvalSafetyError("run_manifest root must be an object")
    return raw


def resolve_epoch12_checkpoint_path(run_dir: Path, manifest: Mapping[str, Any] | None = None) -> Path:
    """Insist on epoch-12 primary; never select best or intermediate epochs."""
    run_dir = Path(run_dir)
    # Prefer explicit naming convention from training loop
    candidate = run_dir / "checkpoints" / PRIMARY_CHECKPOINT_SUFFIX
    name = candidate.name
    assert_primary_epoch_checkpoint(epoch=PRIMARY_EPOCH, checkpoint_name=name)
    if manifest is not None:
        arm = str(manifest.get("arm", "")).upper()
        seed = int(manifest.get("seed", -1))
        assert_run_identity(arm, seed, manifest.get("run_identity"))
        if int(manifest.get("primary_epoch", PRIMARY_EPOCH)) != PRIMARY_EPOCH:
            raise ProtocolAEvalSafetyError("manifest primary_epoch must be 12")
    # Existence check is allowed as a filesystem metadata check on the run tree
    # only after auth in the authorised path; here we return the expected path.
    return candidate


def validate_manifest_for_eval(manifest: Mapping[str, Any]) -> dict[str, Any]:
    arm = str(manifest.get("arm", "")).upper()
    seed = int(manifest.get("seed", -1))
    rid = assert_run_identity(arm, seed, manifest.get("run_identity"))
    assert_primary_epoch_checkpoint(
        epoch=int(manifest.get("primary_epoch", PRIMARY_EPOCH)),
        checkpoint_name=manifest.get("primary_checkpoint", PRIMARY_CHECKPOINT_SUFFIX),
    )
    return {
        "arm": arm,
        "seed": seed,
        "run_identity": rid,
        "epoch": PRIMARY_EPOCH,
        "config_sha256": manifest.get("config_sha256"),
        "source_revision": manifest.get("source_revision"),
        "expected_init_sha256": manifest.get("expected_init_sha256"),
    }
