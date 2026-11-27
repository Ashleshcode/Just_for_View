"""Shared paths and freeze-record helpers for the bcr_* scripts (no heavy imports)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from synthrad_sct.bone_core_refinement import constants as K
from synthrad_sct.bone_core_refinement.safety import BoneCoreSafetyError, sha256_file

CORE_DIR = K.RUN_ROOT / "core_targets"
CALIB_DIR = K.RUN_ROOT / "calibration"
OOF_CALIB_DIR = K.RUN_ROOT / "oof_calibration"
MASK_AUDIT_DIR = K.REPORT_ROOT / "mask_audit"
EVAL_DIR = K.REPORT_ROOT / "validation_eval"
PRED_DIR = K.RUN_ROOT / "validation_predictions"


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def verify_calibration_freeze() -> tuple[dict[str, Any], dict[str, Any]]:
    """Return ``(frozen_config, freeze_record)`` after verifying every frozen artefact hash."""
    freeze = load_json(CALIB_DIR / "freeze_record.json")
    for key, fname in (
        ("frozen_config_sha256", "frozen_config.json"),
        ("delta_cap_sha256", "delta_cap.json"),
        ("coefficients_sha256", "coefficients.json"),
        ("oof_folds_sha256", "oof_folds.json"),
        ("core_manifest_sha256", "core_manifest.json"),
    ):
        if sha256_file(CALIB_DIR / fname) != freeze[key]:
            raise BoneCoreSafetyError(f"calibration artefact hash mismatch: {fname}")
    frozen = load_json(CALIB_DIR / "frozen_config.json")
    return frozen, freeze


def verify_threshold_freeze() -> dict[str, Any]:
    """Return the frozen threshold record after verifying its hash (written by bcr_oof_calibrate_threshold)."""
    rec = load_json(OOF_CALIB_DIR / "threshold_freeze_record.json")
    for key, fname in (
        ("frozen_threshold_sha256", "frozen_threshold.json"),
        ("oof_sweep_table_sha256", "oof_threshold_sweep_aggregate.csv"),
    ):
        if sha256_file(OOF_CALIB_DIR / fname) != rec[key]:
            raise BoneCoreSafetyError(f"threshold artefact hash mismatch: {fname}")
    return load_json(OOF_CALIB_DIR / "frozen_threshold.json")


def verify_core_dir(manifest: dict[str, Any]) -> None:
    """Every patient core file must exist with the audited hash (cheap size/hash check)."""
    for pid, info in manifest["patients"].items():
        f = CORE_DIR / f"{pid}.npy"
        if not f.is_file() or sha256_file(f) != info["sha256"]:
            raise BoneCoreSafetyError(f"core target file missing or modified: {pid}")


def verify_completed_run(run_id: str, *, frozen_config_sha256: str) -> dict[str, Any]:
    rd = K.RUN_ROOT / run_id
    man = load_json(rd / "run_manifest.json")
    if man.get("status") != "COMPLETED" or not (rd / "COMPLETED.json").is_file():
        raise BoneCoreSafetyError(f"{run_id} not COMPLETED")
    if man["frozen_config_sha256"] != frozen_config_sha256 or man["v1_checkpoint_sha256"] != K.V1_SHA256:
        raise BoneCoreSafetyError(f"{run_id} manifest config/V1 hash mismatch")
    if not man.get("v1_unchanged"):
        raise BoneCoreSafetyError(f"{run_id} reports V1 change")
    ck = man["checkpoints"]
    if sorted(int(e) for e in ck) != list(K.SAVE_EPOCHS):
        raise BoneCoreSafetyError(f"{run_id} checkpoint epochs {sorted(ck)}")
    for e, info in ck.items():
        if sha256_file(rd / "checkpoints" / info["file"]) != info["file_sha256"]:
            raise BoneCoreSafetyError(f"{run_id} epoch {e} checkpoint file hash mismatch")
    return man


def load_primary_heads(run_id: str, seed: int, man: dict[str, Any], feature_channels: int, in_channels: int):
    """Load epoch-12 primary heads with identity + hash verification (CPU)."""
    import torch

    from synthrad_sct.bone_core_refinement.model import RefinementHeads, heads_payload_sha

    prim = man["checkpoints"][str(K.PRIMARY_EPOCH)]
    p = K.RUN_ROOT / run_id / "checkpoints" / prim["file"]
    if p.name != "epoch_12_primary.pt":
        raise BoneCoreSafetyError(f"{run_id} primary file {p.name}")
    payload = torch.load(p, map_location="cpu", weights_only=False)
    if (
        int(payload["epoch"]) != K.PRIMARY_EPOCH
        or payload["role"] != "primary"
        or payload["run_id"] != run_id
        or int(payload["seed"]) != int(seed)
    ):
        raise BoneCoreSafetyError(f"{run_id} primary payload identity mismatch")
    heads = RefinementHeads(feature_channels, in_channels, delta_max_hu=payload["delta_max_hu"])
    heads.load_state_dict(payload["heads"], strict=True)
    h = heads_payload_sha(heads)
    if h != payload["heads_sha256"] or h != prim["heads_sha256"]:
        raise BoneCoreSafetyError(f"{run_id} heads hash mismatch")
    heads.eval()
    return heads, {"file": str(p), "file_sha256": prim["file_sha256"], "heads_sha256": h, "delta_max_hu": payload["delta_max_hu"]}
