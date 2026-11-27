"""Option B occupancy×intensity pilot control helpers (no data I/O)."""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from synthrad_sct.config import config_hash, load_config
from synthrad_sct.data.patch_sampling import build_epoch_patient_sequence
from synthrad_sct.losses.option_b_losses import FROZEN_ALPHA, FROZEN_BETA, FROZEN_W_K
from synthrad_sct.models.occupancy_head import V1_INIT_SHA256

PILOT_EPOCHS: int = 12
CHECKPOINT_EPOCHS: tuple[int, ...] = (4, 8, 12)  # 1-indexed epoch numbers
PRIMARY_EPOCH: int = 12
CONSTANT_LR_DEFAULT: float = 1e-4
EXPECTED_V1_SHA: str = V1_INIT_SHA256


class PilotConfigError(ValueError):
    pass


def validate_pilot_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """Validate Option B pilot config block; raise on malformed settings."""
    block = cfg.get("occupancy_intensity_pilot") or {}
    if not bool(block.get("enabled", False)):
        raise PilotConfigError("occupancy_intensity_pilot.enabled must be true for pilot path")
    arm = str(block.get("arm", "")).upper()
    if arm not in {"M0", "A", "B", "C"}:
        raise PilotConfigError(f"invalid arm {arm!r}")
    if arm == "C" and not bool(block.get("c_gate_satisfied", False)):
        raise PilotConfigError(
            "C-101 is CONDITIONAL: set occupancy_intensity_pilot.c_gate_satisfied=true "
            "only after a future authorised A/B gate pass; refusing accidental launch"
        )
    epochs = int(cfg.get("training", {}).get("epochs", 0))
    if epochs != PILOT_EPOCHS:
        raise PilotConfigError(f"pilot requires exactly {PILOT_EPOCHS} epochs, got {epochs}")
    es = cfg.get("early_stopping") or {}
    if bool(es.get("enabled", False)):
        raise PilotConfigError("metric early_stopping must be disabled for Option B pilot")
    sch = cfg.get("scheduler") or {}
    if str(sch.get("type", "none")).lower() not in {"none", "constant", "null", ""}:
        raise PilotConfigError("pilot requires constant LR (scheduler.type=none)")
    if block.get("constant_lr") is False:
        raise PilotConfigError("occupancy_intensity_pilot.constant_lr must not be false")
    if bool(block.get("bone_centred_oversampling", False)):
        raise PilotConfigError("bone_centred_oversampling is forbidden")
    alpha = float(block.get("alpha", 0.0))
    beta = float(block.get("beta", 0.0))
    _assert_arm_coeffs(arm, alpha, beta)
    init_sha = str(block.get("expected_init_sha256", EXPECTED_V1_SHA))
    if init_sha != EXPECTED_V1_SHA:
        raise PilotConfigError(f"expected V1 init SHA {EXPECTED_V1_SHA}, got {init_sha}")
    ckpt_eps = tuple(int(x) for x in (block.get("checkpoint_epochs") or CHECKPOINT_EPOCHS))
    if ckpt_eps != CHECKPOINT_EPOCHS:
        raise PilotConfigError(f"checkpoint_epochs must be {CHECKPOINT_EPOCHS}, got {ckpt_eps}")
    primary = int(block.get("primary_epoch", PRIMARY_EPOCH))
    if primary != PRIMARY_EPOCH:
        raise PilotConfigError(f"primary_epoch must be {PRIMARY_EPOCH}, got {primary}")
    seed = int(cfg.get("reproducibility", {}).get("seed") or cfg.get("training", {}).get("seed"))
    if arm in {"M0", "A", "B", "C"} and seed not in {101, 202}:
        raise PilotConfigError(f"pilot seed must be 101 or 202, got {seed}")
    if arm in {"A", "B", "C"} and seed != 101:
        raise PilotConfigError(f"{arm} requires seed 101, got {seed}")
    if arm == "M0" and seed not in {101, 202}:
        raise PilotConfigError("M0 requires seed 101 or 202")
    return {
        "arm": arm,
        "alpha": alpha,
        "beta": beta,
        "seed": seed,
        "checkpoint_epochs": ckpt_eps,
        "primary_epoch": primary,
        "expected_init_sha256": init_sha,
        "w_k": list(block.get("w_k") or FROZEN_W_K),
        "train_occ_head": arm in {"A", "C"},
        "run_identity": f"{arm}_{seed}",
        "requires_c_gate_artifact": arm == "C",
    }


def _assert_arm_coeffs(arm: str, alpha: float, beta: float) -> None:
    if arm == "M0" and (alpha != 0.0 or beta != 0.0):
        raise PilotConfigError("M0 requires alpha=0 and beta=0")
    if arm == "A":
        if abs(alpha - FROZEN_ALPHA) > 1e-12 or beta != 0.0:
            raise PilotConfigError("A requires frozen alpha and beta=0")
    if arm == "B":
        if alpha != 0.0 or abs(beta - FROZEN_BETA) > 1e-12:
            raise PilotConfigError("B requires alpha=0 and frozen beta")
    if arm == "C":
        if abs(alpha - FROZEN_ALPHA) > 1e-12 or abs(beta - FROZEN_BETA) > 1e-12:
            raise PilotConfigError("C requires frozen alpha and beta")


def should_save_checkpoint(epoch_index0: int, checkpoint_epochs: Sequence[int] = CHECKPOINT_EPOCHS) -> bool:
    """epoch_index0 is 0-based loop index; checkpoints use 1-based epoch numbers."""
    return (int(epoch_index0) + 1) in {int(e) for e in checkpoint_epochs}


def assert_init_sha(actual_sha: str, expected: str = EXPECTED_V1_SHA) -> None:
    if actual_sha != expected:
        raise PilotConfigError(f"V1 checkpoint SHA mismatch: {actual_sha} != {expected}")


def matched_seed101_digest_table(
    train_patient_ids: Sequence[str],
    *,
    base_seed: int = 101,
    n_epochs: int = PILOT_EPOCHS,
) -> dict[int, str]:
    """Patient-sequence digests for seed-101 matching (no volume I/O)."""
    out: dict[int, str] = {}
    for ep in range(int(n_epochs)):
        seq, quota = build_epoch_patient_sequence(train_patient_ids, ep, base_seed=base_seed)
        payload = json.dumps({"epoch": ep, "seq": seq, "quota": quota}, sort_keys=True)
        out[ep] = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    return out


def assert_matched_digests(
    digests_by_arm: dict[str, dict[int, str]],
    *,
    reference_arm: str = "M0",
) -> None:
    """Fail if seed-matched arms disagree on per-epoch digests."""
    if reference_arm not in digests_by_arm:
        raise PilotConfigError(f"missing reference arm digests {reference_arm}")
    ref = digests_by_arm[reference_arm]
    for arm, dig in digests_by_arm.items():
        if dig != ref:
            # find first mismatch
            for ep in sorted(set(ref) | set(dig)):
                if ref.get(ep) != dig.get(ep):
                    raise PilotConfigError(
                        f"matched-digest mismatch arm={arm} epoch={ep}: "
                        f"{dig.get(ep)} != ref {ref.get(ep)}"
                    )


def build_run_manifest(
    *,
    arm: str,
    seed: int,
    config_sha256: str,
    source_revision: str,
    occupancy_head_meta: dict[str, Any],
    alpha: float,
    beta: float,
    sampler_digests: dict[int, str],
    lr: float,
    device_meta: dict[str, Any],
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    man = {
        "pilot": "occupancy_intensity_option_b",
        "arm": arm,
        "seed": int(seed),
        "expected_init_sha256": EXPECTED_V1_SHA,
        "config_sha256": config_sha256,
        "source_revision": source_revision,
        "occupancy_head": occupancy_head_meta,
        "alpha": float(alpha),
        "beta": float(beta),
        "w_k": list(FROZEN_W_K),
        "epochs": PILOT_EPOCHS,
        "checkpoint_epochs": list(CHECKPOINT_EPOCHS),
        "primary_epoch": PRIMARY_EPOCH,
        "lr_constant": float(lr),
        "scheduler": "none",
        "early_stopping": False,
        "sampler_digests_by_epoch": {str(k): v for k, v in sampler_digests.items()},
        "device": device_meta,
        "training_authorised_by_coding_task": False,
    }
    if extra:
        man.update(extra)
    return man


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def unique_run_dir(root: Path, stem: str) -> Path:
    """Allocate a non-colliding run directory under root."""
    root.mkdir(parents=True, exist_ok=True)
    candidate = root / stem
    if not candidate.exists():
        return candidate
    for i in range(1, 10000):
        alt = root / f"{stem}__{i:04d}"
        if not alt.exists():
            return alt
    raise RuntimeError("exhausted unique run dir suffixes")


@dataclass(frozen=True)
class ResolvedPilotConfig:
    """Canonical fully resolved Option B pilot config + validated info."""

    cfg: dict[str, Any]
    info: dict[str, Any]
    config_path: str
    config_sha256: str
    summary: dict[str, Any]


def apply_cli_overrides(cfg: dict[str, Any], overrides: Mapping[str, Any] | None) -> dict[str, Any]:
    """Apply documented CLI path overrides after YAML resolution (CLI wins).

    Supported keys: split, index, manifest, init_generator, output_root,
    digest_store_dir, c_gate_artifact (paths as strings/Paths).
    """
    out = copy.deepcopy(cfg)
    if not overrides:
        return out
    if overrides.get("split"):
        out.setdefault("split", {})["output"] = str(overrides["split"])
    if overrides.get("index"):
        out.setdefault("preprocessing", {})["index_path"] = str(overrides["index"])
    if overrides.get("manifest"):
        out.setdefault("paths", {})["manifest_csv"] = str(overrides["manifest"])
    pilot = dict(out.get("occupancy_intensity_pilot") or {})
    if overrides.get("init_generator"):
        pilot["init_generator"] = str(overrides["init_generator"])
    if overrides.get("output_root"):
        pilot["output_root"] = str(overrides["output_root"])
    if overrides.get("digest_store_dir"):
        pilot["digest_store_dir"] = str(overrides["digest_store_dir"])
    if overrides.get("c_gate_artifact"):
        pilot["c_gate_artifact"] = str(overrides["c_gate_artifact"])
    out["occupancy_intensity_pilot"] = pilot
    return out


def resolve_option_b_pilot_config(
    config_path: str | Path,
    *,
    cli_overrides: Mapping[str, Any] | None = None,
) -> ResolvedPilotConfig:
    """Canonical loader for dry-validate and authorised path (same deep-merge).

    Precedence: ``_base`` chain (deep-merge) → optional ``local.yaml`` →
    ``SYNTHRAD_DATASET_ROOT`` → CLI overrides (this function).
    Does not open datasets, checkpoints, or CUDA.
    """
    path = Path(config_path)
    if not path.is_file():
        raise FileNotFoundError(f"Config not found: {path}")
    cfg = load_config(path)
    cfg = apply_cli_overrides(cfg, cli_overrides)
    info = validate_pilot_config(cfg)
    # Pure string-level split restriction (no filesystem walk)
    split_out = str((cfg.get("split") or {}).get("output", "")).lower()
    if split_out and "test" in Path(split_out).name and "split" not in Path(split_out).name:
        raise PilotConfigError(f"refusing test-like split path string: {split_out}")
    summary = {
        "arm": info["arm"],
        "seed": info["seed"],
        "run_identity": info["run_identity"],
        "epochs": int((cfg.get("training") or {}).get("epochs")),
        "scheduler_type": str((cfg.get("scheduler") or {}).get("type")),
        "early_stopping_enabled": bool((cfg.get("early_stopping") or {}).get("enabled", False)),
        "checkpoint_epochs": list(info["checkpoint_epochs"]),
        "primary_epoch": info["primary_epoch"],
        "alpha": info["alpha"],
        "beta": info["beta"],
        "l1_weight": float((cfg.get("loss") or {}).get("l1_weight", 0.0)),
        "ssim_weight": float((cfg.get("loss") or {}).get("ssim_weight", 0.0)),
        "dense_bone_l1_enabled": bool(
            ((cfg.get("loss") or {}).get("dense_bone_l1") or {}).get("enabled", False)
        ),
        "requires_c_gate_artifact": info["requires_c_gate_artifact"],
        "expected_init_sha256": info["expected_init_sha256"],
    }
    return ResolvedPilotConfig(
        cfg=cfg,
        info=info,
        config_path=str(path.resolve()),
        config_sha256=config_hash(cfg),
        summary=summary,
    )
