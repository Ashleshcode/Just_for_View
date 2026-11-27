"""Option B pilot training loop (future-executable; fail-closed without auth).

Historical ``train_native_patch.py`` is not modified. This module is designed so
dataset/checkpoint/CUDA factories are injectable and are never invoked until
authorisation and config gates pass.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Mapping, Sequence

import torch
from torch import nn
from torch.optim import Adam

from synthrad_sct.losses.option_b_losses import FROZEN_W_K, option_b_total_loss
from synthrad_sct.training.occupancy_intensity_pilot import (
    CHECKPOINT_EPOCHS,
    EXPECTED_V1_SHA,
    PILOT_EPOCHS,
    PRIMARY_EPOCH,
    PilotConfigError,
    assert_init_sha,
    build_run_manifest,
    matched_seed101_digest_table,
    should_save_checkpoint,
    validate_pilot_config,
)

COEFFICIENT_FREEZE_SHA256 = "11b8c5fa67fc684dcdba313b54d76562db7c3152baeed750a2b22f76ec1b491d"
AUTH_ENV = "OPTION_B_TRAINING_AUTHORISED"


class PilotSafetyError(RuntimeError):
    """Fail-closed safety / gate violation."""


@dataclass
class PilotFactories:
    """Injectable I/O boundaries for real vs synthetic execution."""

    open_train_batches: Callable[[int], Iterable[Mapping[str, torch.Tensor]]]
    """Return an iterable of batches for a 0-based epoch index."""

    load_generator_state_dict: Callable[[], dict[str, torch.Tensor]]
    """Load HU generator weights after SHA verification (future authorised runs)."""

    sha256_bytes_or_path: Callable[[Any], str]
    """Hash a path or bytes-like object; used for checkpoint SHA gate."""

    get_torch_device: Callable[[], torch.device]
    """Device factory — must not be called before authorisation."""

    train_patient_ids: Sequence[str]
    """Train IDs for digest computation (synthetic IDs OK in tests)."""


@dataclass
class PilotLoopResult:
    run_dir: Path
    epoch_logs: list[dict[str, Any]] = field(default_factory=list)
    checkpoint_paths: dict[int, str] = field(default_factory=dict)
    digests: dict[int, str] = field(default_factory=dict)
    aborted: bool = False
    abort_reason: str | None = None


def assert_training_authorised(
    *,
    env: Mapping[str, str] | None = None,
    arm: str,
    require_arm_cli: str | None = None,
) -> None:
    """First runtime safety boundary — before dataset/checkpoint/CUDA factories."""
    env = env or os.environ
    if str(env.get(AUTH_ENV, "")).strip() != "1":
        raise PilotSafetyError(
            f"{AUTH_ENV}!=1; refusing before dataset/checkpoint/CUDA access"
        )
    if require_arm_cli is not None and str(require_arm_cli).upper() != str(arm).upper():
        raise PilotSafetyError(
            f"explicit --arm {require_arm_cli!r} does not match config arm {arm!r}"
        )


def reject_test_split(cfg: Mapping[str, Any]) -> None:
    blob = json.dumps(cfg, default=str).lower()
    # Allow the word only inside known-safe keys that mention sealing the test set
    split = cfg.get("split") or {}
    out = str(split.get("output", "")).lower()
    if "test" in Path(out).name and "split" not in Path(out).name:
        # e.g. test_only.json
        if "split" not in out:
            raise PilotSafetyError(f"refusing test-like split path: {out}")
    for key in ("dataset", "data_root", "test_dir", "test_split"):
        val = str(cfg.get(key, "")).lower()
        if "test" in val and "split_seed" not in val:
            raise PilotSafetyError(f"refusing test data path in config key {key}: {val}")
    block = cfg.get("occupancy_intensity_pilot") or {}
    if str(block.get("force_test_split", "")).lower() in {"1", "true", "yes"}:
        raise PilotSafetyError("force_test_split is forbidden")


def verify_file_sha256(path: Path, expected: str, sha_fn: Callable[[Path], str]) -> str:
    """Runtime SHA gate for future authorised runs. Do not call on real V1 in coding tasks."""
    actual = sha_fn(path)
    assert_init_sha(actual, expected)
    return actual


def load_v1_generator_weights(
    *,
    checkpoint_path: Path,
    expected_sha: str = EXPECTED_V1_SHA,
    sha_fn: Callable[[Path], str],
    torch_load_fn: Callable[[Path], Any],
) -> dict[str, torch.Tensor]:
    """SHA-verify then extract generator state_dict. Fail-closed on mismatch/structure."""
    verify_file_sha256(checkpoint_path, expected_sha, sha_fn)
    obj = torch_load_fn(checkpoint_path)
    if not isinstance(obj, dict):
        raise PilotSafetyError("checkpoint payload is not a dict")
    if "generator" in obj and isinstance(obj["generator"], dict):
        return obj["generator"]
    # raw state_dict
    if any(k.startswith("encoder.") for k in obj):
        return obj
    raise PilotSafetyError("unexpected checkpoint structure: missing generator weights")


# ----- seed-101 digest reference store (M0-101 sole creator) -----

DIGEST_SCHEMA_VERSION = "option_b_seed101_digest_reference_v1"
DIGEST_HEX_LEN = 64
SEED101_EPOCH_INDICES: tuple[int, ...] = tuple(range(PILOT_EPOCHS))


def digest_reference_path(store_dir: Path) -> Path:
    return store_dir / "seed101_draw_digest_reference.json"


def _assert_complete_digest_map(digests: Mapping[int, str], *, n_epochs: int = PILOT_EPOCHS) -> dict[int, str]:
    expected = set(range(int(n_epochs)))
    got = {int(k) for k in digests}
    if got != expected:
        raise PilotSafetyError(
            f"digest epoch set incomplete/extra: got={sorted(got)} expected={sorted(expected)}"
        )
    out: dict[int, str] = {}
    for ep in sorted(expected):
        dig = str(digests[ep])
        if len(dig) != DIGEST_HEX_LEN or any(c not in "0123456789abcdef" for c in dig.lower()):
            raise PilotSafetyError(f"digest epoch={ep} is not a 64-char hex SHA-256")
        out[ep] = dig.lower()
    return out


def validate_digest_reference_payload(raw: Any) -> dict[int, str]:
    """Validate schema/identity/completeness; return epoch→digest map."""
    if not isinstance(raw, dict):
        raise PilotSafetyError("digest reference root must be an object")
    if str(raw.get("schema")) != DIGEST_SCHEMA_VERSION:
        raise PilotSafetyError(f"digest reference schema/version mismatch: {raw.get('schema')!r}")
    if raw.get("complete") is not True:
        raise PilotSafetyError("digest reference is not marked complete=true")
    if raw.get("immutable") is not True:
        raise PilotSafetyError("digest reference missing immutable=true")
    if int(raw.get("seed", -1)) != 101:
        raise PilotSafetyError(f"digest reference seed must be 101, got {raw.get('seed')!r}")
    if str(raw.get("created_by_arm", "")).upper() != "M0":
        raise PilotSafetyError("digest reference created_by_arm must be M0")
    if str(raw.get("run_identity", "")) != "M0_101":
        raise PilotSafetyError("digest reference run_identity must be M0_101")
    if int(raw.get("n_epochs", -1)) != PILOT_EPOCHS:
        raise PilotSafetyError(f"digest reference n_epochs must be {PILOT_EPOCHS}")
    by_ep = raw.get("digests_by_epoch")
    if not isinstance(by_ep, dict):
        raise PilotSafetyError("digests_by_epoch missing or not an object")
    try:
        mapped = {int(k): str(v) for k, v in by_ep.items()}
    except (TypeError, ValueError) as exc:
        raise PilotSafetyError(f"digests_by_epoch keys/values malformed: {exc}") from exc
    return _assert_complete_digest_map(mapped, n_epochs=PILOT_EPOCHS)


def write_digest_reference_atomic(
    store_dir: Path,
    digests: Mapping[int, str],
    *,
    meta: Mapping[str, Any],
) -> Path:
    """Exclusively create a complete immutable M0-101 reference (O_EXCL; no overwrite)."""
    complete = _assert_complete_digest_map(digests, n_epochs=PILOT_EPOCHS)
    if str(meta.get("created_by_arm", "")).upper() != "M0":
        raise PilotSafetyError("only M0 may create the seed-101 digest reference")
    if int(meta.get("seed", -1)) != 101:
        raise PilotSafetyError("seed-101 reference meta.seed must be 101")
    store_dir.mkdir(parents=True, exist_ok=True)
    target = digest_reference_path(store_dir)
    payload = {
        "schema": DIGEST_SCHEMA_VERSION,
        "complete": True,
        "immutable": True,
        "seed": 101,
        "created_by_arm": "M0",
        "run_identity": "M0_101",
        "n_epochs": PILOT_EPOCHS,
        "digests_by_epoch": {str(k): v for k, v in sorted(complete.items())},
        "meta": dict(meta),
    }
    text = json.dumps(payload, indent=2, sort_keys=True)
    flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY
    try:
        fd = os.open(str(target), flags)
    except FileExistsError as exc:
        raise PilotSafetyError(
            f"seed-101 digest reference already exists (immutable; refuse overwrite): {target}"
        ) from exc
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
    except Exception:
        try:
            target.unlink(missing_ok=True)  # type: ignore[call-arg]
        except TypeError:
            if target.exists():
                target.unlink()
        raise
    try:
        target.chmod(0o444)
    except OSError:
        pass
    return target


def load_and_compare_digest_reference(
    store_dir: Path,
    digests: Mapping[int, str],
) -> None:
    target = digest_reference_path(store_dir)
    if not target.is_file():
        raise PilotSafetyError(
            f"missing M0-101 seed-101 digest reference (A/B/C cannot create it): {target}"
        )
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise PilotSafetyError(f"digest reference malformed JSON: {exc}") from exc
    ref = validate_digest_reference_payload(raw)
    local = _assert_complete_digest_map(digests, n_epochs=PILOT_EPOCHS)
    for ep in SEED101_EPOCH_INDICES:
        if local[ep] != ref[ep]:
            raise PilotSafetyError(
                f"seed-101 digest mismatch epoch={ep}: got {local[ep]} expected {ref[ep]}"
            )


def assert_consumer_seed101_reference_ready(
    *,
    arm: str,
    seed: int,
    store_dir: Path,
) -> None:
    """Fail-closed preflight for A/B/C-101 before dataset/checkpoint/CUDA factories.

    M0-101 (creator) and M0-202 (excluded) are no-ops here. Consumers must see an
    already-complete immutable reference; this does not create or repair anything.
    """
    arm_u = str(arm).upper()
    seed_i = int(seed)
    if seed_i == 202:
        if arm_u != "M0":
            raise PilotSafetyError("seed 202 is reserved for M0-202 control only")
        return
    if seed_i != 101:
        return
    if arm_u == "M0":
        return
    if arm_u not in {"A", "B", "C"}:
        raise PilotSafetyError(f"arm {arm_u!r} with seed 101 is not permitted for digest protocol")
    target = digest_reference_path(store_dir)
    if not target.is_file():
        raise PilotSafetyError(
            f"missing M0-101 seed-101 digest reference (A/B/C cannot create it; "
            f"refuse before factories): {target}"
        )
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise PilotSafetyError(f"digest reference malformed JSON: {exc}") from exc
    validate_digest_reference_payload(raw)


def ensure_seed101_digests(
    *,
    seed: int,
    arm: str,
    train_patient_ids: Sequence[str],
    store_dir: Path,
    n_epochs: int = PILOT_EPOCHS,
) -> dict[int, str]:
    """M0-101 creates the complete reference once; A/B/C-101 only compare; M0-202 excluded."""
    arm_u = str(arm).upper()
    seed_i = int(seed)
    if int(n_epochs) != PILOT_EPOCHS:
        raise PilotSafetyError(f"seed-101 protocol requires n_epochs={PILOT_EPOCHS}")

    # M0-202: deterministic digests for logging only — no read/write of seed-101 reference
    if seed_i == 202:
        if arm_u != "M0":
            raise PilotSafetyError("seed 202 is reserved for M0-202 control only")
        return matched_seed101_digest_table(
            train_patient_ids, base_seed=202, n_epochs=n_epochs
        )

    if seed_i != 101:
        raise PilotSafetyError(
            f"seed {seed_i} cannot participate in seed-101 digest reference protocol"
        )

    digests = matched_seed101_digest_table(
        train_patient_ids, base_seed=101, n_epochs=n_epochs
    )
    digests = _assert_complete_digest_map(digests, n_epochs=n_epochs)

    if arm_u == "M0":
        # Sole creator. Second M0-101 attempt fails closed (no overwrite, no silent refresh).
        write_digest_reference_atomic(
            store_dir,
            digests,
            meta={
                "created_by_arm": "M0",
                "seed": 101,
                "run_identity": "M0_101",
                "n_patients": len(train_patient_ids),
            },
        )
        return digests

    if arm_u in {"A", "B", "C"}:
        # Consumers only — never create/repair/replace
        load_and_compare_digest_reference(store_dir, digests)
        return digests

    raise PilotSafetyError(f"arm {arm_u!r} with seed 101 is not permitted for digest protocol")


# ----- C gate artifact -----


def validate_c_gate_artifact(
    path: Path,
    *,
    expected_config_sha: str | None = None,
    max_age_hours: float | None = None,
) -> dict[str, Any]:
    """Fail-closed G5 gate artifact checks. Does not open patient data."""
    if not path.is_file():
        raise PilotSafetyError(f"C gate artifact missing: {path}")
    try:
        art = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise PilotSafetyError(f"C gate artifact malformed JSON: {exc}") from exc
    if not isinstance(art, dict):
        raise PilotSafetyError("C gate artifact must be an object")
    # reject test contamination
    blob = json.dumps(art).lower()
    if '"split": "test"' in blob or "internal_test" in blob or "/test/" in blob:
        raise PilotSafetyError("C gate artifact appears test-contaminated")
    if str(art.get("protocol", "A")).upper() not in {"A", "PROTOCOL_A", "PROTOCOL A"}:
        raise PilotSafetyError("C gate artifact must be Protocol A")
    gate = art.get("c_gate") or art
    if not bool(gate.get("run_c") or gate.get("c_gate_satisfied")):
        raise PilotSafetyError("C gate artifact does not satisfy run_c/c_gate_satisfied")
    if expected_config_sha is not None:
        got = str(art.get("config_sha256") or art.get("pilot_config_sha256") or "")
        if got and got != expected_config_sha:
            raise PilotSafetyError(
                f"C gate config_sha mismatch: {got} != {expected_config_sha}"
            )
    if max_age_hours is not None and "generated_utc" in art:
        # optional staleness — if unparsable, fail closed
        from datetime import datetime, timezone

        try:
            ts = datetime.fromisoformat(str(art["generated_utc"]).replace("Z", "+00:00"))
            age_h = (datetime.now(timezone.utc) - ts.astimezone(timezone.utc)).total_seconds() / 3600.0
            if age_h > float(max_age_hours):
                raise PilotSafetyError(f"C gate artifact stale: age_h={age_h}")
        except PilotSafetyError:
            raise
        except Exception as exc:
            raise PilotSafetyError(f"C gate artifact timestamp unusable: {exc}") from exc
    return art


def require_unique_run_dir(path: Path) -> Path:
    if path.exists():
        raise PilotSafetyError(f"run directory already exists (refuse overwrite): {path}")
    path.mkdir(parents=True, exist_ok=False)
    return path


def _optimizer_for_arm(model: Any, arm: str, lr: float, betas: tuple[float, float]) -> Adam:
    params = list(model.hu_parameters())
    if arm in {"A", "C"}:
        params = params + list(model.occupancy_parameters())
    else:
        # ensure occ params require_grad False for dormancy
        for p in model.occupancy_parameters():
            p.requires_grad_(False)
    return Adam(params, lr=float(lr), betas=betas)


def run_option_b_training_loop(
    *,
    model: Any,
    cfg: Mapping[str, Any],
    pilot_info: Mapping[str, Any],
    factories: PilotFactories,
    run_dir: Path,
    digest_store_dir: Path,
    use_amp: bool = False,
    max_batches_per_epoch: int | None = None,
    source_revision: str = "unknown",
    config_sha256: str = "",
    coefficient_freeze_sha256: str = COEFFICIENT_FREEZE_SHA256,
    actual_init_sha: str | None = None,
) -> PilotLoopResult:
    """Execute the 12-epoch Option B loop on an already-built model + factories.

    Callers must enforce authorisation *before* constructing factories that touch
    real data/checkpoints/CUDA.
    """
    arm = str(pilot_info["arm"]).upper()
    seed = int(pilot_info["seed"])
    alpha = float(pilot_info["alpha"])
    beta = float(pilot_info["beta"])
    lr = float((cfg.get("optimizer") or {}).get("learning_rate", 1e-4))
    betas_opt = (
        float((cfg.get("optimizer") or {}).get("beta1", 0.5)),
        float((cfg.get("optimizer") or {}).get("beta2", 0.999)),
    )
    w_k = tuple(pilot_info.get("w_k") or FROZEN_W_K)

    digests = ensure_seed101_digests(
        seed=seed,
        arm=arm,
        train_patient_ids=factories.train_patient_ids,
        store_dir=digest_store_dir,
    )

    device = factories.get_torch_device()
    model.to(device)
    optim = _optimizer_for_arm(model, arm, lr, betas_opt)

    # Constant LR: no scheduler object attached.
    scaler = None
    if use_amp and device.type == "cuda":
        scaler = torch.cuda.amp.GradScaler()

    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    logs: list[dict[str, Any]] = []
    ckpt_paths: dict[int, str] = {}
    result = PilotLoopResult(run_dir=run_dir, digests=digests)

    head_meta = getattr(model, "head_meta", {})
    manifest = build_run_manifest(
        arm=arm,
        seed=seed,
        config_sha256=config_sha256,
        source_revision=source_revision,
        occupancy_head_meta=dict(head_meta) if isinstance(head_meta, dict) else {},
        alpha=alpha,
        beta=beta,
        sampler_digests=digests,
        lr=lr,
        device_meta={"device": str(device), "amp": bool(use_amp)},
        extra={
            "coefficient_freeze_sha256": coefficient_freeze_sha256,
            "expected_init_sha256": EXPECTED_V1_SHA,
            "actual_init_sha256": actual_init_sha,
            "primary_epoch": PRIMARY_EPOCH,
            "checkpoint_epochs": list(CHECKPOINT_EPOCHS),
            "scheduler": "none_constant_lr",
            "early_stopping": False,
            "validation_during_training": False,
        },
    )
    (run_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (run_dir / "epoch_digests.json").write_text(
        json.dumps({str(k): v for k, v in digests.items()}, indent=2), encoding="utf-8"
    )

    t0 = time.perf_counter()
    for epoch in range(PILOT_EPOCHS):
        model.train()
        # freeze occ params each epoch for dormant arms (defence in depth)
        if arm in {"M0", "B"}:
            for p in model.occupancy_parameters():
                p.requires_grad_(False)

        batch_losses: list[float] = []
        comp_sums: dict[str, float] = {
            "l1": 0.0,
            "ssim": 0.0,
            "locc": 0.0,
            "lcond": 0.0,
            "total": 0.0,
        }
        n_batches = 0
        for bi, batch in enumerate(factories.open_train_batches(epoch)):
            if max_batches_per_epoch is not None and bi >= int(max_batches_per_epoch):
                break
            mr = batch["mr"].to(device)
            ct = batch["ct"].to(device)
            valid = batch["valid_mask"].to(device)
            body = batch["body_mask"].to(device) if "body_mask" in batch else batch["mask"].to(device)

            optim.zero_grad(set_to_none=True)
            if scaler is not None:
                with torch.cuda.amp.autocast():
                    hu, logits = model(mr, return_occupancy=True)
                    loss, parts = option_b_total_loss(
                        hu, ct, valid, body, logits if alpha != 0.0 else None,
                        alpha=alpha, beta=beta, w_k=w_k,
                    )
                if not torch.isfinite(loss):
                    result.aborted = True
                    result.abort_reason = f"non_finite_loss epoch={epoch} batch={bi}"
                    (run_dir / "ABORT.json").write_text(
                        json.dumps({"reason": result.abort_reason}, indent=2), encoding="utf-8"
                    )
                    return result
                scaler.scale(loss).backward()
                scaler.step(optim)
                scaler.update()
            else:
                hu, logits = model(mr, return_occupancy=True)
                loss, parts = option_b_total_loss(
                    hu, ct, valid, body, logits if alpha != 0.0 else None,
                    alpha=alpha, beta=beta, w_k=w_k,
                )
                if not torch.isfinite(loss):
                    result.aborted = True
                    result.abort_reason = f"non_finite_loss epoch={epoch} batch={bi}"
                    (run_dir / "ABORT.json").write_text(
                        json.dumps({"reason": result.abort_reason}, indent=2), encoding="utf-8"
                    )
                    return result
                loss.backward()
                optim.step()

            # Enforce constant LR
            for pg in optim.param_groups:
                pg["lr"] = lr

            n_batches += 1
            batch_losses.append(float(loss.detach().cpu()))
            comp_sums["total"] += float(loss.detach().cpu())
            comp_sums["l1"] += float(parts["l1_valid_raw"].detach().cpu())
            comp_sums["ssim"] += float(parts["ssim_loss_raw"].detach().cpu())
            comp_sums["locc"] += float(parts["L_occ"].detach().cpu())
            comp_sums["lcond"] += float(parts["L_cond"].detach().cpu())

        ep_log = {
            "epoch_1based": epoch + 1,
            "n_batches": n_batches,
            "lr": lr,
            "mean_total": (sum(batch_losses) / max(n_batches, 1)),
            "mean_l1": comp_sums["l1"] / max(n_batches, 1),
            "mean_ssim": comp_sums["ssim"] / max(n_batches, 1),
            "mean_locc": comp_sums["locc"] / max(n_batches, 1),
            "mean_lcond": comp_sums["lcond"] / max(n_batches, 1),
            "alpha": alpha,
            "beta": beta,
            "digest": digests.get(epoch),
            "elapsed_s": time.perf_counter() - t0,
        }
        logs.append(ep_log)
        (run_dir / "epoch_logs.jsonl").open("a", encoding="utf-8").write(
            json.dumps(ep_log) + "\n"
        )

        if should_save_checkpoint(epoch):
            ep1 = epoch + 1
            role = "primary" if ep1 == PRIMARY_EPOCH else "intermediate"
            out_ck = ckpt_dir / f"epoch_{ep1:02d}_{role}.pt"
            payload = {
                "epoch": ep1,
                "role": role,
                "arm": arm,
                "seed": seed,
                "generator": {k: v.detach().cpu() for k, v in model.generator.state_dict().items()},
                "occupancy_head": {
                    k: v.detach().cpu() for k, v in model.occupancy_head.state_dict().items()
                },
                "alpha": alpha,
                "beta": beta,
                "lr": lr,
            }
            torch.save(payload, out_ck)
            ckpt_paths[ep1] = str(out_ck)

    result.epoch_logs = logs
    result.checkpoint_paths = ckpt_paths
    (run_dir / "COMPLETED.json").write_text(
        json.dumps(
            {
                "aborted": False,
                "epochs": PILOT_EPOCHS,
                "checkpoints": ckpt_paths,
                "primary_epoch": PRIMARY_EPOCH,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return result


def prepare_and_run_authorised_pilot(
    *,
    cfg: dict[str, Any],
    arm_cli: str,
    run_dir: Path,
    digest_store_dir: Path,
    factories: PilotFactories,
    model: Any,
    env: Mapping[str, str] | None = None,
    config_sha256: str = "",
    source_revision: str = "unknown",
    actual_init_sha: str | None = None,
    c_gate_artifact: Path | None = None,
    use_amp: bool = False,
    max_batches_per_epoch: int | None = None,
) -> PilotLoopResult:
    """Authorisation → C-gate → unique run dir → loop. Factories already constructed by caller
    only after auth in the real entrypoint; tests may pass mocks.
    """
    info = validate_pilot_config(cfg)
    assert_training_authorised(env=env, arm=info["arm"], require_arm_cli=arm_cli)
    reject_test_split(cfg)
    if info["arm"] == "C":
        if c_gate_artifact is None:
            raise PilotSafetyError("C arm requires --c-gate-artifact")
        validate_c_gate_artifact(c_gate_artifact, expected_config_sha=config_sha256 or None)
        # still need auth (already checked) — gate necessary but not sufficient
    # A/B/C-101: refuse missing/incomplete digest reference before checkpoint factory use
    assert_consumer_seed101_reference_ready(
        arm=str(info["arm"]),
        seed=int(info["seed"]),
        store_dir=digest_store_dir,
    )
    require_unique_run_dir(run_dir)
    # Load generator weights via factory (SHA already verified by factory in real path)
    gen_sd = factories.load_generator_state_dict()
    model.generator.load_state_dict(gen_sd, strict=True)
    return run_option_b_training_loop(
        model=model,
        cfg=cfg,
        pilot_info=info,
        factories=factories,
        run_dir=run_dir,
        digest_store_dir=digest_store_dir,
        use_amp=use_amp,
        max_batches_per_epoch=max_batches_per_epoch,
        source_revision=source_revision,
        config_sha256=config_sha256,
        actual_init_sha=actual_init_sha,
    )
