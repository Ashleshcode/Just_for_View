"""Configurable mid-training review pause (human go/no-go, not auto-stop)."""

from __future__ import annotations

import csv
import json
import logging
from dataclasses import asdict, dataclass, fields
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# Distinct process exit code: not success (0) and not a generic failure (1).
REVIEW_PAUSE_EXIT_CODE = 75
REVIEW_PAUSE_STATUS = "review_pause"


@dataclass
class ReviewConfig:
    """Resolved review-point settings from config ``review:`` block."""

    enabled: bool = False
    epoch: int = 75  # 0-based epoch index; pause after this epoch completes
    action: str = "pause"  # pause | none
    continue_approved: bool = False

    @classmethod
    def from_cfg(cls, cfg: dict[str, Any] | None) -> ReviewConfig:
        cfg = cfg or {}
        action = str(cfg.get("action", "pause")).lower()
        if action not in {"pause", "none"}:
            raise ValueError(f"review.action must be 'pause' or 'none', got {action!r}")
        return cls(
            enabled=bool(cfg.get("enabled", False)),
            epoch=int(cfg.get("epoch", 75)),
            action=action,
            continue_approved=bool(cfg.get("continue_approved", False)),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ReviewCheckpointMeta:
    """Persisted review metadata inside a checkpoint payload."""

    triggered: bool = False
    paused_at_epoch: int | None = None
    awaiting_approval: bool = False
    approved: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> ReviewCheckpointMeta:
        if not data:
            return cls()
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})


def should_trigger_review(
    epoch: int,
    review: ReviewConfig,
    *,
    already_triggered: bool,
    early_stopped: bool,
) -> bool:
    """Return True iff a review pause should fire after ``epoch`` completes.

    Parameters
    ----------
    epoch:
        0-based epoch index that just finished (train + val + scheduler + save).
    already_triggered:
        True if a prior review pause already occurred (or resume is past it).
    early_stopped:
        True if early stopping already decided to stop on this epoch.
    """
    if not review.enabled or review.action != "pause":
        return False
    if early_stopped:
        return False
    if already_triggered:
        return False
    return int(epoch) == int(review.epoch)


def resume_requires_review_approval(
    checkpoint_state: dict[str, Any],
    *,
    approve: bool,
) -> tuple[bool, str]:
    """If True, caller must refuse to continue without ``approve``.

    Returns ``(blocked, message)``.
    """
    meta = ReviewCheckpointMeta.from_dict(checkpoint_state.get("review"))
    if meta.awaiting_approval and not approve:
        return (
            True,
            (
                f"Checkpoint is paused at review epoch {meta.paused_at_epoch} "
                f"awaiting manual approval. Re-run with --approve-review "
                f"(and preferably --run-dir pointing at the original run) after "
                f"inspecting the epoch_{meta.paused_at_epoch}_review report. "
                f"Do not use the internal test set for this decision."
            ),
        )
    return False, ""


def collect_rng_state() -> dict[str, Any]:
    """Best-effort host/device RNG snapshot for resumable checkpoints."""
    import random

    import numpy as np
    import torch

    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        try:
            state["torch_cuda"] = torch.cuda.get_rng_state_all()
        except Exception:  # pragma: no cover - device-specific
            logger.debug("Could not capture CUDA RNG state", exc_info=True)
    return state


def restore_rng_state(state: dict[str, Any] | None) -> None:
    """Restore RNG snapshot previously produced by :func:`collect_rng_state`.

    ``torch.load(..., map_location=cuda)`` may relocate the CPU ByteTensor used
    by ``torch.get_rng_state`` onto the GPU; ``torch.set_rng_state`` requires a
    CPU ByteTensor, so tensors are moved back to CPU before restore.
    """
    if not state:
        return
    import random

    import numpy as np
    import torch

    if "python" in state:
        random.setstate(state["python"])
    if "numpy" in state:
        np.random.set_state(state["numpy"])
    if "torch" in state and state["torch"] is not None:
        t = state["torch"]
        if torch.is_tensor(t):
            # Critical: keep CPU ByteTensor even when checkpoint was mapped to CUDA.
            t = t.detach().to(device="cpu", dtype=torch.uint8)
        torch.set_rng_state(t)
    if "torch_cuda" in state and state["torch_cuda"] is not None and torch.cuda.is_available():
        try:
            cuda_states = state["torch_cuda"]
            if isinstance(cuda_states, (list, tuple)):
                cuda_states = [
                    s.detach().cpu() if torch.is_tensor(s) else s for s in cuda_states
                ]
            torch.cuda.set_rng_state_all(cuda_states)
        except Exception:  # pragma: no cover
            logger.debug("Could not restore CUDA RNG state", exc_info=True)


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _float_or_none(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def build_review_report_payload(
    *,
    run_dir: Path,
    epoch: int,
    review: ReviewConfig,
    best_scores: dict[str, float],
    early_stopping: dict[str, Any],
    tissue_controller: dict[str, Any],
    learning_rate: float,
    checkpoint_paths: dict[str, str],
    resume_command: str,
    project_name: str,
) -> dict[str, Any]:
    """Assemble structured review JSON from run CSVs + live trainer state."""
    val_rows = _read_csv_rows(run_dir / "val_metrics.csv")
    train_rows = _read_csv_rows(run_dir / "train_metrics.csv")
    tissue_rows = _read_csv_rows(run_dir / "tissue_weights.csv")
    es_rows = _read_csv_rows(run_dir / "early_stopping.csv")

    val_mae_history = [
        {
            "epoch": int(float(r["epoch"])),
            "mae_hu": _float_or_none(r.get("mae_hu")),
            "rmse_hu": _float_or_none(r.get("rmse_hu")),
            "psnr": _float_or_none(r.get("psnr")),
        }
        for r in val_rows
        if r.get("epoch") not in (None, "")
    ]
    current_val = next((v for v in reversed(val_mae_history) if v["epoch"] == epoch), None)
    current_mae = current_val["mae_hu"] if current_val else None

    best_mae = best_scores.get("mae_hu")
    best_epoch_from_es = early_stopping.get("best_epoch")
    best_mae_from_es = early_stopping.get("best_score")
    # Prefer early-stopping tracked best when available (validation-only).
    if best_mae_from_es is not None:
        best_mae = float(best_mae_from_es)

    # Recent improvements: last few validation deltas (negative = better for MAE).
    recent_deltas: list[dict[str, Any]] = []
    for i in range(1, len(val_mae_history)):
        prev_m = val_mae_history[i - 1]["mae_hu"]
        cur_m = val_mae_history[i]["mae_hu"]
        if prev_m is None or cur_m is None:
            continue
        recent_deltas.append(
            {
                "from_epoch": val_mae_history[i - 1]["epoch"],
                "to_epoch": val_mae_history[i]["epoch"],
                "delta_mae_hu": cur_m - prev_m,
            }
        )
    recent_deltas = recent_deltas[-8:]

    bad_checks = int(early_stopping.get("bad_checks") or 0)
    patience = int(early_stopping.get("patience") or 0)
    near_early_stop = bool(
        early_stopping.get("enabled")
        and patience > 0
        and bad_checks >= max(patience - 2, 0)
        and not early_stopping.get("stopped")
    )

    train_times = [_float_or_none(r.get("epoch_seconds")) for r in train_rows]
    train_times_f = [t for t in train_times if t is not None]
    # Validation duration is not always logged separately; leave null if absent.
    val_times = [_float_or_none(r.get("val_seconds")) for r in val_rows]
    val_times_f = [t for t in val_times if t is not None]

    tissue_train_history = [
        {
            "epoch": int(float(r["epoch"])),
            "l1_air_train": _float_or_none(r.get("l1_air")),
            "l1_soft_train": _float_or_none(r.get("l1_soft")),
            "l1_bone_train": _float_or_none(r.get("l1_bone")),
            "coeff_air": _float_or_none(r.get("coeff_air_after") or r.get("coeff_air")),
            "coeff_soft": _float_or_none(r.get("coeff_soft_after") or r.get("coeff_soft")),
            "coeff_bone": _float_or_none(r.get("coeff_bone_after") or r.get("coeff_bone")),
            "updated": r.get("updated"),
        }
        for r in tissue_rows
        if r.get("epoch") not in (None, "")
    ]

    weights = tissue_controller.get("weights") or {}
    min_w = float(tissue_controller.get("min_weight") or 0.7)
    max_w = float(tissue_controller.get("max_weight") or 1.5)
    bound_hits = {"air": 0, "soft": 0, "bone": 0}
    for row in tissue_train_history:
        for key in ("air", "soft", "bone"):
            c = row.get(f"coeff_{key}")
            if c is None:
                continue
            if abs(c - min_w) < 1e-6 or abs(c - max_w) < 1e-6:
                bound_hits[key] += 1

    return {
        "generated_utc": datetime.now(UTC).isoformat(),
        "status": REVIEW_PAUSE_STATUS,
        "project": project_name,
        "review": review.to_dict(),
        "epoch_completed": epoch,
        "epoch_index_convention": "0-based (loop variable); resume continues at epoch+1",
        "validation": {
            "domain": "validation only — never use the internal test set for this decision",
            "current_epoch_mae_hu": current_mae,
            "best_mae_hu": best_mae,
            "best_mae_epoch": best_epoch_from_es,
            "mae_history": val_mae_history,
            "recent_mae_deltas": recent_deltas,
            "note": (
                "Fast validation MAE/RMSE/PSNR only during training. "
                "Tissue-specific validation metrics are NOT computed here."
            ),
        },
        "early_stopping": {
            "enabled": early_stopping.get("enabled"),
            "bad_checks": bad_checks,
            "patience": patience,
            "min_epochs": early_stopping.get("min_epochs"),
            "min_delta": early_stopping.get("min_delta"),
            "best_score": early_stopping.get("best_score"),
            "best_epoch": early_stopping.get("best_epoch"),
            "n_checks": early_stopping.get("n_checks"),
            "stopped": early_stopping.get("stopped"),
            "near_trigger": near_early_stop,
            "checks_remaining_before_stop": max(patience - bad_checks, 0) if patience else None,
            "history_tail": es_rows[-10:] if es_rows else [],
        },
        "training_tissue_losses": {
            "label": "TRAINING losses only (adaptive controller); not validation tissue MAE",
            "history": tissue_train_history,
            "current_coefficients": weights,
            "bound_hit_counts": bound_hits,
            "controller_n_updates": tissue_controller.get("n_updates"),
            "last_update_epoch": tissue_controller.get("last_update_epoch"),
        },
        "learning_rate": learning_rate,
        "timing": {
            "train_epoch_seconds_mean": (
                sum(train_times_f) / len(train_times_f) if train_times_f else None
            ),
            "train_epoch_seconds_last": train_times_f[-1] if train_times_f else None,
            "val_seconds_mean": (sum(val_times_f) / len(val_times_f) if val_times_f else None),
            "note": "val_seconds may be absent if not logged in val_metrics.csv",
        },
        "checkpoints": checkpoint_paths,
        "decision_options": [
            "Continue toward epoch 100 after manual approval (resume with --approve-review).",
            "Stop development here and use best_mae.pt obtained so far.",
        ],
        "decision_guidance": (
            "This report does not recommend either option automatically. "
            "Inspect plateau / early-stopping proximity / tissue-coefficient behaviour "
            "on validation MAE only. Do NOT consult the internal test set."
        ),
        "resume_procedure": {
            "approve_flag": "--approve-review",
            "command": resume_command,
            "next_epoch": epoch + 1,
        },
    }


def write_review_reports(run_dir: Path, payload: dict[str, Any]) -> tuple[Path, Path]:
    """Write ``epoch_{N}_review.json`` and ``.md`` under ``run_dir``."""
    epoch = int(payload["epoch_completed"])
    json_path = run_dir / f"epoch_{epoch}_review.json"
    md_path = run_dir / f"epoch_{epoch}_review.md"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    md_path.write_text(_format_review_markdown(payload), encoding="utf-8")
    return json_path, md_path


def _format_review_markdown(payload: dict[str, Any]) -> str:
    val = payload["validation"]
    es = payload["early_stopping"]
    tissue = payload["training_tissue_losses"]
    timing = payload["timing"]
    ckpt = payload["checkpoints"]
    coeffs = tissue.get("current_coefficients") or {}
    lines = [
        f"# Epoch {payload['epoch_completed']} training review",
        "",
        f"**Status:** `{payload['status']}` (not full-schedule completion)",
        f"**Project:** {payload.get('project')}",
        f"**Generated (UTC):** {payload.get('generated_utc')}",
        "",
        "## Validation MAE (validation set only)",
        "",
        f"- Current epoch MAE: **{val.get('current_epoch_mae_hu')}** HU",
        f"- Best MAE: **{val.get('best_mae_hu')}** HU @ epoch {val.get('best_mae_epoch')}",
        f"- Validation checks completed: {len(val.get('mae_history') or [])}",
        f"- Early-stopping bad checks: {es.get('bad_checks')}/{es.get('patience')} "
        f"(near trigger: {es.get('near_trigger')}; "
        f"checks remaining: {es.get('checks_remaining_before_stop')})",
        "",
        "> **Do not use the internal test set** to decide whether to continue.",
        "",
        "## Decision options (human choice)",
        "",
    ]
    for opt in payload.get("decision_options") or []:
        lines.append(f"- {opt}")
    lines.extend(
        [
            "",
            payload.get("decision_guidance", ""),
            "",
            "## Adaptive tissue coefficients (training-driven)",
            "",
            f"- Current: air={coeffs.get('air')}, soft={coeffs.get('soft')}, bone={coeffs.get('bone')}",
            f"- Bound-hit counts (history): {tissue.get('bound_hit_counts')}",
            f"- Controller updates: {tissue.get('controller_n_updates')}",
            "",
            "_Training tissue L1 losses are listed in the JSON companion; "
            "they are not validation tissue MAE._",
            "",
            "## Learning rate & timing",
            "",
            f"- LR at review: {payload.get('learning_rate')}",
            f"- Mean train epoch time (s): {timing.get('train_epoch_seconds_mean')}",
            f"- Last train epoch time (s): {timing.get('train_epoch_seconds_last')}",
            f"- Mean val time (s): {timing.get('val_seconds_mean')}",
            "",
            "## Checkpoints",
            "",
        ]
    )
    for name, path in (ckpt or {}).items():
        lines.append(f"- `{name}`: `{path}`")
    resume = payload.get("resume_procedure") or {}
    lines.extend(
        [
            "",
            "## Resume after approval",
            "",
            "```powershell",
            str(resume.get("command") or ""),
            "```",
            "",
            f"Continues at epoch **{resume.get('next_epoch')}** without re-running "
            f"epoch {payload['epoch_completed']}.",
            "",
            "## Recent validation MAE deltas",
            "",
        ]
    )
    for d in val.get("recent_mae_deltas") or []:
        lines.append(
            f"- epochs {d['from_epoch']}→{d['to_epoch']}: ΔMAE = {d['delta_mae_hu']:.4f} HU"
        )
    if not val.get("recent_mae_deltas"):
        lines.append("- (no history yet)")
    lines.append("")
    return "\n".join(lines)
