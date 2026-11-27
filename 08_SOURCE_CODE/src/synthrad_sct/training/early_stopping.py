"""Validation-based early stopping (validation metrics only; never test)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from typing import Any

# Map config monitor names → keys produced by validate_slices / validate_slices_fast.
MONITOR_KEY_ALIASES: dict[str, str] = {
    "val_mae": "mae_hu",
    "val_mae_hu": "mae_hu",
    "mae_hu": "mae_hu",
    "val_psnr": "psnr",
    "psnr": "psnr",
    "val_ssim": "ssim",
    "ssim": "ssim",
}


@dataclass
class EarlyStoppingState:
    """Serializable early-stopping state for checkpoints / resume."""

    enabled: bool = False
    monitor: str = "val_mae"
    mode: str = "min"
    min_epochs: int = 50
    patience: int = 10
    min_delta: float = 0.5
    bad_checks: int = 0
    best_score: float | None = None
    best_epoch: int | None = None
    stopped: bool = False
    stop_reason: str = ""
    n_checks: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> EarlyStoppingState:
        if not data:
            return cls()
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})


class EarlyStopping:
    """Stop when monitored validation metric stops improving meaningfully.

    Only call :meth:`step` on epochs where validation actually ran. Skipped
    epochs must not increment the patience counter.

    Patience (unsuccessful checks) is counted only once ``epoch >= min_epochs``.
    Improvements before ``min_epochs`` still update the best score and reset the
    counter. Training never stops before ``min_epochs``.
    """

    def __init__(self, cfg: dict[str, Any] | None = None):
        cfg = cfg or {}
        self.enabled = bool(cfg.get("enabled", False))
        self.monitor = str(cfg.get("monitor", "val_mae"))
        self.mode = str(cfg.get("mode", "min")).lower()
        if self.mode not in ("min", "max"):
            raise ValueError(f"early_stopping.mode must be 'min' or 'max', got {self.mode!r}")
        self.min_epochs = int(cfg.get("min_epochs", 50))
        self.patience = int(cfg.get("patience", 10))
        self.min_delta = float(cfg.get("min_delta", 0.5))
        self.bad_checks = 0
        self.best_score: float | None = None
        self.best_epoch: int | None = None
        self.stopped = False
        self.stop_reason = ""
        self.n_checks = 0
        self.metric_key = MONITOR_KEY_ALIASES.get(self.monitor, self.monitor)

    def state_dict(self) -> dict[str, Any]:
        return EarlyStoppingState(
            enabled=self.enabled,
            monitor=self.monitor,
            mode=self.mode,
            min_epochs=self.min_epochs,
            patience=self.patience,
            min_delta=self.min_delta,
            bad_checks=self.bad_checks,
            best_score=self.best_score,
            best_epoch=self.best_epoch,
            stopped=self.stopped,
            stop_reason=self.stop_reason,
            n_checks=self.n_checks,
        ).to_dict()

    def load_state_dict(self, data: dict[str, Any] | None) -> None:
        if not data:
            return
        state = EarlyStoppingState.from_dict(data)
        # Restore counters / best metric from checkpoint; keep current cfg for
        # enabled/monitor/patience so a resumed run can continue under the same policy.
        self.bad_checks = int(state.bad_checks)
        self.best_score = state.best_score
        self.best_epoch = state.best_epoch
        self.stopped = bool(state.stopped)
        self.stop_reason = str(state.stop_reason or "")
        self.n_checks = int(state.n_checks)

    def is_improvement(self, score: float) -> bool:
        """True if ``score`` improves on ``best_score`` by at least ``min_delta``."""
        if self.best_score is None:
            return True
        if self.mode == "min":
            return score <= self.best_score - self.min_delta
        return score >= self.best_score + self.min_delta

    def step(self, epoch: int, metrics: dict[str, float], *, max_epochs: int) -> bool:
        """Update state after a validation check.

        Parameters
        ----------
        epoch:
            Zero-based epoch index that was just validated.
        metrics:
            Validation metric dict (must contain the monitored key).
        max_epochs:
            Configured maximum epoch count (exclusive upper bound of the loop).

        Returns
        -------
        bool
            True if training should stop now.
        """
        if not self.enabled:
            return False
        if self.stopped:
            return True

        if self.metric_key not in metrics:
            raise KeyError(
                f"Early stopping monitor {self.monitor!r} requires metric "
                f"{self.metric_key!r} in validation output; got {sorted(metrics)}"
            )
        score = float(metrics[self.metric_key])
        self.n_checks += 1

        improved = self.is_improvement(score)
        if improved:
            self.best_score = score
            self.best_epoch = int(epoch)
            self.bad_checks = 0
        elif epoch >= self.min_epochs:
            # Patience accrues only after the minimum-epoch floor.
            self.bad_checks += 1

        # Never stop before min_epochs (0-based epoch index).
        if epoch < self.min_epochs:
            return False

        if self.bad_checks >= self.patience:
            self.stopped = True
            self.stop_reason = (
                f"early_stopping: no meaningful improvement in {self.patience} "
                f"validation checks after epoch {self.min_epochs} "
                f"(monitor={self.monitor}, min_delta={self.min_delta}, "
                f"best={self.best_score} @ epoch {self.best_epoch}, "
                f"last={score} @ epoch {epoch})"
            )
            return True

        if epoch >= max_epochs - 1:
            self.stop_reason = f"reached_max_epochs: {max_epochs}"
        return False

    def mark_max_epochs_reached(self, max_epochs: int) -> None:
        """Record normal completion when the trainer finishes all epochs."""
        if not self.stop_reason:
            self.stop_reason = f"reached_max_epochs: {max_epochs}"

    def status_log(self, epoch: int, current_score: float | None = None) -> str:
        return (
            f"early_stop | epoch={epoch} enabled={self.enabled} "
            f"current={current_score} best={self.best_score} best_epoch={self.best_epoch} "
            f"bad_checks={self.bad_checks}/{self.patience} "
            f"n_checks={self.n_checks} stopped={self.stopped}"
        )
