"""Bounded DWA-inspired adaptive tissue-weight controller (training losses only)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from typing import Any

import numpy as np

TISSUE_KEYS: tuple[str, ...] = ("air", "soft", "bone")


@dataclass
class TissueWeightControllerState:
    enabled: bool = False
    method: str = "dwa"
    temperature: float = 2.0
    min_weight: float = 0.7
    max_weight: float = 1.5
    smoothing: float = 0.25
    max_relative_change: float = 0.10
    update_interval_epochs: int = 2
    weights: dict[str, float] = field(
        default_factory=lambda: {"air": 1.0, "soft": 1.0, "bone": 1.0}
    )
    loss_history: list[dict[str, float]] = field(default_factory=list)
    n_updates: int = 0
    last_update_epoch: int | None = None
    last_rates: dict[str, float] = field(default_factory=dict)
    last_proposal: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> TissueWeightControllerState:
        if not data:
            return cls()
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})


class TissueWeightController:
    """Dynamic Weight Average–inspired relative tissue coefficients.

    Classic DWA rate for tissue ``k`` after epoch ``t`` (0-based)::

        r_k = L_k(t) / max(L_k(t-1), eps)

    Proposed unnormalized scores::

        s_k = exp(r_k / T)

    Mean-normalized proposal (K = 3 tissues)::

        \\tilde{w}_k = K * s_k / sum_j s_j

    Then EMA-smooth with factor ``smoothing`` against the previous coefficients
    and **project** onto the feasible set defined by:

    - ``w_k ∈ [min_weight, max_weight]``
    - ``|w_k - w_k^{old}| / w_k^{old} ≤ max_relative_change``
    - ``mean(w) = 1`` (equivalently ``sum(w) = K``)

    Projection uses a scalar bisection offset so all three constraints hold
    simultaneously (avoids the old normalize→clamp→normalize bound leak).

    Updates use **training** tissue losses only. Validation/test never enter.
    """

    def __init__(self, cfg: dict[str, Any] | None = None):
        cfg = cfg or {}
        ctrl = cfg.get("controller") or cfg
        init = cfg.get("initial_weights") or {}
        self.enabled = bool(cfg.get("enabled", False))
        self.method = str(ctrl.get("method", "dwa")).lower()
        if self.enabled and self.method not in {"dwa", "dwa-inspired", "dwa_inspired"}:
            raise ValueError(
                f"Unsupported adaptive tissue controller method {self.method!r}; "
                "expected DWA-inspired ('dwa')."
            )
        self.temperature = float(ctrl.get("temperature", 2.0))
        self.min_weight = float(ctrl.get("min_weight", 0.7))
        self.max_weight = float(ctrl.get("max_weight", 1.5))
        self.smoothing = float(ctrl.get("smoothing", 0.25))
        self.max_relative_change = float(ctrl.get("max_relative_change", 0.10))
        self.update_interval_epochs = int(ctrl.get("update_interval_epochs", 2))
        self.eps = float(ctrl.get("eps", 1e-8))
        if self.min_weight <= 0 or self.max_weight < self.min_weight:
            raise ValueError("invalid weight bounds")
        if not (0.0 <= self.smoothing <= 1.0):
            raise ValueError("smoothing must be in [0, 1]")
        if self.max_relative_change < 0:
            raise ValueError("max_relative_change must be >= 0")
        if self.update_interval_epochs < 1:
            raise ValueError("update_interval_epochs must be >= 1")
        if self.temperature <= 0:
            raise ValueError("temperature must be > 0")

        self.projection_tol = float(ctrl.get("projection_tol", 1e-10))
        self.projection_max_iters = int(ctrl.get("projection_max_iters", 64))
        self.weights = self._sanitize_weights(
            {
                "air": float(init.get("air", 1.0)),
                "soft": float(init.get("soft", 1.0)),
                "bone": float(init.get("bone", 1.0)),
            }
        )
        self.loss_history: list[dict[str, float]] = []
        self.n_updates = 0
        self.last_update_epoch: int | None = None
        self.last_rates: dict[str, float] = {}
        self.last_proposal: dict[str, float] = {}

    def state_dict(self) -> dict[str, Any]:
        return TissueWeightControllerState(
            enabled=self.enabled,
            method=self.method,
            temperature=self.temperature,
            min_weight=self.min_weight,
            max_weight=self.max_weight,
            smoothing=self.smoothing,
            max_relative_change=self.max_relative_change,
            update_interval_epochs=self.update_interval_epochs,
            weights=dict(self.weights),
            loss_history=[dict(x) for x in self.loss_history],
            n_updates=self.n_updates,
            last_update_epoch=self.last_update_epoch,
            last_rates=dict(self.last_rates),
            last_proposal=dict(self.last_proposal),
        ).to_dict()

    def load_state_dict(self, data: dict[str, Any] | None) -> None:
        if not data:
            return
        state = TissueWeightControllerState.from_dict(data)
        self.weights = self._sanitize_weights(
            {k: float(state.weights.get(k, 1.0)) for k in TISSUE_KEYS}
        )
        self.loss_history = [dict(x) for x in (state.loss_history or [])]
        self.n_updates = int(state.n_updates)
        self.last_update_epoch = state.last_update_epoch
        self.last_rates = {k: float(v) for k, v in (state.last_rates or {}).items()}
        self.last_proposal = {k: float(v) for k, v in (state.last_proposal or {}).items()}

    @property
    def coefficients(self) -> dict[str, float]:
        return dict(self.weights)

    def _equal_weights(self) -> dict[str, float]:
        return {k: 1.0 for k in TISSUE_KEYS}

    def _sanitize_weights(self, weights: dict[str, float]) -> dict[str, float]:
        """Project onto bounds + mean-1 without a relative-change constraint.

        Used for initialization / resume repair when prior coefficients may be
        invalid. Falls back to equal weights if the box is empty or non-finite.
        """
        vals = []
        for k in TISSUE_KEYS:
            v = float(weights.get(k, 1.0))
            if not np.isfinite(v):
                return self._equal_weights()
            vals.append(v)
        # Bounds-only intervals; relative-change not applicable without a prior step.
        lower = np.full(len(TISSUE_KEYS), self.min_weight, dtype=np.float64)
        upper = np.full(len(TISSUE_KEYS), self.max_weight, dtype=np.float64)
        projected = self._project_sum_box(
            np.asarray(vals, dtype=np.float64),
            lower,
            upper,
            target_sum=float(len(TISSUE_KEYS)),
        )
        if projected is None:
            return self._equal_weights()
        return {k: float(projected[i]) for i, k in enumerate(TISSUE_KEYS)}

    def _feasible_intervals(
        self, old_weights: dict[str, float]
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """Per-coefficient [lower, upper] from bounds ∩ relative-change ball."""
        lower = np.empty(len(TISSUE_KEYS), dtype=np.float64)
        upper = np.empty(len(TISSUE_KEYS), dtype=np.float64)
        for i, k in enumerate(TISSUE_KEYS):
            old = float(old_weights[k])
            if not np.isfinite(old) or old <= self.eps:
                return None
            lo = max(self.min_weight, (1.0 - self.max_relative_change) * old)
            hi = min(self.max_weight, (1.0 + self.max_relative_change) * old)
            if lo > hi + self.projection_tol:
                return None
            lower[i] = lo
            upper[i] = max(hi, lo)  # numerical guard
        target = float(len(TISSUE_KEYS))
        if float(lower.sum()) - self.projection_tol > target:
            return None
        if float(upper.sum()) + self.projection_tol < target:
            return None
        return lower, upper

    def _project_sum_box(
        self,
        proposal: np.ndarray,
        lower: np.ndarray,
        upper: np.ndarray,
        *,
        target_sum: float,
    ) -> np.ndarray | None:
        """Project ``proposal`` onto ``lower ≤ w ≤ upper`` with ``sum(w)=target_sum``.

        Finds ``lambda`` by bisection such that
        ``w_i = clip(proposal_i - lambda, lower_i, upper_i)`` and ``sum(w)=target_sum``.
        """
        if (
            proposal.shape != lower.shape
            or lower.shape != upper.shape
            or not np.isfinite(proposal).all()
            or not np.isfinite(lower).all()
            or not np.isfinite(upper).all()
        ):
            return None
        if np.any(lower > upper + self.projection_tol):
            return None
        if float(lower.sum()) - self.projection_tol > target_sum:
            return None
        if float(upper.sum()) + self.projection_tol < target_sum:
            return None

        def clipped(lam: float) -> np.ndarray:
            return np.clip(proposal - lam, lower, upper)

        # Monotone: larger lambda → smaller sum. Bracket root of sum(w) - target.
        lam_lo = float(np.min(proposal - upper) - 1.0)
        lam_hi = float(np.max(proposal - lower) + 1.0)
        for _ in range(32):
            if float(clipped(lam_lo).sum()) >= target_sum:
                break
            lam_lo -= 10.0
        else:
            return None
        for _ in range(32):
            if float(clipped(lam_hi).sum()) <= target_sum:
                break
            lam_hi += 10.0
        else:
            return None

        w = clipped(0.5 * (lam_lo + lam_hi))
        for _ in range(self.projection_max_iters):
            lam_mid = 0.5 * (lam_lo + lam_hi)
            w = clipped(lam_mid)
            s = float(w.sum())
            if abs(s - target_sum) <= self.projection_tol:
                break
            if s > target_sum:
                lam_lo = lam_mid
            else:
                lam_hi = lam_mid
        else:
            w = clipped(0.5 * (lam_lo + lam_hi))

        w = np.clip(w, lower, upper)
        drift = target_sum - float(w.sum())
        if abs(drift) > self.projection_tol:
            free = (w > lower + self.projection_tol) & (w < upper - self.projection_tol)
            if np.any(free):
                w = w.copy()
                w[free] += drift / float(free.sum())
                w = np.clip(w, lower, upper)
        if abs(float(w.sum()) - target_sum) > 1e-8:
            return None
        if np.any(w < lower - 1e-9) or np.any(w > upper + 1e-9):
            return None
        return w

    def propose_from_rates(self, rates: dict[str, float]) -> dict[str, float]:
        """DWA softmax over loss-change rates, mean-normalized to 1."""
        scores = {}
        for k in TISSUE_KEYS:
            r = float(rates[k])
            if not np.isfinite(r):
                r = 1.0
            # Cap extreme rates for numerical stability.
            r = float(np.clip(r, 1e-3, 1e3))
            scores[k] = float(np.exp(r / self.temperature))
        total = sum(scores.values())
        k_n = float(len(TISSUE_KEYS))
        if total <= self.eps:
            return {k: 1.0 for k in TISSUE_KEYS}
        return {k: k_n * scores[k] / total for k in TISSUE_KEYS}

    def apply_proposal(self, proposed: dict[str, float]) -> dict[str, float]:
        """EMA-smooth proposal, then project onto bounds ∩ Δrel ∩ mean=1."""
        current = self._sanitize_weights(self.weights)
        self.weights = current  # repair in place if needed

        prop_vals = []
        for k in TISSUE_KEYS:
            v = float(proposed.get(k, float("nan")))
            if not np.isfinite(v):
                # Non-finite proposal: keep previous valid coefficients.
                return dict(current)
            prop_vals.append(v)
        proposal = {k: prop_vals[i] for i, k in enumerate(TISSUE_KEYS)}

        alpha = self.smoothing
        smoothed = {
            k: (1.0 - alpha) * current[k] + alpha * proposal[k] for k in TISSUE_KEYS
        }
        intervals = self._feasible_intervals(current)
        if intervals is None:
            return dict(current)
        lower, upper = intervals
        sm = np.array([smoothed[k] for k in TISSUE_KEYS], dtype=np.float64)
        projected = self._project_sum_box(
            sm, lower, upper, target_sum=float(len(TISSUE_KEYS))
        )
        if projected is None:
            return dict(current)
        out = {k: float(projected[i]) for i, k in enumerate(TISSUE_KEYS)}
        # Hard post-conditions (fail closed to previous if somehow violated).
        mean = sum(out.values()) / 3.0
        if abs(mean - 1.0) > 1e-6:
            return dict(current)
        for k in TISSUE_KEYS:
            if not (self.min_weight - 1e-9 <= out[k] <= self.max_weight + 1e-9):
                return dict(current)
            old = current[k]
            rel = abs(out[k] - old) / max(old, self.eps)
            if rel > self.max_relative_change + 1e-9:
                return dict(current)
        return out

    def should_update(self, epoch: int) -> bool:
        if not self.enabled:
            return False
        if len(self.loss_history) < 2:
            return False
        return (int(epoch) + 1) % self.update_interval_epochs == 0

    def record_epoch_losses(self, epoch: int, losses: dict[str, float]) -> dict[str, Any]:
        """Append epoch tissue losses; maybe update coefficients.

        ``losses`` must contain air/soft/bone unweighted mean absolute errors
        (training domain). Missing/non-finite tissues skip the update.
        """
        row = {"epoch": int(epoch)}
        for k in TISSUE_KEYS:
            row[k] = float(losses.get(k, float("nan")))
        self.loss_history.append(row)

        info: dict[str, Any] = {
            "updated": False,
            "epoch": int(epoch),
            "weights": dict(self.weights),
            "rates": {},
            "proposal": {},
            "skipped_reason": "",
        }
        if not self.should_update(epoch):
            info["skipped_reason"] = "interval_or_warmup"
            return info

        prev = self.loss_history[-2]
        cur = self.loss_history[-1]
        rates = {}
        for k in TISSUE_KEYS:
            a = float(prev[k])
            b = float(cur[k])
            if not (np.isfinite(a) and np.isfinite(b)) or a <= self.eps or b < 0:
                info["skipped_reason"] = f"invalid_loss_{k}"
                return info
            rates[k] = b / max(a, self.eps)

        proposal = self.propose_from_rates(rates)
        new_w = self.apply_proposal(proposal)
        self.weights = new_w
        self.n_updates += 1
        self.last_update_epoch = int(epoch)
        self.last_rates = rates
        self.last_proposal = proposal
        info.update(
            {
                "updated": True,
                "weights": dict(self.weights),
                "rates": rates,
                "proposal": proposal,
                "n_updates": self.n_updates,
            }
        )
        return info
