"""Read-only storage reporting, preflight gates, and dry-run cleanup manifests.

Never deletes files. Any future deletion must be a separate, explicitly approved
workflow that re-validates a frozen manifest.
"""

from __future__ import annotations

import hashlib
import os
import shutil
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

# Defaults tuned for a Windows laptop with a large project footprint.
DEFAULT_WARNING_FREE_GB: float = 40.0
DEFAULT_CRITICAL_FREE_GB: float = 20.0
DEFAULT_MAX_PROJECT_GB: float = 80.0
DEFAULT_SAFETY_RESERVE_GB: float = 15.0
# Informational only. Training never auto-deletes epoch dumps; preflight estimates
# keep-all disk use. Configs may still record a historical retention integer.
DEFAULT_MAX_EPOCH_CHECKPOINTS: int = -1
BYTES_PER_GB: float = 1024.0**3

PROTECTED_NAME_PATTERNS: tuple[str, ...] = (
    "best_mae.pt",
    "best_psnr.pt",
    "best_ssim.pt",
    "latest.pt",
    "config.yaml",
    "train_metrics.csv",
    "val_metrics.csv",
    "best_scores.json",
    "reproducibility.json",
    "environment.json",
)

PROTECTED_PATH_PREFIXES: tuple[str, ...] = (
    "src/",
    "scripts/",
    "tests/",
    "docs/",
    "configs/",
    "data/splits/",
    "data/manifests/",
    "SynthRAD2025/",
    ".git/",
)


@dataclass
class DiskStatus:
    path: str
    total_bytes: int
    used_bytes: int
    free_bytes: int

    @property
    def free_gb(self) -> float:
        return self.free_bytes / BYTES_PER_GB

    @property
    def total_gb(self) -> float:
        return self.total_bytes / BYTES_PER_GB


@dataclass
class Thresholds:
    warning_free_gb: float = DEFAULT_WARNING_FREE_GB
    critical_free_gb: float = DEFAULT_CRITICAL_FREE_GB
    max_project_gb: float = DEFAULT_MAX_PROJECT_GB
    safety_reserve_gb: float = DEFAULT_SAFETY_RESERVE_GB


@dataclass
class PreflightResult:
    ok: bool
    level: str  # "ok" | "warning" | "critical" | "error"
    reasons: list[str] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def resolve_project_root(start: Path | None = None) -> Path:
    """Resolve repository root containing ``pyproject.toml``."""
    cur = (start or Path.cwd()).resolve()
    for candidate in [cur, *cur.parents]:
        if (candidate / "pyproject.toml").is_file():
            return candidate
    raise FileNotFoundError("Could not locate project root (pyproject.toml)")


def ensure_under_root(path: Path, root: Path) -> Path:
    resolved = path.resolve()
    root_resolved = root.resolve()
    if not str(resolved).startswith(str(root_resolved)):
        raise ValueError(f"path escapes project root: {resolved}")
    return resolved


def disk_status_for(path: Path) -> DiskStatus:
    """Return disk usage for the volume containing ``path``."""
    path = path.resolve()
    if not path.exists():
        path = path.parent if path.parent.exists() else Path(path.anchor)
    usage = shutil.disk_usage(path)
    return DiskStatus(
        path=str(path),
        total_bytes=int(usage.total),
        used_bytes=int(usage.used),
        free_bytes=int(usage.free),
    )


def directory_size_bytes(path: Path) -> tuple[int, int]:
    """Return ``(total_bytes, file_count)`` for an existing directory."""
    if not path.exists():
        return 0, 0
    total = 0
    n = 0
    for root, _dirs, files in os.walk(path):
        for name in files:
            fp = Path(root) / name
            try:
                total += fp.stat().st_size
                n += 1
            except OSError:
                continue
    return total, n


def thresholds_from_config(cfg: dict[str, Any] | None) -> Thresholds:
    block = ((cfg or {}).get("storage") or {})
    return Thresholds(
        warning_free_gb=float(block.get("warning_free_gb", DEFAULT_WARNING_FREE_GB)),
        critical_free_gb=float(block.get("critical_free_gb", DEFAULT_CRITICAL_FREE_GB)),
        max_project_gb=float(block.get("max_project_gb", DEFAULT_MAX_PROJECT_GB)),
        safety_reserve_gb=float(block.get("safety_reserve_gb", DEFAULT_SAFETY_RESERVE_GB)),
    )


def checkpoint_retention_from_config(cfg: dict[str, Any] | None) -> int:
    """Configured retention integer, if any.

    This value is **not** used to delete files. Training keeps all ``epoch_*.pt``
    dumps plus named ``best_*`` / ``latest.pt``. ``-1`` means keep-all.
    """
    train = (cfg or {}).get("training") or {}
    ret = train.get("checkpoint_retention") or {}
    if "max_epoch_checkpoints" not in ret:
        return DEFAULT_MAX_EPOCH_CHECKPOINTS
    return int(ret["max_epoch_checkpoints"])


def estimate_training_output_bytes(
    *,
    epochs: int,
    save_every: int,
    checkpoint_bytes: int,
    max_epoch_checkpoints: int,
    include_best_slots: int = 4,
) -> dict[str, Any]:
    """Conservative estimate of checkpoint storage for a future training run.

    Assumptions (documented, uncertain):
    - Each save writes ~``checkpoint_bytes`` (measured from an existing best_mae
      or a provided estimate).
    - With retention ``N>=0``, at most ``N`` intermediate epoch files coexist,
      plus up to ``include_best_slots`` named slots (best_mae/psnr/ssim/latest).
    - With retention ``-1`` (keep all), estimate uses roughly
      ``epochs / save_every`` full dumps plus named slots (upper bound).
    """
    if checkpoint_bytes <= 0:
        raise ValueError("checkpoint_bytes must be positive")
    named = include_best_slots * checkpoint_bytes
    if max_epoch_checkpoints < 0:
        n_periodic = max(1, (epochs + save_every - 1) // max(save_every, 1))
        # During training, peak may approach all periodic dumps still on disk.
        peak_epoch = n_periodic * checkpoint_bytes
        note = "legacy keep-all: peak ≈ all periodic epoch dumps + named slots"
    else:
        peak_epoch = max_epoch_checkpoints * checkpoint_bytes
        note = (
            f"retention keeps ≤{max_epoch_checkpoints} epoch_*.pt; "
            "peak ignores transient double-write during prune"
        )
    low = named + peak_epoch
    # Add 20% contingency for samples/TB/logs.
    high = int(low * 1.2) + checkpoint_bytes
    return {
        "estimate_low_bytes": int(low),
        "estimate_high_bytes": int(high),
        "checkpoint_bytes_assumed": int(checkpoint_bytes),
        "epochs": int(epochs),
        "save_every": int(save_every),
        "max_epoch_checkpoints": int(max_epoch_checkpoints),
        "assumptions": note,
    }


def measure_reference_checkpoint_bytes(root: Path) -> int | None:
    """Best-effort size from an existing ``best_mae.pt`` under ``outputs/runs``."""
    runs = root / "outputs" / "runs"
    if not runs.is_dir():
        return None
    best = None
    for p in runs.glob("*/checkpoints/best_mae.pt"):
        try:
            sz = p.stat().st_size
        except OSError:
            continue
        if best is None or sz > best:
            best = sz
    return best


def classify_level(
    *,
    free_gb: float,
    project_gb: float,
    projected_high_gb: float,
    thresholds: Thresholds,
) -> tuple[str, list[str]]:
    reasons: list[str] = []
    level = "ok"
    if free_gb < thresholds.critical_free_gb:
        level = "critical"
        reasons.append(
            f"free space {free_gb:.1f} GB < critical {thresholds.critical_free_gb:.1f} GB"
        )
    elif free_gb < thresholds.warning_free_gb:
        level = "warning"
        reasons.append(
            f"free space {free_gb:.1f} GB < warning {thresholds.warning_free_gb:.1f} GB"
        )
    if free_gb < thresholds.safety_reserve_gb:
        level = "critical"
        reasons.append(
            f"free space {free_gb:.1f} GB < safety reserve {thresholds.safety_reserve_gb:.1f} GB"
        )
    if project_gb > thresholds.max_project_gb:
        if level == "ok":
            level = "warning"
        reasons.append(
            f"project size {project_gb:.1f} GB > budget {thresholds.max_project_gb:.1f} GB"
        )
    # Will projected growth leave less than safety reserve?
    remaining_after = free_gb - projected_high_gb
    if remaining_after < thresholds.safety_reserve_gb:
        level = "critical"
        reasons.append(
            f"projected high growth {projected_high_gb:.1f} GB would leave "
            f"{remaining_after:.1f} GB (< reserve {thresholds.safety_reserve_gb:.1f} GB)"
        )
    return level, reasons


def run_storage_report(root: Path | None = None) -> dict[str, Any]:
    """Read-only inventory suitable for CLI JSON/Markdown summaries."""
    root = resolve_project_root(root)
    disk = disk_status_for(root)
    project_bytes, project_files = directory_size_bytes(root)
    majors = {}
    for rel in (
        "outputs/runs",
        "outputs/predictions",
        "outputs/reports",
        "data/processed",
        "SynthRAD2025",
        ".venv",
    ):
        b, n = directory_size_bytes(root / rel)
        majors[rel] = {"bytes": b, "gb": round(b / BYTES_PER_GB, 3), "files": n}

    ckpt_rows: list[dict[str, Any]] = []
    runs_dir = root / "outputs" / "runs"
    if runs_dir.is_dir():
        for run in sorted(runs_dir.iterdir()):
            ckpt = run / "checkpoints"
            if not ckpt.is_dir():
                continue
            files = list(ckpt.glob("*.pt"))
            total = sum(f.stat().st_size for f in files)
            ckpt_rows.append(
                {
                    "run": run.name,
                    "n_pt": len(files),
                    "bytes": total,
                    "gb": round(total / BYTES_PER_GB, 3),
                    "named": sorted(
                        f.name
                        for f in files
                        if f.name.startswith("best_") or f.name == "latest.pt"
                    ),
                    "epoch_count": sum(1 for f in files if f.name.startswith("epoch_")),
                }
            )

    # Largest files (metadata only; skip reading contents)
    largest: list[dict[str, Any]] = []
    for dirpath, _dirs, files in os.walk(root):
        # Skip huge venv walks partially? Still need sizes — walk all but cap list.
        for name in files:
            fp = Path(dirpath) / name
            try:
                sz = fp.stat().st_size
            except OSError:
                continue
            largest.append({"path": str(fp.relative_to(root)).replace("\\", "/"), "bytes": sz})
    largest.sort(key=lambda x: x["bytes"], reverse=True)
    largest = [
        {**x, "gb": round(x["bytes"] / BYTES_PER_GB, 3)} for x in largest[:25]
    ]

    thr = Thresholds()
    project_gb = project_bytes / BYTES_PER_GB
    level, reasons = classify_level(
        free_gb=disk.free_gb,
        project_gb=project_gb,
        projected_high_gb=0.0,
        thresholds=thr,
    )
    return {
        "generated_utc": datetime.now(UTC).isoformat(),
        "root": str(root),
        "disk": asdict(disk) | {"free_gb": disk.free_gb, "total_gb": disk.total_gb},
        "project": {
            "bytes": project_bytes,
            "gb": round(project_gb, 3),
            "files": project_files,
        },
        "major_directories": majors,
        "checkpoints_by_run": ckpt_rows,
        "largest_files": largest,
        "thresholds": asdict(thr),
        "level": level,
        "reasons": reasons,
        "read_only": True,
        "note": "Recent growth time-series is not tracked on disk; compare successive reports manually.",
    }


def preflight_expensive_job(
    *,
    root: Path | None = None,
    cfg: dict[str, Any] | None = None,
    job: str = "training",
    epochs: int | None = None,
    save_every: int | None = None,
    n_patients: int | None = None,
    estimated_bytes_per_patient: int | None = None,
    checkpoint_bytes: int | None = None,
    disk_override: DiskStatus | None = None,
    project_bytes_override: int | None = None,
) -> PreflightResult:
    """Gate training or bulk inference. Never deletes files."""
    root = resolve_project_root(root)
    thr = thresholds_from_config(cfg)
    try:
        disk = disk_override or disk_status_for(root)
    except OSError as exc:
        return PreflightResult(
            ok=False,
            level="error",
            reasons=[f"cannot read disk usage: {exc}"],
            details={"job": job},
        )

    if project_bytes_override is not None:
        project_bytes = int(project_bytes_override)
    else:
        project_bytes, _ = directory_size_bytes(root)

    projected_high = 0
    estimate: dict[str, Any] = {}
    if job == "training":
        train = (cfg or {}).get("training") or {}
        epochs = int(epochs if epochs is not None else train.get("epochs", 100))
        save_every = int(save_every if save_every is not None else train.get("save_every", 5))
        ckpt_b = checkpoint_bytes or measure_reference_checkpoint_bytes(root) or (650 * 1024**2)
        # Nothing is auto-deleted, so project peak disk as keep-all epoch dumps.
        # Using a small retention integer here would under-estimate space need.
        estimate = estimate_training_output_bytes(
            epochs=epochs,
            save_every=save_every,
            checkpoint_bytes=int(ckpt_b),
            max_epoch_checkpoints=-1,
        )
        estimate["config_max_epoch_checkpoints"] = checkpoint_retention_from_config(cfg)
        projected_high = int(estimate["estimate_high_bytes"])
    elif job == "bulk_inference":
        n = int(n_patients or 0)
        per = int(estimated_bytes_per_patient or (150 * 1024**2))
        if n <= 0:
            return PreflightResult(
                ok=False,
                level="error",
                reasons=["bulk_inference requires n_patients > 0"],
                details={"job": job},
            )
        low = n * per
        high = int(low * 1.25)
        estimate = {
            "estimate_low_bytes": low,
            "estimate_high_bytes": high,
            "n_patients": n,
            "bytes_per_patient_assumed": per,
            "assumptions": "rough MHA bundle size; actual volumes vary by patient",
        }
        projected_high = high
    else:
        return PreflightResult(
            ok=False,
            level="error",
            reasons=[f"unknown job type: {job}"],
            details={},
        )

    level, reasons = classify_level(
        free_gb=disk.free_gb,
        project_gb=project_bytes / BYTES_PER_GB,
        projected_high_gb=projected_high / BYTES_PER_GB,
        thresholds=thr,
    )
    ok = level in {"ok", "warning"}
    # Warnings allow proceed but surface reasons; critical/error block.
    if level in {"critical", "error"}:
        ok = False
        reasons.append(
            "Refusing to launch expensive job. Free disk space or raise thresholds "
            "only after explicit review. The storage guard never auto-deletes files."
        )
    return PreflightResult(
        ok=ok,
        level=level,
        reasons=reasons,
        details={
            "job": job,
            "disk": asdict(disk) | {"free_gb": disk.free_gb},
            "project_gb": round(project_bytes / BYTES_PER_GB, 3),
            "projected_high_gb": round(projected_high / BYTES_PER_GB, 3),
            "thresholds": asdict(thr),
            "estimate": estimate,
        },
    )


def gated_launch(
    preflight: PreflightResult,
    launch_fn: Callable[[], Any],
) -> Any:
    """Invoke ``launch_fn`` only if preflight passed. Used by tests and wrappers."""
    if not preflight.ok:
        raise RuntimeError(
            "storage preflight blocked launch: " + "; ".join(preflight.reasons)
        )
    return launch_fn()


def is_protected_relative(rel: str) -> bool:
    norm = rel.replace("\\", "/")
    base = Path(norm).name
    if base in PROTECTED_NAME_PATTERNS:
        return True
    if base.startswith("best_") and base.endswith(".pt"):
        return True
    for prefix in PROTECTED_PATH_PREFIXES:
        if norm.startswith(prefix):
            return True
    if "/reports/" in f"/{norm}" and norm.endswith((".md", ".json", ".csv")):
        # Research reports are protected by default
        if "outputs/reports/" in norm or norm.startswith("outputs/reports/"):
            return True
    if norm.startswith("outputs/predictions/"):
        return True
    return False


def sha256_file(path: Path, chunk: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def build_dry_run_cleanup_manifest(
    root: Path | None = None,
    *,
    include_epoch_checkpoints: bool = True,
    include_pycache: bool = True,
    hash_files: bool = False,
) -> dict[str, Any]:
    """Propose cleanup candidates without deleting anything."""
    root = resolve_project_root(root)
    candidates: list[dict[str, Any]] = []

    def add(path: Path, reason: str, risk: str) -> None:
        rel = str(path.relative_to(root)).replace("\\", "/")
        protected = is_protected_relative(rel)
        try:
            size = path.stat().st_size
        except OSError:
            return
        entry: dict[str, Any] = {
            "relative_path": rel,
            "bytes": size,
            "reason": reason,
            "risk": risk,
            "protected": protected,
            "executable_by_default": False,
            "dependencies_note": (
                "Protected artifacts require a separate explicit approval workflow."
                if protected
                else "Verify no scripts/reports reference this path before any future deletion."
            ),
        }
        if hash_files and size < 64 * 1024**2:
            try:
                entry["sha256"] = sha256_file(path)
            except OSError:
                entry["sha256"] = None
        candidates.append(entry)

    if include_epoch_checkpoints:
        runs = root / "outputs" / "runs"
        if runs.is_dir():
            for p in runs.glob("*/checkpoints/epoch_*.pt"):
                add(p, "intermediate epoch checkpoint", "medium")

    if include_pycache:
        for p in root.rglob("__pycache__"):
            if p.is_dir():
                for f in p.rglob("*"):
                    if f.is_file():
                        add(f, "Python bytecode cache", "low")

    # Never mark protected as executable
    reclaimable = sum(
        c["bytes"] for c in candidates if not c["protected"] and c["risk"] != "high"
    )
    return {
        "generated_utc": datetime.now(UTC).isoformat(),
        "root": str(root),
        "read_only": True,
        "auto_delete": False,
        "note": (
            "DRY-RUN ONLY. This manifest must not be executed automatically. "
            "Any future deletion requires explicit user approval, re-hash validation, "
            "and a separate executor that defaults to excluding protected=true rows."
        ),
        "candidates": candidates,
        "n_candidates": len(candidates),
        "n_protected": sum(1 for c in candidates if c["protected"]),
        "estimated_reclaimable_bytes_nonprotected": reclaimable,
        "estimated_reclaimable_gb_nonprotected": round(reclaimable / BYTES_PER_GB, 3),
    }


def prune_epoch_checkpoints(ckpt_dir: Path, max_keep: int) -> list[str]:
    """No-op. The storage guard never deletes checkpoints or other artifacts.

    ``max_keep`` is ignored. ``best_*`` / ``latest.pt`` and ``epoch_*.pt`` are
    left in place. Callers must not treat a non-empty return as authorization
    to unlink files.
    """
    del ckpt_dir, max_keep
    return []
