"""Windows-safe lifecycle for per-epoch native-patch draw memmaps.

Scientific sampling is unchanged; this module only manages disk lifetime so at
most one ``epoch_XXXX_draws.npy`` exists in an active run's draw-store directory.
"""

from __future__ import annotations

import csv
import gc
import json
import logging
import time
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from synthrad_sct.data.patch_padding import DEFAULT_PATCH_SIZE

logger = logging.getLogger(__name__)

DRAW_STORE_GLOB = "epoch_*_draws.npy"
METRICS_CSV_NAME = "train_val_epoch.csv"
METRICS_JSONL_NAME = "train_val_epoch.jsonl"

METRICS_CSV_FIELDS: tuple[str, ...] = (
    "epoch",
    "train_loss_mean",
    "train_l1_mean",
    "train_ssim_mean",
    "train_dense_l1_raw_mean",
    "train_dense_l1_weighted_mean",
    "train_n_dense_mean",
    "native_patch_monitor_mae_hu",
    "native_patch_monitor_ssim",
    "native_patch_bone_diagnostic_bone_mae_hu",
    "native_patch_bone_diagnostic_dense_mae_hu",
    "native_patch_bone_diagnostic_bone_signed_mean_hu",
    "native_patch_bone_diagnostic_bone_precision",
    "native_patch_bone_diagnostic_bone_recall",
    "native_patch_bone_diagnostic_pred_bone_fraction",
    "native_patch_bone_diagnostic_dense_pred_mean_hu",
    "native_patch_bone_diagnostic_pct_patches_with_dense",
    "learning_rate",
    "sampler_digest",
    "draw_store_path",
    "draw_store_sha256_optional",
    "n_draws",
    "n_train_patients",
    "lru_capacity",
    "lru_size",
    "lru_hits",
    "lru_misses",
    "lru_evictions",
    "origin_index_cache_hits",
    "origin_index_cache_misses",
    "origin_index_cache_evictions",
    "elapsed_epoch_sec",
    "metric_label",
    "not_protocol_a",
    "not_protocol_b",
)


class DrawStoreLifecycleError(RuntimeError):
    """Raised when draw-store rotation/cleanup cannot proceed safely."""


def draw_store_filename(epoch: int) -> str:
    return f"epoch_{int(epoch):04d}_draws.npy"


def draw_store_path(store_dir: str | Path, epoch: int) -> Path:
    return Path(store_dir) / draw_store_filename(epoch)


def list_draw_stores(store_dir: str | Path) -> list[Path]:
    root = Path(store_dir)
    if not root.is_dir():
        return []
    return sorted(p for p in root.glob(DRAW_STORE_GLOB) if p.is_file())


def assert_ready_for_new_epoch_store(store_dir: str | Path) -> None:
    """Refuse to create a new store if any prior ``*_draws.npy`` still exists."""
    existing = list_draw_stores(store_dir)
    if existing:
        names = ", ".join(p.name for p in existing)
        raise DrawStoreLifecycleError(
            "Refusing to create a new epoch draw store while prior store(s) remain: "
            f"{names}. A completed store must be deleted after successful epoch "
            "finalization; an incomplete leftover indicates an interrupted epoch "
            "and must be handled before continuing (do not silently accumulate)."
        )


def create_write_memmap(path: str | Path, n_draws: int) -> np.memmap:
    """Allocate a new writeable draw store; path must not already exist."""
    path = Path(path)
    if path.exists():
        raise DrawStoreLifecycleError(f"draw store already exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    assert_ready_for_new_epoch_store(path.parent)
    mm = np.lib.format.open_memmap(
        path,
        mode="w+",
        dtype=np.float32,
        shape=(int(n_draws), 4, DEFAULT_PATCH_SIZE, DEFAULT_PATCH_SIZE),
    )
    return mm


def close_memmap(mm: np.ndarray | None) -> None:
    """Flush and close an np.memmap / mmap-backed ndarray on Windows-safe paths."""
    if mm is None:
        return
    try:
        if hasattr(mm, "flush"):
            mm.flush()
    except Exception as exc:  # noqa: BLE001 — best-effort flush before close
        logger.warning("memmap flush failed: %s", exc)
    # NumPy memmap exposes the underlying mmap as ``_mmap``.
    underlying = getattr(mm, "_mmap", None)
    if underlying is not None:
        try:
            underlying.close()
        except Exception as exc:  # noqa: BLE001
            logger.warning("memmap._mmap.close failed: %s", exc)
        try:
            mm._mmap = None  # type: ignore[attr-defined]
        except Exception:  # noqa: BLE001
            pass
    # Break reference cycles aggressively.
    try:
        mm_base = getattr(mm, "base", None)
        if mm_base is not None and mm_base is not mm:
            u2 = getattr(mm_base, "_mmap", None)
            if u2 is not None:
                try:
                    u2.close()
                except Exception:  # noqa: BLE001
                    pass
    except Exception:  # noqa: BLE001
        pass
    del mm
    gc.collect()


def delete_draw_store_file(path: str | Path, *, retries: int = 8, delay_sec: float = 0.05) -> None:
    """Delete a draw-store file after handles are released; verify absence."""
    path = Path(path)
    if not path.exists():
        return
    last_err: Exception | None = None
    for attempt in range(max(1, int(retries))):
        gc.collect()
        try:
            path.unlink()
            if not path.exists():
                return
            last_err = DrawStoreLifecycleError(f"unlink reported success but file remains: {path}")
        except OSError as exc:
            last_err = exc
            time.sleep(float(delay_sec) * (attempt + 1))
    raise DrawStoreLifecycleError(
        f"Failed to delete draw store {path} after releasing references "
        f"(Windows may still hold a mapping). Last error: {last_err}"
    )


def release_dataset_draw_store(dataset: Any) -> Path | None:
    """Close dataset-owned memmap and clear PatchDraw store paths. Returns store path if any."""
    store_path = getattr(dataset, "draw_store_path", None)
    close_fn = getattr(dataset, "close_draw_store", None)
    if callable(close_fn):
        close_fn()
    else:
        # Fallback: clear store_path on draws and drop attrs.
        draws = getattr(dataset, "draws", None)
        if draws is not None:
            for d in draws:
                if hasattr(d, "store_path"):
                    d.store_path = None
                    d.store_index = -1
        mm = getattr(dataset, "_store_mm", None)
        if mm is not None:
            close_memmap(mm)
            try:
                dataset._store_mm = None
            except Exception:  # noqa: BLE001
                pass
    gc.collect()
    return Path(store_path) if store_path else None


def finalize_completed_epoch_draw_store(
    *,
    store_path: str | Path | None,
    dataset: Any | None,
    loader: Any | None = None,
) -> None:
    """After a successful epoch: drop loader/dataset refs, close mmap, delete file.

    Call only after train batches, validation, durable metrics, and checkpoints
    have completed. Does nothing if ``store_path`` is None (in-memory draws).
    """
    if store_path is None:
        return
    path = Path(store_path)

    # Drop DataLoader first (may hold worker refs; num_workers should be 0).
    if loader is not None:
        try:
            # PyTorch DataLoader has no close(); break cycles explicitly.
            if hasattr(loader, "_iterator"):
                loader._iterator = None  # type: ignore[attr-defined]
        except Exception:  # noqa: BLE001
            pass
        del loader
        gc.collect()

    if dataset is not None:
        release_dataset_draw_store(dataset)
        del dataset
        gc.collect()

    if not path.exists():
        # Already gone — treat as success (idempotent cleanup).
        return

    delete_draw_store_file(path)
    remaining = list_draw_stores(path.parent)
    if remaining:
        raise DrawStoreLifecycleError(
            "Draw-store cleanup incomplete; remaining files: "
            + ", ".join(p.name for p in remaining)
        )


def metrics_dir(run_dir: str | Path) -> Path:
    d = Path(run_dir) / "metrics"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _existing_metric_epochs(csv_path: Path) -> set[int]:
    if not csv_path.is_file():
        return set()
    out: set[int] = set()
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                out.add(int(row["epoch"]))
            except (KeyError, TypeError, ValueError):
                continue
    return out


def append_epoch_metrics(run_dir: str | Path, record: dict[str, Any]) -> dict[str, Path]:
    """Append one completed-epoch record to CSV and JSONL (idempotent per epoch)."""
    if "epoch" not in record:
        raise ValueError("metrics record requires 'epoch'")
    epoch = int(record["epoch"])
    mdir = metrics_dir(run_dir)
    csv_path = mdir / METRICS_CSV_NAME
    jsonl_path = mdir / METRICS_JSONL_NAME

    # Normalize / fill defaults for schema stability.
    row = {k: record.get(k, "") for k in METRICS_CSV_FIELDS}
    row["epoch"] = epoch
    row.setdefault("metric_label", "native_patch_monitor")
    row.setdefault("not_protocol_a", True)
    row.setdefault("not_protocol_b", True)

    existing = _existing_metric_epochs(csv_path)
    if epoch in existing:
        logger.info("Skipping duplicate metrics append for epoch %s", epoch)
        return {"csv": csv_path, "jsonl": jsonl_path}

    write_header = not csv_path.is_file()
    with csv_path.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(METRICS_CSV_FIELDS))
        if write_header:
            writer.writeheader()
        writer.writerow(row)
        f.flush()

    with jsonl_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, default=str) + "\n")
        f.flush()

    return {"csv": csv_path, "jsonl": jsonl_path}


def read_metric_epochs(run_dir: str | Path) -> list[int]:
    csv_path = Path(run_dir) / "metrics" / METRICS_CSV_NAME
    return sorted(_existing_metric_epochs(csv_path))
