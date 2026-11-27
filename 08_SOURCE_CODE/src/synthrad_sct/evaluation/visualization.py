"""Publication-oriented MRI / CT / sCT / error visualizations."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from synthrad_sct.constants import DEFAULT_CT_WINDOW_LEVEL, DEFAULT_CT_WINDOW_WIDTH


def ct_window_bounds(
    level: float = DEFAULT_CT_WINDOW_LEVEL,
    width: float = DEFAULT_CT_WINDOW_WIDTH,
) -> tuple[float, float]:
    """Return ``(low_hu, high_hu)`` for a window/level pair."""
    if width <= 0:
        raise ValueError(f"window width must be positive, got {width}")
    return level - width / 2.0, level + width / 2.0


def apply_ct_window(
    ct_hu: np.ndarray,
    level: float = DEFAULT_CT_WINDOW_LEVEL,
    width: float = DEFAULT_CT_WINDOW_WIDTH,
) -> np.ndarray:
    """Clip HU to a display window (still HU units). Prefer :func:`ct_hu_to_display`.

    Display / debugging only — never for metric computation.
    """
    low, high = ct_window_bounds(level, width)
    return np.clip(np.asarray(ct_hu, dtype=np.float64), low, high)


def ct_hu_to_display(
    ct_hu: np.ndarray,
    level: float = DEFAULT_CT_WINDOW_LEVEL,
    width: float = DEFAULT_CT_WINDOW_WIDTH,
) -> np.ndarray:
    """Map HU to ``[0, 1]`` with a fixed window (``low`` → 0, ``high`` → 1).

    Input must already be in HU; no denormalization is performed. Returns a new
    array and never modifies ``ct_hu``. Display only — never for metrics.
    """
    low, high = ct_window_bounds(level, width)
    return (np.clip(np.asarray(ct_hu, dtype=np.float64), low, high) - low) / (high - low)


def save_error_panel(
    mr: np.ndarray,
    gt: np.ndarray,
    pred: np.ndarray,
    error: np.ndarray,
    path: str | Path,
    *,
    patient_id: str = "",
    slice_index: int | None = None,
    ct_level: float = DEFAULT_CT_WINDOW_LEVEL,
    ct_width: float = DEFAULT_CT_WINDOW_WIDTH,
    error_vmax: float | None = None,
) -> None:
    """MRI | GT CT | sCT | absolute error (HU) panel.

    CT/sCT panels use :func:`ct_hu_to_display` (display copy only). Inputs ``gt``
    and ``pred`` must already be HU; MRI is shown without CT windowing.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    gt_disp = ct_hu_to_display(gt, ct_level, ct_width)
    pred_disp = ct_hu_to_display(pred, ct_level, ct_width)
    vmax = float(error_vmax if error_vmax is not None else max(float(np.percentile(error, 99)), 1.0))
    low, high = ct_window_bounds(ct_level, ct_width)

    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    axes[0].imshow(mr, cmap="gray", aspect="equal")
    axes[0].set_title("MRI")
    im1 = axes[1].imshow(gt_disp, cmap="gray", aspect="equal", vmin=0.0, vmax=1.0)
    axes[1].set_title(f"Ground-truth CT (W/L {ct_width:.0f}/{ct_level:.0f})")
    axes[2].imshow(pred_disp, cmap="gray", aspect="equal", vmin=0.0, vmax=1.0)
    axes[2].set_title("Synthetic CT (sCT)")
    im3 = axes[3].imshow(error, cmap="magma", aspect="equal", vmin=0, vmax=vmax)
    axes[3].set_title("Spatial error |CT−sCT| (HU)")
    for ax in axes:
        ax.axis("off")
    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04, label=f"display [{low:.0f},{high:.0f}] HU → [0,1]")
    fig.colorbar(im3, ax=axes[3], fraction=0.046, pad=0.04, label="|error| HU")
    title = "Ground-truth-based spatial error analysis"
    if patient_id:
        title += f" | {patient_id}"
    if slice_index is not None:
        title += f" | slice {slice_index}"
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_triptych(
    mr: np.ndarray,
    gt: np.ndarray,
    pred: np.ndarray,
    path: str | Path,
    *,
    patient_id: str = "",
    slice_index: int | None = None,
    ct_level: float = DEFAULT_CT_WINDOW_LEVEL,
    ct_width: float = DEFAULT_CT_WINDOW_WIDTH,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    gt_disp = ct_hu_to_display(gt, ct_level, ct_width)
    pred_disp = ct_hu_to_display(pred, ct_level, ct_width)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(mr, cmap="gray", aspect="equal")
    axes[0].set_title("MRI")
    axes[1].imshow(gt_disp, cmap="gray", aspect="equal", vmin=0.0, vmax=1.0)
    axes[1].set_title(f"Ground-truth CT (W/L {ct_width:.0f}/{ct_level:.0f})")
    axes[2].imshow(pred_disp, cmap="gray", aspect="equal", vmin=0.0, vmax=1.0)
    axes[2].set_title(f"Synthetic CT (W/L {ct_width:.0f}/{ct_level:.0f})")
    for ax in axes:
        ax.axis("off")
    title = "MRI / CT / sCT"
    if patient_id:
        title += f" | {patient_id}"
    if slice_index is not None:
        title += f" | slice {slice_index}"
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_mri_sct_pair(
    mr: np.ndarray,
    pred: np.ndarray,
    path: str | Path,
    *,
    patient_id: str = "",
    slice_index: int | None = None,
    ct_level: float = DEFAULT_CT_WINDOW_LEVEL,
    ct_width: float = DEFAULT_CT_WINDOW_WIDTH,
) -> None:
    """MRI-only inference visualization (no error map — no ground-truth CT)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pred_disp = ct_hu_to_display(pred, ct_level, ct_width)
    fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    axes[0].imshow(mr, cmap="gray", aspect="equal")
    axes[0].set_title("MRI")
    axes[1].imshow(pred_disp, cmap="gray", aspect="equal", vmin=0.0, vmax=1.0)
    axes[1].set_title(f"Synthetic CT (W/L {ct_width:.0f}/{ct_level:.0f})")
    for ax in axes:
        ax.axis("off")
    title = "MRI-only inference (no ground-truth error map)"
    if patient_id:
        title += f" | {patient_id}"
    if slice_index is not None:
        title += f" | slice {slice_index}"
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_metric_curves(history: dict[str, list[float]], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 4))
    for name, values in history.items():
        ax.plot(values, label=name)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Value")
    ax.legend()
    ax.set_title("Training / validation curves")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_patient_metric_distribution(values: list[float], path: str | Path, metric_name: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(values, bins=min(20, max(5, len(values))), color="#334155", edgecolor="white")
    ax.set_xlabel(metric_name)
    ax.set_ylabel("Patients")
    ax.set_title(f"Patient-level {metric_name} distribution")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def export_film_slice(
    ct_hu: np.ndarray,
    path: str | Path,
    *,
    label: str,
    patient_id: str,
    slice_index: int,
    ct_level: float = DEFAULT_CT_WINDOW_LEVEL,
    ct_width: float = DEFAULT_CT_WINDOW_WIDTH,
) -> None:
    """Export a single windowed CT/sCT slice for radiology-film-style hard copy."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    disp = ct_hu_to_display(ct_hu, ct_level, ct_width)
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(disp, cmap="gray", aspect="equal", vmin=0.0, vmax=1.0)
    ax.axis("off")
    ax.set_title(f"{label} | {patient_id} | slice {slice_index} | W/L {ct_width:.0f}/{ct_level:.0f}")
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
