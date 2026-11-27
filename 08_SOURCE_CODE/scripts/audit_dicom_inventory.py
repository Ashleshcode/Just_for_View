#!/usr/bin/env python3
"""Extension-independent DICOM inventory scanner (aggregate counts only).

Public-archive safety rules:
- Never emit patient names, IDs, UIDs, filenames, or directory paths.
- Scan roots are accepted as filesystem paths for execution, but reports use
  sanitised labels only.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

# SOP Class UIDs (DICOM standard)
SOP_RTSTRUCT = "1.2.840.10008.5.1.4.1.1.481.3"
SOP_RTPLAN = "1.2.840.10008.5.1.4.1.1.481.5"
SOP_RTDOSE = "1.2.840.10008.5.1.4.1.1.481.2"
SOP_REG = "1.2.840.10008.5.1.4.1.1.66.1"

SKIP_DIR_NAMES = {
    ".git",
    ".venv",
    "venv",
    "node_modules",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    "site-packages",
    "checkpoints",
    "native_volume_cache",
    ".venv_audit_site",
    "3D Slicer 5.12.4",
    "SynthRAD2025",
}

NON_DICOM_SUFFIXES = {
    ".mha",
    ".mhd",
    ".nii",
    ".nrrd",
    ".pt",
    ".pth",
    ".ckpt",
    ".onnx",
    ".safetensors",
    ".npy",
    ".npz",
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".bmp",
    ".tif",
    ".tiff",
    ".pdf",
    ".svg",
    ".mp4",
    ".avi",
    ".py",
    ".pyc",
    ".md",
    ".txt",
    ".csv",
    ".tsv",
    ".json",
    ".yaml",
    ".yml",
    ".toml",
    ".html",
    ".css",
    ".js",
    ".ts",
    ".lock",
    ".log",
    ".zip",
    ".7z",
    ".rar",
    ".gz",
    ".whl",
    ".exe",
    ".dll",
    ".pyd",
    ".so",
    ".git",
}

MAX_NON_PART10_FORCE_BYTES = 32_000_000


@dataclass
class DicomInventoryResult:
    scan_root_labels: list[str]
    n_roots_requested: int = 0
    n_roots_present: int = 0
    n_roots_missing: int = 0
    missing_root_labels: list[str] = field(default_factory=list)
    n_files_examined: int = 0
    n_skipped_dirs_encountered: int = 0
    n_traversal_errors: int = 0
    traversal_error_kinds: dict[str, int] = field(default_factory=dict)
    n_unreadable_files: int = 0
    n_part10_dicom: int = 0
    n_non_part10_valid_dataset: int = 0
    n_unrecognized_or_not_dicom: int = 0
    n_skipped_by_extension_policy: int = 0
    n_skipped_by_size_policy: int = 0
    counts_by_class: dict[str, int] = field(default_factory=dict)
    counts_by_modality: dict[str, int] = field(default_factory=dict)
    pydicom_available: bool = False
    force_read_attempted: bool = False
    n_force_reads_attempted: int = 0
    scan_completed_successfully: bool = False
    incomplete_reason: str | None = None
    notes: list[str] = field(default_factory=list)

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "scan_root_labels": list(self.scan_root_labels),
            "n_roots_requested": self.n_roots_requested,
            "n_roots_present": self.n_roots_present,
            "n_roots_missing": self.n_roots_missing,
            "missing_root_labels": list(self.missing_root_labels),
            "n_files_examined": self.n_files_examined,
            "n_skipped_dir_names_policy": sorted(SKIP_DIR_NAMES),
            "n_skipped_dirs_encountered": self.n_skipped_dirs_encountered,
            "n_traversal_errors": self.n_traversal_errors,
            "traversal_error_kinds": dict(self.traversal_error_kinds),
            "n_unreadable_files": self.n_unreadable_files,
            "n_part10_dicom": self.n_part10_dicom,
            "n_non_part10_valid_dataset": self.n_non_part10_valid_dataset,
            "n_unrecognized_or_not_dicom": self.n_unrecognized_or_not_dicom,
            "n_skipped_by_extension_policy": self.n_skipped_by_extension_policy,
            "n_skipped_by_size_policy": self.n_skipped_by_size_policy,
            "counts_by_class": dict(self.counts_by_class),
            "counts_by_modality": dict(self.counts_by_modality),
            "pydicom_available": self.pydicom_available,
            "force_read_attempted": self.force_read_attempted,
            "n_force_reads_attempted": self.n_force_reads_attempted,
            "scan_completed_successfully": self.scan_completed_successfully,
            "incomplete_reason": self.incomplete_reason,
            "notes": list(self.notes),
        }


def is_part10_dicom(header: bytes) -> bool:
    return len(header) >= 132 and header[128:132] == b"DICM"


def classify_sop(sop_class_uid: str | None, modality: str | None) -> str:
    if sop_class_uid == SOP_RTSTRUCT or modality == "RTSTRUCT":
        return "RTSTRUCT"
    if sop_class_uid == SOP_RTPLAN or modality == "RTPLAN":
        return "RTPLAN"
    if sop_class_uid == SOP_RTDOSE or modality == "RTDOSE":
        return "RTDOSE"
    if sop_class_uid == SOP_REG or (modality or "").upper() in {"REG", "SPATIAL REGISTRATION"}:
        return "SpatialRegistration"
    return "OtherDICOM"


def _try_import_pydicom():
    try:
        import pydicom  # type: ignore

        return pydicom
    except Exception:
        return None


def _policy_skip_reason(path: Path, part10: bool) -> str | None:
    """Return skip reason for force-read eligibility; None if eligible."""
    name = path.name.lower()
    if name.endswith(".nii.gz"):
        return "extension_policy"
    suf = path.suffix.lower()
    if part10:
        return None
    if suf in NON_DICOM_SUFFIXES:
        return "extension_policy"
    try:
        if path.stat().st_size > MAX_NON_PART10_FORCE_BYTES:
            return "size_policy"
    except OSError:
        return "size_policy"
    return None


def inspect_file(path: Path, pydicom_mod: Any | None) -> dict[str, Any]:
    """Inspect one file. Aggregate tags only (no PHI/paths)."""
    out: dict[str, Any] = {
        "part10": False,
        "valid_dataset": False,
        "class": None,
        "modality": None,
        "unreadable": False,
        "not_dicom": False,
        "skip_reason": None,
        "force_read_attempted": False,
    }
    try:
        with path.open("rb") as f:
            header = f.read(256)
    except OSError:
        out["unreadable"] = True
        return out

    part10 = is_part10_dicom(header)
    out["part10"] = part10

    if pydicom_mod is None:
        if not part10:
            out["not_dicom"] = True
        return out

    skip = _policy_skip_reason(path, part10)
    if skip is not None:
        out["skip_reason"] = skip
        return out

    out["force_read_attempted"] = True
    try:
        ds = pydicom_mod.dcmread(
            str(path),
            force=True,
            stop_before_pixels=True,
        )
    except Exception:
        if part10:
            out["unreadable"] = True
        else:
            out["not_dicom"] = True
        return out

    sop = getattr(ds, "SOPClassUID", None)
    modality = getattr(ds, "Modality", None)
    if sop is None and modality is None and not part10:
        out["not_dicom"] = True
        return out

    out["valid_dataset"] = True
    out["modality"] = str(modality) if modality is not None else None
    out["class"] = classify_sop(str(sop) if sop is not None else None, out["modality"])
    return out


def iter_files(
    roots: list[Path],
    labels: list[str],
) -> tuple[list[Path], int, list[str], int, dict[str, int]]:
    """Walk roots. Returns files, skipped_dir_hits, missing_labels, n_trav_err, err_kinds."""
    files: list[Path] = []
    skipped_dir_hits = 0
    missing_labels: list[str] = []
    n_trav_err = 0
    err_kinds: Counter[str] = Counter()

    for root, label in zip(roots, labels):
        if not root.exists():
            missing_labels.append(label)
            continue
        if root.is_file():
            files.append(root)
            continue
        def _onerror(err: OSError) -> None:
            nonlocal n_trav_err
            n_trav_err += 1
            err_kinds[type(err).__name__] += 1

        try:
            for dirpath, dirnames, filenames in os.walk(root, onerror=_onerror):
                before = len(dirnames)
                dirnames[:] = [d for d in dirnames if d not in SKIP_DIR_NAMES]
                skipped_dir_hits += before - len(dirnames)
                base = Path(dirpath)
                for name in filenames:
                    files.append(base / name)
        except OSError as e:
            n_trav_err += 1
            err_kinds[type(e).__name__] += 1

    return files, skipped_dir_hits, missing_labels, n_trav_err, dict(err_kinds)


def scan_dicom_inventory(
    roots: list[Path],
    root_labels: list[str] | None = None,
) -> DicomInventoryResult:
    if root_labels is None:
        labels = [f"root_{i}" for i in range(len(roots))]
    else:
        labels = list(root_labels)
    if len(labels) != len(roots):
        raise ValueError("root_labels length must match roots length")

    result = DicomInventoryResult(scan_root_labels=labels)
    result.n_roots_requested = len(roots)

    pydicom_mod = _try_import_pydicom()
    result.pydicom_available = pydicom_mod is not None
    if not result.pydicom_available:
        result.notes.append(
            "pydicom is not installed; Part 10 marker detection can run, but "
            "force-read classification cannot be completed."
        )

    files, skipped, missing, n_trav, err_kinds = iter_files(roots, labels)
    result.n_skipped_dirs_encountered = skipped
    result.missing_root_labels = missing
    result.n_roots_missing = len(missing)
    result.n_roots_present = result.n_roots_requested - result.n_roots_missing
    result.n_traversal_errors = n_trav
    result.traversal_error_kinds = err_kinds

    if missing:
        result.notes.append(
            f"{len(missing)} requested scan root(s) were missing "
            f"(labels only): {', '.join(missing)}"
        )
    if n_trav:
        result.notes.append(
            f"{n_trav} traversal error(s) occurred; kinds recorded without paths."
        )

    class_counts: Counter[str] = Counter()
    modality_counts: Counter[str] = Counter()

    for path in files:
        result.n_files_examined += 1
        info = inspect_file(path, pydicom_mod)
        if info["force_read_attempted"]:
            result.force_read_attempted = True
            result.n_force_reads_attempted += 1
        if info["unreadable"]:
            result.n_unreadable_files += 1
            continue
        if info["skip_reason"] == "extension_policy":
            result.n_skipped_by_extension_policy += 1
            continue
        if info["skip_reason"] == "size_policy":
            result.n_skipped_by_size_policy += 1
            continue
        if info["part10"]:
            result.n_part10_dicom += 1
        if info["valid_dataset"]:
            if not info["part10"]:
                result.n_non_part10_valid_dataset += 1
            if info["class"]:
                class_counts[info["class"]] += 1
            if info["modality"]:
                modality_counts[str(info["modality"])] += 1
        elif info["not_dicom"]:
            result.n_unrecognized_or_not_dicom += 1
        elif info["part10"] and pydicom_mod is None:
            class_counts["Part10_unclassified"] += 1
        else:
            result.n_unrecognized_or_not_dicom += 1

    result.counts_by_class = dict(class_counts)
    result.counts_by_modality = dict(modality_counts)

    # Completion requires: all roots present, no traversal errors, and either
    # (a) pydicom available for full classification, or (b) marker-only with
    # explicit incomplete_reason (never marked successful).
    incomplete: list[str] = []
    if result.n_roots_missing:
        incomplete.append("one_or_more_scan_roots_missing")
    if result.n_traversal_errors:
        incomplete.append("traversal_errors_occurred")
    if not result.pydicom_available:
        incomplete.append("pydicom_unavailable")

    if incomplete:
        result.scan_completed_successfully = False
        result.incomplete_reason = ";".join(incomplete)
        if not result.pydicom_available:
            result.notes.append(
                "Marker-only results must not be reported as a complete "
                "extension-independent DICOM inventory."
            )
    else:
        result.scan_completed_successfully = True
        result.incomplete_reason = None

    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        action="append",
        dest="roots",
        required=True,
        help="Filesystem scan root (repeatable). Not printed in public mode.",
    )
    parser.add_argument(
        "--label",
        action="append",
        dest="labels",
        default=None,
        help="Sanitised public label for each --root (repeatable, same order).",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to write aggregate JSON (no PHI/paths).",
    )
    args = parser.parse_args(argv)
    roots = [Path(r) for r in args.roots]
    labels = args.labels
    if labels is not None and len(labels) != len(roots):
        print("error: --label count must match --root count", file=sys.stderr)
        return 2
    result = scan_dicom_inventory(roots, labels)
    payload = result.to_public_dict()
    text = json.dumps(payload, indent=2, sort_keys=True)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if result.scan_completed_successfully else 1


if __name__ == "__main__":
    raise SystemExit(main())
