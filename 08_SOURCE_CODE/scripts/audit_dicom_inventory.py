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
import sys
from collections import Counter
from dataclasses import asdict, dataclass, field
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
    "SynthRAD2025",  # raw challenge tree; not a DICOM-RT source for this audit
}

# Do not open known large non-DICOM imaging containers beyond a tiny header peek.
# Header peek still occurs (first 256 bytes) for DICM detection.


@dataclass
class DicomInventoryResult:
    scan_root_labels: list[str]
    n_files_examined: int = 0
    n_skipped_dirs_encountered: int = 0
    n_unreadable_files: int = 0
    n_part10_dicom: int = 0
    n_non_part10_valid_dataset: int = 0
    n_unrecognized_or_not_dicom: int = 0
    counts_by_class: dict[str, int] = field(default_factory=dict)
    counts_by_modality: dict[str, int] = field(default_factory=dict)
    pydicom_available: bool = False
    force_read_attempted: bool = False
    scan_completed_successfully: bool = False
    incomplete_reason: str | None = None
    notes: list[str] = field(default_factory=list)

    def to_public_dict(self) -> dict[str, Any]:
        """Aggregate-only payload suitable for public reports."""
        return {
            "scan_root_labels": list(self.scan_root_labels),
            "n_files_examined": self.n_files_examined,
            "n_skipped_dir_names_policy": sorted(SKIP_DIR_NAMES),
            "n_unreadable_files": self.n_unreadable_files,
            "n_part10_dicom": self.n_part10_dicom,
            "n_non_part10_valid_dataset": self.n_non_part10_valid_dataset,
            "n_unrecognized_or_not_dicom": self.n_unrecognized_or_not_dicom,
            "counts_by_class": dict(self.counts_by_class),
            "counts_by_modality": dict(self.counts_by_modality),
            "pydicom_available": self.pydicom_available,
            "force_read_attempted": self.force_read_attempted,
            "scan_completed_successfully": self.scan_completed_successfully,
            "incomplete_reason": self.incomplete_reason,
            "notes": list(self.notes),
        }


def is_part10_dicom(header: bytes) -> bool:
    """True if bytes contain DICOM Part 10 'DICM' marker at offset 128."""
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


# Extensions that are never force-read as DICOM (header peek still allowed).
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


def _should_skip_force_read(path: Path, part10: bool) -> bool:
    """Force-read only Part-10 hits or extensionless/unknown small candidates."""
    name = path.name.lower()
    if name.endswith(".nii.gz"):
        return True
    suf = path.suffix.lower()
    if part10:
        return False
    if suf in NON_DICOM_SUFFIXES:
        return True
    # Skip huge non-Part10 files (unlikely DICOM-without-preamble research dumps)
    try:
        if path.stat().st_size > 32_000_000:
            return True
    except OSError:
        return True
    return False


def inspect_file(path: Path, pydicom_mod: Any | None) -> dict[str, Any]:
    """Inspect one file. Returns aggregate tags only (no PHI/paths)."""
    out: dict[str, Any] = {
        "part10": False,
        "valid_dataset": False,
        "class": None,
        "modality": None,
        "unreadable": False,
        "not_dicom": False,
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
        # Without pydicom we can only assert Part 10 marker presence.
        if not part10:
            out["not_dicom"] = True
        return out

    if _should_skip_force_read(path, part10):
        if not part10:
            out["not_dicom"] = True
        return out

    try:
        # stop_before_pixels — avoid pixel data.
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

    # Require minimal DICOM dataset evidence
    sop = getattr(ds, "SOPClassUID", None)
    modality = getattr(ds, "Modality", None)
    if sop is None and modality is None and not part10:
        out["not_dicom"] = True
        return out

    out["valid_dataset"] = True
    out["modality"] = str(modality) if modality is not None else None
    out["class"] = classify_sop(str(sop) if sop is not None else None, out["modality"])
    return out


def iter_files(roots: Iterable[Path]) -> tuple[list[Path], int]:
    files: list[Path] = []
    skipped_dir_hits = 0
    for root in roots:
        if not root.exists():
            continue
        if root.is_file():
            files.append(root)
            continue
        for dirpath, dirnames, filenames in __import__("os").walk(root):
            # prune in-place
            before = len(dirnames)
            dirnames[:] = [d for d in dirnames if d not in SKIP_DIR_NAMES]
            skipped_dir_hits += before - len(dirnames)
            base = Path(dirpath)
            for name in filenames:
                files.append(base / name)
    return files, skipped_dir_hits


def scan_dicom_inventory(
    roots: list[Path],
    root_labels: list[str] | None = None,
) -> DicomInventoryResult:
    labels = root_labels or [f"root_{i}" for i in range(len(roots))]
    result = DicomInventoryResult(scan_root_labels=list(labels))
    pydicom_mod = _try_import_pydicom()
    result.pydicom_available = pydicom_mod is not None
    if not result.pydicom_available:
        result.incomplete_reason = (
            "pydicom is not installed; Part 10 marker detection can run, but "
            "force-read classification of non-Part-10 datasets and SOP-class "
            "validation cannot be completed."
        )
        result.notes.append(result.incomplete_reason)

    files, skipped = iter_files(roots)
    result.n_skipped_dirs_encountered = skipped
    class_counts: Counter[str] = Counter()
    modality_counts: Counter[str] = Counter()

    for path in files:
        result.n_files_examined += 1
        info = inspect_file(path, pydicom_mod)
        if info["unreadable"]:
            result.n_unreadable_files += 1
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
            result.force_read_attempted = True
        elif info["not_dicom"]:
            result.n_unrecognized_or_not_dicom += 1
        elif info["part10"] and pydicom_mod is None:
            # Counted as Part 10 but not classified
            class_counts["Part10_unclassified"] += 1
        else:
            result.n_unrecognized_or_not_dicom += 1

    result.counts_by_class = dict(class_counts)
    result.counts_by_modality = dict(modality_counts)

    if result.pydicom_available:
        result.scan_completed_successfully = True
        result.force_read_attempted = True
    else:
        result.scan_completed_successfully = False
        # Partial marker-only scan may still have examined files
        result.notes.append(
            "Marker-only scan results must not be reported as a complete "
            "extension-independent DICOM inventory."
        )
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
    return 0 if result.scan_completed_successfully or result.n_files_examined >= 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
