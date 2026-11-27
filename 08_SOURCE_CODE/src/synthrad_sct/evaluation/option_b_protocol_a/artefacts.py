"""Versioned Protocol A artefact writers (atomic, unique directories)."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Mapping

import pandas as pd

from synthrad_sct.evaluation.option_b_protocol_a.constants import ARTEFACT_SCHEMA_VERSION
from synthrad_sct.evaluation.option_b_protocol_a.safety import ProtocolAEvalSafetyError


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path: Path, obj: Mapping[str, Any] | list[Any]) -> str:
    text = json.dumps(obj, indent=2, sort_keys=True, default=str)
    _atomic_write_text(path, text + "\n")
    return sha256_file(path)


def write_patient_table(path: Path, df: pd.DataFrame) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)
    return sha256_file(path)


def create_unique_output_dir(root: Path, stem: str) -> Path:
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    candidate = root / stem
    if not candidate.exists():
        candidate.mkdir(parents=False)
        return candidate
    raise ProtocolAEvalSafetyError(f"output directory collision (refuse overwrite): {candidate}")


def write_artefact_bundle(
    out_dir: Path,
    *,
    patient_df: pd.DataFrame,
    cohort_summary: Mapping[str, Any],
    paired_effects: Mapping[str, Any] | None,
    g4_result: Mapping[str, Any] | None,
    g5_input: Mapping[str, Any] | None,
    g5_decision: Mapping[str, Any] | None,
    provenance: Mapping[str, Any],
    report_md: str,
    high_hu_support: Mapping[str, Any] | None = None,
    pairwise_common_support_df: pd.DataFrame | None = None,
    three_way_common_support_df: pd.DataFrame | None = None,
) -> dict[str, str]:
    """Write the stable artefact set; returns path→sha256."""
    out_dir = Path(out_dir)
    if not out_dir.is_dir():
        raise ProtocolAEvalSafetyError(f"output dir missing: {out_dir}")
    hashes: dict[str, str] = {}
    meta = {"schema": ARTEFACT_SCHEMA_VERSION}
    hashes["patient_metrics.csv"] = write_patient_table(out_dir / "patient_metrics.csv", patient_df)
    hashes["cohort_summary.json"] = write_json(
        out_dir / "cohort_summary.json", {**meta, **dict(cohort_summary)}
    )
    if paired_effects is not None:
        hashes["paired_effects.json"] = write_json(
            out_dir / "paired_effects.json", {**meta, **dict(paired_effects)}
        )
    if g4_result is not None:
        hashes["g4_warning.json"] = write_json(out_dir / "g4_warning.json", dict(g4_result))
        _atomic_write_text(
            out_dir / "g4_warning.md",
            f"# G4 warning (documentation only)\n\n"
            f"status={g4_result.get('overall_status')}\n"
            f"combined_warning={g4_result.get('combined_warning')}\n"
            f"hard_fail={g4_result.get('hard_fail')}\n"
            f"controls_c_gate={g4_result.get('controls_c_gate')}\n",
        )
        hashes["g4_warning.md"] = sha256_file(out_dir / "g4_warning.md")
    if high_hu_support is not None:
        hashes["high_hu_support.json"] = write_json(
            out_dir / "high_hu_support.json", dict(high_hu_support)
        )
    if pairwise_common_support_df is not None:
        # PRIMARY: candidate ∩ M0_101 pairwise detected-bone support.
        hashes["common_support_pairwise_primary.csv"] = write_patient_table(
            out_dir / "common_support_pairwise_primary.csv", pairwise_common_support_df
        )
    if three_way_common_support_df is not None:
        # SUPPLEMENTARY: M0_101 ∩ A ∩ B (all-three). Never the primary comparison.
        hashes["common_support_all_three_supplementary.csv"] = write_patient_table(
            out_dir / "common_support_all_three_supplementary.csv", three_way_common_support_df
        )
    if g5_input is not None:
        hashes["g5_input.json"] = write_json(out_dir / "g5_input.json", dict(g5_input))
    if g5_decision is not None:
        hashes["g5_decision.json"] = write_json(out_dir / "g5_decision.json", dict(g5_decision))
        _atomic_write_text(
            out_dir / "g5_decision.md",
            f"# G5 decision\n\n"
            f"a_full_pass={g5_decision.get('a_full_pass')}\n"
            f"b_full_pass={g5_decision.get('b_full_pass')}\n"
            f"intensity_signal_b_status={g5_decision.get('intensity_signal_b_status')}\n"
            f"c_gate={g5_decision.get('c_gate')}\n"
            f"promotion={g5_decision.get('promotion')}\n",
        )
        hashes["g5_decision.md"] = sha256_file(out_dir / "g5_decision.md")
    prov = dict(provenance)
    prov["artefact_hashes"] = hashes
    hashes["provenance_manifest.json"] = write_json(out_dir / "provenance_manifest.json", prov)
    _atomic_write_text(out_dir / "REPORT.md", report_md)
    hashes["REPORT.md"] = sha256_file(out_dir / "REPORT.md")
    return hashes
