"""Tests for public-archive safety auditor (synthetic fixtures only)."""
from __future__ import annotations

import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
AUDIT = SCRIPTS / "audit_public_safety.py"


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _write_manifest(root: Path, files: list[Path]) -> None:
    idx = root / "09_ARCHIVE_INDEX"
    idx.mkdir(parents=True, exist_ok=True)
    rows = []
    for p in files:
        rel = p.relative_to(root).as_posix()
        b = p.read_bytes()
        rows.append(
            {
                "public_relative_path": rel,
                "description": "t",
                "source_worktree": "T",
                "original_project_relative_path": "t",
                "sha256": hashlib.sha256(b).hexdigest(),
                "category": "t",
                "sanitisation_or_transformation": "no",
                "bytes": str(len(b)),
            }
        )
    man = idx / "FILE_MANIFEST.csv"
    with man.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    (idx / "FILE_MANIFEST.sha256.txt").write_text(_sha(man) + "\n", encoding="utf-8")


def test_safety_passes_clean_tree(tmp_path: Path):
    (tmp_path / "README.md").write_text("# T\n\nSee [x](ok.md)\n", encoding="utf-8")
    (tmp_path / "ok.md").write_text("ok\n", encoding="utf-8")
    (tmp_path / "t.csv").write_text("split,center,n_cases\ntrain,A,1\n", encoding="utf-8")
    _write_manifest(tmp_path, [tmp_path / "README.md", tmp_path / "ok.md", tmp_path / "t.csv"])
    proc = subprocess.run(
        [sys.executable, str(AUDIT), str(tmp_path)],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    report = json.loads((tmp_path / "09_ARCHIVE_INDEX" / "SAFETY_AUDIT_REPORT.json").read_text())
    assert report["passed"] is True
    assert report.get("audit_finished") is True


def test_safety_fails_on_anon_id_column(tmp_path: Path):
    (tmp_path / "README.md").write_text("# T\n", encoding="utf-8")
    bad = tmp_path / "bad.csv"
    bad.write_text("anon_id,split\nx,train\n", encoding="utf-8")
    _write_manifest(tmp_path, [tmp_path / "README.md", bad])
    proc = subprocess.run(
        [sys.executable, str(AUDIT), str(tmp_path)],
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0
    report = json.loads((tmp_path / "09_ARCHIVE_INDEX" / "SAFETY_AUDIT_REPORT.json").read_text())
    assert report["passed"] is False
    assert any("ID_COLUMN" in f for f in report["fails"])


def test_safety_fails_closed_on_hash_mismatch(tmp_path: Path):
    (tmp_path / "README.md").write_text("# T\n", encoding="utf-8")
    _write_manifest(tmp_path, [tmp_path / "README.md"])
    man = tmp_path / "09_ARCHIVE_INDEX" / "FILE_MANIFEST.csv"
    rows = list(csv.DictReader(man.open(encoding="utf-8")))
    rows[0]["sha256"] = "0" * 64
    with man.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    (tmp_path / "09_ARCHIVE_INDEX" / "FILE_MANIFEST.sha256.txt").write_text(
        _sha(man) + "\n", encoding="utf-8"
    )
    proc = subprocess.run(
        [sys.executable, str(AUDIT), str(tmp_path)],
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0


def test_safety_flags_arbitrary_windows_staging_path(tmp_path: Path):
    """Catch arbitrary Windows drive paths, not only a few hardcoded worktree names."""
    sample = "D:" + "/" + "mri_sct_public_review_staging"
    (tmp_path / "README.md").write_text(
        "# note\n\nClone path example: " + sample + "\n",
        encoding="utf-8",
    )
    _write_manifest(tmp_path, [tmp_path / "README.md"])
    proc = subprocess.run(
        [sys.executable, str(AUDIT), str(tmp_path)],
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0
    report = json.loads((tmp_path / "09_ARCHIVE_INDEX" / "SAFETY_AUDIT_REPORT.json").read_text())
    assert report["passed"] is False
    assert any("ABS_PATH" in f for f in report["fails"])
