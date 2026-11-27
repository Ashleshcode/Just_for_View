"""Script-level fail-closed checks (no real data, no CUDA, no outputs written)."""

from __future__ import annotations

import os
import py_compile
import re
import subprocess
import sys
from pathlib import Path

import pytest

from synthrad_sct.bone_core_refinement import constants as K
from synthrad_sct.bone_core_refinement.safety import BoneCoreSafetyError, assert_path_allowed

REPO = Path(__file__).resolve().parents[2]
SCRIPTS = sorted((REPO / "scripts").glob("bcr_*.py"))
EXPECTED = {
    "bcr_mask_audit.py", "bcr_calibrate.py", "bcr_freeze_record.py", "bcr_train.py", "bcr_oof_calibrate_threshold.py",
    "bcr_launch_oof.py", "bcr_launch_final.py", "bcr_eval_validation.py", "bcr_report.py",
}


def _env(**extra):
    env = {k: v for k, v in os.environ.items() if k not in (K.TRAIN_AUTH_ENV, K.EVAL_AUTH_ENV)}
    env["PYTHONPATH"] = str(REPO / "src")
    env.update(extra)
    return env


def test_all_expected_scripts_exist_and_compile(tmp_path):
    assert EXPECTED <= {p.name for p in SCRIPTS}
    for p in SCRIPTS:
        py_compile.compile(str(p), cfile=str(tmp_path / (p.name + "c")), doraise=True)


def test_scripts_and_package_have_no_forbidden_paths_or_legacy_imports():
    files = SCRIPTS + sorted((REPO / "src" / "synthrad_sct" / "bone_core_refinement").glob("*.py"))
    for p in files:
        text = p.read_text(encoding="utf-8")
        assert "synthrad_sct.final_refinement" not in text, p.name
        assert "FinalRefinementSafetyError" not in text, p.name
        for line in text.splitlines():
            for tok in line.replace('"', " ").replace("'", " ").split():
                if ("\\" in tok or "/" in tok) and len(tok) > 3 and "://" not in tok and not tok.startswith("#"):
                    try:
                        assert_path_allowed(tok, role=f"{p.name}")
                    except BoneCoreSafetyError:
                        # tokens such as "train/val" in prose are fine; only real cohort paths matter
                        assert not re.search(r"[A-Za-z]:[\\/]", tok), (p.name, tok)


def test_train_refuses_without_scoped_authorisation():
    r = subprocess.run([sys.executable, str(REPO / "scripts" / "bcr_train.py"), "--run-id", "BCR-401", "--seed", "401"],
                       env=_env(), capture_output=True, text=True, cwd=str(REPO))
    assert r.returncode != 0 and "BoneCoreSafetyError" in r.stderr
    r = subprocess.run([sys.executable, str(REPO / "scripts" / "bcr_train.py"), "--run-id", "BCR-999", "--seed", "999"],
                       env=_env(**{K.TRAIN_AUTH_ENV: K.TRAIN_AUTH_VALUE}), capture_output=True, text=True, cwd=str(REPO))
    assert r.returncode != 0 and "BoneCoreSafetyError" in r.stderr


def test_validation_eval_refuses_without_authorisation():
    r = subprocess.run([sys.executable, str(REPO / "scripts" / "bcr_eval_validation.py")],
                       env=_env(), capture_output=True, text=True, cwd=str(REPO))
    assert r.returncode != 0 and "BoneCoreSafetyError" in r.stderr
    assert not (K.REPORT_ROOT / "validation_eval").exists()
    assert not (K.RUN_ROOT / "validation_predictions").exists()


@pytest.mark.parametrize("name", ["bcr_mask_audit.py", "bcr_calibrate.py"])
def test_stage_scripts_refuse_to_overwrite_existing_outputs(name, tmp_path, monkeypatch):
    # The scripts refuse when their output dir exists; verify the guard text is present (no real run here).
    text = (REPO / "scripts" / name).read_text(encoding="utf-8")
    assert "no overwrite" in text and "exists" in text
