#!/usr/bin/env python3
"""Fail-closed public-archive safety audit (aggregate privacy checks)."""
from __future__ import annotations

import csv
import hashlib
import json
import re
import sys
from pathlib import Path

PROHIBITED_EXT = {
    ".mha",
    ".mhd",
    ".raw",
    ".nii",
    ".nrrd",
    ".dcm",
    ".dicom",
    ".pt",
    ".pth",
    ".ckpt",
    ".onnx",
    ".safetensors",
}
ID_COL_RE = re.compile(
    r"(?i)\b(anon_id|patient_id|case_id|subject_id|worst_patient_id)\b"
)
CASE_HASH_RE = re.compile(r"(?i)\b(train|val|test)_[AC]_[0-9a-f]{8,}\b")
SYNTHRAD_ID_RE = re.compile(r"\b1HN[AC]\d{3}\b", re.I)
SECRET_RE = re.compile(
    r"(?i)(ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|"
    r"BEGIN (RSA |OPENSSH )?PRIVATE KEY|"
    r"api[_-]?key\s*=\s*['\"][^'\"]+)"
)
# Any Windows drive-letter absolute path (drive letter + slash + path chars).
# Avoids requiring a hardcoded directory allowlist of known worktree names.
ABS_WIN_PATH_RE = re.compile(r"(?i)\b[A-Z]:(?:\\|/)[^\s\"'`\]]+")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv: list[str] | None = None) -> int:
    args = argv if argv is not None else sys.argv
    root = Path(args[1]) if len(args) > 1 else Path.cwd()
    fails: list[str] = []
    warns: list[str] = []
    skip_dirs = {".git", ".venv_audit_site", ".venv", "venv", "node_modules", "__pycache__"}
    files = [
        p
        for p in root.rglob("*")
        if p.is_file()
        and not skip_dirs.intersection(p.parts)
        and not p.name.startswith("_")
    ]
    audit_finished = False
    try:
        for p in files:
            rel = p.relative_to(root).as_posix()
            if p.name.lower().endswith(".nii.gz") or p.suffix.lower() in PROHIBITED_EXT:
                fails.append(f"PROHIBITED_EXT:{rel}")
            if p.suffix.lower() == ".zip" and p.stat().st_size > 5_000_000:
                fails.append(f"LARGE_ZIP:{rel}")
            if p.suffix.lower() == ".csv":
                header = p.read_text(encoding="utf-8", errors="replace").splitlines()[:1]
                if header and ID_COL_RE.search(header[0]):
                    fails.append(f"ID_COLUMN:{rel}")
            if p.suffix.lower() in {".md", ".csv", ".json", ".txt", ".yaml", ".yml", ".py"}:
                text = p.read_text(encoding="utf-8", errors="replace")
                if CASE_HASH_RE.search(text) or SYNTHRAD_ID_RE.search(text):
                    fails.append(f"CASE_ID_PATTERN:{rel}")
                if SECRET_RE.search(text):
                    fails.append(f"SECRET:{rel}")
                if ABS_WIN_PATH_RE.search(text):
                    fails.append(f"ABS_PATH:{rel}")

        man = root / "09_ARCHIVE_INDEX" / "FILE_MANIFEST.csv"
        if not man.is_file():
            fails.append("MISSING_MANIFEST")
        else:
            rows = list(csv.DictReader(man.open(encoding="utf-8")))
            for r in rows:
                fp = root / r["public_relative_path"]
                if not fp.is_file():
                    fails.append(f"MANIFEST_MISSING:{r['public_relative_path']}")
                    continue
                if sha256_file(fp) != r["sha256"]:
                    fails.append(f"HASH_MISMATCH:{r['public_relative_path']}")
                if str(fp.stat().st_size) != str(r.get("bytes")):
                    fails.append(f"SIZE_MISMATCH:{r['public_relative_path']}")
            sha_txt = root / "09_ARCHIVE_INDEX" / "FILE_MANIFEST.sha256.txt"
            if not sha_txt.is_file():
                fails.append("MISSING_MANIFEST_CHECKSUM")
            else:
                expect = sha_txt.read_text(encoding="utf-8").strip().split()[0]
                if sha256_file(man) != expect:
                    fails.append("MANIFEST_CHECKSUM_MISMATCH")

        readme = root / "README.md"
        if readme.is_file():
            for m in re.finditer(r"\(([^)]+\.md)\)", readme.read_text(encoding="utf-8")):
                target = root / m.group(1)
                if not target.exists():
                    fails.append(f"BROKEN_LINK:{m.group(1)}")
        audit_finished = True
    except Exception as e:  # fail closed
        fails.append(f"AUDIT_CRASH:{type(e).__name__}:{e}")
        audit_finished = False

    # Pass status is claimed only after the audit body finishes without crash.
    passed = audit_finished and len(fails) == 0
    report = {
        "passed": passed,
        "audit_finished": audit_finished,
        "n_files_scanned": len(files),
        "n_fails": len(fails),
        "fails": fails,
        "warns": warns,
        "fail_closed": True,
    }
    out = root / "09_ARCHIVE_INDEX" / "SAFETY_AUDIT_REPORT.json"
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"passed": passed, "n_fails": len(fails), "n_files": len(files)}))
    for item in fails[:80]:
        print("FAIL", item)
    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
