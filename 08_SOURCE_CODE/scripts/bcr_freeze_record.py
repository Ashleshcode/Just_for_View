"""Write a hash/timestamp freeze record for the protocol snapshot and the experiment code (never overwrites)."""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO / "src"))

from synthrad_sct.bone_core_refinement import constants as K  # noqa: E402


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> int:
    name = sys.argv[1] if len(sys.argv) > 1 else "00_protocol_freeze_record.json"
    out = K.REPORT_ROOT / name
    if out.exists():
        raise SystemExit(f"freeze record exists: {out}")
    files = sorted((K.CONFIG_ROOT).glob("*.md"))
    files += sorted((_REPO / "src" / "synthrad_sct" / "bone_core_refinement").glob("*.py"))
    files += sorted((_REPO / "scripts").glob("bcr_*.py"))
    files += sorted((_REPO / "tests" / "bone_core_refinement_final").glob("*.py"))
    rec = {
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "files": {str(f.relative_to(_REPO)).replace("\\", "/"): sha(f) for f in files},
    }
    out.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    print(json.dumps(rec, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
