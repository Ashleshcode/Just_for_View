"""Write a hash/timestamp freeze record for the protocol document and experiment code."""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
REPORT = _REPO / "outputs" / "reports" / "final_v1_preserving_bone_refinement_audit_20261126"


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> int:
    name = sys.argv[1] if len(sys.argv) > 1 else "00_protocol_freeze_record.json"
    out = REPORT / name
    if out.exists():
        raise SystemExit(f"freeze record exists: {out}")
    files = [REPORT / "00_FROZEN_PROTOCOL.md"]
    files += sorted((_REPO / "src" / "synthrad_sct" / "final_refinement").glob("*.py"))
    files += sorted((_REPO / "scripts").glob("final_rbf_*.py"))
    files += sorted((_REPO / "tests" / "final_refinement").glob("*.py"))
    rec = {
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "files": {str(f.relative_to(_REPO)).replace("\\", "/"): sha(f) for f in files},
    }
    out.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    print(json.dumps(rec, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
