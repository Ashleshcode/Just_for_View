"""Preflight + sequential launch of exactly BCR-401 .. BCR-405 (requires a frozen OOF gate threshold).

Same scoped-authorisation contract as ``bcr_launch_oof.py``; stops at the first failure.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO / "src"))
sys.path.insert(0, str(_REPO / "scripts"))

import bcr_launch_oof as L  # noqa: E402

from synthrad_sct.bone_core_refinement import constants as K  # noqa: E402
from synthrad_sct.bone_core_refinement.runtime import verify_calibration_freeze, verify_completed_run, verify_threshold_freeze  # noqa: E402

L.LOG = K.REPORT_ROOT / "launch_final_log.jsonl"
PREFLIGHT = K.REPORT_ROOT / "preflight_final.json"


def main() -> int:
    if PREFLIGHT.exists():
        raise SystemExit(f"{PREFLIGHT.name} exists (launch already attempted)")
    for rid in K.RUN_IDS:
        if (K.RUN_ROOT / rid).exists():
            raise SystemExit(f"run dir exists: {K.RUN_ROOT / rid}")
    _, freeze = verify_calibration_freeze()
    for rid in K.OOF_FOLD_IDS:
        verify_completed_run(rid, frozen_config_sha256=freeze["frozen_config_sha256"])
    thr = verify_threshold_freeze()
    checks = L.common_preflight()
    checks["frozen_gate_threshold"] = {k: thr[k] for k in ("threshold", "mean_core_recall", "mean_fp_delta")}
    PREFLIGHT.write_text(json.dumps(checks, indent=2), encoding="utf-8")
    L.log({"event": "PREFLIGHT_PASS", "checks": checks})
    rc = L.launch(K.RUN_IDS, K.SEEDS)
    if rc == 0:
        L.log({"event": "ALL_FINAL_RUNS_COMPLETED"})
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
