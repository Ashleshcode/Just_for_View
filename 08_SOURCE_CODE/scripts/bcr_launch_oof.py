"""Preflight + sequential launch of exactly OOF-451 .. OOF-455.

The training authorisation variable is set only in each child process environment (never persisted).
Stops at the first failure; never resumes or retries.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO / "src"))

from synthrad_sct.bone_core_refinement import constants as K  # noqa: E402
from synthrad_sct.bone_core_refinement.runtime import (  # noqa: E402
    CALIB_DIR,
    load_json,
    verify_calibration_freeze,
    verify_core_dir,
)
from synthrad_sct.bone_core_refinement.safety import assert_path_allowed, load_train_val_split, verify_v1_checkpoint  # noqa: E402

LOG = K.REPORT_ROOT / "launch_oof_log.jsonl"
RUN_IDS = K.OOF_FOLD_IDS
SEEDS = K.OOF_SEEDS
PREFLIGHT = K.REPORT_ROOT / "preflight_oof.json"


def log(event: dict) -> None:
    event = {"utc": datetime.now(timezone.utc).isoformat(), **event}
    with open(LOG, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(event) + "\n")
    print(json.dumps(event), flush=True)


def common_preflight() -> dict:
    checks: dict = {"v1_sha256": verify_v1_checkpoint()}
    split = load_train_val_split()
    checks["split"] = {"n_train": len(split["train"]), "train_centers": split["train_centers"], "n_val": len(split["val"]),
                       "val_centers": split["val_centers"], "n_test_counted_only": split["n_test_counted_only"]}
    frozen, freeze = verify_calibration_freeze()
    verify_core_dir(load_json(CALIB_DIR / "core_manifest.json"))
    checks["frozen"] = {k: frozen[k] for k in ("delta_max_hu", "delta_cap_unclamped_hu", "lambda_occ", "epochs", "lr", "batch_size", "amp", "ema")}
    checks["freeze_record"] = freeze
    free_gb = shutil.disk_usage(K.RUN_ROOT).free / 2**30
    if free_gb < 20:
        raise SystemExit(f"insufficient disk: {free_gb:.1f} GB")
    checks["free_disk_gb"] = round(free_gb, 1)
    import torch

    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable")
    free_b, total_b = torch.cuda.mem_get_info(0)
    if free_b < 4 * 2**30:
        raise SystemExit("less than 4 GB free GPU memory")
    checks["cuda"] = {"device": torch.cuda.get_device_name(0), "torch": torch.__version__, "cuda": torch.version.cuda,
                      "free_mb": round(free_b / 2**20), "total_mb": round(total_b / 2**20)}
    for p in (Path(__file__), _REPO / "scripts" / "bcr_train.py", CALIB_DIR / "frozen_config.json"):
        for line in p.read_text(encoding="utf-8").splitlines():
            for tok in line.replace('"', " ").replace("'", " ").split():
                if ("\\" in tok or "/" in tok) and len(tok) > 3 and "://" not in tok:
                    assert_path_allowed(tok, role=f"path token in {p.name}")
    checks["forbidden_path_scan"] = "no forbidden cohort paths found"
    return checks


def launch(run_ids, seeds) -> int:
    py = sys.executable
    for rid, seed in zip(run_ids, seeds):
        env = dict(os.environ)
        env[K.TRAIN_AUTH_ENV] = K.TRAIN_AUTH_VALUE
        env["PYTHONPATH"] = str(_REPO / "src")
        cmd = [py, str(_REPO / "scripts" / "bcr_train.py"), "--run-id", rid, "--seed", str(seed)]
        log({"event": "LAUNCH", "run_id": rid, "cmd": cmd})
        t0 = time.time()
        with open(K.REPORT_ROOT / f"train_stdout_{rid}.txt", "w", encoding="utf-8") as fh:
            rc = subprocess.run(cmd, env=env, stdout=fh, stderr=subprocess.STDOUT, cwd=str(_REPO)).returncode
        log({"event": "EXIT", "run_id": rid, "returncode": rc, "seconds": round(time.time() - t0, 1)})
        if rc != 0:
            log({"event": "STOP", "reason": f"{rid} failed; remaining runs not launched"})
            return rc
    return 0


def main() -> int:
    K.RUN_ROOT.mkdir(parents=True, exist_ok=True)
    if PREFLIGHT.exists():
        raise SystemExit(f"{PREFLIGHT.name} exists (launch already attempted)")
    for rid in RUN_IDS:
        if (K.RUN_ROOT / rid).exists():
            raise SystemExit(f"run dir exists: {K.RUN_ROOT / rid}")
    checks = common_preflight()
    PREFLIGHT.write_text(json.dumps(checks, indent=2), encoding="utf-8")
    log({"event": "PREFLIGHT_PASS", "checks": checks})
    rc = launch(RUN_IDS, SEEDS)
    if rc == 0:
        log({"event": "ALL_OOF_RUNS_COMPLETED"})
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
