"""Preflight + sequential launch of exactly RBF-301, RBF-302, RBF-303.

The training authorisation variable is set only in each child process environment
(never persisted). Stops at the first failure; never resumes or retries.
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

from synthrad_sct.final_refinement import constants as K  # noqa: E402
from synthrad_sct.final_refinement.safety import (  # noqa: E402
    assert_path_allowed,
    load_train_val_split,
    sha256_file,
    verify_v1_checkpoint,
)

LOG = K.REPORT_ROOT / "launch_log.jsonl"


def log(event: dict) -> None:
    event = {"utc": datetime.now(timezone.utc).isoformat(), **event}
    with open(LOG, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(event) + "\n")
    print(json.dumps(event), flush=True)


def preflight() -> dict:
    checks: dict = {}
    checks["v1_sha256"] = verify_v1_checkpoint()
    split = load_train_val_split()
    checks["split"] = {
        "n_train": len(split["train"]), "train_centers": split["train_centers"],
        "n_val": len(split["val"]), "val_centers": split["val_centers"],
        "n_test_counted_only": split["n_test_counted_only"],
    }
    calib = K.REPORT_ROOT / "calibration"
    freeze = json.loads((calib / "freeze_record.json").read_text(encoding="utf-8"))
    for k, f in (("frozen_config_sha256", "frozen_config.json"), ("delta_cap_sha256", "delta_cap.json"), ("coefficients_sha256", "coefficients.json")):
        if sha256_file(calib / f) != freeze[k]:
            raise SystemExit(f"freeze artefact hash mismatch: {f}")
    frozen = json.loads((calib / "frozen_config.json").read_text(encoding="utf-8"))
    checks["frozen"] = {k: frozen[k] for k in ("delta_max_hu", "delta_cap_unclamped_hu", "lambda_occ", "lambda_preserve", "tau", "epochs", "lr", "batch_size", "amp", "ema")}
    for rid in K.RUN_IDS:
        if (K.RUN_ROOT / rid).exists():
            raise SystemExit(f"run dir exists: {K.RUN_ROOT / rid}")
    free_gb = shutil.disk_usage(K.RUN_ROOT).free / 2**30
    if free_gb < 30:
        raise SystemExit(f"insufficient disk: {free_gb:.1f} GB")
    checks["free_disk_gb"] = round(free_gb, 1)
    import torch

    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable")
    free_b, total_b = torch.cuda.mem_get_info(0)
    checks["cuda"] = {"device": torch.cuda.get_device_name(0), "torch": torch.__version__, "cuda": torch.version.cuda,
                      "free_mb": round(free_b / 2**20), "total_mb": round(total_b / 2**20)}
    smi = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], capture_output=True, text=True)
    checks["cuda"]["driver"] = smi.stdout.strip()
    if free_b < 4 * 2**30:
        raise SystemExit("less than 4 GB free GPU memory")
    checks["tests"] = {}
    for name in ("pytest_group1_general_plus_new.txt", "pytest_group2_option_b_and_cpu_only.txt"):
        raw = (K.REPORT_ROOT / name).read_bytes()
        txt = raw.decode("utf-16") if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else raw.decode("utf-8", errors="replace")
        txt += raw.replace(b"\x00", b"").decode("utf-8", errors="replace")
        if "EXIT=0" not in txt or " failed" in txt or "FAILED" in txt:
            raise SystemExit(f"pre-training test group did not pass: {name}")
        checks["tests"][name] = {"exit": 0, "sha256": sha256_file(K.REPORT_ROOT / name)}
    checks["tests"]["note"] = (
        "single-session full suite has 2 pre-existing order-dependent failures (historical Option B test modules "
        "set CUDA_VISIBLE_DEVICES='' at import); reproduced without the new tests; both pass in isolation"
    )
    scanned = {}
    for p in (Path(__file__), _REPO / "scripts" / "final_rbf_train.py", calib / "frozen_config.json"):
        text = p.read_text(encoding="utf-8")
        for line in text.splitlines():
            for tok in line.replace('"', " ").replace("'", " ").split():
                if ("\\" in tok or "/" in tok) and len(tok) > 3:
                    assert_path_allowed(tok, role=f"path token in {p.name}")
        scanned[p.name] = sha256_file(p)
    checks["forbidden_path_scan"] = {"files": scanned, "result": "no forbidden cohort paths found"}
    return checks


def main() -> int:
    K.RUN_ROOT.mkdir(parents=True, exist_ok=True)
    checks = preflight()
    out = K.REPORT_ROOT / "preflight.json"
    if out.exists():
        raise SystemExit("preflight.json exists (launch already attempted)")
    out.write_text(json.dumps(checks, indent=2), encoding="utf-8")
    log({"event": "PREFLIGHT_PASS", "checks": checks})
    py = sys.executable
    for rid, seed in zip(K.RUN_IDS, K.SEEDS):
        env = dict(os.environ)
        env[K.TRAIN_AUTH_ENV] = K.TRAIN_AUTH_VALUE
        env["PYTHONPATH"] = str(_REPO / "src")
        cmd = [py, str(_REPO / "scripts" / "final_rbf_train.py"), "--run-id", rid, "--seed", str(seed)]
        log({"event": "LAUNCH", "run_id": rid, "cmd": cmd})
        t0 = time.time()
        with open(K.REPORT_ROOT / f"train_stdout_{rid}.txt", "w", encoding="utf-8") as fh:
            rc = subprocess.run(cmd, env=env, stdout=fh, stderr=subprocess.STDOUT, cwd=str(_REPO)).returncode
        log({"event": "EXIT", "run_id": rid, "returncode": rc, "seconds": round(time.time() - t0, 1)})
        if rc != 0:
            log({"event": "STOP", "reason": f"{rid} failed; remaining seeds not launched"})
            return rc
    log({"event": "ALL_THREE_COMPLETED"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
