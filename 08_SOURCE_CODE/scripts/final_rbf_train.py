"""Fail-closed single-seed trainer for RBF-301/302/303 (final refinement experiment).

Refuses before any dataset / checkpoint / CUDA factory unless the scoped child-process
authorisation, the exact pre-registered run id + seed, the frozen config and the V1
checkpoint SHA are all valid, and the run directory does not exist.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO / "src"))

from synthrad_sct.final_refinement import constants as K  # noqa: E402
from synthrad_sct.final_refinement.safety import (  # noqa: E402
    FinalRefinementSafetyError,
    sha256_file,
    validate_run_request,
    verify_v1_checkpoint,
)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--seed", type=int, required=True)
    args = ap.parse_args()
    if os.environ.get(K.TRAIN_AUTH_ENV) != K.TRAIN_AUTH_VALUE or args.run_id not in K.RUN_IDS:
        raise FinalRefinementSafetyError("refused: scoped training authorisation / run id invalid")

    calib = K.REPORT_ROOT / "calibration"
    frozen_path = calib / "frozen_config.json"
    freeze = json.loads((calib / "freeze_record.json").read_text(encoding="utf-8"))
    if sha256_file(frozen_path) != freeze["frozen_config_sha256"]:
        raise FinalRefinementSafetyError("frozen_config.json hash differs from freeze record")
    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    run_dir = K.RUN_ROOT / args.run_id
    config = dict(frozen)
    observed = verify_v1_checkpoint(frozen["v1_checkpoint"])
    validate_run_request(
        run_id=args.run_id,
        seed=args.seed,
        config=config,
        frozen_config=frozen,
        run_dir=run_dir,
        observed_v1_sha=observed,
        auth_value=os.environ.get(K.TRAIN_AUTH_ENV),
    )
    resolved = {**frozen, "run_id": args.run_id, "seed": int(args.seed), "run_dir": str(run_dir)}

    # ---- factories only after every gate passed ----
    import numpy as np
    import torch

    from synthrad_sct.final_refinement.data import RefinementSliceDataset
    from synthrad_sct.final_refinement.model import V1PreservingBoneRefiner, describe_heads, load_frozen_v1, v1_param_sha
    from synthrad_sct.final_refinement.safety import filter_train_records, load_train_val_split
    from synthrad_sct.final_refinement.training import run_training

    split = load_train_val_split(frozen["split_path"], frozen["manifest_path"])
    records = json.loads(Path(frozen["index_path"]).read_text(encoding="utf-8"))
    records = filter_train_records(records, split["train"])
    if len(records) != int(frozen["n_train_slices"]):
        raise FinalRefinementSafetyError(f"train slice count {len(records)} != frozen {frozen['n_train_slices']}")
    if not torch.cuda.is_available():
        raise FinalRefinementSafetyError("CUDA unavailable")
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = False

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    gen = load_frozen_v1(frozen["v1_checkpoint"], device=device)
    if v1_param_sha(gen) != frozen["v1_generator_state_sha256"]:
        raise FinalRefinementSafetyError("V1 generator state hash differs from calibration record")
    torch.manual_seed(args.seed)  # head initialisation is seed-specific
    model = V1PreservingBoneRefiner(gen, delta_max_hu=frozen["delta_max_hu"], tau=frozen["tau"])
    ds = RefinementSliceDataset(records, augmentation=frozen["augmentation"], seed=args.seed)

    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "resolved_config.json").write_text(json.dumps(resolved, indent=2, sort_keys=True), encoding="utf-8")
    started = datetime.now(timezone.utc).isoformat()
    manifest = {
        "run_id": args.run_id,
        "seed": int(args.seed),
        "status": "RUNNING",
        "started_utc": started,
        "resolved_config_sha256": sha256_file(run_dir / "resolved_config.json"),
        "frozen_config_sha256": freeze["frozen_config_sha256"],
        "v1_checkpoint_sha256": observed,
        "v1_generator_state_sha256": frozen["v1_generator_state_sha256"],
        "heads": describe_heads(model.heads),
        "n_train_patients": len(split["train"]),
        "train_centers": split["train_centers"],
        "n_train_slices": len(records),
        "python": sys.version,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0),
        "platform": platform.platform(),
        "test_accessed": False,
        "validation_accessed": False,
    }
    (run_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    cfg = {
        "epochs": frozen["epochs"],
        "save_epochs": frozen["save_epochs"],
        "primary_epoch": frozen["primary_epoch"],
        "lr": frozen["lr"],
        "betas": frozen["betas"],
        "weight_decay": frozen["weight_decay"],
        "batch_size": frozen["batch_size"],
        "num_workers": frozen["num_workers"],
        "seed": int(args.seed),
        "lambda_occ": frozen["lambda_occ"],
        "lambda_preserve": frozen["lambda_preserve"],
    }
    t0 = time.time()
    try:
        res = run_training(
            model=model,
            dataset=ds,
            run_dir=run_dir,
            cfg=cfg,
            device=device,
            run_meta={"run_id": args.run_id, "seed": int(args.seed), "v1_checkpoint_sha256": observed,
                      "frozen_config_sha256": freeze["frozen_config_sha256"]},
        )
    except Exception as exc:  # record failure; never resume automatically
        manifest.update({"status": "FAILED", "error": f"{type(exc).__name__}: {exc}", "ended_utc": datetime.now(timezone.utc).isoformat()})
        (run_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        raise
    manifest.update({
        "status": "COMPLETED",
        "ended_utc": datetime.now(timezone.utc).isoformat(),
        "wall_seconds": round(time.time() - t0, 1),
        "checkpoints": res["checkpoints"],
        "v1_param_sha256_start": res["v1_param_sha256_start"],
        "v1_param_sha256_end": res["v1_param_sha256_end"],
        "v1_unchanged": res["v1_param_sha256_start"] == res["v1_param_sha256_end"],
        "nonfinite_total": res["nonfinite_total"],
    })
    (run_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (run_dir / "COMPLETED.json").write_text(json.dumps({"run_id": args.run_id, "checkpoints": res["checkpoints"]}, indent=2), encoding="utf-8")
    print(json.dumps({"run_id": args.run_id, "status": "COMPLETED", "checkpoints": res["checkpoints"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
