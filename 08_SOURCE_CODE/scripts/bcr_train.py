"""Fail-closed single-run trainer for OOF-451..455 (4 folds, 88 patients) and BCR-401..405 (all 110 patients).

Refuses before any dataset / checkpoint / CUDA factory unless the scoped child-process authorisation, the exact
pre-registered run id + seed, the frozen config + hashes, the audited core targets and the V1 checkpoint SHA are
valid and the run directory does not exist. Final runs additionally require a frozen OOF gate threshold.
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

from synthrad_sct.bone_core_refinement import constants as K  # noqa: E402
from synthrad_sct.bone_core_refinement import oof as OOF  # noqa: E402
from synthrad_sct.bone_core_refinement.runtime import (  # noqa: E402
    CALIB_DIR,
    CORE_DIR,
    load_json,
    verify_calibration_freeze,
    verify_core_dir,
    verify_threshold_freeze,
)
from synthrad_sct.bone_core_refinement.safety import (  # noqa: E402
    BoneCoreSafetyError,
    parse_run_id,
    sha256_file,
    validate_run_request,
    verify_v1_checkpoint,
)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--seed", type=int, required=True)
    args = ap.parse_args()
    if os.environ.get(K.TRAIN_AUTH_ENV) != K.TRAIN_AUTH_VALUE:
        raise BoneCoreSafetyError("refused: scoped training authorisation invalid")
    phase, run_seed, fold = parse_run_id(args.run_id)  # raises for unknown ids

    frozen, freeze = verify_calibration_freeze()
    core_manifest = load_json(CALIB_DIR / "core_manifest.json")
    verify_core_dir(core_manifest)
    thr_rec = None
    if phase == "final":
        thr_rec = verify_threshold_freeze()  # OOF stage must be complete and frozen
    run_dir = K.RUN_ROOT / args.run_id
    config = dict(frozen)
    observed = verify_v1_checkpoint(frozen["v1_checkpoint"])
    validate_run_request(
        run_id=args.run_id, seed=args.seed, config=config, frozen_config=frozen,
        run_dir=run_dir, observed_v1_sha=observed, auth_value=os.environ.get(K.TRAIN_AUTH_ENV),
    )

    # ---- factories only after every gate passed ----
    import numpy as np
    import torch

    from synthrad_sct.bone_core_refinement.data import CoreTargetStore, RefinementSliceDataset
    from synthrad_sct.bone_core_refinement.model import V1PreservingBoneRefiner, describe_heads, load_frozen_v1, v1_param_sha
    from synthrad_sct.bone_core_refinement.safety import filter_train_records, load_train_val_split
    from synthrad_sct.bone_core_refinement.training import run_training

    split = load_train_val_split(frozen["split_path"], frozen["manifest_path"])
    all_records = json.loads(Path(frozen["index_path"]).read_text(encoding="utf-8"))
    if phase == "oof":
        folds_rec = load_json(CALIB_DIR / "oof_folds.json")
        folds = [f["heldout_patients"] for f in folds_rec["folds"]]
        OOF.assert_folds_valid(folds, split["train"], split["centre_of"])
        if folds_rec["folds_sha256"] != frozen["oof_folds_sha256"]:
            raise BoneCoreSafetyError("fold membership differs from frozen record")
        run_train_ids, heldout = OOF.split_for_fold(folds, fold)
    else:
        run_train_ids, heldout = list(split["train"]), []
    records = filter_train_records(all_records, run_train_ids)
    if phase == "final" and len(records) != int(frozen["n_train_slices"]):
        raise BoneCoreSafetyError(f"train slice count {len(records)} != frozen {frozen['n_train_slices']}")
    if {r["patient_id"] for r in records} != set(run_train_ids):
        raise BoneCoreSafetyError("not every run training patient has slice records")
    if set(run_train_ids) & set(heldout):
        raise BoneCoreSafetyError("held-out patient in training set")
    if not torch.cuda.is_available():
        raise BoneCoreSafetyError("CUDA unavailable")
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = False

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    gen = load_frozen_v1(frozen["v1_checkpoint"], device=device)
    if v1_param_sha(gen) != frozen["v1_generator_state_sha256"]:
        raise BoneCoreSafetyError("V1 generator state hash differs from calibration record")
    torch.manual_seed(args.seed)  # head initialisation is seed-specific
    model = V1PreservingBoneRefiner(gen, delta_max_hu=frozen["delta_max_hu"])
    ds = RefinementSliceDataset(records, augmentation=frozen["augmentation"], seed=args.seed, core_store=CoreTargetStore(CORE_DIR))

    resolved = {
        **frozen, "run_id": args.run_id, "seed": int(args.seed), "run_dir": str(run_dir), "phase": phase,
        "fold": fold, "n_train_patients_run": len(run_train_ids), "n_train_slices_run": len(records),
        "train_patients_sha256": OOF.ids_digest(run_train_ids), "heldout_patients_sha256": OOF.ids_digest(heldout) if heldout else None,
    }
    if thr_rec is not None:
        resolved["frozen_gate_threshold"] = thr_rec["threshold"]
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "resolved_config.json").write_text(json.dumps(resolved, indent=2, sort_keys=True), encoding="utf-8")
    manifest = {
        "run_id": args.run_id, "seed": int(args.seed), "phase": phase, "fold": fold, "status": "RUNNING",
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "resolved_config_sha256": sha256_file(run_dir / "resolved_config.json"),
        "frozen_config_sha256": freeze["frozen_config_sha256"],
        "v1_checkpoint_sha256": observed, "v1_generator_state_sha256": frozen["v1_generator_state_sha256"],
        "heads": describe_heads(model.heads),
        "n_train_patients": len(run_train_ids), "n_train_slices": len(records),
        "train_patients_sha256": resolved["train_patients_sha256"], "heldout_patients_sha256": resolved["heldout_patients_sha256"],
        "python": sys.version, "torch": torch.__version__, "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0), "platform": platform.platform(),
        "test_accessed": False, "validation_accessed": False,
    }
    (run_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    cfg = {
        "epochs": frozen["epochs"], "save_epochs": frozen["save_epochs"], "primary_epoch": frozen["primary_epoch"],
        "lr": frozen["lr"], "betas": frozen["betas"], "weight_decay": frozen["weight_decay"],
        "batch_size": frozen["batch_size"], "num_workers": frozen["num_workers"], "seed": int(args.seed),
        "lambda_occ": frozen["lambda_occ"],
    }
    t0 = time.time()
    try:
        res = run_training(
            model=model, dataset=ds, run_dir=run_dir, cfg=cfg, device=device,
            run_meta={"run_id": args.run_id, "seed": int(args.seed), "phase": phase, "fold": fold,
                      "v1_checkpoint_sha256": observed, "frozen_config_sha256": freeze["frozen_config_sha256"],
                      "train_patients_sha256": resolved["train_patients_sha256"]},
        )
    except Exception as exc:  # record failure; never resume automatically
        manifest.update({"status": "FAILED", "error": f"{type(exc).__name__}: {exc}", "ended_utc": datetime.now(timezone.utc).isoformat()})
        (run_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        raise
    manifest.update({
        "status": "COMPLETED", "ended_utc": datetime.now(timezone.utc).isoformat(), "wall_seconds": round(time.time() - t0, 1),
        "checkpoints": res["checkpoints"],
        "v1_param_sha256_start": res["v1_param_sha256_start"], "v1_param_sha256_end": res["v1_param_sha256_end"],
        "v1_unchanged": res["v1_param_sha256_start"] == res["v1_param_sha256_end"],
        "nonfinite_total": res["nonfinite_total"],
    })
    (run_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (run_dir / "COMPLETED.json").write_text(json.dumps({"run_id": args.run_id, "checkpoints": res["checkpoints"]}, indent=2), encoding="utf-8")
    print(json.dumps({"run_id": args.run_id, "status": "COMPLETED", "checkpoints": res["checkpoints"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
