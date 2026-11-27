"""Stage 3: OOF inference on the 110 TRAINING patients, gate-threshold sweep and freeze.

Requires OOF-451..455 COMPLETED. Each training patient is inferred exactly once, by the fold model that did NOT
train on it. Per threshold, patient-equal mean( fp_bone_frac(final) - fp_bone_frac(V1) ) must be <= 0.005; the most
permissive feasible threshold (highest patient-equal core recall; ties -> higher threshold) is frozen.
Stops with NO_FEASIBLE_GATE_THRESHOLD if none is feasible. Never reads validation or test arrays.
"""

from __future__ import annotations

import json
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
    OOF_CALIB_DIR,
    load_json,
    load_primary_heads,
    verify_calibration_freeze,
    verify_completed_run,
    verify_core_dir,
)
from synthrad_sct.bone_core_refinement.safety import (  # noqa: E402
    BoneCoreSafetyError,
    assert_path_allowed,
    load_train_val_split,
    sha256_file,
    verify_v1_checkpoint,
)


def main() -> int:
    if OOF_CALIB_DIR.exists():
        raise SystemExit(f"OOF calibration directory exists (no overwrite): {OOF_CALIB_DIR}")
    assert_path_allowed(OOF_CALIB_DIR)
    frozen, freeze = verify_calibration_freeze()
    verify_core_dir(load_json(CALIB_DIR / "core_manifest.json"))
    verify_v1_checkpoint()
    split = load_train_val_split()
    train_ids = split["train"]
    folds_rec = load_json(CALIB_DIR / "oof_folds.json")
    folds = [f["heldout_patients"] for f in folds_rec["folds"]]
    OOF.assert_folds_valid(folds, train_ids, split["centre_of"])
    mans = {rid: verify_completed_run(rid, frozen_config_sha256=freeze["frozen_config_sha256"]) for rid in K.OOF_FOLD_IDS}

    import numpy as np
    import pandas as pd
    import torch

    from synthrad_sct.bone_core_refinement import masks as M
    from synthrad_sct.bone_core_refinement.data import CoreTargetStore
    from synthrad_sct.bone_core_refinement.evaluation import predict_core_fields
    from synthrad_sct.bone_core_refinement.model import FrozenV1, load_frozen_v1, v1_param_sha
    from synthrad_sct.bone_core_refinement.native_io import PatientVolumeLoader

    OOF_CALIB_DIR.mkdir(parents=True)
    t0 = time.time()
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = False
    gen = load_frozen_v1(device=device)
    v1_state = v1_param_sha(gen)
    if v1_state != frozen["v1_generator_state_sha256"]:
        raise BoneCoreSafetyError("V1 generator state hash differs from calibration record")
    v1 = FrozenV1(gen)
    loader = PatientVolumeLoader(train_ids)
    store = CoreTargetStore(CORE_DIR)

    rows, seen, head_info = [], [], {}
    for k, rid in enumerate(K.OOF_FOLD_IDS):
        seed = K.OOF_SEEDS[k]
        heads, info = load_primary_heads(rid, seed, mans[rid], v1.feature_channels, v1.in_channels)
        heads.to(device)
        head_info[rid] = info
        man_train, man_held = OOF.split_for_fold(folds, k)
        if mans[rid]["train_patients_sha256"] != OOF.ids_digest(man_train) or mans[rid]["heldout_patients_sha256"] != OOF.ids_digest(man_held):
            raise BoneCoreSafetyError(f"{rid} trained on a different patient set than the frozen fold")
        for pid in man_held:
            tp = time.time()
            vin = loader.load_v1_input(pid)
            raw = loader.load_raw(pid)
            body, _ = M.mri_body_mask(raw["mri_raw"], spacing_zyx=raw["spacing_zyx"])
            f = predict_core_fields(v1=v1, heads={"h": heads}, mri_n=np.asarray(vin["mri_n"]), retained=vin["retained"], device=device)
            for r in OOF.sweep_patient(
                v1_hu=f["v1_hu"], p_core=f["p_core_native"]["h"], bounded_delta=f["bounded_delta_native"]["h"],
                mri_body=body, ct_hu=raw["ct_hu"], outline=raw["outline"], core=np.asarray(store.get(pid)),
            ):
                rows.append({"patient_id": pid, "center": raw["center"], "fold": k, "run_id": rid, **r})
            seen.append(pid)
            print(f"[{len(seen)}/{len(train_ids)}] {rid} {pid} {time.time() - tp:.1f}s", flush=True)
            del vin, raw, body, f
        heads.cpu()
        torch.cuda.empty_cache()
    if v1_param_sha(gen) != v1_state:
        raise BoneCoreSafetyError("V1 parameters changed during OOF inference")
    if sorted(seen) != sorted(train_ids) or len(set(seen)) != len(seen):
        raise BoneCoreSafetyError("OOF inference did not cover each training patient exactly once")

    per = pd.DataFrame(rows)
    per.to_csv(OOF_CALIB_DIR / "oof_threshold_sweep_per_patient.csv", index=False)
    agg = OOF.aggregate_sweep(per)
    for c in ("A", "C"):
        sub = OOF.aggregate_sweep(per[per.center == c]).set_index("threshold")
        agg[f"mean_fp_delta_centre_{c}"] = agg["threshold"].map(sub["mean_fp_delta"])
        agg[f"mean_core_recall_centre_{c}"] = agg["threshold"].map(sub["mean_core_recall"])
    agg.to_csv(OOF_CALIB_DIR / "oof_threshold_sweep_aggregate.csv", index=False)
    try:
        sel = OOF.select_threshold(agg)
    except OOF.NoFeasibleGateThreshold as exc:
        (OOF_CALIB_DIR / "NO_FEASIBLE_GATE_THRESHOLD.json").write_text(json.dumps({"error": str(exc)}, indent=2), encoding="utf-8")
        print(f"STOP: {exc}")
        return 3
    frozen_thr = {
        **sel, "frozen_at_utc": datetime.now(timezone.utc).isoformat(), "n_oof_patients": len(seen),
        "oof_folds_sha256": folds_rec["folds_sha256"], "frozen_config_sha256": freeze["frozen_config_sha256"],
        "oof_checkpoints": head_info, "mri_body_mask": frozen["mri_body_mask"],
        "validation_or_test_arrays_read": False, "seconds": round(time.time() - t0, 1),
    }
    (OOF_CALIB_DIR / "frozen_threshold.json").write_text(json.dumps(frozen_thr, indent=2), encoding="utf-8")
    rec = {
        "frozen_threshold_sha256": sha256_file(OOF_CALIB_DIR / "frozen_threshold.json"),
        "oof_sweep_table_sha256": sha256_file(OOF_CALIB_DIR / "oof_threshold_sweep_aggregate.csv"),
        "oof_sweep_per_patient_sha256": sha256_file(OOF_CALIB_DIR / "oof_threshold_sweep_per_patient.csv"),
    }
    (OOF_CALIB_DIR / "threshold_freeze_record.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
    print(json.dumps({"selected": sel, **rec}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
