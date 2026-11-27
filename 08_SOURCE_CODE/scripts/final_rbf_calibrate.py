"""Train-only calibration + config freeze for the final V1-preserving bone refinement.

Outputs (fail if the directory already exists):
  <REPORT_ROOT>/calibration/{v1_verification.json, delta_cap.json, coefficients.json, frozen_config.json}

Never reads validation or test arrays. Validation/test IDs are not used except
that test IDs are counted (from the split file) to verify the frozen split.
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO / "src"))

from synthrad_sct.final_refinement import constants as K  # noqa: E402
from synthrad_sct.final_refinement.safety import (  # noqa: E402
    assert_path_allowed,
    filter_train_records,
    load_train_val_split,
    sha256_file,
    verify_v1_checkpoint,
)


def main() -> int:
    out = K.REPORT_ROOT / "calibration"
    if out.exists():
        raise SystemExit(f"calibration directory exists (no overwrite): {out}")
    for p in (K.SPLIT_PATH, K.INDEX_PATH, K.MANIFEST_PATH, K.V1_CHECKPOINT):
        assert_path_allowed(p)
    t0 = time.time()
    v1_sha = verify_v1_checkpoint()
    split = load_train_val_split()
    train_ids = split["train"]
    records = json.loads(Path(K.INDEX_PATH).read_text(encoding="utf-8"))
    records = filter_train_records(records, train_ids)
    if {r["patient_id"] for r in records} != set(train_ids):
        raise SystemExit("not every training patient has slice records")

    import numpy as np
    import torch

    from synthrad_sct.final_refinement.calibration import calibrate_coefficients, calibrate_delta_cap
    from synthrad_sct.final_refinement.data import RefinementSliceDataset, collate
    from synthrad_sct.final_refinement.model import V1PreservingBoneRefiner, load_frozen_v1, v1_param_sha
    from synthrad_sct.inference.slice_inference import predict_slice

    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    gen = load_frozen_v1(K.V1_CHECKPOINT, device=device)
    v1_state_sha = v1_param_sha(gen)

    # V1 equivalence on real training slices: wrapper output vs historical predict_slice.
    probe = RefinementSliceDataset(sorted(records, key=lambda r: (r["patient_id"], r["slice_index"]))[:: max(1, len(records) // 64)][:64],
                                   augmentation={"enabled": False}, seed=0)
    wrapper = V1PreservingBoneRefiner(gen, delta_max_hu=K.CAP_CLAMP_HU[0]).to(device)
    max_diff = 0.0
    for i in range(len(probe)):
        b = collate([probe.load(i, None)])
        hist = predict_slice(gen, b["mr"][0, 0].numpy(), device)
        with torch.no_grad():
            o = wrapper(b["mr"].to(device))
        max_diff = max(max_diff, float(np.abs(o["v1_norm"].cpu().numpy()[0, 0] - hist).max()))
    del wrapper
    v1_record = {
        "checkpoint": str(K.V1_CHECKPOINT),
        "file_sha256": v1_sha,
        "expected_sha256": K.V1_SHA256,
        "match": v1_sha == K.V1_SHA256,
        "generator_state_sha256": v1_state_sha,
        "architecture": K.V1_ARCH,
        "wrapper_vs_historical_predict_slice_max_abs_norm": max_diff,
        "wrapper_equivalence_tolerance": 0.0,
        "n_probe_train_slices": len(probe),
        "device": torch.cuda.get_device_name(0),
    }
    if max_diff > 0.0:
        raise SystemExit(f"V1 wrapper output differs from historical path: {max_diff}")

    cap = calibrate_delta_cap(gen, records, train_ids, device=device, batch_size=16)
    torch.manual_seed(K.CALIBRATION_SEED)
    model = V1PreservingBoneRefiner(gen, delta_max_hu=cap["delta_max_hu"]).to(device)
    coeffs = calibrate_coefficients(model, records, train_ids, device=device, augmentation=K.V1_AUGMENTATION)
    if v1_param_sha(gen) != v1_state_sha:
        raise SystemExit("V1 parameters changed during calibration")

    frozen = {
        "experiment": "final_v1_preserving_bone_refinement_20261126",
        "arm": K.ARM,
        "cohort": "train",
        "split_path": str(K.SPLIT_PATH),
        "index_path": str(K.INDEX_PATH),
        "manifest_path": str(K.MANIFEST_PATH),
        "split_sha256": sha256_file(K.SPLIT_PATH),
        "v1_checkpoint": str(K.V1_CHECKPOINT),
        "v1_sha256": v1_sha,
        "v1_generator_state_sha256": v1_state_sha,
        "n_train_patients": len(train_ids),
        "train_centers": split["train_centers"],
        "n_train_slices": len(records),
        "image_size": list(K.V1_IMAGE_SIZE),
        "min_mask_fraction": K.V1_MIN_MASK_FRACTION,
        "augmentation": K.V1_AUGMENTATION,
        "sampling": "every training slice once per epoch, seed-specific permutation; no bone oversampling",
        "tau": K.GATE_TAU,
        "gate": "smoothstep((p-tau)/(1-tau)) for p>tau else exactly 0",
        "delta_max_hu": cap["delta_max_hu"],
        "delta_cap_unclamped_hu": cap["unclamped_percentile_hu"],
        "lambda_occ": coeffs["lambda_occ"],
        "lambda_preserve": coeffs["lambda_preserve"],
        "loss": "L_bone(Huber beta=50HU on HU/1000, ref bone) + lambda_occ*(BCE+SoftDice) + lambda_preserve*mean|gated|/1000 (ref non-bone)",
        "head_mid_channels": K.HEAD_MID_CHANNELS,
        "occ_init_prior": K.OCC_INIT_PRIOR,
        "epochs": K.EPOCHS,
        "save_epochs": list(K.SAVE_EPOCHS),
        "primary_epoch": K.PRIMARY_EPOCH,
        "lr": K.LEARNING_RATE,
        "scheduler": "none (constant LR)",
        "betas": list(K.ADAM_BETAS),
        "weight_decay": K.WEIGHT_DECAY,
        "batch_size": K.BATCH_SIZE,
        "num_workers": K.NUM_WORKERS,
        "amp": K.AMP_ENABLED,
        "ema": K.EMA_ENABLED,
        "validation_during_training": False,
        "checkpoint_selection": "none; epoch 12 primary by protocol",
        "seeds": list(K.SEEDS),
        "calibration_seed": K.CALIBRATION_SEED,
    }
    out.mkdir(parents=True)
    (out / "v1_verification.json").write_text(json.dumps(v1_record, indent=2), encoding="utf-8")
    (out / "delta_cap.json").write_text(json.dumps(cap, indent=2), encoding="utf-8")
    (out / "coefficients.json").write_text(json.dumps(coeffs, indent=2), encoding="utf-8")
    (out / "frozen_config.json").write_text(json.dumps(frozen, indent=2, sort_keys=True), encoding="utf-8")
    freeze = {
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "frozen_config_sha256": sha256_file(out / "frozen_config.json"),
        "delta_cap_sha256": sha256_file(out / "delta_cap.json"),
        "coefficients_sha256": sha256_file(out / "coefficients.json"),
        "seconds": round(time.time() - t0, 1),
        "validation_or_test_arrays_read": False,
    }
    (out / "freeze_record.json").write_text(json.dumps(freeze, indent=2), encoding="utf-8")
    print(json.dumps({"v1": v1_record, "cap": {k: cap[k] for k in ("unclamped_percentile_hu", "delta_max_hu", "was_clamped", "n_bone_voxels")},
                      "lambda_occ": coeffs["lambda_occ"], "lambda_preserve": coeffs["lambda_preserve"], **freeze}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
