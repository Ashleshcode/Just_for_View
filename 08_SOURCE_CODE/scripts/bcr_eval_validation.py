"""ONE-TIME exploratory internal validation of V1 + BCR-401..405 (epoch 12, frozen OOF gate threshold).

Fail-closed: requires the scoped evaluation authorisation, all five BCR runs COMPLETED, epoch-12 primary
checkpoint file/head hashes matching the run manifests, the frozen OOF threshold record, the V1 SHA, and fresh
(non-existing) output directories. Validation cohort only (24 = 14 A + 10 C); the test cohort is never opened.
Saves validation prediction volumes (V1 + 5 refinements) with hashes for the next phase.

V1 MRI normalisation / slice retention use the provided outline (historical V1 bit-stability). The correction
gate uses only p_core and the MRI-only body mask.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO / "src"))

from synthrad_sct.bone_core_refinement import constants as K  # noqa: E402
from synthrad_sct.bone_core_refinement.runtime import (  # noqa: E402
    EVAL_DIR,
    PRED_DIR,
    load_primary_heads,
    verify_calibration_freeze,
    verify_completed_run,
    verify_threshold_freeze,
)
from synthrad_sct.bone_core_refinement.safety import (  # noqa: E402
    BoneCoreSafetyError,
    assert_path_allowed,
    load_train_val_split,
    sha256_file,
    verify_v1_checkpoint,
)

V1_HIST_CSV = K.V1_RUN_DIR / "reports" / "native_val_comparison" / "patient_metrics_n24.csv"


def main() -> int:
    if os.environ.get(K.EVAL_AUTH_ENV) != K.EVAL_AUTH_VALUE:
        raise BoneCoreSafetyError(f"{K.EVAL_AUTH_ENV} missing/wrong: one-time evaluation not authorised in this process")
    for d in (EVAL_DIR, PRED_DIR):
        assert_path_allowed(d)
        if d.exists():
            raise BoneCoreSafetyError(f"one-time evaluation output exists (no re-evaluation): {d}")
    v1_sha = verify_v1_checkpoint()
    frozen, freeze = verify_calibration_freeze()
    thr_rec = verify_threshold_freeze()
    threshold = float(thr_rec["threshold"])
    mans = {rid: verify_completed_run(rid, frozen_config_sha256=freeze["frozen_config_sha256"]) for rid in K.RUN_IDS}
    split = load_train_val_split()
    val_meta = [{"patient_id": p, "center": split["centre_of"][p]} for p in split["val"]]

    import numpy as np
    import pandas as pd
    import torch

    from synthrad_sct.bone_core_refinement import masks as M
    from synthrad_sct.bone_core_refinement.analysis import REPORT_METRICS, across_seed_effects, effects_vs_reference, evaluate_screen
    from synthrad_sct.bone_core_refinement.evaluation import distance_to_reference_bone_mm, extra_metrics, infer_patient
    from synthrad_sct.bone_core_refinement.model import FrozenV1, load_frozen_v1, v1_param_sha
    from synthrad_sct.bone_core_refinement.native_io import PatientVolumeLoader
    from synthrad_sct.data.mha_io import write_mha
    from synthrad_sct.data.normalization import denormalize_ct
    from synthrad_sct.evaluation.option_b_protocol_a.aggregation import centre_stratified_summaries, patient_equal_summary
    from synthrad_sct.evaluation.option_b_protocol_a.patient_metrics import compute_patient_protocol_a_row
    from synthrad_sct.inference.volume_inference import predict_retained_slices_from_volume, stack_slices_to_volume

    counts = pd.Series([p["center"] for p in val_meta]).value_counts().to_dict()
    if len(val_meta) != K.EXPECTED_VAL_N or counts != K.EXPECTED_VAL_CENTERS:
        raise BoneCoreSafetyError(f"validation cohort {len(val_meta)} {counts}")

    EVAL_DIR.mkdir(parents=True)
    PRED_DIR.mkdir(parents=True)
    t0 = time.time()
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = False
    gen = load_frozen_v1(device=device)
    v1_state = v1_param_sha(gen)
    if v1_state != frozen["v1_generator_state_sha256"]:
        raise BoneCoreSafetyError("V1 generator state hash differs from calibration record")
    v1 = FrozenV1(gen)
    heads, run_info = {}, {}
    for rid, seed in zip(K.RUN_IDS, K.SEEDS):
        h, info = load_primary_heads(rid, seed, mans[rid], v1.feature_channels, v1.in_channels)
        h.set_inference_threshold(threshold)
        heads[rid] = h.to(device).eval()
        run_info[rid] = {"seed": seed, **info}
    loader = PatientVolumeLoader([p["patient_id"] for p in val_meta])
    hist_v1 = pd.read_csv(V1_HIST_CSV) if V1_HIST_CSV.is_file() else None
    if hist_v1 is not None:
        hist_v1 = hist_v1[hist_v1["model"] == "baseline"].set_index("patient_id")

    arms = ["V1", *K.RUN_IDS]
    ckpt_sha = {"V1": v1_sha, **{rid: run_info[rid]["file_sha256"] for rid in K.RUN_IDS}}
    rows = {a: [] for a in arms}
    pred_manifest, checks = [], []
    for meta in val_meta:
        pid, centre = meta["patient_id"], meta["center"]
        tp = time.time()
        vin = loader.load_v1_input(pid)
        raw = loader.load_raw(pid)
        mri_n = np.asarray(vin["mri_n"], dtype=np.float32)
        outline_f = np.asarray(vin["outline_f"], dtype=np.float32)
        if not np.array_equal(raw["outline"], outline_f > 0.5):
            raise BoneCoreSafetyError(f"{pid}: raw outline differs from cached outline")
        ct, geom, sp = raw["ct_hu"], dict(vin["geometry"]), raw["spacing_zyx"]
        body, bmeta = M.mri_body_mask(raw["mri_raw"], spacing_zyx=sp)  # MRI + spacing only
        res = infer_patient(v1=v1, heads=heads, mri_n=mri_n, retained=vin["retained"], mri_body=body, device=device)
        hist = predict_retained_slices_from_volume(gen, mri_n, res["retained_indices"], device, image_size=K.V1_IMAGE_SIZE)
        v1_hist_hu = denormalize_ct(stack_slices_to_volume(hist, mri_n.shape, fill_value=-1.0), K.CT_MIN_HU, K.CT_MAX_HU)
        v1_vs_hist = float(np.abs(res["v1_hu"] - v1_hist_hu).max())
        del hist, v1_hist_hu
        # diagnostic-only reference core / distance (never used by inference)
        core = M.erode_bone_core_volume(M.reference_bone_mask(ct, raw["outline"]), spacing_zyx=sp)
        dist = distance_to_reference_bone_mm(ct, outline_f, geom["spacing"])
        preds = {"V1": res["v1_hu"], **res["final_hu"]}
        for arm in arms:
            pred = preds[arm]
            row = compute_patient_protocol_a_row(
                pred_hu=pred, gt_hu=ct, mask=outline_f, geometry=geom, patient_id=pid, center=centre,
                arm="V1" if arm == "V1" else "BCR", seed=42 if arm == "V1" else run_info[arm]["seed"],
                epoch=0 if arm == "V1" else K.PRIMARY_EPOCH, ref_geometry=geom,
            )
            row["run_identity"] = arm
            row.update(extra_metrics(
                pred=pred, gt=ct, mask=outline_f, v1_hu=None if arm == "V1" else res["v1_hu"],
                dist_mm=None if arm == "V1" else dist, core=core,
                gate=None if arm == "V1" else res["gate"][arm], mri_body=body,
            ))
            if arm != "V1":
                row["gate_threshold"] = threshold
            arr_sha = hashlib.sha256(np.ascontiguousarray(pred, dtype=np.float32).tobytes()).hexdigest()
            row["prediction_sha256"] = arr_sha
            rows[arm].append(row)
            path = PRED_DIR / arm / f"{pid}_sct.mha"
            write_mha(pred, path, geom)
            pred_manifest.append({
                "arm": arm, "patient_id": pid, "center": centre, "split": "validation",
                "path": (str(path.relative_to(_REPO)) if path.is_relative_to(_REPO) else str(path)).replace("\\", "/"),
                "shape_zyx": list(pred.shape), "spacing_xyz": list(geom["spacing"]), "origin_xyz": list(geom["origin"]),
                "direction": list(geom["direction"]), "hu_min": float(pred.min()), "hu_max": float(pred.max()),
                "hu_clip_range": [K.CT_MIN_HU, K.CT_MAX_HU], "dtype": "float32",
                "checkpoint_sha256": ckpt_sha[arm], "v1_checkpoint_sha256": v1_sha,
                "prediction_array_sha256": arr_sha, "file_sha256": sha256_file(path),
            })
        hist_mae = float(hist_v1.loc[pid, "mae_hu"]) if hist_v1 is not None and pid in hist_v1.index else float("nan")
        outline_b = raw["outline"]
        checks.append({
            "patient_id": pid, "center": centre, "n_retained": len(res["retained_indices"]),
            "v1_wrapper_vs_historical_norm_max_abs": res["max_abs_v1_wrapper_vs_historical_norm"],
            "v1_native_vs_historical_function_max_abs_hu": v1_vs_hist,
            "v1_mae_this_run": rows["V1"][-1]["mae_hu"], "v1_mae_historical_native_val_csv": hist_mae,
            "v1_mae_abs_diff_vs_historical_csv": abs(rows["V1"][-1]["mae_hu"] - hist_mae),
            "mri_body_vs_outline_dice": float(2 * (body & outline_b).sum() / max(int(body.sum()) + int(outline_b.sum()), 1)),
            "mri_body_otsu": bmeta["otsu_threshold"],
            "core_in_mri_body": float((core & body).sum() / max(int(core.sum()), 1)),
            "bone_in_mri_body": float(((ct >= K.BONE_HU) & outline_b & body).sum() / max(int(((ct >= K.BONE_HU) & outline_b).sum()), 1)),
            "seconds": round(time.time() - tp, 1),
        })
        print(json.dumps(checks[-1]), flush=True)
        del res, preds, dist, mri_n, ct, raw, vin, body, core
        torch.cuda.empty_cache()
    if v1_param_sha(gen) != v1_state:
        raise BoneCoreSafetyError("V1 parameters changed during evaluation")

    dfs = {a: pd.DataFrame(rows[a]) for a in arms}
    for a, df in dfs.items():
        if len(df) != K.EXPECTED_VAL_N or df["patient_id"].duplicated().any():
            raise BoneCoreSafetyError(f"{a} table incomplete or duplicated")
        df.to_csv(EVAL_DIR / f"patient_metrics_{a}.csv", index=False)
    pd.DataFrame(checks).to_csv(EVAL_DIR / "v1_path_and_body_mask_checks.csv", index=False)
    pd.DataFrame(pred_manifest).to_csv(EVAL_DIR / "prediction_volume_manifest.csv", index=False)

    extra_keys = [m for m in REPORT_METRICS if m not in ("psnr",)]
    summaries = {}
    for a, df in dfs.items():
        s = centre_stratified_summaries(df)
        for scope, sub in (("combined", df), ("center_A", df[df.center == "A"]), ("center_C", df[df.center == "C"])):
            s[scope]["extra"] = patient_equal_summary(sub.to_dict(orient="records"), keys=extra_keys + [
                c for c in df.columns if c.startswith(("corr_", "fp_corr_", "gate_", "core_", "new_fp"))])
        summaries[a] = s
    (EVAL_DIR / "cohort_centre_summaries.json").write_text(json.dumps(summaries, indent=2, default=float), encoding="utf-8")

    seed_eff, seed_pp = {}, []
    for rid in K.RUN_IDS:
        eff, pt = effects_vs_reference(dfs[rid], dfs["V1"], rid, REPORT_METRICS)
        seed_eff[rid] = eff
        seed_pp.append(pt)
        eff.to_csv(EVAL_DIR / f"paired_effects_{rid}_minus_V1.csv", index=False)
    pd.concat(seed_pp).to_csv(EVAL_DIR / "per_patient_deltas_by_seed.csv", index=False)
    across, across_pp = across_seed_effects({rid: dfs[rid] for rid in K.RUN_IDS}, dfs["V1"], REPORT_METRICS)
    across.to_csv(EVAL_DIR / "paired_effects_across_seed_mean_minus_V1.csv", index=False)
    across_pp.to_csv(EVAL_DIR / "per_patient_across_seed_mean_deltas.csv", index=False)
    screen = evaluate_screen(seed_eff, across, across_pp)
    (EVAL_DIR / "internal_screen_decision.json").write_text(json.dumps(screen, indent=2, default=float), encoding="utf-8")
    prov = {
        "completed_utc": datetime.now(timezone.utc).isoformat(), "seconds": round(time.time() - t0, 1),
        "label": "exploratory internal validation (validation cohort has prior use)",
        "n_patients": len(val_meta), "center_counts": counts, "arms": arms, "checkpoint_sha256": ckpt_sha,
        "heads_sha256": {rid: run_info[rid]["heads_sha256"] for rid in K.RUN_IDS},
        "frozen_gate_threshold": threshold, "threshold_record": thr_rec,
        "v1_generator_state_sha256": v1_state,
        "max_v1_wrapper_vs_historical_norm": max(c["v1_wrapper_vs_historical_norm_max_abs"] for c in checks),
        "max_v1_native_vs_historical_function_hu": max(c["v1_native_vs_historical_function_max_abs_hu"] for c in checks),
        "max_v1_mae_abs_diff_vs_historical_csv": float(np.nanmax([c["v1_mae_abs_diff_vs_historical_csv"] for c in checks])),
        "bootstrap": {"n": K.BOOTSTRAP_N, "seed": K.BOOTSTRAP_SEED, "stratified": "centre", "unit": "patient"},
        "aggregation": "patient-equal", "test_accessed": False, "training_performed": False, "repeat_evaluation": False,
        "prediction_dir": str(PRED_DIR), "screen_all_pass": screen["all_pass"], "decision": screen["decision"],
    }
    (EVAL_DIR / "evaluation_provenance.json").write_text(json.dumps(prov, indent=2, default=str), encoding="utf-8")
    print(json.dumps({k: prov[k] for k in ("seconds", "frozen_gate_threshold", "max_v1_wrapper_vs_historical_norm",
                                           "max_v1_native_vs_historical_function_hu", "max_v1_mae_abs_diff_vs_historical_csv",
                                           "screen_all_pass", "decision")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
