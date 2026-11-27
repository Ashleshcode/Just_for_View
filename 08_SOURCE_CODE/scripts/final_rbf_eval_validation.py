"""ONE-TIME exploratory internal validation of V1 + RBF-301/302/303 (epoch 12).

Fail-closed: requires the scoped evaluation authorisation, all three runs COMPLETED,
epoch-12 primary checkpoint file/head hashes matching the run manifests, V1 SHA,
and fresh (non-existing) output directories. Validation cohort only (24 = 14 A + 10 C).
Saves validation prediction volumes (V1 + 3 refinements) with hashes for the next phase.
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

from synthrad_sct.final_refinement import constants as K  # noqa: E402
from synthrad_sct.final_refinement.safety import (  # noqa: E402
    FinalRefinementSafetyError,
    assert_path_allowed,
    sha256_file,
    verify_v1_checkpoint,
)

EVAL_DIR = K.REPORT_ROOT / "validation_eval"
PRED_DIR = K.RUN_ROOT / "validation_predictions"
V1_HIST_CSV = K.V1_RUN_DIR / "reports" / "native_val_comparison" / "patient_metrics_n24.csv"


def verify_runs() -> dict:
    calib = K.REPORT_ROOT / "calibration"
    freeze = json.loads((calib / "freeze_record.json").read_text(encoding="utf-8"))
    out = {}
    import torch

    from synthrad_sct.final_refinement.model import RefinementHeads, heads_payload_sha

    for rid, seed in zip(K.RUN_IDS, K.SEEDS):
        rd = K.RUN_ROOT / rid
        man = json.loads((rd / "run_manifest.json").read_text(encoding="utf-8"))
        if man.get("status") != "COMPLETED" or not (rd / "COMPLETED.json").is_file():
            raise FinalRefinementSafetyError(f"{rid} not COMPLETED")
        if man["frozen_config_sha256"] != freeze["frozen_config_sha256"] or man["v1_checkpoint_sha256"] != K.V1_SHA256:
            raise FinalRefinementSafetyError(f"{rid} manifest config/V1 hash mismatch")
        if not man.get("v1_unchanged"):
            raise FinalRefinementSafetyError(f"{rid} reports V1 change")
        ck = man["checkpoints"]
        if sorted(int(e) for e in ck) != list(K.SAVE_EPOCHS):
            raise FinalRefinementSafetyError(f"{rid} checkpoint epochs {sorted(ck)}")
        for e, info in ck.items():
            if sha256_file(rd / "checkpoints" / info["file"]) != info["file_sha256"]:
                raise FinalRefinementSafetyError(f"{rid} epoch {e} checkpoint file hash mismatch")
        prim = ck[str(K.PRIMARY_EPOCH)]
        p = rd / "checkpoints" / prim["file"]
        if p.name != "epoch_12_primary.pt":
            raise FinalRefinementSafetyError(f"{rid} primary file {p.name}")
        payload = torch.load(p, map_location="cpu", weights_only=False)
        if int(payload["epoch"]) != K.PRIMARY_EPOCH or payload["role"] != "primary" or payload["run_id"] != rid or int(payload["seed"]) != seed:
            raise FinalRefinementSafetyError(f"{rid} primary payload identity mismatch")
        heads = RefinementHeads(128, 1, delta_max_hu=payload["delta_max_hu"], tau=payload["tau"])
        heads.load_state_dict(payload["heads"], strict=True)
        h = heads_payload_sha(heads)
        if h != payload["heads_sha256"] or h != prim["heads_sha256"]:
            raise FinalRefinementSafetyError(f"{rid} heads hash mismatch")
        out[rid] = {"seed": seed, "file": str(p), "file_sha256": prim["file_sha256"], "heads_sha256": prim["heads_sha256"],
                    "delta_max_hu": payload["delta_max_hu"], "tau": payload["tau"], "heads": heads}
    return out


def main() -> int:
    if os.environ.get(K.EVAL_AUTH_ENV) != K.EVAL_AUTH_VALUE:
        raise FinalRefinementSafetyError(f"{K.EVAL_AUTH_ENV} missing/wrong: one-time evaluation not authorised in this process")
    for d in (EVAL_DIR, PRED_DIR):
        assert_path_allowed(d)
        if d.exists():
            raise FinalRefinementSafetyError(f"one-time evaluation output exists (no re-evaluation): {d}")
    v1_sha = verify_v1_checkpoint()
    runs = verify_runs()

    import numpy as np
    import pandas as pd
    import torch

    from synthrad_sct.data.mha_io import write_mha
    from synthrad_sct.data.normalization import denormalize_ct
    from synthrad_sct.evaluation.option_b_protocol_a.aggregation import centre_stratified_summaries, patient_equal_summary
    from synthrad_sct.evaluation.option_b_protocol_a.patient_metrics import compute_patient_protocol_a_row
    from synthrad_sct.evaluation.option_b_protocol_a.real_data import build_real_eval_factories
    from synthrad_sct.final_refinement.analysis import REPORT_METRICS, across_seed_effects, effects_vs_reference, evaluate_screen
    from synthrad_sct.final_refinement.evaluation import distance_to_reference_bone_mm, extra_metrics, infer_patient
    from synthrad_sct.final_refinement.model import FrozenV1, load_frozen_v1, v1_param_sha
    from synthrad_sct.inference.volume_inference import predict_retained_slices_from_volume, stack_slices_to_volume

    EVAL_DIR.mkdir(parents=True)
    PRED_DIR.mkdir(parents=True)
    t0 = time.time()
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = False
    factories, info = build_real_eval_factories(
        split_path=K.SPLIT_PATH, index_path=K.INDEX_PATH, manifest_path=K.MANIFEST_PATH, cache_root=K.NATIVE_CACHE,
        arm_checkpoint="UNUSED_NOT_LOADED", arm="M0", seed=0, device_name="cuda",
    )
    patients = factories.list_validation_patients()
    counts = pd.Series([p["center"] for p in patients]).value_counts().to_dict()
    if len(patients) != K.EXPECTED_VAL_N or counts != K.EXPECTED_VAL_CENTERS:
        raise FinalRefinementSafetyError(f"validation cohort {len(patients)} {counts}")
    gen = load_frozen_v1(device=device)
    v1_state = v1_param_sha(gen)
    v1 = FrozenV1(gen)
    heads = {rid: r["heads"].to(device).eval() for rid, r in runs.items()}
    hist_v1 = pd.read_csv(V1_HIST_CSV) if V1_HIST_CSV.is_file() else None
    if hist_v1 is not None:
        hist_v1 = hist_v1[hist_v1["model"] == "baseline"].set_index("patient_id")

    arms = ["V1", *K.RUN_IDS]
    ckpt_sha = {"V1": v1_sha, **{rid: runs[rid]["file_sha256"] for rid in K.RUN_IDS}}
    rows = {a: [] for a in arms}
    pred_manifest, checks = [], []
    for i, meta in enumerate(patients):
        pid, centre = meta["patient_id"], meta["center"]
        tp = time.time()
        arr = factories.load_patient_arrays(pid)
        mri_n = np.asarray(arr["mr"], dtype=np.float32)
        mask = np.asarray(arr["mask"], dtype=np.float32)
        ct = np.asarray(arr["ct"], dtype=np.float32)
        geom = dict(arr["geometry"])
        res = infer_patient(v1=v1, heads=heads, mri_n=mri_n, mask=mask, device=device)
        hist = predict_retained_slices_from_volume(gen, mri_n, res["retained_indices"], device, image_size=K.V1_IMAGE_SIZE)
        v1_hist_hu = denormalize_ct(stack_slices_to_volume(hist, mri_n.shape, fill_value=-1.0), K.CT_MIN_HU, K.CT_MAX_HU)
        v1_vs_hist = float(np.abs(res["v1_hu"] - v1_hist_hu).max())
        del hist, v1_hist_hu
        dist = distance_to_reference_bone_mm(ct, mask, geom["spacing"])
        preds = {"V1": res["v1_hu"], **res["final_hu"]}
        for arm in arms:
            pred = preds[arm]
            row = compute_patient_protocol_a_row(
                pred_hu=pred, gt_hu=ct, mask=mask, geometry=geom, patient_id=pid, center=centre,
                arm="V1" if arm == "V1" else "RBF", seed=42 if arm == "V1" else runs[arm]["seed"],
                epoch=0 if arm == "V1" else K.PRIMARY_EPOCH, ref_geometry=geom,
            )
            row["run_identity"] = arm
            row.update(extra_metrics(pred=pred, gt=ct, mask=mask, v1_hu=None if arm == "V1" else res["v1_hu"], dist_mm=None if arm == "V1" else dist))
            if arm != "V1":
                row["gate_open_frac_256_domain"] = res["gate_open_frac_256"][arm]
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
        checks.append({
            "patient_id": pid, "center": centre, "n_retained": len(res["retained_indices"]),
            "v1_wrapper_vs_historical_norm_max_abs": res["max_abs_v1_wrapper_vs_historical_norm"],
            "v1_native_vs_historical_function_max_abs_hu": v1_vs_hist,
            "v1_mae_this_run": rows["V1"][-1]["mae_hu"], "v1_mae_historical_native_val_csv": hist_mae,
            "v1_mae_abs_diff_vs_historical_csv": abs(rows["V1"][-1]["mae_hu"] - hist_mae),
            "seconds": round(time.time() - tp, 1),
        })
        print(json.dumps(checks[-1]), flush=True)
        del res, preds, dist, mri_n, mask, ct, arr
        torch.cuda.empty_cache()
    if v1_param_sha(gen) != v1_state:
        raise FinalRefinementSafetyError("V1 parameters changed during evaluation")

    dfs = {a: pd.DataFrame(rows[a]) for a in arms}
    for a, df in dfs.items():
        if len(df) != K.EXPECTED_VAL_N or df["patient_id"].duplicated().any():
            raise FinalRefinementSafetyError(f"{a} table incomplete or duplicated")
        df.to_csv(EVAL_DIR / f"patient_metrics_{a}.csv", index=False)
    pd.DataFrame(checks).to_csv(EVAL_DIR / "v1_path_equivalence_checks.csv", index=False)
    pd.DataFrame(pred_manifest).to_csv(EVAL_DIR / "prediction_volume_manifest.csv", index=False)

    extra_keys = [m for m in REPORT_METRICS if m not in ("psnr",)]
    summaries = {}
    for a, df in dfs.items():
        s = centre_stratified_summaries(df)
        for scope, sub in (("combined", df), ("center_A", df[df.center == "A"]), ("center_C", df[df.center == "C"])):
            s[scope]["extra"] = patient_equal_summary(sub.to_dict(orient="records"), keys=extra_keys + [
                c for c in df.columns if c.startswith(("corr_", "fp_corr_", "gate_open"))])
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
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "seconds": round(time.time() - t0, 1),
        "label": "exploratory internal validation (validation cohort has prior use)",
        "n_patients": len(patients), "center_counts": counts,
        "arms": arms, "checkpoint_sha256": ckpt_sha,
        "heads_sha256": {rid: runs[rid]["heads_sha256"] for rid in K.RUN_IDS},
        "v1_generator_state_sha256": v1_state,
        "max_v1_wrapper_vs_historical_norm": max(c["v1_wrapper_vs_historical_norm_max_abs"] for c in checks),
        "max_v1_native_vs_historical_function_hu": max(c["v1_native_vs_historical_function_max_abs_hu"] for c in checks),
        "max_v1_mae_abs_diff_vs_historical_csv": float(np.nanmax([c["v1_mae_abs_diff_vs_historical_csv"] for c in checks])),
        "bootstrap": {"n": K.BOOTSTRAP_N, "seed": K.BOOTSTRAP_SEED, "stratified": "centre", "unit": "patient"},
        "aggregation": "patient-equal",
        "test_accessed": False, "training_performed": False, "repeat_evaluation": False,
        "prediction_dir": str(PRED_DIR),
        "screen_all_pass": screen["all_pass"], "decision": screen["decision"],
    }
    (EVAL_DIR / "evaluation_provenance.json").write_text(json.dumps(prov, indent=2), encoding="utf-8")
    print(json.dumps({k: prov[k] for k in ("seconds", "max_v1_wrapper_vs_historical_norm", "max_v1_native_vs_historical_function_hu",
                                           "max_v1_mae_abs_diff_vs_historical_csv", "screen_all_pass", "decision")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
