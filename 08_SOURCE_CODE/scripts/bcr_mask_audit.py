"""Stage 1 (train-only): bone-core target precompute + MRI body mask audit.

* Reads ONLY the 110 training patients (never validation / test).
* Writes native bone-core targets ``RUN_ROOT/core_targets/<pid>.npy`` (bool, one-time) plus a hash manifest.
* Audits the MRI-only body mask (raw MRI + spacing) against the provided outline and the reference
  bone / bone-core / dense bone (diagnostics only: neither CT nor outline builds the mask).
* Checks NPZ-slice <-> native-slice alignment (nearest-resize of native bone vs the NPZ CT bone).
* Output -> ``REPORT_ROOT/mask_audit/`` (refuses to run if it exists).
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from synthrad_sct.bone_core_refinement import constants as K  # noqa: E402
from synthrad_sct.bone_core_refinement import masks as M  # noqa: E402
from synthrad_sct.bone_core_refinement.data import nearest_resize_2d  # noqa: E402
from synthrad_sct.bone_core_refinement.native_io import PatientVolumeLoader  # noqa: E402
from synthrad_sct.bone_core_refinement.runtime import CORE_DIR, MASK_AUDIT_DIR  # noqa: E402
from synthrad_sct.bone_core_refinement.safety import (  # noqa: E402
    assert_path_allowed,
    filter_train_records,
    load_train_val_split,
    sha256_file,
)
from synthrad_sct.data.dataset import SliceDataset  # noqa: E402
from synthrad_sct.data.normalization import denormalize_ct  # noqa: E402


def _dice(a: np.ndarray, b: np.ndarray) -> float:
    s = int(a.sum()) + int(b.sum())
    return float(2 * (a & b).sum() / s) if s else float("nan")


def main() -> int:
    for d in (MASK_AUDIT_DIR, CORE_DIR):
        assert_path_allowed(d)
        if d.exists():
            raise SystemExit(f"output exists (no overwrite): {d}")
    t0 = time.time()
    split = load_train_val_split()
    train_ids = split["train"]
    records = filter_train_records(json.loads(Path(K.INDEX_PATH).read_text(encoding="utf-8")), train_ids)
    by_pid: dict[str, list[dict]] = {}
    for r in records:
        by_pid.setdefault(r["patient_id"], []).append(r)
    if set(by_pid) != set(train_ids):
        raise SystemExit("not every training patient has slice records")
    loader = PatientVolumeLoader(train_ids)  # training patients only
    MASK_AUDIT_DIR.mkdir(parents=True)
    CORE_DIR.mkdir(parents=True)

    rows, manifest, failures = [], {}, []
    for i, pid in enumerate(train_ids):
        tp = time.time()
        try:
            v = loader.load_raw(pid)
            ct, outline, sp = v["ct_hu"], v["outline"], v["spacing_zyx"]
            bone = M.reference_bone_mask(ct, outline)
            core = M.erode_bone_core_volume(bone, spacing_zyx=sp)
            np.save(CORE_DIR / f"{pid}.npy", core)
            stats = M.core_support_stats(ct, outline, core, spacing_zyx=sp)
            body, meta = M.mri_body_mask(v["mri_raw"], spacing_zyx=sp)
            dense = (ct >= K.DENSE_BONE_HU) & outline
            nout = max(int(outline.sum()), 1)
            row = {
                "patient_id": pid, "center": v["center"], "status": "OK", "shape_zyx": list(ct.shape),
                **{k: stats[k] for k in ("n_bone", "n_core", "core_frac_of_bone", "n_dense_bone", "n_dense_in_core",
                                         "dense_core_frac", "n_empty_core_slices")},
                "spacing_zyx": list(sp),
                "body_n_voxels": int(body.sum()), "outline_n_voxels": nout,
                "outline_covered_by_body": float((body & outline).sum() / nout),
                "body_outside_outline_frac": float((body & ~outline).sum() / max(int(body.sum()), 1)),
                "body_vs_outline_dice": _dice(body, outline),
                "bone_in_body": float((bone & body).sum() / max(int(bone.sum()), 1)),
                "core_in_body": float((core & body).sum() / max(int(core.sum()), 1)),
                "dense_in_body": float((dense & body).sum() / max(int(dense.sum()), 1)),
                "otsu_threshold": meta["otsu_threshold"], "body_n_components": meta["n_components_before_keep_largest"],
            }
            # NPZ <-> native alignment: a few slices per patient
            recs = sorted(by_pid[pid], key=lambda r: int(r["slice_index"]))
            picks = [recs[j] for j in sorted({0, len(recs) // 4, len(recs) // 2, (3 * len(recs)) // 4, len(recs) - 1})]
            dices, core_in_npz_bone = [], []
            for r in picks:
                mr_s, ct_s, mk_s = SliceDataset._load_npz_arrays(r["path"])
                z = int(r["slice_index"])
                if z >= ct.shape[0]:
                    raise RuntimeError(f"slice_index {z} outside native volume {ct.shape}")
                npz_bone = (denormalize_ct(ct_s, K.CT_MIN_HU, K.CT_MAX_HU) >= K.BONE_HU) & (mk_s > 0.5)
                nat_bone = nearest_resize_2d(bone[z], ct_s.shape) > 0.5
                nat_core = nearest_resize_2d(core[z], ct_s.shape) > 0.5
                if npz_bone.any() or nat_bone.any():
                    dices.append(_dice(npz_bone, nat_bone))
                if nat_core.any():
                    core_in_npz_bone.append(float((nat_core & npz_bone).sum() / nat_core.sum()))
            row["npz_native_bone_dice_min"] = float(np.min(dices)) if dices else float("nan")
            row["npz_native_bone_dice_mean"] = float(np.mean(dices)) if dices else float("nan")
            row["npz_core_inside_npz_bone_min"] = float(np.min(core_in_npz_bone)) if core_in_npz_bone else float("nan")
            row["n_npz_slices_checked"] = len(picks)
            manifest[pid] = {"sha256": sha256_file(CORE_DIR / f"{pid}.npy"), "shape": list(core.shape), "n_core": stats["n_core"]}
            del v, ct, outline, bone, core, body, dense
        except Exception as exc:  # fail closed per patient, keep auditing the rest
            failures.append({"patient_id": pid, "error": f"{type(exc).__name__}: {exc}"})
            row = {"patient_id": pid, "center": loader.centre(pid), "status": f"FAILED: {type(exc).__name__}: {exc}"}
        row["seconds"] = round(time.time() - tp, 1)
        rows.append(row)
        print(f"[{i + 1}/{len(train_ids)}] {pid} {row['status']} {row['seconds']}s", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(MASK_AUDIT_DIR / "per_patient_mask_audit.csv", index=False)
    ok = df[df["status"] == "OK"]
    summ = {
        "n_patients": len(df), "n_ok": int(len(ok)), "n_failed": len(failures), "failures": failures,
        "erosion_mm": K.CORE_EROSION_MM,
        "n_patients_empty_core": int((ok["n_core"] == 0).sum()) if len(ok) else None,
        "core_frac_of_bone": {"mean": float(ok["core_frac_of_bone"].mean()), "min": float(ok["core_frac_of_bone"].min()), "max": float(ok["core_frac_of_bone"].max())} if len(ok) else None,
        "dense_core_frac_mean": float(ok["dense_core_frac"].mean()) if len(ok) else None,
        "n_empty_core_slices_total": int(ok["n_empty_core_slices"].sum()) if len(ok) else None,
        "body_vs_outline_dice": {"mean": float(ok["body_vs_outline_dice"].mean()), "min": float(ok["body_vs_outline_dice"].min())} if len(ok) else None,
        "bone_in_body": {"mean": float(ok["bone_in_body"].mean()), "min": float(ok["bone_in_body"].min())} if len(ok) else None,
        "core_in_body": {"mean": float(ok["core_in_body"].mean()), "min": float(ok["core_in_body"].min())} if len(ok) else None,
        "dense_in_body": {"mean": float(ok["dense_in_body"].mean()), "min": float(ok["dense_in_body"].min())} if len(ok) else None,
        "npz_native_bone_dice_min_over_patients": float(ok["npz_native_bone_dice_min"].min()) if len(ok) else None,
        "npz_native_bone_dice_mean": float(ok["npz_native_bone_dice_mean"].mean()) if len(ok) else None,
        "by_centre": {c: {"n": int((ok.center == c).sum()),
                          "core_frac_of_bone_mean": float(ok[ok.center == c]["core_frac_of_bone"].mean()),
                          "bone_in_body_mean": float(ok[ok.center == c]["bone_in_body"].mean()),
                          "core_in_body_min": float(ok[ok.center == c]["core_in_body"].min())} for c in ("A", "C") if (ok.center == c).any()},
        "validation_or_test_arrays_read": False,
        "seconds": round(time.time() - t0, 1),
    }
    (MASK_AUDIT_DIR / "mask_audit_summary.json").write_text(json.dumps(summ, indent=2), encoding="utf-8")
    core_manifest = {
        "generated_utc": datetime.now(timezone.utc).isoformat(), "erosion_mm": K.CORE_EROSION_MM,
        "rule": "erode_bone_core_volume((CT>=200) & outline, native spacing), in-plane physical EDT >= 2 mm; Z not eroded",
        "n_patients": len(manifest), "patients": manifest,
    }
    (MASK_AUDIT_DIR / "core_manifest.json").write_text(json.dumps(core_manifest, indent=2), encoding="utf-8")
    print(json.dumps({k: summ[k] for k in ("n_ok", "n_failed", "core_frac_of_bone", "body_vs_outline_dice", "bone_in_body", "core_in_body", "seconds")}, indent=2))
    return 0 if not failures and len(ok) == K.EXPECTED_TRAIN_N else 2


if __name__ == "__main__":
    raise SystemExit(main())
