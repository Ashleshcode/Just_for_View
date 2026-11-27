"""Build the audit package tables/figures/provenance after the one-time evaluation.

Reads only artefacts already produced (calibration, run dirs, validation_eval). No inference.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from synthrad_sct.final_refinement import constants as K  # noqa: E402
from synthrad_sct.final_refinement.safety import sha256_file  # noqa: E402

R = K.REPORT_ROOT
EV = R / "validation_eval"
FIG = R / "figures"
KEY = [
    ("mae_hu", "Overall MAE (HU)"), ("rmse_hu", "RMSE (HU)"), ("ssim", "SSIM"), ("ms_ssim", "MS-SSIM"),
    ("soft_mae_hu", "Soft MAE (HU)"), ("soft_signed_mean_hu", "Soft signed (HU)"),
    ("air_mae_hu", "Air MAE (HU)"), ("air_signed_mean_hu", "Air signed (HU)"),
    ("bone_mae_hu", "Bone MAE (HU)"), ("bone_signed_mean_hu", "Bone signed (HU)"),
    ("dense_bone_mae_hu", "Dense-bone MAE (HU)"), ("dense_bone_signed_mean_hu", "Dense signed (HU)"),
    ("bone_precision", "Bone precision"), ("bone_recall", "Bone recall"), ("bone_dice", "Bone Dice"),
    ("fp_bone_frac", "FP bone fraction"), ("auprc", "AUPRC"),
    ("bin_200_500_mae_hu", "[200,500) MAE"), ("bin_500_1000_mae_hu", "[500,1000) MAE"),
    ("bin_1000_1500_mae_hu", "[1000,1500) MAE"), ("bin_1500_3071_mae_hu", "[1500,3071] MAE"),
    ("bin_200_500_recall_200", "[200,500) recall"), ("bin_500_1000_recall_200", "[500,1000) recall"),
    ("bin_1000_1500_recall_200", "[1000,1500) recall"), ("bin_1500_3071_recall_200", "[1500,3071] recall"),
]


def fmt(x: float, nd: int = 3) -> str:
    if x is None or not np.isfinite(x):
        return "NA"
    return f"{x:.{nd}g}" if abs(x) < 1 else f"{x:.2f}"


def main() -> int:
    FIG.mkdir(exist_ok=True)
    # ---------------- checkpoint index, configs, epoch logs
    ck_rows, tr_rows = [], []
    (R / "resolved_configs").mkdir(exist_ok=True)
    (R / "run_manifests").mkdir(exist_ok=True)
    (R / "epoch_logs").mkdir(exist_ok=True)
    for rid in K.RUN_IDS:
        rd = K.RUN_ROOT / rid
        for src, sub in (("resolved_config.json", "resolved_configs"), ("run_manifest.json", "run_manifests"), ("epoch_log.jsonl", "epoch_logs")):
            dst = R / sub / f"{rid}_{src}"
            if not dst.exists():
                shutil.copy2(rd / src, dst)
        man = json.loads((rd / "run_manifest.json").read_text(encoding="utf-8"))
        for e, info in sorted(man["checkpoints"].items(), key=lambda kv: int(kv[0])):
            p = rd / "checkpoints" / info["file"]
            ck_rows.append({"run_id": rid, "epoch": int(e), "role": info["role"], "file": str(p.relative_to(_REPO)).replace("\\", "/"),
                            "bytes": p.stat().st_size, "file_sha256": info["file_sha256"], "file_sha256_reverified": sha256_file(p),
                            "heads_sha256": info["heads_sha256"], "v1_checkpoint_sha256": man["v1_checkpoint_sha256"]})
        for line in (rd / "epoch_log.jsonl").read_text(encoding="utf-8").splitlines():
            j = json.loads(line)
            row = {"run_id": rid, "epoch": j["epoch"], "steps": j["steps"], "seconds": j["epoch_seconds"], "gpu_peak_mb": j["gpu_peak_mem_mb"],
                   "lr": j["lr"][0] if j["lr"] else None, "nonfinite": j["skipped_nonfinite"], "order_digest": j["order_digest"],
                   "grad_occ_mean": j["grad_norm_occ"]["mean"], "grad_res_mean": j["grad_norm_res"]["mean"], "v1_unchanged": j["v1_params_unchanged"]}
            row.update({f"mean_{k}": v for k, v in j["means"].items()})
            tr_rows.append(row)
    ck = pd.DataFrame(ck_rows)
    assert (ck["file_sha256"] == ck["file_sha256_reverified"]).all()
    ck.to_csv(R / "checkpoint_sha256_index.csv", index=False)
    tr = pd.DataFrame(tr_rows)
    tr.to_csv(R / "training_epoch_summary.csv", index=False)

    fig, axes = plt.subplots(1, 4, figsize=(17, 3.8))
    for rid, g in tr.groupby("run_id"):
        for ax, col, title in zip(axes, ("mean_L_bone", "mean_L_occ", "mean_L_preserve", "mean_gate_open_frac_nonbone"),
                                  ("L_bone (Huber, HU/1000)", "L_occ (BCE+SoftDice)", "L_preserve (mean |corr|/1000, non-bone)", "Gate-open fraction, ref non-bone (256 px)")):
            ax.plot(g["epoch"], g[col], marker="o", ms=3, label=rid)
            ax.set_title(title, fontsize=9)
            ax.set_xlabel("epoch")
    axes[0].legend(fontsize=8)
    fig.suptitle("Training curves (training slices only; no validation during training)", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "fig1_training_curves.png", dpi=150)
    fig.savefig(FIG / "fig1_training_curves.svg")
    plt.close(fig)

    # ---------------- results tables
    seeds = {rid: pd.read_csv(EV / f"paired_effects_{rid}_minus_V1.csv").set_index("metric") for rid in K.RUN_IDS}
    across = pd.read_csv(EV / "paired_effects_across_seed_mean_minus_V1.csv").set_index("metric")
    screen = json.loads((EV / "internal_screen_decision.json").read_text(encoding="utf-8"))
    lines = ["| Metric | V1 mean | " + " | ".join(f"{r} Δ [95% CI]" for r in K.RUN_IDS) + " | Across-seed Δ [95% CI, patient resampling] | Seed SD of Δ | Centre A Δ | Centre C Δ |",
             "|---|---|" + "---|" * (len(K.RUN_IDS) + 4)]
    key_rows = []
    for m, label in KEY:
        if m not in across.index:
            continue
        a = across.loc[m]
        cells = [f"{fmt(seeds[r].loc[m, 'delta_mean'])} [{fmt(seeds[r].loc[m, 'ci95_low'])}, {fmt(seeds[r].loc[m, 'ci95_high'])}]" for r in K.RUN_IDS]
        lines.append(f"| {label} | {fmt(a['ref_mean'])} | " + " | ".join(cells) +
                     f" | {fmt(a['delta_mean'])} [{fmt(a['ci95_low_patient_resampling'])}, {fmt(a['ci95_high_patient_resampling'])}] | {fmt(a['seed_sd_of_delta_means'])} | {fmt(a['delta_mean_center_A'])} | {fmt(a['delta_mean_center_C'])} |")
        key_rows.append({"metric": m, "label": label, "v1_mean": a["ref_mean"],
                         **{f"{r}_delta": seeds[r].loc[m, "delta_mean"] for r in K.RUN_IDS},
                         **{f"{r}_ci_low": seeds[r].loc[m, "ci95_low"] for r in K.RUN_IDS},
                         **{f"{r}_ci_high": seeds[r].loc[m, "ci95_high"] for r in K.RUN_IDS},
                         **{f"{r}_better_worse": f"{seeds[r].loc[m, 'dir_better']}/{seeds[r].loc[m, 'dir_worse']}" for r in K.RUN_IDS},
                         "across_delta": a["delta_mean"], "across_ci_low": a["ci95_low_patient_resampling"], "across_ci_high": a["ci95_high_patient_resampling"],
                         "seed_sd": a["seed_sd_of_delta_means"], "seed_range": a["seed_range_of_delta_means"],
                         "across_better_worse": f"{a['dir_better']}/{a['dir_worse']}",
                         "centre_A_delta": a["delta_mean_center_A"], "centre_C_delta": a["delta_mean_center_C"],
                         "worst_patient_delta": a["worst_patient_delta"], "worst_patient_id": a["worst_patient_id"]})
    pd.DataFrame(key_rows).to_csv(R / "key_results_table.csv", index=False)
    (R / "key_results_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    scr = ["| Criterion | Observed | Pass |", "|---|---|---|"]
    for c in screen["criteria"]:
        scr.append(f"| {c['criterion']} | `{json.dumps(c['observed'], default=float)}` | {'PASS' if c['pass'] else 'FAIL'} |")
    scr.append(f"\n**All pass:** {screen['all_pass']}  \n**Decision:** {screen['decision']}")
    (R / "internal_screen_table.md").write_text("\n".join(scr) + "\n", encoding="utf-8")

    # correction / FP-anatomy summary
    corr_cols = None
    crow = []
    for rid in K.RUN_IDS:
        df = pd.read_csv(EV / f"patient_metrics_{rid}.csv")
        corr_cols = [c for c in df.columns if c.startswith(("corr_", "fp_corr_", "gate_open"))]
        for scope, sub in (("combined", df), ("A", df[df.center == "A"]), ("C", df[df.center == "C"])):
            crow.append({"run_id": rid, "scope": scope, "n": len(sub), **{c: float(np.nanmean(sub[c])) for c in corr_cols}})
    pd.DataFrame(crow).to_csv(R / "correction_and_fp_anatomy_summary.csv", index=False)

    # ---------------- figures
    show = ["mae_hu", "soft_mae_hu", "air_mae_hu", "bone_mae_hu", "dense_bone_mae_hu", "fp_bone_frac", "bone_recall", "bone_precision"]
    fig, axes = plt.subplots(2, 4, figsize=(16, 7))
    for ax, m in zip(axes.ravel(), show):
        xs, ys, lo, hi = [], [], [], []
        for i, r in enumerate(K.RUN_IDS):
            xs.append(i); ys.append(seeds[r].loc[m, "delta_mean"]); lo.append(seeds[r].loc[m, "ci95_low"]); hi.append(seeds[r].loc[m, "ci95_high"])
        a = across.loc[m]
        xs.append(3.4); ys.append(a["delta_mean"]); lo.append(a["ci95_low_patient_resampling"]); hi.append(a["ci95_high_patient_resampling"])
        ys, lo, hi = map(np.array, (ys, lo, hi))
        ax.errorbar(xs, ys, yerr=[ys - lo, hi - ys], fmt="o", capsize=4, color="k")
        ax.axhline(0, color="grey", lw=0.8)
        lim = {"soft_mae_hu": 1.5, "air_mae_hu": 3.0, "fp_bone_frac": 0.005, "mae_hu": 1.5}.get(m)
        if lim is not None:
            ax.axhline(lim, color="tab:red", ls="--", lw=1, label="predeclared upper-CI limit")
            ax.legend(fontsize=7)
        ax.set_xticks(xs, [*K.RUN_IDS, "across-seed"], fontsize=8)
        ax.set_title(f"Δ {m} (candidate − V1)", fontsize=9)
    fig.suptitle("Patient-equal paired deltas vs V1, 95% centre-stratified bootstrap CI (n=24; exploratory internal validation)", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "fig2_paired_deltas_vs_v1.png", dpi=150)
    fig.savefig(FIG / "fig2_paired_deltas_vs_v1.svg")
    plt.close(fig)

    pp = pd.read_csv(EV / "per_patient_across_seed_mean_deltas.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, (xm, ym) in zip(axes, (("bone_mae_hu", "soft_mae_hu"), ("bone_mae_hu", "mae_hu"))):
        for c, col in (("A", "tab:blue"), ("C", "tab:orange")):
            s = pp[pp.center == c]
            ax.scatter(s[f"acrossseed_delta_{xm}"], s[f"acrossseed_delta_{ym}"], c=col, label=f"Centre {c}", s=25)
        ax.axhline(0, color="grey", lw=0.8); ax.axvline(0, color="grey", lw=0.8)
        ax.set_xlabel(f"Δ {xm} (HU, across-seed mean)"); ax.set_ylabel(f"Δ {ym} (HU, across-seed mean)")
        ax.legend(fontsize=8)
    fig.suptitle("Per-patient across-seed mean deltas vs V1 (each point = one patient)", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "fig3_per_patient_tradeoff.png", dpi=150)
    fig.savefig(FIG / "fig3_per_patient_tradeoff.svg")
    plt.close(fig)

    # ---------------- provenance
    def git(*a):
        return subprocess.run(["git", *a], cwd=_REPO, capture_output=True, text=True).stdout.strip()

    status_end = git("status", "--short").splitlines()
    status_start = (R / "git_status_start.txt").read_text(encoding="utf-8", errors="replace").splitlines()
    new_entries = sorted(set(status_end) - set(l.rstrip() for l in status_start))
    removed = sorted(set(l.rstrip() for l in status_start) - set(status_end))
    (R / "git_status_end.txt").write_text("\n".join(status_end) + "\n", encoding="utf-8")
    pm = pd.read_csv(EV / "prediction_volume_manifest.csv")
    prov = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
        "head_start": "03ce1c8f57d082a3e83ba4c8bf3930c192e8503b",
        "head_end": git("rev-parse", "HEAD"),
        "git_status_new_entries": new_entries,
        "git_status_entries_removed_or_changed": removed,
        "no_stage_commit_push_or_destructive_git": True,
        "files_added": [
            "src/synthrad_sct/final_refinement/{__init__,constants,safety,model,losses,data,calibration,training,evaluation,analysis}.py",
            "scripts/final_rbf_{calibrate,freeze_record,dry_check,launch,train,eval_validation,report}.py",
            "tests/final_refinement/test_final_rbf{,_analysis,_eval_smoke}.py",
            str(K.RUN_ROOT.relative_to(_REPO)), str(R.relative_to(_REPO)),
        ],
        "historical_files_modified": [],
        "v1_checkpoint": str(K.V1_CHECKPOINT), "v1_sha256": K.V1_SHA256,
        "seeds": list(K.SEEDS), "run_ids": list(K.RUN_IDS),
        "n_train": K.EXPECTED_TRAIN_N, "train_centers": K.EXPECTED_TRAIN_CENTERS,
        "n_val": K.EXPECTED_VAL_N, "val_centers": K.EXPECTED_VAL_CENTERS,
        "test_set_accessed": False,
        "test_ids_counted_only_from_split_file": K.EXPECTED_TEST_N,
        "checkpoints": ck_rows,
        "n_prediction_volumes": int(len(pm)),
        "prediction_volume_root": str(K.RUN_ROOT / "validation_predictions"),
        "commands": json.loads((R / "commands_run.json").read_text(encoding="utf-8")) if (R / "commands_run.json").exists() else [],
        "report_file_hashes": {str(p.relative_to(R)).replace("\\", "/"): sha256_file(p) for p in sorted(R.rglob("*"))
                               if p.is_file() and p.name not in ("provenance_manifest.json",)},
    }
    (R / "provenance_manifest.json").write_text(json.dumps(prov, indent=2, default=str), encoding="utf-8")
    print(json.dumps({"new_git_entries": new_entries, "removed": removed, "n_ckpt": len(ck_rows), "n_pred": len(pm)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
