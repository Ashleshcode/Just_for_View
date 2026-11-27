#!/usr/bin/env python
"""Forward-only dense-bone aux scale audit on validation NPZ batches.

Loads a frozen baseline checkpoint and the seed-42 validation SliceDataset.
No backward through the optimizer, no weight updates, no checkpoint writes,
no test-set access. Does not change the pre-registered λ=0.05.
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset

from synthrad_sct.config import load_config
from synthrad_sct.data.dataset import SliceDataset
from synthrad_sct.data.manifest import center_from_patient_id
from synthrad_sct.data.splitting import assert_no_overlap, load_split
from synthrad_sct.losses.pix2pix_losses import generator_loss
from synthrad_sct.models.registry import build_model
from synthrad_sct.training.checkpoint import load_checkpoint
from synthrad_sct.utils.device import describe_device, get_device
from synthrad_sct.utils.logging import setup_logging

OUT_DEFAULT = Path(
    "outputs/reports/adaptive_tissue_weighting/bone_gap_diagnostic/dense_aux_scale_audit"
)
BASELINE_CKPT = Path(
    "outputs/runs/20261009_084905_pix2pix_256_hn_seed42/checkpoints/best_mae.pt"
)
BASELINE_CFG = "configs/pix2pix_256.yaml"
DENSE_CFG = "configs/pix2pix_256_hn_dense_bone_aux.yaml"
LAMBDA = 0.05


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", default=str(OUT_DEFAULT))
    p.add_argument("--checkpoint", default=str(BASELINE_CKPT))
    p.add_argument("--max-batches", type=int, default=16)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    setup_logging("INFO")

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    device = get_device()

    if not Path(args.checkpoint).is_file():
        raise FileNotFoundError(
            f"Baseline checkpoint missing: {args.checkpoint}. "
            "Cannot substitute invented weights for the scale audit."
        )

    split = load_split("data/splits/split_seed42.json")
    assert_no_overlap(split)
    val_ids = list(split["val"])
    if set(val_ids) & set(split["test"]):
        raise RuntimeError("validation/test overlap — refusing audit")

    cfg_base = load_config(BASELINE_CFG)
    cfg_dense = load_config(DENSE_CFG)
    pre = cfg_base["preprocessing"]
    index_path = pre["index_path"]
    if not Path(index_path).is_file():
        raise FileNotFoundError(f"Processed index missing: {index_path}")

    ds = SliceDataset(
        index_path,
        patient_ids=val_ids,
        augmentation={"enabled": False},
        seed=int(args.seed),
    )
    if not ds.patient_ids:
        raise RuntimeError("No validation NPZ slices found for seed-42 val patients")

    # Deterministic, center-balanced subset of training-resolution val slices.
    n_take = min(len(ds), args.max_batches * args.batch_size)
    by_center: dict[str, list[int]] = {"A": [], "C": []}
    for idx, row in enumerate(ds.records):
        c = center_from_patient_id(str(row["patient_id"]))
        if c in by_center:
            by_center[c].append(idx)
    half = n_take // 2
    chosen: list[int] = []
    chosen.extend(by_center["A"][:half])
    chosen.extend(by_center["C"][: n_take - len(chosen)])
    if len(chosen) < n_take:
        rest = [i for i in range(len(ds)) if i not in set(chosen)]
        chosen.extend(rest[: n_take - len(chosen)])
    subset = Subset(ds, chosen)
    loader = DataLoader(subset, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = build_model(cfg_base["model"])
    load_checkpoint(args.checkpoint, model, device=device)
    model.to(device)
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)

    rows: list[dict[str, Any]] = []
    with torch.no_grad():
        for bi, batch in enumerate(loader):
            if bi >= args.max_batches:
                break
            mr = batch["mr"].to(device)
            ct = batch["ct"].to(device)
            mask = batch["mask"].to(device)
            # Centers from patient IDs (SliceDataset does not collate a center field).
            pids = batch["patient_id"]
            pid_list = [pids] if isinstance(pids, str) else [str(x) for x in pids]
            centers = [center_from_patient_id(pid) for pid in pid_list]
            center_tag = ",".join(centers)

            fake = model.generator(mr)
            # Dummy logits for generator_loss bookkeeping (GAN term unused for scale).
            logits = torch.zeros(fake.shape[0], 1, 8, 8, device=device)
            _, parts = generator_loss(
                logits,
                fake,
                ct,
                adversarial_weight=0.0,
                l1_weight=1.0,
                patient_mask=mask,
                dense_bone_l1={
                    "enabled": True,
                    "dense_hu_threshold": 500.0,
                    "lambda_dense": LAMBDA,
                },
                ct_min_hu=float(pre["ct_min_hu"]),
                ct_max_hu=float(pre["ct_max_hu"]),
            )
            n_dense = float(parts["n_dense"])
            n_global = float(parts["n_pixels"])
            l_global = float(parts["l1_global"])
            l_dense = float(parts["l1_dense"])
            weighted = float(parts["l1_dense_weighted"])
            frac = n_dense / max(n_global, 1.0)
            analytical_grad_ratio = (
                LAMBDA * n_global / n_dense if n_dense > 0 else float("nan")
            )
            rows.append(
                {
                    "batch_index": bi,
                    "patient_ids": ",".join(pid_list),
                    "centers": center_tag,
                    "n_dense": n_dense,
                    "n_global": n_global,
                    "dense_fraction": frac,
                    "l1_global": l_global,
                    "l1_dense": l_dense,
                    "l1_dense_weighted": weighted,
                    "weighted_over_global": weighted / l_global if l_global > 0 else float("nan"),
                    "analytical_local_grad_ratio": analytical_grad_ratio,
                    "lambda_dense": LAMBDA,
                }
            )

    df = pd.DataFrame(rows)
    df.to_csv(out / "batch_scale_metrics.csv", index=False)

    nonempty = df[df["n_dense"] > 0]
    summary: dict[str, Any] = {
        "generated_utc": datetime.now(UTC).isoformat(),
        "checkpoint": str(args.checkpoint),
        "config_dense": DENSE_CFG,
        "lambda_dense_preregistered": LAMBDA,
        "n_batches": int(len(df)),
        "n_batches_with_dense": int(len(nonempty)),
        "device": describe_device(device),
        "split": "val",
        "n_val_patients_in_dataset": len(ds.patient_ids),
        "no_optimizer_step": True,
        "no_training": True,
        "test_set_evaluated": False,
        "cohort_means": {
            "dense_fraction": float(df["dense_fraction"].mean()),
            "l1_global": float(df["l1_global"].mean()),
            "l1_dense": float(df["l1_dense"].mean()) if len(nonempty) else float("nan"),
            "weighted_over_global": float(nonempty["weighted_over_global"].mean())
            if len(nonempty)
            else float("nan"),
            "analytical_local_grad_ratio": float(
                nonempty["analytical_local_grad_ratio"].mean()
            )
            if len(nonempty)
            else float("nan"),
        },
        "cohort_medians": {
            "dense_fraction": float(df["dense_fraction"].median()),
            "analytical_local_grad_ratio": float(
                nonempty["analytical_local_grad_ratio"].median()
            )
            if len(nonempty)
            else float("nan"),
            "weighted_over_global": float(nonempty["weighted_over_global"].median())
            if len(nonempty)
            else float("nan"),
        },
        "design_rationale_approx_1x": {
            "target_local_grad_ratio": 1.0,
            "observed_mean_local_grad_ratio": float(
                nonempty["analytical_local_grad_ratio"].mean()
            )
            if len(nonempty)
            else float("nan"),
            "recommendation": None,
        },
        "resolved_dense_config": {
            "lambda_dense": cfg_dense["loss"]["dense_bone_l1"]["lambda_dense"],
            "dense_hu_threshold": cfg_dense["loss"]["dense_bone_l1"]["dense_hu_threshold"],
            "validation": cfg_dense["validation"],
            "early_stopping": cfg_dense["early_stopping"],
            "validate_every": cfg_dense["training"].get("validate_every"),
        },
    }

    mean_ratio = summary["cohort_means"]["analytical_local_grad_ratio"]
    if not np.isfinite(mean_ratio):
        summary["design_rationale_approx_1x"]["recommendation"] = (
            "NOT READY: no dense voxels observed in audited batches — check data/masks."
        )
    elif 0.5 <= mean_ratio <= 2.0:
        summary["design_rationale_approx_1x"]["recommendation"] = (
            "READY WITH LIMITATIONS: observed local-grad ratio is within ~0.5–2× of the "
            "design's ~1× rationale; keep pre-registered λ=0.05 (do not auto-retune)."
        )
    else:
        summary["design_rationale_approx_1x"]["recommendation"] = (
            "READY WITH LIMITATIONS / design review advised: observed mean analytical "
            f"local-grad ratio {mean_ratio:.2f} differs materially from ~1×. "
            "Document before training; do not silently change λ."
        )

    # Batches whose patients are all from one center.
    if "centers" in df.columns:
        for tag in ("A", "C"):
            pure = nonempty[
                nonempty["centers"].map(
                    lambda s, t=tag: set(str(s).split(",")) == {t}
                )
            ]
            if len(pure):
                summary[f"center_{tag}_mean_grad_ratio"] = float(
                    pure["analytical_local_grad_ratio"].mean()
                )
                summary[f"center_{tag}_mean_dense_fraction"] = float(
                    pure["dense_fraction"].mean()
                )

    (out / "scale_audit_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    md = [
        "# Dense-bone aux forward-only scale audit",
        "",
        f"**UTC:** {summary['generated_utc']}",
        f"**Checkpoint:** `{args.checkpoint}` (frozen, eval mode)",
        f"**Batches:** {summary['n_batches']} (val NPZ only; seed={args.seed})",
        f"**λ_dense (pre-registered):** {LAMBDA}",
        "",
        "## Results",
        "",
        f"- Mean dense fraction `n_dense/N_global`: **{summary['cohort_means']['dense_fraction']:.6f}**",
        f"- Mean `L_global` (norm CT): **{summary['cohort_means']['l1_global']:.6f}**",
        f"- Mean `L_dense` (norm CT, nonempty): **{summary['cohort_means']['l1_dense']:.6f}**",
        f"- Mean `0.05*L_dense / L_global`: **{summary['cohort_means']['weighted_over_global']:.4f}**",
        f"- Mean analytical local-grad ratio `0.05*N/n_dense`: "
        f"**{summary['cohort_means']['analytical_local_grad_ratio']:.3f}**",
        "",
        f"**Recommendation:** {summary['design_rationale_approx_1x']['recommendation']}",
        "",
        "## Confirmations",
        "",
        "- No optimizer step / no weight update / no checkpoint write.",
        "- Test set not used.",
        "- Coefficient not changed.",
        "",
    ]
    (out / "scale_audit_report.md").write_text("\n".join(md), encoding="utf-8")
    print(json.dumps(summary["design_rationale_approx_1x"], indent=2))
    print(json.dumps({"out": str(out), **summary["cohort_means"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
