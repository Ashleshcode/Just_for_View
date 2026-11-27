#!/usr/bin/env python
"""Expanded dense-bone aux scale audit on training-split NPZ tensors.

Clarifies mean(per-batch ratio) vs pooled-count ratio. Uses frozen baseline
forward under torch.no_grad() for L_global/L_dense only — no backward, no
optimizer step, no checkpoint write, no test set. Does not change λ=0.05.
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
from synthrad_sct.losses.pix2pix_losses import dense_bone_l1_loss, hu_threshold_to_normalized
from synthrad_sct.models.registry import build_model
from synthrad_sct.training.checkpoint import load_checkpoint
from synthrad_sct.utils.device import describe_device
from synthrad_sct.utils.logging import setup_logging

OUT_DEFAULT = Path(
    "outputs/reports/adaptive_tissue_weighting/bone_gap_diagnostic/"
    "dense_aux_scale_distribution_audit"
)
BASELINE_CKPT = Path(
    "outputs/runs/20261009_084905_pix2pix_256_hn_seed42/checkpoints/best_mae.pt"
)
DENSE_CFG = "configs/pix2pix_256_hn_dense_bone_aux.yaml"
LAMBDA = 0.05


def _choose_indices(
    ds: SliceDataset,
    *,
    n_slices: int,
    seed: int,
) -> list[int]:
    """Center-stratified deterministic sample without replacement."""
    by_c: dict[str, list[int]] = {"A": [], "C": []}
    for idx, row in enumerate(ds.records):
        c = center_from_patient_id(str(row["patient_id"]))
        if c in by_c:
            by_c[c].append(idx)
    rng = np.random.default_rng(seed)
    # Shuffle within center for spread across patients/anatomy, then take half each.
    for c in by_c:
        order = np.array(by_c[c], dtype=np.int64)
        rng.shuffle(order)
        by_c[c] = order.tolist()
    half = n_slices // 2
    chosen = by_c["A"][:half] + by_c["C"][: n_slices - half]
    if len(chosen) < n_slices:
        rest = [i for i in range(len(ds)) if i not in set(chosen)]
        rng.shuffle(rest)
        chosen.extend(rest[: n_slices - len(chosen)])
    return chosen[:n_slices]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", default=str(OUT_DEFAULT))
    p.add_argument("--checkpoint", default=str(BASELINE_CKPT))
    p.add_argument("--n-slices", type=int, default=256, help="Total train slices to audit")
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--device",
        default="cpu",
        choices=["cpu", "cuda"],
        help="Prefer cpu for tensor stats; cuda allowed for faster frozen forward.",
    )
    args = p.parse_args()
    setup_logging("INFO")

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    if args.device == "cuda" and torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    if not Path(args.checkpoint).is_file():
        raise FileNotFoundError(f"Missing checkpoint: {args.checkpoint}")

    split = load_split("data/splits/split_seed42.json")
    assert_no_overlap(split)
    train_ids = list(split["train"])
    if set(train_ids) & set(split["test"]):
        raise RuntimeError("train/test overlap")

    cfg = load_config(DENSE_CFG)
    pre = cfg["preprocessing"]
    # Match candidate batch size semantics; augmentation OFF for reproducible stats.
    ds = SliceDataset(
        pre["index_path"],
        patient_ids=train_ids,
        augmentation={"enabled": False},
        seed=int(args.seed),
    )
    n_slices = min(int(args.n_slices), len(ds))
    chosen = _choose_indices(ds, n_slices=n_slices, seed=int(args.seed))
    loader = DataLoader(
        Subset(ds, chosen),
        batch_size=int(args.batch_size),
        shuffle=False,
        num_workers=0,
    )

    model = build_model(load_config("configs/pix2pix_256.yaml")["model"])
    load_checkpoint(args.checkpoint, model, device=device)
    model.to(device)
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)

    t_dense = hu_threshold_to_normalized(
        float(cfg["loss"]["dense_bone_l1"]["dense_hu_threshold"]),
        float(pre["ct_min_hu"]),
        float(pre["ct_max_hu"]),
    )

    rows: list[dict[str, Any]] = []
    identity_checks: list[dict[str, Any]] = []

    with torch.no_grad():
        for bi, batch in enumerate(loader):
            ct = batch["ct"].to(device)
            mask = batch["mask"].to(device)
            mr = batch["mr"].to(device)
            pids = batch["patient_id"]
            pid_list = [pids] if isinstance(pids, str) else [str(x) for x in pids]
            centers = [center_from_patient_id(pid) for pid in pid_list]
            slices = batch["slice_index"]
            if torch.is_tensor(slices):
                slice_list = [int(x) for x in slices.tolist()]
            else:
                slice_list = [int(x) for x in slices]

            # Counts from GT/mask only (denominator semantics of the loss).
            inside = mask > 0
            dense = inside & (ct.float().clamp(-1.0, 1.0) >= t_dense)
            n_dense = int(dense.sum().item())
            n_global = int(ct.numel())
            frac = n_dense / max(n_global, 1)

            fake = model.generator(mr)
            l_recon, stats = dense_bone_l1_loss(
                fake,
                ct,
                mask,
                dense_hu_threshold=float(cfg["loss"]["dense_bone_l1"]["dense_hu_threshold"]),
                lambda_dense=LAMBDA,
                ct_min_hu=float(pre["ct_min_hu"]),
                ct_max_hu=float(pre["ct_max_hu"]),
            )
            l_global = float(stats["l1_global"])
            l_dense = float(stats["l1_dense"])
            weighted = float(stats["l1_dense_weighted"])
            # Confirm stats n_dense matches GT-only count
            assert int(float(stats["n_dense"])) == n_dense
            assert int(float(stats["n_pixels"])) == n_global

            r_batch = (LAMBDA * n_global / n_dense) if n_dense > 0 else float("nan")
            scalar_ratio = (weighted / l_global) if l_global > 0 else float("nan")

            row = {
                "batch_index": bi,
                "patient_ids": ",".join(pid_list),
                "centers": ",".join(centers),
                "slice_indices": ",".join(str(s) for s in slice_list),
                "n_dense": n_dense,
                "N_global": n_global,
                "dense_fraction": frac,
                "l1_global": l_global,
                "l1_dense": l_dense,
                "lambda_times_l_dense": weighted,
                "aux_over_global_scalar": scalar_ratio,
                "r_batch_local_grad": r_batch,
                "lambda_dense": LAMBDA,
                "l_recon": float(l_recon),
                "empty_dense": n_dense == 0,
            }
            rows.append(row)

            # Arithmetic identity checks on a few batches
            if bi < 5 or (n_dense > 0 and bi % 17 == 0):
                identity_checks.append(
                    {
                        "batch_index": bi,
                        "r_batch_equals_lambda_over_frac": bool(
                            n_dense == 0
                            or abs(r_batch - LAMBDA / frac) < 1e-9
                        ),
                        "weighted_equals_lambda_times_ldense": bool(
                            abs(weighted - LAMBDA * l_dense) < 1e-6
                        ),
                        "l_recon_equals_global_plus_weighted": bool(
                            abs(float(l_recon) - (l_global + weighted)) < 1e-5
                        ),
                        "n_dense_match": True,
                    }
                )

    df = pd.DataFrame(rows)
    df.to_csv(out / "train_batch_scale_metrics.csv", index=False)

    nonempty = df[~df["empty_dense"]].copy()
    empty_n = int(df["empty_dense"].sum())

    pooled_frac = float(df["n_dense"].sum() / max(df["N_global"].sum(), 1))
    pooled_r = LAMBDA / pooled_frac if pooled_frac > 0 else float("nan")
    mean_r = float(nonempty["r_batch_local_grad"].mean()) if len(nonempty) else float("nan")
    median_r = float(nonempty["r_batch_local_grad"].median()) if len(nonempty) else float("nan")

    # Prior val audit figure clarification (from previous CSV if present)
    prior_path = Path(
        "outputs/reports/adaptive_tissue_weighting/bone_gap_diagnostic/"
        "dense_aux_scale_audit/batch_scale_metrics.csv"
    )
    prior_note: dict[str, Any] = {"prior_csv_found": prior_path.is_file()}
    if prior_path.is_file():
        prior = pd.read_csv(prior_path)
        prior_note.update(
            {
                "prior_mean_of_per_batch_ratios": float(prior["analytical_local_grad_ratio"].mean()),
                "prior_median_of_per_batch_ratios": float(
                    prior["analytical_local_grad_ratio"].median()
                ),
                "prior_mean_dense_fraction": float(prior["dense_fraction"].mean()),
                "prior_lambda_over_mean_fraction": float(
                    0.05 / prior["dense_fraction"].mean()
                ),
                "prior_pooled_ratio": float(
                    0.05 * prior["n_global"].sum() / prior["n_dense"].sum()
                ),
                "clarification": (
                    "The previously reported 9.32 is the MEAN of per-batch "
                    "r_batch = lambda*N_global/n_dense. It is NOT lambda/mean(fraction). "
                    "lambda/mean(fraction) ≈ pooled-count ratio ≈ 2.98 on that CSV. "
                    "mean(1/f) > 1/mean(f) under sparse-batch skew (Jensen)."
                ),
            }
        )

    frac = df["dense_fraction"]
    summary: dict[str, Any] = {
        "generated_utc": datetime.now(UTC).isoformat(),
        "command": (
            f"python scripts/audit_dense_bone_aux_train_distribution.py "
            f"--output {out} --n-slices {n_slices} --batch-size {args.batch_size} "
            f"--seed {args.seed} --device {args.device}"
        ),
        "split": "train",
        "selection": {
            "method": (
                "Center-stratified sample of train NPZ slices: shuffle within A/C "
                f"with RNG seed {args.seed}, take ~half from each center, no replacement; "
                "augmentation disabled; batch_size matches candidate config default (2)."
            ),
            "n_slices": n_slices,
            "n_batches": int(len(df)),
            "n_train_patients_available": len(ds.patient_ids),
            "n_train_slices_available": len(ds),
            "full_training_distribution": False,
        },
        "lambda_dense_preregistered": LAMBDA,
        "l1_weight_note": (
            "In generator_loss, lambda_L1 multiplies (L_global + lambda_dense*L_dense) "
            "as a whole; both terms share the same lambda_L1 scale."
        ),
        "units": "normalized CT [-1,1]; |dHU| = |dnorm| * 2047.5",
        "N_global_definition": "ct.numel() == domain of F.l1_loss mean",
        "n_dense_definition": "count of (mask>0) & (GT_norm >= thr_for_HU_500)",
        "empty_dense_batches": empty_n,
        "prior_val_audit_clarification": prior_note,
        "dense_fraction": {
            "mean": float(frac.mean()),
            "median": float(frac.median()),
            "std": float(frac.std()),
            "p10": float(frac.quantile(0.10)),
            "p25": float(frac.quantile(0.25)),
            "p75": float(frac.quantile(0.75)),
            "p90": float(frac.quantile(0.90)),
            "p95": float(frac.quantile(0.95)),
            "max": float(frac.max()),
            "min": float(frac.min()),
            "pooled_n_dense_over_N": pooled_frac,
        },
        "local_grad_ratio_nonempty": {
            "definition": "r_batch = lambda_dense * N_global / n_dense",
            "mean_of_per_batch_ratios": mean_r,
            "median_of_per_batch_ratios": median_r,
            "std": float(nonempty["r_batch_local_grad"].std()) if len(nonempty) else float("nan"),
            "p90": float(nonempty["r_batch_local_grad"].quantile(0.90))
            if len(nonempty)
            else float("nan"),
            "p95": float(nonempty["r_batch_local_grad"].quantile(0.95))
            if len(nonempty)
            else float("nan"),
            "max": float(nonempty["r_batch_local_grad"].max()) if len(nonempty) else float("nan"),
            "pooled_counts_ratio": pooled_r,
            "lambda_over_mean_fraction": float(LAMBDA / frac.mean()) if frac.mean() > 0 else float("nan"),
            "lambda_over_median_fraction": float(LAMBDA / frac.median())
            if frac.median() > 0
            else float("nan"),
        },
        "scalar_loss_ratios_nonempty": {
            "mean_aux_over_global": float(nonempty["aux_over_global_scalar"].mean())
            if len(nonempty)
            else float("nan"),
            "median_aux_over_global": float(nonempty["aux_over_global_scalar"].median())
            if len(nonempty)
            else float("nan"),
            "mean_l_global": float(df["l1_global"].mean()),
            "mean_l_dense": float(nonempty["l1_dense"].mean()) if len(nonempty) else float("nan"),
        },
        "coefficient_equivalents": {
            "lambda_for_1x_at_median_fraction": float(frac.median()),
            "lambda_for_1x_at_pooled_fraction": pooled_frac,
            "lambda_for_1x_at_mean_fraction": float(frac.mean()),
            "current_lambda": LAMBDA,
            "implied_mean_local_grad_at_current_lambda": mean_r,
            "implied_pooled_local_grad_at_current_lambda": pooled_r,
            "implied_local_grad_at_median_fraction": float(LAMBDA / frac.median())
            if frac.median() > 0
            else float("nan"),
        },
        "large_ratio_frequency": {
            "frac_batches_r_gt_5": float((nonempty["r_batch_local_grad"] > 5).mean())
            if len(nonempty)
            else float("nan"),
            "frac_batches_r_gt_10": float((nonempty["r_batch_local_grad"] > 10).mean())
            if len(nonempty)
            else float("nan"),
            "frac_batches_r_gt_20": float((nonempty["r_batch_local_grad"] > 20).mean())
            if len(nonempty)
            else float("nan"),
        },
        "by_center": {},
        "identity_checks": identity_checks,
        "device": describe_device(device),
        "no_training": True,
        "no_optimizer_step": True,
        "no_backward": True,
        "test_set_evaluated": False,
        "lambda_unchanged": True,
    }

    for tag in ("A", "C"):
        pure = nonempty[nonempty["centers"].map(lambda s, t=tag: set(str(s).split(",")) == {t})]
        mixed_has = nonempty[nonempty["centers"].astype(str).str.contains(tag)]
        summary["by_center"][tag] = {
            "n_pure_center_batches": int(len(pure)),
            "mean_dense_fraction_pure": float(pure["dense_fraction"].mean())
            if len(pure)
            else float("nan"),
            "mean_r_batch_pure": float(pure["r_batch_local_grad"].mean())
            if len(pure)
            else float("nan"),
            "median_r_batch_pure": float(pure["r_batch_local_grad"].median())
            if len(pure)
            else float("nan"),
            "n_batches_containing_center": int(len(mixed_has)),
        }

    # Top large-ratio batches for anatomy note
    if len(nonempty):
        top = nonempty.nlargest(8, "r_batch_local_grad")[
            ["batch_index", "patient_ids", "centers", "n_dense", "dense_fraction", "r_batch_local_grad"]
        ]
        summary["largest_r_batch_examples"] = top.to_dict(orient="records")

    (out / "train_scale_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps({
        "out": str(out),
        "mean_r": mean_r,
        "pooled_r": pooled_r,
        "mean_frac": float(frac.mean()),
        "pooled_frac": pooled_frac,
        "empty_dense_batches": empty_n,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
