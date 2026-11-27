"""Fixed-length head-only training loop (no validation, no checkpoint selection)."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
from torch.utils.data import DataLoader

from synthrad_sct.bone_core_refinement import constants as K
from synthrad_sct.bone_core_refinement.data import EpochOrderSampler, RefinementSliceDataset, collate, order_digest
from synthrad_sct.bone_core_refinement.losses import compute_losses
from synthrad_sct.bone_core_refinement.model import V1PreservingBoneRefiner, heads_payload_sha, v1_param_sha
from synthrad_sct.bone_core_refinement.safety import BoneCoreSafetyError, sha256_file


def build_optimizer(model: V1PreservingBoneRefiner, cfg: Mapping[str, Any]) -> torch.optim.Optimizer:
    params = model.trainable_parameters()
    opt = torch.optim.Adam(params, lr=float(cfg["lr"]), betas=tuple(cfg["betas"]), weight_decay=float(cfg["weight_decay"]))
    assert_optimizer_excludes_v1(model, opt)
    return opt


def assert_optimizer_excludes_v1(model: V1PreservingBoneRefiner, opt: torch.optim.Optimizer) -> None:
    v1_ids = {id(p) for p in model.v1.parameters()}
    head_ids = {id(p) for p in model.heads.parameters()}
    opt_ids = {id(p) for g in opt.param_groups for p in g["params"]}
    if opt_ids & v1_ids:
        raise BoneCoreSafetyError("V1 parameters present in optimiser")
    if opt_ids != head_ids:
        raise BoneCoreSafetyError("optimiser parameters != refinement-head parameters")
    if any(p.requires_grad for p in model.v1.parameters()):
        raise BoneCoreSafetyError("V1 parameter has requires_grad=True")


def _group_grad_norm(params) -> float:
    sq = 0.0
    for p in params:
        if p.grad is not None:
            sq += float((p.grad.detach() ** 2).sum().item())
    return math.sqrt(sq)


def save_checkpoint_once(path: Path, payload: dict[str, Any]) -> str:
    if path.exists():
        raise BoneCoreSafetyError(f"refusing to overwrite checkpoint {path}")
    tmp = path.with_suffix(".tmp")
    if tmp.exists():
        raise BoneCoreSafetyError(f"stale temporary checkpoint {tmp}")
    torch.save(payload, tmp)
    tmp.rename(path)
    return sha256_file(path)


def run_training(
    *,
    model: V1PreservingBoneRefiner,
    dataset: RefinementSliceDataset,
    run_dir: str | Path,
    cfg: Mapping[str, Any],
    device: torch.device,
    run_meta: Mapping[str, Any],
    check_v1_every_epoch: bool = True,
) -> dict[str, Any]:
    """Train heads for exactly cfg['epochs'] epochs; save cfg['save_epochs'].

    Constant learning rate, no scheduler, no validation, no early stopping,
    no checkpoint selection. Epoch ``cfg['primary_epoch']`` is the primary checkpoint.
    """
    if getattr(dataset, "core_store", None) is None:
        raise BoneCoreSafetyError("training dataset has no bone-core target store")
    run_dir = Path(run_dir)
    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=False)
    log_path = run_dir / "epoch_log.jsonl"
    epochs = int(cfg["epochs"])
    save_epochs = tuple(int(e) for e in cfg["save_epochs"])
    primary = int(cfg["primary_epoch"])
    coeffs = {"lambda_occ": float(cfg["lambda_occ"])}  # L_total = L_core + lambda_occ * L_occ (no preserve term)
    lr0 = float(cfg["lr"])

    model.to(device)
    model.train()
    opt = build_optimizer(model, cfg)
    v1_sha_start = v1_param_sha(model.v1.generator)
    sampler = EpochOrderSampler(len(dataset), seed=int(cfg["seed"]))
    nw = int(cfg.get("num_workers", 0))
    loader = DataLoader(
        dataset,
        batch_size=int(cfg["batch_size"]),
        sampler=sampler,
        num_workers=nw,
        collate_fn=collate,
        pin_memory=device.type == "cuda",
        persistent_workers=nw > 0,
        drop_last=False,
    )
    occ_params = list(model.heads.occupancy.parameters())
    res_params = list(model.heads.residual.parameters())
    checkpoints: dict[int, dict[str, str]] = {}
    nonfinite_total = 0
    epoch_rows: list[dict[str, Any]] = []
    for epoch in range(1, epochs + 1):
        sampler.set_epoch(epoch)
        digest = order_digest(sampler.order(epoch), dataset.records)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        t0 = time.time()
        sums: dict[str, float] = {}
        counts: dict[str, int] = {}
        nonev: dict[str, int] = {}
        gn_occ, gn_res = [], []
        lrs = set()
        steps = 0
        skipped_nonfinite = 0
        skipped_nonevaluable = 0
        for batch in loader:
            x = batch["mr"].to(device, non_blocking=True)
            ct = batch["ct"].to(device, non_blocking=True)
            mask = batch["mask"].to(device, non_blocking=True)
            out = model(x)
            core = batch["core"].to(device, non_blocking=True)
            lb = compute_losses(out, ct, mask, core, coeffs)
            for name, val in lb.terms.items():
                if val is None:
                    nonev[name] = nonev.get(name, 0) + 1
                    continue
                v = float(val.detach().item())
                sums[name] = sums.get(name, 0.0) + v
                counts[name] = counts.get(name, 0) + 1
            for name, val in lb.logs.items():
                sums[name] = sums.get(name, 0.0) + float(val)
                counts[name] = counts.get(name, 0) + 1
            if lb.total is None:
                skipped_nonevaluable += 1
                continue
            if not torch.isfinite(lb.total):
                skipped_nonfinite += 1
                nonfinite_total += 1
                opt.zero_grad(set_to_none=True)
                if nonfinite_total > K.MAX_NONFINITE_STEPS:
                    raise BoneCoreSafetyError(f"non-finite loss persisted ({nonfinite_total} steps)")
                continue
            opt.zero_grad(set_to_none=True)
            lb.total.backward()
            go, gr = _group_grad_norm(occ_params), _group_grad_norm(res_params)
            if not (math.isfinite(go) and math.isfinite(gr)):
                skipped_nonfinite += 1
                nonfinite_total += 1
                opt.zero_grad(set_to_none=True)
                if nonfinite_total > K.MAX_NONFINITE_STEPS:
                    raise BoneCoreSafetyError(f"non-finite gradients persisted ({nonfinite_total} steps)")
                continue
            if any(p.grad is not None for p in model.v1.parameters()):
                raise BoneCoreSafetyError("V1 parameter received a gradient")
            opt.step()
            gn_occ.append(go)
            gn_res.append(gr)
            sums["total"] = sums.get("total", 0.0) + float(lb.total.detach().item())
            counts["total"] = counts.get("total", 0) + 1
            for g in opt.param_groups:
                lrs.add(float(g["lr"]))
            steps += 1
        if lrs and lrs != {lr0}:
            raise BoneCoreSafetyError(f"learning rate changed: {sorted(lrs)}")
        v1_ok = True
        if check_v1_every_epoch or epoch == epochs:
            v1_ok = v1_param_sha(model.v1.generator) == v1_sha_start
            if not v1_ok:
                raise BoneCoreSafetyError(f"V1 parameters changed during epoch {epoch}")
        row = {
            "epoch": epoch,
            "steps": steps,
            "samples_drawn": len(dataset),
            "order_digest": digest,
            "lr": sorted(lrs),
            "means": {k: sums[k] / counts[k] for k in sorted(sums) if counts.get(k)},
            "evaluable_batches": {k: counts.get(k, 0) for k in sorted(counts)},
            "non_evaluable_batches": nonev,
            "grad_norm_occ": {"mean": float(np.mean(gn_occ)) if gn_occ else float("nan"), "max": float(np.max(gn_occ)) if gn_occ else float("nan")},
            "grad_norm_res": {"mean": float(np.mean(gn_res)) if gn_res else float("nan"), "max": float(np.max(gn_res)) if gn_res else float("nan")},
            "skipped_nonfinite": skipped_nonfinite,
            "skipped_nonevaluable": skipped_nonevaluable,
            "v1_params_unchanged": v1_ok,
            "gpu_peak_mem_mb": float(torch.cuda.max_memory_allocated(device) / 2**20) if device.type == "cuda" else 0.0,
            "epoch_seconds": round(time.time() - t0, 2),
        }
        epoch_rows.append(row)
        with open(log_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")
        if epoch in save_epochs:
            role = "primary" if epoch == primary else "intermediate"
            name = f"epoch_{epoch:02d}_primary.pt" if role == "primary" else f"epoch_{epoch:02d}.pt"
            heads_state = {k: v.detach().cpu().clone() for k, v in model.heads.state_dict().items()}
            payload = {
                "schema": "bcr_heads_v1",
                "epoch": epoch,
                "role": role,
                "arm": K.ARM,
                **dict(run_meta),
                "heads": heads_state,
                "heads_sha256": heads_payload_sha(model.heads),
                "v1_param_sha256": v1_sha_start,
                "delta_max_hu": model.heads.delta_max_hu,
                "coefficients": coeffs,
                "optimizer": opt.state_dict(),
            }
            file_sha = save_checkpoint_once(ckpt_dir / name, payload)
            checkpoints[epoch] = {"file": name, "file_sha256": file_sha, "heads_sha256": payload["heads_sha256"], "role": role}
    if loader.persistent_workers:
        del loader
    return {
        "epochs": epoch_rows,
        "checkpoints": checkpoints,
        "v1_param_sha256_start": v1_sha_start,
        "v1_param_sha256_end": v1_param_sha(model.v1.generator),
        "nonfinite_total": nonfinite_total,
    }
