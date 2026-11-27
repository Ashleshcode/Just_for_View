"""Short GPU dry check of the real training step (40 steps, nothing saved except a JSON summary).

Uses training slices only; throwaway heads (seed 999); no checkpoints, no run directory.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO / "src"))

import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from synthrad_sct.final_refinement import constants as K  # noqa: E402
from synthrad_sct.final_refinement.data import EpochOrderSampler, RefinementSliceDataset, collate  # noqa: E402
from synthrad_sct.final_refinement.losses import compute_losses  # noqa: E402
from synthrad_sct.final_refinement.model import V1PreservingBoneRefiner, load_frozen_v1, v1_param_sha  # noqa: E402
from synthrad_sct.final_refinement.safety import filter_train_records, load_train_val_split, verify_v1_checkpoint  # noqa: E402
from synthrad_sct.final_refinement.training import build_optimizer  # noqa: E402


def main() -> int:
    out = K.REPORT_ROOT / "dry_check_gpu.json"
    if out.exists():
        raise SystemExit("dry check already recorded")
    frozen = json.loads((K.REPORT_ROOT / "calibration" / "frozen_config.json").read_text(encoding="utf-8"))
    verify_v1_checkpoint()
    split = load_train_val_split()
    recs = filter_train_records(json.loads(Path(K.INDEX_PATH).read_text(encoding="utf-8")), split["train"])
    dev = torch.device("cuda")
    gen = load_frozen_v1(device=dev)
    sha0 = v1_param_sha(gen)
    torch.manual_seed(999)
    model = V1PreservingBoneRefiner(gen, delta_max_hu=frozen["delta_max_hu"]).to(dev)
    model.train()
    opt = build_optimizer(model, {"lr": frozen["lr"], "betas": frozen["betas"], "weight_decay": 0.0})
    ds = RefinementSliceDataset(recs, augmentation=frozen["augmentation"], seed=999)
    sampler = EpochOrderSampler(len(ds), seed=999)
    sampler.set_epoch(1)
    dl = DataLoader(ds, batch_size=frozen["batch_size"], sampler=sampler, num_workers=frozen["num_workers"], collate_fn=collate, pin_memory=True)
    coeffs = {"lambda_occ": frozen["lambda_occ"], "lambda_preserve": frozen["lambda_preserve"]}
    torch.cuda.reset_peak_memory_stats(dev)
    finite, n, t_start = True, 0, None
    terms_seen = {}
    for i, b in enumerate(dl):
        if i == 5:
            torch.cuda.synchronize()
            t_start = time.time()
        out_ = model(b["mr"].to(dev))
        lb = compute_losses(out_, b["ct"].to(dev), b["mask"].to(dev), coeffs)
        if lb.total is None:
            continue
        finite &= bool(torch.isfinite(lb.total))
        opt.zero_grad(set_to_none=True)
        lb.total.backward()
        for p in model.heads.parameters():
            if p.grad is not None:
                finite &= bool(torch.isfinite(p.grad).all())
        opt.step()
        for k, v in lb.terms.items():
            if v is not None:
                terms_seen[k] = float(v.detach())
        n += 1
        if i >= 44:
            break
    torch.cuda.synchronize()
    sec_per_step = (time.time() - t_start) / max(i - 5, 1)
    steps_per_epoch = math.ceil(len(ds) / frozen["batch_size"])
    res = {
        "steps": n,
        "all_finite": finite,
        "amp": False,
        "batch_size": frozen["batch_size"],
        "peak_gpu_mem_mb": round(torch.cuda.max_memory_allocated(dev) / 2**20, 1),
        "sec_per_step": round(sec_per_step, 4),
        "est_epoch_minutes": round(sec_per_step * steps_per_epoch / 60, 1),
        "est_run_minutes_12_epochs": round(sec_per_step * steps_per_epoch * 12 / 60, 1),
        "last_terms": terms_seen,
        "v1_unchanged": v1_param_sha(gen) == sha0,
        "note": "throwaway heads seed 999; no checkpoint or run directory written",
    }
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))
    return 0 if finite and res["v1_unchanged"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
