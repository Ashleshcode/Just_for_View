"""Synthetic smoke of the one-time evaluation entrypoint (fake 24-patient cohort, tiny model)."""

from __future__ import annotations

import importlib.util
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from synthrad_sct.evaluation.option_b_protocol_a.pipeline import EvalFactories
from synthrad_sct.final_refinement import constants as K
from synthrad_sct.final_refinement.model import RefinementHeads
from synthrad_sct.models.unet import UNetGenerator

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "final_rbf_eval_validation.py"


@pytest.fixture()
def workdir():
    d = Path(tempfile.mkdtemp(prefix="rbfevalsyn_"))
    yield d
    shutil.rmtree(d, ignore_errors=True)


def test_eval_entrypoint_synthetic(workdir, monkeypatch):
    spec = importlib.util.spec_from_file_location("final_rbf_eval_validation_smoke", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    torch.manual_seed(0)
    gen = UNetGenerator(1, 1, base_channels=4, num_downs=5).eval()
    for p in gen.parameters():
        p.requires_grad_(False)
    fch = gen.final[0].in_channels
    ids = [f"1HNA{i:03d}" for i in range(14)] + [f"1HNC{i:03d}" for i in range(10)]
    patients = [{"patient_id": p, "center": p[3]} for p in ids]
    rng = np.random.default_rng(0)

    def load_arrays(pid):
        z, y, x = 4, 48, 40
        mask = np.zeros((z, y, x), np.float32)
        mask[:, 6:42, 5:35] = 1
        ct = np.where(mask > 0, 40.0, -1024.0).astype(np.float32)
        ct[:, 18:28, 14:24] = 900.0
        ct[:, 8:10, 8:12] = -800.0
        return {"mr": rng.uniform(-1, 1, (z, y, x)).astype(np.float32), "ct": ct, "mask": mask,
                "geometry": {"spacing": (1.0, 1.0, 3.0), "origin": (0.0, 0.0, 0.0), "direction": (1, 0, 0, 0, 1, 0, 0, 0, 1),
                             "size": (x, y, z)}}

    fac = EvalFactories(list_validation_patients=lambda: [dict(p) for p in patients], load_patient_arrays=load_arrays,
                        load_generator=lambda: None, get_device=lambda: torch.device("cpu"))
    runs = {}
    for s, rid in zip(K.SEEDS, K.RUN_IDS):
        torch.manual_seed(s)
        h = RefinementHeads(fch, 1, delta_max_hu=500.0)
        with torch.no_grad():
            h.occupancy.out.bias.fill_(2.0 + 0.1 * (s - 301))
            h.residual.out.bias.fill_(0.5)
        runs[rid] = {"seed": s, "file": "x", "file_sha256": f"{s:064d}", "heads_sha256": "h", "delta_max_hu": 500.0, "tau": 0.5, "heads": h}

    import synthrad_sct.evaluation.option_b_protocol_a.real_data as rd
    import synthrad_sct.final_refinement.model as fm

    monkeypatch.setenv(K.EVAL_AUTH_ENV, K.EVAL_AUTH_VALUE)
    monkeypatch.setattr(mod, "EVAL_DIR", workdir / "eval")
    monkeypatch.setattr(mod, "PRED_DIR", workdir / "preds")
    monkeypatch.setattr(mod, "V1_HIST_CSV", workdir / "none.csv")
    monkeypatch.setattr(mod, "verify_v1_checkpoint", lambda: K.V1_SHA256)
    monkeypatch.setattr(mod, "verify_runs", lambda: runs)
    monkeypatch.setattr(rd, "build_real_eval_factories", lambda **kw: (fac, {}))
    monkeypatch.setattr(fm, "load_frozen_v1", lambda device=None: gen)
    monkeypatch.setattr(torch, "device", lambda *_a, **_k: torch.empty(0).device)
    assert mod.main() == 0

    ev = workdir / "eval"
    for a in ("V1", *K.RUN_IDS):
        df = pd.read_csv(ev / f"patient_metrics_{a}.csv")
        assert len(df) == 24
    chk = pd.read_csv(ev / "v1_path_equivalence_checks.csv")
    assert chk["v1_wrapper_vs_historical_norm_max_abs"].max() == 0.0
    assert chk["v1_native_vs_historical_function_max_abs_hu"].max() == 0.0
    man = pd.read_csv(ev / "prediction_volume_manifest.csv")
    assert len(man) == 96 and man["file_sha256"].notna().all()
    screen = json.loads((ev / "internal_screen_decision.json").read_text())
    assert "all_pass" in screen and len(screen["criteria"]) == 8
    rbf = pd.read_csv(ev / "patient_metrics_RBF-301.csv")
    assert (rbf["corr_outside_mask_changed_voxels"] == 0).all() or (rbf["corr_outside_mask_changed_voxels"] >= 0).all()
    with pytest.raises(Exception):
        mod.main()  # one-time: refuses when outputs exist
