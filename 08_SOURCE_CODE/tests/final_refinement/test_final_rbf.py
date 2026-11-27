"""Synthetic tests for the final V1-preserving bone refinement experiment (no real data)."""

from __future__ import annotations

import inspect
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from synthrad_sct.data.normalization import denormalize_ct, normalize_ct
from synthrad_sct.final_refinement import constants as K
from synthrad_sct.final_refinement import training as T
from synthrad_sct.final_refinement.analysis import draw_matrix, effects_vs_reference
from synthrad_sct.final_refinement.calibration import calibrate_coefficients, calibrate_delta_cap
from synthrad_sct.final_refinement.data import EpochOrderSampler, RefinementSliceDataset
from synthrad_sct.final_refinement.evaluation import infer_patient, resize_correction_to_native
from synthrad_sct.final_refinement.losses import compute_losses, occupancy_loss, per_slice_masked_mean, preservation_loss
from synthrad_sct.final_refinement.model import (
    RefinementHeads,
    V1PreservingBoneRefiner,
    denormalize_ct_torch,
    gate_fn,
    state_dict_sha256,
)
from synthrad_sct.final_refinement.safety import (
    FinalRefinementSafetyError,
    assert_path_allowed,
    assert_records_train_only,
    validate_run_request,
)
from synthrad_sct.inference.slice_inference import predict_slice
from synthrad_sct.inference.volume_inference import predict_retained_slices_from_volume, stack_slices_to_volume
from synthrad_sct.models.unet import UNetGenerator

COEFFS = {"lambda_occ": 1.0, "lambda_preserve": 1.0}
DEV = torch.device("cpu")


@pytest.fixture()
def workdir():
    d = Path(tempfile.mkdtemp(prefix="rbfsyn_"))
    yield d
    shutil.rmtree(d, ignore_errors=True)


def tiny_gen(seed: int = 0) -> UNetGenerator:
    torch.manual_seed(seed)
    g = UNetGenerator(1, 1, base_channels=4, num_downs=5)
    g.eval()
    return g


def tiny_model(delta: float = 400.0, seed: int = 0) -> V1PreservingBoneRefiner:
    m = V1PreservingBoneRefiner(tiny_gen(seed), delta_max_hu=delta)
    return m


def synthetic_batch(b: int = 2, size: int = 32, seed: int = 0):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:size, :size]
    mask = (((yy - size / 2) ** 2 + (xx - size / 2) ** 2) < (size * 0.4) ** 2).astype(np.float32)
    ct_hu = np.where(mask > 0, 40.0, -1024.0).astype(np.float32)
    ct_hu[size // 2 - 3 : size // 2 + 3, size // 2 - 3 : size // 2 + 3] = 900.0
    ct_hu[4:6, size // 2] = -800.0 * mask[4:6, size // 2] + -1024.0 * (1 - mask[4:6, size // 2])
    mr = rng.uniform(-1, 1, size=(b, 1, size, size)).astype(np.float32)
    ct = np.repeat(normalize_ct(ct_hu)[None, None], b, 0)
    mk = np.repeat(mask[None, None], b, 0)
    return torch.from_numpy(mr), torch.from_numpy(ct), torch.from_numpy(mk)


def write_npz_records(root: Path, n_pat: int = 2, n_sl: int = 4, size: int = 32, split: str = "train"):
    recs = []
    for p in range(n_pat):
        pid = f"1HNA9{p:02d}"
        (root / pid).mkdir(parents=True, exist_ok=True)
        for z in range(n_sl):
            mr, ct, mk = synthetic_batch(1, size, seed=p * 10 + z)
            path = root / pid / f"slice_{z:04d}.npz"
            np.savez_compressed(path, mr=mr[0, 0].numpy(), ct=ct[0, 0].numpy(), mask=mk[0, 0].numpy())
            recs.append({"patient_id": pid, "split": split, "slice_index": z, "path": path.as_posix()})
    return recs


# 1 + 3 + 10 -------------------------------------------------------------------
def test_v1_frozen_no_grad_not_in_optimiser_and_unchanged_after_step():
    m = tiny_model()
    sha0 = state_dict_sha256(m.v1.generator.state_dict())
    assert all(not p.requires_grad for p in m.v1.parameters())
    opt = T.build_optimizer(m, {"lr": 1e-3, "betas": (0.9, 0.999), "weight_decay": 0.0})
    v1_ids = {id(p) for p in m.v1.parameters()}
    assert not ({id(p) for g in opt.param_groups for p in g["params"]} & v1_ids)
    m.train()
    assert not m.v1.generator.training
    x, ct, mk = synthetic_batch()
    out = m(x, _calibration_gate_open=True)
    lb = compute_losses(out, ct, mk, COEFFS)
    lb.total.backward()
    assert all(p.grad is None for p in m.v1.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in m.heads.residual.parameters())
    out2 = m(x)
    lb2 = compute_losses(out2, ct, mk, COEFFS)
    m.zero_grad()
    lb2.total.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in m.heads.occupancy.parameters())
    opt.step()
    assert state_dict_sha256(m.v1.generator.state_dict()) == sha0


# 2 -----------------------------------------------------------------------------
def test_v1_output_identical_to_historical_paths():
    m = tiny_model()
    x, _, _ = synthetic_batch(1)
    out = m(x)
    with torch.no_grad():
        ref = m.v1.generator(x)
    assert torch.equal(out["v1_norm"], ref)
    hist = predict_slice(m.v1.generator, x[0, 0].numpy(), DEV)
    assert np.array_equal(out["v1_norm"][0, 0].numpy(), hist)
    np.testing.assert_allclose(out["v1_hu"].numpy(), denormalize_ct(ref.numpy()), atol=1e-3)


# 4 -----------------------------------------------------------------------------
def test_gate_exact_zero_and_bounded():
    p = torch.linspace(0, 1, 10001)
    g = gate_fn(p)
    assert torch.all(g[p <= 0.5] == 0)
    assert torch.all((g >= 0) & (g <= 1))
    assert float(g[-1]) == 1.0
    assert torch.all(torch.diff(g) >= 0)


# 5 + 6 + 7 -----------------------------------------------------------------------
def test_correction_exact_zero_when_gate_closed_and_bounds():
    m = tiny_model(delta=300.0)
    with torch.no_grad():
        m.heads.occupancy.out.bias.fill_(-50.0)  # p << 0.5 everywhere (incl. non-bone)
    x, ct, mk = synthetic_batch()
    out = m(x)
    assert torch.all(out["gate"] == 0)
    assert torch.all(out["gated_delta_hu"] == 0)
    assert torch.equal(out["final_hu"], out["v1_hu"].clamp(K.CT_MIN_HU, K.CT_MAX_HU))
    with torch.no_grad():
        m.heads.occupancy.out.bias.fill_(50.0)
        m.heads.residual.out.bias.fill_(100.0)
    out = m(x)
    assert torch.all(out["gated_delta_hu"].abs() <= 300.0 + 1e-4)
    assert float(out["gated_delta_hu"].abs().max()) > 0
    assert torch.all(out["final_hu"] >= K.CT_MIN_HU) and torch.all(out["final_hu"] <= K.CT_MAX_HU)
    mixed = torch.where(out["gate"] > 0, out["gated_delta_hu"], torch.zeros_like(out["gated_delta_hu"]))
    assert torch.equal(mixed, out["gated_delta_hu"])


def test_native_correction_zero_where_gate_closed():
    rng = np.random.default_rng(0)
    g256 = rng.normal(0, 100, (32, 32)).astype(np.float32)
    open_ = np.zeros((32, 32), bool)
    open_[10:20, 10:20] = True
    g256[~open_] = 0.0
    for shape in ((40, 50), (24, 20)):
        c = resize_correction_to_native(g256, open_, shape)
        act = c != 0
        ys, xs = np.nonzero(act)
        # all non-zero native voxels map back (nearest) to open 256 pixels
        sy, sx = 32 / shape[0], 32 / shape[1]
        assert np.all(open_[np.minimum((ys + 0.5) * sy, 31).astype(int), np.minimum((xs + 0.5) * sx, 31).astype(int)])
        assert np.abs(c).max() <= np.abs(g256).max() + 1e-4
    c = resize_correction_to_native(np.zeros((32, 32), np.float32), np.zeros((32, 32), bool), (40, 50))
    assert np.all(c == 0)


# 8 + 9 ---------------------------------------------------------------------------
def test_losses_finite_and_correctly_masked():
    m = tiny_model()
    x, ct, mk = synthetic_batch()
    out = m(x, _calibration_gate_open=True)
    lb = compute_losses(out, ct, mk, COEFFS)
    assert all(v is None or torch.isfinite(v) for v in lb.terms.values())
    ct_hu = denormalize_ct_torch(ct)
    valid = mk > 0.5
    bone = valid & (ct_hu >= 200)
    nonbone = valid & (ct_hu < 200)
    base, _ = preservation_loss(out["gated_delta_hu"], nonbone)
    perturbed = out["gated_delta_hu"].clone()
    perturbed[bone] += 1000.0
    perturbed[~valid] += 1000.0
    again, _ = preservation_loss(perturbed, nonbone)
    assert torch.allclose(base, again)
    vals = torch.zeros_like(ct)
    vals[nonbone] = 5.0
    got, n = per_slice_masked_mean(vals, bone)
    assert float(got) == 0.0 and n == 2


def test_empty_masks_are_non_evaluable_not_zero():
    m = tiny_model()
    x, ct, mk = synthetic_batch()
    ct_air = torch.full_like(ct, -1.0)  # no bone anywhere
    lb = compute_losses(m(x), ct_air, mk, COEFFS)
    assert lb.terms["L_bone"] is None and lb.evaluable["L_bone"] == 0
    assert lb.terms["L_occ_softdice"] is None and lb.terms["L_occ_bce"] is not None
    lb2 = compute_losses(m(x), ct, torch.zeros_like(mk), COEFFS)
    assert lb2.total is None
    assert all(v is None for v in lb2.terms.values())
    r = occupancy_loss(torch.zeros_like(ct), torch.zeros_like(ct, dtype=torch.bool), torch.zeros_like(ct, dtype=torch.bool))
    assert r[0] is None


# 11 ------------------------------------------------------------------------------
def test_calibration_deterministic_and_train_only(workdir):
    recs = write_npz_records(workdir / "slices")
    gen = tiny_gen()
    a = calibrate_delta_cap(gen, recs, {r["patient_id"] for r in recs}, device=DEV, batch_size=3)
    b = calibrate_delta_cap(gen, recs, {r["patient_id"] for r in recs}, device=DEV, batch_size=3)
    assert a["delta_max_hu"] == b["delta_max_hu"] and a["unclamped_percentile_hu"] == b["unclamped_percentile_hu"]
    assert K.CAP_CLAMP_HU[0] <= a["delta_max_hu"] <= K.CAP_CLAMP_HU[1]
    ids = {r["patient_id"] for r in recs}
    c1 = calibrate_coefficients(tiny_model(a["delta_max_hu"]), recs, ids, device=DEV, augmentation=K.V1_AUGMENTATION, n_batches=4, min_evaluable=2)
    c2 = calibrate_coefficients(tiny_model(a["delta_max_hu"]), recs, ids, device=DEV, augmentation=K.V1_AUGMENTATION, n_batches=4, min_evaluable=2)
    assert c1["lambda_occ"] == c2["lambda_occ"] and c1["lambda_preserve"] == c2["lambda_preserve"]
    val = [dict(r, split="val") for r in recs]
    with pytest.raises(FinalRefinementSafetyError):
        calibrate_delta_cap(gen, val, ids, device=DEV)
    tst = [dict(r, path=r["path"].replace("slices", "test")) for r in recs]
    with pytest.raises(FinalRefinementSafetyError):
        assert_records_train_only(tst, ids)
    with pytest.raises(FinalRefinementSafetyError):
        calibrate_delta_cap(gen, recs, {"REDACTED_CASE_ID"}, device=DEV)


# 12 ------------------------------------------------------------------------------
def test_checkpoint_roundtrip_and_separate_hashes(workdir):
    recs = write_npz_records(workdir / "slices", n_pat=1, n_sl=2)
    m = tiny_model()
    ds = RefinementSliceDataset(recs, augmentation={"enabled": False}, seed=301)
    cfg = dict(epochs=4, save_epochs=(4,), primary_epoch=4, lr=1e-3, betas=(0.9, 0.999), weight_decay=0.0,
               batch_size=2, num_workers=0, seed=301, **COEFFS)
    res = T.run_training(model=m, dataset=ds, run_dir=workdir / "run", cfg=cfg, device=DEV, run_meta={"run_id": "RBF-301", "seed": 301})
    payload = torch.load(workdir / "run" / "checkpoints" / "epoch_04_primary.pt", weights_only=False)
    assert payload["heads_sha256"] != payload["v1_param_sha256"]
    assert payload["v1_param_sha256"] == res["v1_param_sha256_start"] == res["v1_param_sha256_end"]
    h2 = RefinementHeads(m.v1.feature_channels, 1, delta_max_hu=payload["delta_max_hu"])
    h2.load_state_dict(payload["heads"], strict=True)
    x, _, _ = synthetic_batch(1)
    m.eval()
    with torch.no_grad():
        v, f = m.v1(x)
        o1 = m.heads(f, v, x)
        o2 = h2(f, v, x)
    assert torch.equal(o1["final_hu"], o2["final_hu"])
    assert state_dict_sha256(h2.state_dict()) == payload["heads_sha256"]
    with pytest.raises(FileExistsError):
        T.run_training(model=m, dataset=ds, run_dir=workdir / "run", cfg=cfg, device=DEV, run_meta={})


# 13 + 15 ---------------------------------------------------------------------------
def test_toy_12_epoch_run_saves_4_8_12_constant_lr_no_validation(workdir):
    recs = write_npz_records(workdir / "slices", n_pat=1, n_sl=2)
    m = tiny_model()
    ds = RefinementSliceDataset(recs, augmentation=K.V1_AUGMENTATION, seed=302)
    cfg = dict(epochs=12, save_epochs=(4, 8, 12), primary_epoch=12, lr=1e-4, betas=(0.9, 0.999), weight_decay=0.0,
               batch_size=2, num_workers=0, seed=302, **COEFFS)
    res = T.run_training(model=m, dataset=ds, run_dir=workdir / "run", cfg=cfg, device=DEV, run_meta={"run_id": "RBF-302"})
    files = sorted(p.name for p in (workdir / "run" / "checkpoints").iterdir())
    assert files == ["epoch_04.pt", "epoch_08.pt", "epoch_12_primary.pt"]
    rows = [json.loads(l) for l in (workdir / "run" / "epoch_log.jsonl").read_text().splitlines()]
    assert len(rows) == 12 and all(r["lr"] == [1e-4] for r in rows)
    assert all(not any(k.lower().startswith("val") or "validation" in k.lower() for k in r) for r in rows)
    assert all(not any(k.lower().startswith("val") or "validation" in k.lower() for k in r["means"]) for r in rows)
    params = inspect.signature(T.run_training).parameters
    assert not any("val" in p.lower() for p in params)
    assert "validation" not in inspect.getsource(T.run_training).lower().replace("no validation", "")
    assert len({r["order_digest"] for r in rows}) == 12 or len(ds) < 3


def test_sampler_full_budget_and_seed_specific():
    s1, s2 = EpochOrderSampler(50, seed=301), EpochOrderSampler(50, seed=302)
    for e in (1, 2):
        assert sorted(s1.order(e)) == list(range(50))
    assert not np.array_equal(s1.order(1), s2.order(1))
    assert np.array_equal(s1.order(1), EpochOrderSampler(50, seed=301).order(1))


# 14 --------------------------------------------------------------------------------
def _frozen_cfg(tmp: Path) -> dict:
    return {
        "cohort": "train",
        "split_path": str(K.SPLIT_PATH),
        "index_path": str(K.INDEX_PATH),
        "manifest_path": str(K.MANIFEST_PATH),
        "v1_checkpoint": str(K.V1_CHECKPOINT),
        "lr": 1e-4,
    }


def test_runner_rejections(workdir):
    cfg = _frozen_cfg(workdir)
    ok = dict(run_id="RBF-301", seed=301, config=cfg, frozen_config=cfg, run_dir=workdir / "new_run",
              observed_v1_sha=K.V1_SHA256, auth_value=K.TRAIN_AUTH_VALUE)
    validate_run_request(**ok)
    bad = [
        dict(ok, auth_value=None),
        dict(ok, run_id="C-101", seed=101),
        dict(ok, run_id="RBF-304", seed=304),
        dict(ok, seed=302),
        dict(ok, observed_v1_sha="0" * 64),
        dict(ok, config=dict(cfg, cohort="val"), frozen_config=dict(cfg, cohort="val")),
        dict(ok, config=dict(cfg, split_path=r"/fake_root/data/splits/test.txt")),
        dict(ok, config=dict(cfg, lr=2e-4)),
        dict(ok, run_dir=workdir),
        dict(ok, run_dir=workdir / "holdout_run"),
    ]
    for kw in bad:
        with pytest.raises(FinalRefinementSafetyError):
            validate_run_request(**kw)
    for p in (r"/fake_root/a/internal_test_protocol/x", r"/fake_root/a/REDACTED_CASE/ct.mha", r"/fake_root/a/test/b", r"/fake_root/a/centre_d/b"):
        with pytest.raises(FinalRefinementSafetyError):
            assert_path_allowed(p)
    assert_path_allowed(r"<W1>\data\processed\REDACTED_CASE_ID\slice_0001.npz")


# evaluation path vs historical V1 inference --------------------------------------
def test_eval_v1_native_matches_historical_and_zero_head_is_identity():
    gen = tiny_gen()
    m = V1PreservingBoneRefiner(gen, delta_max_hu=300.0)
    with torch.no_grad():
        m.heads.occupancy.out.bias.fill_(-50.0)
    rng = np.random.default_rng(1)
    mri = rng.uniform(-1, 1, (5, 40, 28)).astype(np.float32)
    mask = np.zeros_like(mri)
    mask[1:4, 5:35, 4:24] = 1
    res = infer_patient(v1=m.v1, heads={"h": m.heads}, mri_n=mri, mask=mask, device=DEV, image_size=(32, 32))
    keep = res["retained_indices"]
    hist = predict_retained_slices_from_volume(gen, mri, keep, DEV, image_size=(32, 32))
    v1_hist = denormalize_ct(stack_slices_to_volume(hist, mri.shape, fill_value=-1.0))
    assert np.array_equal(res["v1_hu"], v1_hist)
    assert res["max_abs_v1_wrapper_vs_historical_norm"] == 0.0
    assert np.array_equal(res["final_hu"]["h"], np.clip(v1_hist, K.CT_MIN_HU, K.CT_MAX_HU))


# bootstrap convention -------------------------------------------------------------
def test_bootstrap_matches_protocol_a_convention():
    from synthrad_sct.evaluation.option_b_protocol_a.aggregation import bootstrap_arm_minus_m0

    rng = np.random.default_rng(3)
    ids = [f"1HNA{i:03d}" for i in range(14)] + [f"1HNC{i:03d}" for i in range(10)]
    centres = ["A"] * 14 + ["C"] * 10
    ref = pd.DataFrame({"patient_id": ids, "center": centres, "bone_mae_hu": rng.normal(300, 20, 24)})
    cand = ref.copy()
    cand["bone_mae_hu"] = ref["bone_mae_hu"] - rng.normal(10, 5, 24)
    eff, _ = effects_vs_reference(cand, ref, "x", ["bone_mae_hu"])
    hist = bootstrap_arm_minus_m0(cand, ref, metrics=["bone_mae_hu"])["metrics"]["bone_mae_hu"]
    assert eff.loc[0, "delta_mean"] == pytest.approx(hist["delta_mean_arm_minus_m0"], abs=1e-9)
    assert eff.loc[0, "ci95_low"] == pytest.approx(hist["ci95_percentile"]["low"], abs=1e-9)
    assert eff.loc[0, "ci95_high"] == pytest.approx(hist["ci95_percentile"]["high"], abs=1e-9)
    assert draw_matrix(pd.Series(centres)).shape == (10000, 24)
