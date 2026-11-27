"""Synthetic CPU tests for the conservative bone-core refinement experiment (no real data)."""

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

from synthrad_sct.bone_core_refinement import constants as K
from synthrad_sct.bone_core_refinement import evaluation as EV
from synthrad_sct.bone_core_refinement import masks as M
from synthrad_sct.bone_core_refinement import oof as OOF
from synthrad_sct.bone_core_refinement import training as T
from synthrad_sct.bone_core_refinement.analysis import evaluate_screen
from synthrad_sct.bone_core_refinement.calibration import calibrate_coefficients, calibrate_delta_cap
from synthrad_sct.bone_core_refinement.data import CoreTargetStore, RefinementSliceDataset, collate, nearest_resize_2d
from synthrad_sct.bone_core_refinement.losses import compute_losses, core_reconstruction_loss, occupancy_loss, region_masks
from synthrad_sct.bone_core_refinement.model import (
    RefinementHeads,
    V1PreservingBoneRefiner,
    denormalize_ct_torch,
    state_dict_sha256,
)
from synthrad_sct.bone_core_refinement.safety import (
    BoneCoreSafetyError,
    assert_path_allowed,
    assert_records_train_only,
    validate_run_request,
)
from synthrad_sct.data.normalization import denormalize_ct, normalize_ct
from synthrad_sct.evaluation.option_b_protocol_a.occupancy_ext import occupancy_metrics_patient
from synthrad_sct.inference.slice_inference import predict_slice
from synthrad_sct.inference.volume_inference import predict_retained_slices_from_volume, stack_slices_to_volume
from synthrad_sct.models.unet import UNetGenerator

COEFFS = {"lambda_occ": 1.0}
DEV = torch.device("cpu")
SIZE = 32


@pytest.fixture()
def workdir():
    d = Path(tempfile.mkdtemp(prefix="bcrsyn_"))
    yield d
    shutil.rmtree(d, ignore_errors=True)


def tiny_gen(seed: int = 0) -> UNetGenerator:
    torch.manual_seed(seed)
    g = UNetGenerator(1, 1, base_channels=4, num_downs=5)
    g.eval()
    return g


def tiny_model(delta: float = 400.0, seed: int = 0) -> V1PreservingBoneRefiner:
    return V1PreservingBoneRefiner(tiny_gen(seed), delta_max_hu=delta)


def synthetic_planes(size: int = SIZE):
    yy, xx = np.mgrid[:size, :size]
    mask = (((yy - size / 2) ** 2 + (xx - size / 2) ** 2) < (size * 0.4) ** 2).astype(np.float32)
    ct_hu = np.where(mask > 0, 40.0, -1024.0).astype(np.float32)
    h = size // 2
    ct_hu[h - 6 : h + 6, h - 6 : h + 6] = 900.0  # 12x12 bone block
    bone = (ct_hu >= 200) & (mask > 0)
    core = M.erode_bone_core_2d(bone, spacing_yx=(1.0, 1.0), erosion_mm=2.0)
    return mask, ct_hu, bone, core.astype(np.float32)


def synthetic_batch(b: int = 2, size: int = SIZE, seed: int = 0):
    rng = np.random.default_rng(seed)
    mask, ct_hu, _, core = synthetic_planes(size)
    mr = rng.uniform(-1, 1, size=(b, 1, size, size)).astype(np.float32)
    ct = np.repeat(normalize_ct(ct_hu)[None, None], b, 0)
    mk = np.repeat(mask[None, None], b, 0)
    cr = np.repeat(core[None, None], b, 0)
    return torch.from_numpy(mr), torch.from_numpy(ct), torch.from_numpy(mk), torch.from_numpy(cr)


def write_npz_records(root: Path, n_pat: int = 2, n_sl: int = 4, size: int = SIZE, split: str = "train"):
    recs = []
    core_native = {}
    _, _, _, core = synthetic_planes(size)
    for p in range(n_pat):
        pid = f"1HNA9{p:02d}"
        (root / pid).mkdir(parents=True, exist_ok=True)
        core_native[pid] = np.repeat(core[None].astype(bool), n_sl, axis=0)
        for z in range(n_sl):
            mr, ct, mk, _ = synthetic_batch(1, size, seed=p * 10 + z)
            path = root / pid / f"slice_{z:04d}.npz"
            np.savez_compressed(path, mr=mr[0, 0].numpy(), ct=ct[0, 0].numpy(), mask=mk[0, 0].numpy())
            recs.append({"patient_id": pid, "split": split, "slice_index": z, "path": path.as_posix()})
    return recs, CoreTargetStore(core_native)


# 1. 2 mm anisotropic erosion --------------------------------------------------------
def _brute_core(bone: np.ndarray, sy: float, sx: float, r: float) -> np.ndarray:
    ys, xs = np.nonzero(~bone)
    out = np.zeros_like(bone)
    for y, x in zip(*np.nonzero(bone)):
        if ys.size == 0:
            out[y, x] = True
            continue
        d = np.sqrt(((ys - y) * sy) ** 2 + ((xs - x) * sx) ** 2).min()
        out[y, x] = d >= r
    return out


@pytest.mark.parametrize("sy,sx", [(1.0, 1.0), (1.0, 2.0), (0.5, 1.5), (2.5, 0.8)])
def test_core_erosion_2mm_anisotropic_matches_bruteforce(sy, sx):
    bone = np.zeros((30, 34), dtype=bool)
    bone[5:25, 6:30] = True
    bone[10:14, 14:18] = False  # inner hole
    got = M.erode_bone_core_2d(bone, spacing_yx=(sy, sx), erosion_mm=K.CORE_EROSION_MM)
    assert K.CORE_EROSION_MM == 2.0
    assert np.array_equal(got, _brute_core(bone, sy, sx, 2.0))
    assert got.sum() < bone.sum() and not (got & ~bone).any()


def test_core_erosion_inplane_only_and_empty():
    vol = np.zeros((5, 20, 20), dtype=bool)
    vol[:, 4:16, 4:16] = True
    core = M.erode_bone_core_volume(vol, spacing_zyx=(3.0, 1.0, 1.0), erosion_mm=2.0)
    assert core[0].any() and core[-1].any()  # Z not eroded
    assert all(np.array_equal(core[z], core[0]) for z in range(5))
    assert not M.erode_bone_core_volume(np.zeros_like(vol), spacing_zyx=(3.0, 1.0, 1.0)).any()
    thin = np.zeros((1, 20, 20), dtype=bool)
    thin[0, 10, 2:18] = True  # 1-voxel-thin bone vanishes
    assert not M.erode_bone_core_volume(thin, spacing_zyx=(3.0, 1.0, 1.0)).any()


# 2. MRI body mask: MRI + spacing only ---------------------------------------------
def test_mri_body_mask_no_ct_or_outline_inputs():
    params = set(inspect.signature(M.mri_body_mask).parameters)
    assert params <= {"mri", "spacing_zyx", "close_mm", "open_mm", "otsu_bins", "min_volume_fraction"}
    assert not any(any(t in p.lower() for t in ("ct", "outline", "mask", "bone", "ref")) for p in params - {"min_volume_fraction"})
    rng = np.random.default_rng(0)
    z, y, x = np.mgrid[:6, :40, :40]
    body = ((y - 20) ** 2 + (x - 20) ** 2) < 14**2
    body = np.broadcast_to(body, (6, 40, 40)).copy()
    mri = np.where(body, 300.0, 5.0) + rng.normal(0, 3, body.shape)
    mask, meta = M.mri_body_mask(mri.astype(np.float32), spacing_zyx=(3.0, 1.0, 1.0))
    assert mask.dtype == bool and mask.shape == body.shape
    assert (mask & body).sum() / body.sum() > 0.98 and (mask & ~body).sum() / mask.sum() < 0.02
    assert meta["inputs"] == "raw_mri_and_spacing_only"
    again, _ = M.mri_body_mask(mri.astype(np.float32), spacing_zyx=(3.0, 1.0, 1.0))
    assert np.array_equal(mask, again)
    with pytest.raises(RuntimeError):
        M.mri_body_mask(np.zeros((3, 10, 10), np.float32), spacing_zyx=(3.0, 1.0, 1.0))


# 3. exact-zero correction outside gate / body -----------------------------------------
def test_compose_exact_zero_outside_gate_and_body():
    rng = np.random.default_rng(1)
    shp = (4, 20, 24)
    v1 = rng.uniform(-1024, 3071, shp).astype(np.float32)
    p = rng.uniform(0, 1, shp).astype(np.float32)
    d = rng.uniform(-400, 400, shp).astype(np.float32)
    body = rng.uniform(0, 1, shp) > 0.4
    c = EV.compose_final(v1, p, d, body, 0.7)
    gate = (p >= np.float32(0.7)) & body
    assert np.array_equal(c["gate"], gate)
    assert np.all(c["delta_applied"][~gate] == 0)
    assert np.all(c["delta_applied"][~body] == 0)
    assert np.array_equal(c["final_hu"][~gate], v1[~gate])  # bit identical
    assert c["final_hu"].min() >= K.CT_MIN_HU and c["final_hu"].max() <= K.CT_MAX_HU
    # high p outside body must not correct
    p2 = np.ones(shp, np.float32)
    c2 = EV.compose_final(v1, p2, d, body, 0.5)
    assert np.array_equal(c2["final_hu"][~body], v1[~body])
    # assertion helper detects violations
    bad = c["delta_applied"].copy()
    bad[~gate.astype(bool)][:1] = 1.0
    bad_idx = np.argwhere(~gate)[0]
    bad[tuple(bad_idx)] = 5.0
    with pytest.raises(BoneCoreSafetyError):
        EV.assert_exact_zero_outside_gate(v1, c["final_hu"], bad, gate, body)
    with pytest.raises(BoneCoreSafetyError):
        EV.compose_final(v1, p, d, body, 1.5)


def test_inference_signature_has_no_reference_inputs():
    forbidden = ("ct", "bone", "outline", "core", "reference", "ref", "gt", "mask")
    for fn in (EV.compose_final, EV.infer_patient, EV.predict_core_fields):
        names = [n.lower() for n in inspect.signature(fn).parameters]
        for n in names:
            assert not any(n == f or n.startswith(f + "_") for f in forbidden if f != "mask"), (fn.__name__, n)
            assert n != "mask"
    assert {"mri_body"} <= set(inspect.signature(EV.compose_final).parameters) | {"mri_body"}
    assert "mri_body" in inspect.signature(EV.infer_patient).parameters
    assert set(inspect.signature(EV.compose_final).parameters) == {
        "v1_hu", "p_core_native", "bounded_delta_native", "mri_body", "threshold"
    }


def test_infer_patient_gate_from_p_and_mri_body_only_and_v1_historical():
    gen = tiny_gen()
    m = V1PreservingBoneRefiner(gen, delta_max_hu=300.0)
    with torch.no_grad():
        m.heads.occupancy.out.bias.fill_(50.0)  # p ~ 1 everywhere
        m.heads.residual.out.bias.fill_(100.0)  # delta = +300
    m.heads.set_inference_threshold(0.6)
    rng = np.random.default_rng(1)
    mri = rng.uniform(-1, 1, (5, 40, 28)).astype(np.float32)
    outline = np.zeros_like(mri)
    outline[1:4, 5:35, 4:24] = 1
    from synthrad_sct.data.slicing import retained_indices

    keep = retained_indices(outline, K.V1_MIN_MASK_FRACTION)
    body = np.zeros(mri.shape, bool)
    body[:, 10:30, 8:20] = True  # deliberately different from the outline
    res = EV.infer_patient(v1=m.v1, heads={"h": m.heads}, mri_n=mri, retained=keep, mri_body=body, device=DEV, image_size=(32, 32))
    hist = predict_retained_slices_from_volume(gen, mri, keep, DEV, image_size=(32, 32))
    v1_hist = denormalize_ct(stack_slices_to_volume(hist, mri.shape, fill_value=-1.0))
    assert np.array_equal(res["v1_hu"], v1_hist)
    assert res["max_abs_v1_wrapper_vs_historical_norm"] == 0.0
    gate = res["gate"]["h"]
    assert gate.any() and not (gate & ~body).any()
    assert not gate[[0, 4]].any()  # non-retained slices never corrected
    assert np.array_equal(res["final_hu"]["h"][~gate], np.clip(v1_hist, K.CT_MIN_HU, K.CT_MAX_HU)[~gate])
    assert np.abs(res["correction_native"]["h"]).max() <= 300.0 + 1e-3
    # head without frozen threshold refuses
    h2 = RefinementHeads(m.v1.feature_channels, 1, delta_max_hu=300.0)
    with pytest.raises(BoneCoreSafetyError):
        EV.infer_patient(v1=m.v1, heads={"x": h2}, mri_n=mri, retained=keep, mri_body=body, device=DEV, image_size=(32, 32))


# 4. V1 frozen -------------------------------------------------------------------------
def test_v1_frozen_no_grad_not_in_optimiser_and_unchanged_after_step():
    m = tiny_model()
    sha0 = state_dict_sha256(m.v1.generator.state_dict())
    assert all(not p.requires_grad for p in m.v1.parameters())
    opt = T.build_optimizer(m, {"lr": 1e-3, "betas": (0.9, 0.999), "weight_decay": 0.0})
    v1_ids = {id(p) for p in m.v1.parameters()}
    assert not ({id(p) for g in opt.param_groups for p in g["params"]} & v1_ids)
    m.train()
    assert not m.v1.generator.training
    x, ct, mk, cr = synthetic_batch()
    out = m(x)
    lb = compute_losses(out, ct, mk, cr, COEFFS)
    lb.total.backward()
    assert all(p.grad is None for p in m.v1.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in m.heads.residual.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in m.heads.occupancy.parameters())
    opt.step()
    assert state_dict_sha256(m.v1.generator.state_dict()) == sha0
    # optimiser containing a V1 parameter is refused
    bad = torch.optim.Adam(list(m.heads.parameters()) + list(m.v1.parameters())[:1], lr=1e-3)
    with pytest.raises(BoneCoreSafetyError):
        T.assert_optimizer_excludes_v1(m, bad)


# 5. empty-core occupancy ------------------------------------------------------------------
def test_empty_core_occupancy_is_bce_only_and_finite():
    m = tiny_model()
    x, ct, mk, cr = synthetic_batch()
    zero_core = torch.zeros_like(cr)
    out = m(x)
    lb = compute_losses(out, ct, mk, zero_core, COEFFS)
    assert lb.terms["L_core"] is None and lb.evaluable["L_core"] == 0
    assert lb.terms["L_occ_softdice"] is None and lb.terms["L_occ_bce"] is not None
    assert lb.total is not None and torch.isfinite(lb.total)
    lb.total.backward()
    assert all(p.grad is None for p in m.v1.parameters())
    assert not any(p.grad is not None and p.grad.abs().sum() > 0 for p in m.heads.residual.parameters())
    # no valid domain at all -> non-evaluable, never zero
    lb2 = compute_losses(m(x), ct, torch.zeros_like(mk), cr, COEFFS)
    assert lb2.total is None and all(v is None for v in lb2.terms.values())
    r = occupancy_loss(torch.zeros_like(ct), torch.zeros_like(ct, dtype=torch.bool), torch.zeros_like(ct, dtype=torch.bool))
    assert r[0] is None


# 6. residual loss is core-only; no preservation term ----------------------------------------
def test_residual_loss_core_only_and_no_preserve_term():
    m = tiny_model()
    x, ct, mk, cr = synthetic_batch()
    out = m(x)
    out["raw_delta"].retain_grad()
    reg = region_masks(ct, mk, cr)
    lc, n = core_reconstruction_loss(out["train_final_hu"], reg["ct_hu"], reg["core"])
    assert n == 2 and lc is not None
    lc.backward()
    g = out["raw_delta"].grad
    assert torch.all(g[~reg["core"]] == 0) and g[reg["core"]].abs().sum() > 0
    # perturbing the composition outside the core cannot change L_core
    pert = out["train_final_hu"].detach().clone()
    pert[~reg["core"]] += 1234.0
    a, _ = core_reconstruction_loss(out["train_final_hu"].detach(), reg["ct_hu"], reg["core"])
    b, _ = core_reconstruction_loss(pert, reg["ct_hu"], reg["core"])
    assert torch.allclose(a, b)
    # core only counted inside valid domain
    core_out = cr.clone()
    core_out[mk < 0.5] = 1.0
    assert torch.equal(region_masks(ct, mk, core_out)["core"], region_masks(ct, mk, cr)["core"])
    lb = compute_losses(m(x), ct, mk, cr, {"lambda_occ": 2.0})
    assert set(lb.terms) == {"L_core", "L_occ", "L_occ_bce", "L_occ_softdice"}
    assert torch.allclose(lb.total, lb.terms["L_core"] + 2.0 * lb.terms["L_occ"])
    with pytest.raises(KeyError):
        compute_losses(m(x), ct, mk, cr, {})
    # a boundary (bone & ~core) voxel and a non-bone voxel receive no residual loss
    assert bool(((reg["bone"]) & ~reg["core"]).any())


# 7. OOF folds + threshold rule ---------------------------------------------------------------
def _synthetic_cohort():
    ids = [f"1HNA{i:03d}" for i in range(64)] + [f"1HNC{i:03d}" for i in range(46)]
    centre = {p: ("A" if "HNA" in p else "C") for p in ids}
    return ids, centre


def test_oof_folds_disjoint_stratified_and_seed_mapping():
    ids, centre = _synthetic_cohort()
    folds = OOF.make_folds(ids, centre)
    OOF.assert_folds_valid(folds, ids, centre)
    assert len(folds) == 5 and sorted(sum(folds, [])) == sorted(ids)
    held_counts = {p: sum(p in f for f in folds) for p in ids}
    assert set(held_counts.values()) == {1}
    assert [len(f) for f in folds] == [22] * 5
    assert OOF.make_folds(ids, centre) == folds  # deterministic
    assert K.OOF_SEEDS == (451, 452, 453, 454, 455) and [OOF.fold_for_run(f"OOF-{s}") for s in K.OOF_SEEDS] == [0, 1, 2, 3, 4]
    for k in range(5):
        tr, held = OOF.split_for_fold(folds, k)
        assert not set(tr) & set(held) and len(tr) == 88 and len(held) == 22
        assert set(tr) | set(held) == set(ids)
    rec = OOF.fold_membership_record(folds, centre)
    assert rec["folds"][2]["seed"] == 453 and rec["folds"][2]["heldout_patients_sha256"] == OOF.ids_digest(folds[2])
    with pytest.raises(BoneCoreSafetyError):
        OOF.fold_for_run("BCR-401")
    # violations
    dup = [list(f) for f in folds]
    dup[1].append(dup[0][0])
    with pytest.raises(BoneCoreSafetyError):
        OOF.assert_folds_valid(dup, ids, centre)
    miss = [list(f) for f in folds]
    miss[0] = miss[0][:-1]
    with pytest.raises(BoneCoreSafetyError):
        OOF.assert_folds_valid(miss, ids, centre)


def _table(rows):
    return pd.DataFrame(rows, columns=["threshold", "mean_fp_delta", "mean_core_recall"])


def test_threshold_selection_permissive_tiebreak_and_no_feasible():
    t = _table([(0.5, 0.020, 0.95), (0.6, 0.006, 0.90), (0.7, 0.004, 0.80), (0.8, 0.001, 0.60)])
    s = OOF.select_threshold(t)
    assert s["threshold"] == 0.7 and s["n_feasible"] == 2  # most permissive feasible
    # exact limit is feasible
    assert OOF.select_threshold(_table([(0.6, 0.005, 0.9), (0.7, 0.001, 0.5)]))["threshold"] == 0.6
    # exact recall tie -> higher threshold
    t2 = _table([(0.6, 0.004, 0.8), (0.7, 0.003, 0.8), (0.8, 0.001, 0.8), (0.9, 0.0, 0.5)])
    assert OOF.select_threshold(t2)["threshold"] == 0.8
    with pytest.raises(OOF.NoFeasibleGateThreshold, match="NO_FEASIBLE_GATE_THRESHOLD"):
        OOF.select_threshold(_table([(0.5, 0.02, 0.9), (0.9, 0.0051, 0.1)]))
    assert issubclass(OOF.NoFeasibleGateThreshold, BoneCoreSafetyError)


def test_sweep_patient_equals_compose_and_fp_definition():
    rng = np.random.default_rng(7)
    shp = (3, 24, 26)
    ct = rng.uniform(-1024, 1500, shp).astype(np.float32)
    outline = rng.uniform(0, 1, shp) > 0.15
    v1 = np.clip(ct + rng.normal(0, 150, shp), -1024, 3071).astype(np.float32)
    p = rng.uniform(0, 1, shp).astype(np.float32)
    d = rng.uniform(-500, 500, shp).astype(np.float32)
    body = rng.uniform(0, 1, shp) > 0.2
    core = (ct >= 400) & outline
    thr = [0.5, 0.6, 0.75, 0.9, 0.999]
    rows = OOF.sweep_patient(v1_hu=v1, p_core=p, bounded_delta=d, mri_body=body, ct_hu=ct, outline=outline, core=core, thresholds=thr)
    fp_v1 = occupancy_metrics_patient(v1, ct, outline)["fp_bone_frac"]
    for r in rows:
        c = EV.compose_final(v1, p, d, body, r["threshold"])
        ref = occupancy_metrics_patient(c["final_hu"], ct, outline)["fp_bone_frac"]
        assert r["fp_bone_frac_final"] == pytest.approx(ref, abs=1e-12)
        assert r["fp_bone_frac_v1"] == pytest.approx(fp_v1, abs=1e-12)
        assert r["gate_core_recall"] == pytest.approx((c["gate"] & core).sum() / core.sum(), abs=1e-12)
        assert r["gate_voxels"] == int(c["gate"].sum())
    recalls = [r["gate_core_recall"] for r in rows]
    assert all(a >= b for a, b in zip(recalls, recalls[1:]))  # monotone in threshold
    assert EV.fp_bone_frac_exact(v1, ct, outline) == pytest.approx(fp_v1)
    agg = OOF.aggregate_sweep(pd.DataFrame([dict(patient_id="a", **r) for r in rows] + [dict(patient_id="b", **r) for r in rows]))
    assert len(agg) == len(thr) and agg["n_patients"].eq(2).all()


# 8. calibration -----------------------------------------------------------------------------
def test_calibration_deterministic_core_domain_and_train_only(workdir):
    recs, store = write_npz_records(workdir / "slices")
    gen = tiny_gen()
    ids = {r["patient_id"] for r in recs}
    a = calibrate_delta_cap(gen, recs, ids, core_store=store, device=DEV, batch_size=3)
    b = calibrate_delta_cap(gen, recs, ids, core_store=store, device=DEV, batch_size=3)
    assert a["delta_max_hu"] == b["delta_max_hu"] and a["unclamped_percentile_hu"] == b["unclamped_percentile_hu"]
    assert K.CAP_CLAMP_HU[0] <= a["delta_max_hu"] <= K.CAP_CLAMP_HU[1]
    assert a["n_core_voxels"] == int(sum(store.get(p).sum() for p in ids))  # exactly the core domain
    c1 = calibrate_coefficients(tiny_model(a["delta_max_hu"]), recs, ids, core_store=store, device=DEV, augmentation=K.V1_AUGMENTATION, n_batches=4, min_evaluable=2)
    c2 = calibrate_coefficients(tiny_model(a["delta_max_hu"]), recs, ids, core_store=store, device=DEV, augmentation=K.V1_AUGMENTATION, n_batches=4, min_evaluable=2)
    assert c1["lambda_occ"] == c2["lambda_occ"] and c1["lambda_occ"] > 0 and "lambda_preserve" not in c1
    assert c1["median_grad_res_L_core"] > 0  # forced residual path: gradient never zero from a closed gate
    val = [dict(r, split="val") for r in recs]
    with pytest.raises(BoneCoreSafetyError):
        calibrate_delta_cap(gen, val, ids, core_store=store, device=DEV)
    tst = [dict(r, path=r["path"].replace("slices", "test")) for r in recs]
    with pytest.raises(BoneCoreSafetyError):
        assert_records_train_only(tst, ids)
    with pytest.raises(BoneCoreSafetyError):
        calibrate_delta_cap(gen, recs, {"REDACTED_CASE_ID"}, core_store=store, device=DEV)


# 9. data: core target alignment ------------------------------------------------------------------
def test_dataset_core_nearest_resize_and_augmentation_alignment(workdir):
    recs, store = write_npz_records(workdir / "slices", n_pat=1, n_sl=2)
    ds = RefinementSliceDataset(recs, augmentation={"enabled": False}, seed=1, core_store=store)
    it = ds.load(0, None)
    assert it["core"].shape == (1, SIZE, SIZE) and set(np.unique(it["core"].numpy())) <= {0.0, 1.0}
    assert np.array_equal(it["core"][0].numpy() > 0.5, store.get("REDACTED_CASE_ID")[0])
    # nearest resize of a native core to a different NPZ shape
    big = np.zeros((10, 10), bool)
    big[2:8, 2:8] = True
    r = nearest_resize_2d(big, (5, 5))
    assert r.shape == (5, 5) and set(np.unique(r)) <= {0.0, 1.0}
    # with augmentation the core is warped exactly like the outline (core == outline here)
    native = {"REDACTED_CASE_ID": np.repeat((synthetic_planes()[0] > 0)[None], 2, axis=0)}
    ds2 = RefinementSliceDataset(recs, augmentation=K.V1_AUGMENTATION, seed=3, core_store=CoreTargetStore(native))
    for e in (1, 2, 3):
        for i in (0, 1):
            item = ds2.load(i, e)
            assert np.array_equal(item["core"].numpy() > 0.5, item["mask"].numpy() > 0.5)
    batch = collate([ds2.load(0, 1), ds2.load(1, 1)])
    assert batch["core"].shape == (2, 1, SIZE, SIZE)
    # directory-backed store
    d = workdir / "cores"
    d.mkdir()
    np.save(d / "REDACTED_CASE_ID.npy", native["REDACTED_CASE_ID"])
    assert np.array_equal(CoreTargetStore(d).slice("REDACTED_CASE_ID", 1), native["REDACTED_CASE_ID"][1])
    with pytest.raises(KeyError):
        CoreTargetStore(d).get("REDACTED_CASE_ID")
    with pytest.raises(BoneCoreSafetyError):
        CoreTargetStore(d).get("1HND001")


# 10. training --------------------------------------------------------------------------------
def test_toy_12_epoch_run_saves_4_8_12_constant_lr_no_validation(workdir):
    recs, store = write_npz_records(workdir / "slices", n_pat=1, n_sl=2)
    m = tiny_model()
    ds = RefinementSliceDataset(recs, augmentation=K.V1_AUGMENTATION, seed=451, core_store=store)
    cfg = dict(epochs=12, save_epochs=(4, 8, 12), primary_epoch=12, lr=1e-4, betas=(0.9, 0.999), weight_decay=0.0,
               batch_size=2, num_workers=0, seed=451, **COEFFS)
    res = T.run_training(model=m, dataset=ds, run_dir=workdir / "run", cfg=cfg, device=DEV, run_meta={"run_id": "OOF-451", "seed": 451})
    files = sorted(p.name for p in (workdir / "run" / "checkpoints").iterdir())
    assert files == ["epoch_04.pt", "epoch_08.pt", "epoch_12_primary.pt"]
    rows = [json.loads(line) for line in (workdir / "run" / "epoch_log.jsonl").read_text().splitlines()]
    assert len(rows) == 12 and all(r["lr"] == [1e-4] for r in rows)
    assert all(not any(k.lower().startswith("val") or "validation" in k.lower() for k in r["means"]) for r in rows)
    assert "L_preserve" not in rows[0]["means"] and "L_core" in rows[0]["means"]
    params = inspect.signature(T.run_training).parameters
    assert not any("val" in p.lower() for p in params)
    assert res["v1_param_sha256_start"] == res["v1_param_sha256_end"]
    payload = torch.load(workdir / "run" / "checkpoints" / "epoch_12_primary.pt", weights_only=False)
    assert payload["heads_sha256"] != payload["v1_param_sha256"] and payload["schema"] == "bcr_heads_v1"
    h2 = RefinementHeads(m.v1.feature_channels, 1, delta_max_hu=payload["delta_max_hu"])
    h2.load_state_dict(payload["heads"], strict=True)
    assert state_dict_sha256(h2.state_dict()) == payload["heads_sha256"]
    assert h2.inference_threshold is None  # threshold is set only after OOF calibration
    with pytest.raises(FileExistsError):
        T.run_training(model=m, dataset=ds, run_dir=workdir / "run", cfg=cfg, device=DEV, run_meta={})
    ds_nocore = RefinementSliceDataset(recs, augmentation={"enabled": False}, seed=1)
    with pytest.raises(BoneCoreSafetyError):
        T.run_training(model=tiny_model(), dataset=ds_nocore, run_dir=workdir / "run2", cfg=cfg, device=DEV, run_meta={})


# 11. run request validation ---------------------------------------------------------------------
def _frozen_cfg() -> dict:
    return {
        "cohort": "train",
        "split_path": str(K.SPLIT_PATH),
        "index_path": str(K.INDEX_PATH),
        "manifest_path": str(K.MANIFEST_PATH),
        "v1_checkpoint": str(K.V1_CHECKPOINT),
        "lr": 1e-4,
    }


def test_runner_accepts_oof_and_final_and_rejects_bad(workdir):
    cfg = _frozen_cfg()
    ok = dict(run_id="BCR-401", seed=401, config=cfg, frozen_config=cfg, run_dir=workdir / "new_run",
              observed_v1_sha=K.V1_SHA256, auth_value=K.TRAIN_AUTH_VALUE)
    validate_run_request(**ok)
    for rid, seed in list(zip(K.OOF_FOLD_IDS, K.OOF_SEEDS)) + list(zip(K.RUN_IDS, K.SEEDS)):
        validate_run_request(**dict(ok, run_id=rid, seed=seed, config=dict(cfg, fold=1, phase="x", train_patients_sha256="a")))
    bad = [
        dict(ok, auth_value=None),
        dict(ok, auth_value="BCR-401"),
        dict(ok, run_id="RBF-301", seed=301),
        dict(ok, run_id="BCR-406", seed=406),
        dict(ok, run_id="OOF-456", seed=456),
        dict(ok, seed=402),
        dict(ok, observed_v1_sha="0" * 64),
        dict(ok, config=dict(cfg, cohort="val"), frozen_config=dict(cfg, cohort="val")),
        dict(ok, config=dict(cfg, split_path=r"/fake_root/data/splits/test.txt")),
        dict(ok, config=dict(cfg, lr=2e-4)),
        dict(ok, run_dir=workdir),
        dict(ok, run_dir=workdir / "holdout_run"),
    ]
    for kw in bad:
        with pytest.raises(BoneCoreSafetyError):
            validate_run_request(**kw)
    for p in (r"/fake_root/a/internal_test_protocol/x", r"/fake_root/a/REDACTED_CASE/ct.mha", r"/fake_root/a/test/b", r"/fake_root/a/centre_d/b"):
        with pytest.raises(BoneCoreSafetyError):
            assert_path_allowed(p)
    assert_path_allowed(r"<W1>\data\processed\REDACTED_CASE_ID\slice_0001.npz")
    assert K.AMP_ENABLED is False and K.EMA_ENABLED is False
    assert K.TRAIN_AUTH_ENV == "BCR_TRAINING_AUTHORISED" and K.EVAL_AUTH_VALUE == "BCR-ONE-TIME-VALIDATION"


# 12. screen over N seeds --------------------------------------------------------------------------
def _effects(metrics: dict[str, float]) -> pd.DataFrame:
    return pd.DataFrame([{"metric": k, "delta_mean": v} for k, v in metrics.items()])


def test_screen_five_seeds_dense_two_of_five_and_bone_all_seeds():
    base_across = {
        "mae_hu": (-1.0, 0.2), "soft_mae_hu": (0.1, 0.5), "air_mae_hu": (0.0, 1.0), "fp_bone_frac": (0.0, 0.001),
        "bone_mae_hu": (-30.0, -10.0), "dense_bone_mae_hu": (-20.0, -5.0),
    }
    rows = []
    for m, (mean, hi) in base_across.items():
        rows.append({"metric": m, "delta_mean": mean, "ci95_high_patient_resampling": hi,
                     "delta_mean_center_A": mean, "delta_mean_center_C": mean})
    across = pd.DataFrame(rows)
    pp = pd.DataFrame({"acrossseed_delta_mae_hu": [0.1, 1.0], "acrossseed_delta_soft_mae_hu": [0.0, 0.5]})
    seeds = {f"BCR-{s}": _effects({"bone_mae_hu": -30.0, "dense_bone_mae_hu": -20.0}) for s in K.SEEDS}
    assert K.GUARDRAILS["dense_bone_min_seeds_improved"] == 2
    ok = evaluate_screen(seeds, across, pp)
    assert ok["all_pass"] and any("of_5_seeds" in c["criterion"] for c in ok["criteria"])
    # dense bone improved in only 1 of 5 -> fail
    one = {k: _effects({"bone_mae_hu": -30.0, "dense_bone_mae_hu": (-20.0 if i == 0 else 5.0)}) for i, k in enumerate(seeds)}
    assert not evaluate_screen(one, across, pp)["all_pass"]
    # dense improved in exactly 2 of 5 -> pass
    two = {k: _effects({"bone_mae_hu": -30.0, "dense_bone_mae_hu": (-20.0 if i < 2 else 5.0)}) for i, k in enumerate(seeds)}
    assert evaluate_screen(two, across, pp)["all_pass"]
    # bone MAE worse in one seed -> fail
    badb = {k: _effects({"bone_mae_hu": (1.0 if i == 4 else -30.0), "dense_bone_mae_hu": -20.0}) for i, k in enumerate(seeds)}
    assert not evaluate_screen(badb, across, pp)["all_pass"]
    with pytest.raises(ValueError):
        evaluate_screen({k: v for k, v in list(seeds.items())[:3]}, across, pp)
    assert K.GUARDRAILS == {
        "soft_mae_upper_ci_max_hu": 1.5, "air_mae_upper_ci_max_hu": 3.0, "fp_bone_frac_upper_ci_max": 0.005,
        "overall_mae_upper_ci_max_hu": 1.5, "dense_bone_min_seeds_improved": 2,
        "severe_patient_overall_mae_increase_hu": 5.0, "severe_patient_soft_mae_increase_hu": 5.0,
        "centre_soft_mae_point_max_hu": 1.5, "centre_fp_bone_frac_point_max": 0.005,
    }


def test_v1_output_identical_to_historical_slice_path():
    m = tiny_model()
    x, _, _, _ = synthetic_batch(1)
    out = m(x)
    with torch.no_grad():
        ref = m.v1.generator(x)
    assert torch.equal(out["v1_norm"], ref)
    assert np.array_equal(out["v1_norm"][0, 0].numpy(), predict_slice(m.v1.generator, x[0, 0].numpy(), DEV))
    np.testing.assert_allclose(out["v1_hu"].numpy(), denormalize_ct(ref.numpy()), atol=1e-3)
    assert torch.all(out["bounded_delta_hu"].abs() <= 400.0 + 1e-4)
    assert float(denormalize_ct_torch(torch.tensor(-1.0))) == K.CT_MIN_HU
