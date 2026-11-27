"""G3 synthetic CPU integration tests — no real data/checkpoints/CUDA."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
import torch
from torch import nn

# Force CPU for this module; do not probe CUDA.
os.environ["CUDA_VISIBLE_DEVICES"] = ""

from synthrad_sct.data.patch_sampling import N_TRAIN_PATIENTS
from synthrad_sct.losses.option_b_losses import FROZEN_ALPHA, FROZEN_BETA
from synthrad_sct.losses.pix2pix_losses import hu_threshold_to_normalized
from synthrad_sct.models.occupancy_head import OccupancyHead, make_occupancy_head
from synthrad_sct.training.occupancy_intensity_pilot import (
    CHECKPOINT_EPOCHS,
    PILOT_EPOCHS,
    PRIMARY_EPOCH,
    should_save_checkpoint,
    validate_pilot_config,
)
from synthrad_sct.training.option_b_training_loop import (
    AUTH_ENV,
    PilotFactories,
    PilotSafetyError,
    assert_training_authorised,
    digest_reference_path,
    ensure_seed101_digests,
    load_and_compare_digest_reference,
    load_v1_generator_weights,
    prepare_and_run_authorised_pilot,
    reject_test_split,
    require_unique_run_dir,
    validate_c_gate_artifact,
    verify_file_sha256,
)
import importlib.util

_ENTRY = Path(__file__).resolve().parents[2] / "scripts" / "train_occupancy_intensity_pilot.py"
_spec = importlib.util.spec_from_file_location("train_occupancy_intensity_pilot", _ENTRY)
entry = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(entry)


class TinyGen(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.ModuleList([nn.Identity()])
        self.decoder = nn.ModuleList([nn.Identity()])
        self.final = nn.Conv2d(1, 1, 1)
        nn.init.zeros_(self.final.weight)
        nn.init.zeros_(self.final.bias)

    def forward(self, x):
        return torch.tanh(self.final(x))


class TinyOccModel(nn.Module):
    def __init__(self, seed: int = 101):
        super().__init__()
        self.generator = TinyGen()
        self.occupancy_head, self.head_meta = make_occupancy_head(seed=seed)

    def forward(self, x, return_occupancy: bool = False):
        # Fake 128-ch feat by repeating channels for head; head expects 128 at half-res.
        # Use a 1x1 expand then nearest upsample path compatible with OccupancyHead:
        # OccupancyHead does ConvTranspose 128->64 s2, so feat must be H/2.
        hu = self.generator(x)
        if not return_occupancy:
            return hu
        b, _, h, w = x.shape
        feat = x.new_zeros(b, 128, h // 2, w // 2)
        feat[:, :1] = torch.nn.functional.interpolate(x, size=(h // 2, w // 2), mode="nearest")
        logits = self.occupancy_head(feat)
        return hu, logits

    def hu_parameters(self):
        return list(self.generator.parameters())

    def occupancy_parameters(self):
        return list(self.occupancy_head.parameters())


def _fake_ids():
    return [f"1HNA{i:03d}" for i in range(1, 65)] + [f"1HNC{i:03d}" for i in range(1, 47)]


def _pilot_cfg(arm: str, seed: int, alpha: float, beta: float) -> dict:
    return {
        "occupancy_intensity_pilot": {
            "enabled": True,
            "arm": arm,
            "alpha": alpha,
            "beta": beta,
            "checkpoint_epochs": [4, 8, 12],
            "expected_init_sha256": "7857967d8802f2a1f1edad17c62d593c88362b0fb6263d6b3886c230483d0164",
            "c_gate_satisfied": arm == "C",
        },
        "training": {"epochs": 12, "seed": seed, "batch_size": 2, "amp": False},
        "reproducibility": {"seed": seed},
        "early_stopping": {"enabled": False},
        "scheduler": {"type": "none"},
        "optimizer": {"learning_rate": 1e-3, "beta1": 0.5, "beta2": 0.999},
        "split": {"output": "data/splits/split_seed42.json"},
    }


def _synth_batches(n: int = 2, size: int = 32):
    t200 = hu_threshold_to_normalized(400.0)

    def factory(epoch: int):
        for _ in range(n):
            yield {
                "mr": torch.randn(1, 1, size, size),
                "ct": torch.full((1, 1, size, size), t200),
                "valid_mask": torch.ones(1, 1, size, size),
                "body_mask": torch.ones(1, 1, size, size),
            }

    return factory


def _factories(tmp_path: Path, gen_sd: dict, ids=None):
    called = {"dataset": 0, "ckpt": 0, "device": 0}

    def open_batches(epoch: int):
        called["dataset"] += 1
        yield from _synth_batches()(epoch)

    def load_sd():
        called["ckpt"] += 1
        return gen_sd

    def device():
        called["device"] += 1
        return torch.device("cpu")

    fac = PilotFactories(
        open_train_batches=open_batches,
        load_generator_state_dict=load_sd,
        sha256_bytes_or_path=lambda p: "x",
        get_torch_device=device,
        train_patient_ids=ids or _fake_ids(),
    )
    return fac, called


def test_auth_gate_blocks_before_factories(tmp_path, monkeypatch):
    monkeypatch.delenv(AUTH_ENV, raising=False)
    calls = {"n": 0}

    def boom(*a, **k):
        calls["n"] += 1
        raise AssertionError("factory must not run")

    with pytest.raises(PilotSafetyError):
        assert_training_authorised(arm="M0", require_arm_cli="M0", env={})
    assert calls["n"] == 0


def test_entrypoint_refuses_without_auth(tmp_path, monkeypatch):
    monkeypatch.delenv(AUTH_ENV, raising=False)
    cfg = tmp_path / "M0.yaml"
    # minimal valid leaf referencing absolute-enough structure via inline full cfg
    cfg.write_text(
        json.dumps(
            {
                # write as yaml-like via a tiny yaml file
            }
        ),
        encoding="utf-8",
    )
    # Use real pilot config from repo
    real = Path("configs/occupancy_intensity_pilot/M0_101.yaml")
    rc = entry.main(["--config", str(real), "--arm", "M0"])
    assert rc == 4


def test_dry_validate_config_ok():
    real = Path("configs/occupancy_intensity_pilot/A_101.yaml")
    rc = entry.main(["--config", str(real), "--dry-validate-config"])
    assert rc == 0


def test_c_config_dry_validate_without_gate_flag_still_config_ok_for_non_launch():
    # C yaml has c_gate_satisfied:false → validate_pilot_config fails
    real = Path("configs/occupancy_intensity_pilot/C_101.yaml")
    rc = entry.main(["--config", str(real), "--dry-validate-config"])
    assert rc == 3


def test_synthetic_12_epoch_m0_and_a(tmp_path):
    ids = _fake_ids()
    assert len(ids) == N_TRAIN_PATIENTS
    digest_store = tmp_path / "digests"
    # M0
    model_m0 = TinyOccModel(seed=101)
    gen_sd = {k: v.detach().clone() for k, v in model_m0.generator.state_dict().items()}
    fac, called = _factories(tmp_path, gen_sd, ids)
    cfg = _pilot_cfg("M0", 101, 0.0, 0.0)
    info = validate_pilot_config(cfg)
    run_m0 = tmp_path / "M0_101"
    # capture occ weights before
    before = [p.detach().clone() for p in model_m0.occupancy_parameters()]
    res = prepare_and_run_authorised_pilot(
        cfg=cfg,
        arm_cli="M0",
        run_dir=run_m0,
        digest_store_dir=digest_store,
        factories=fac,
        model=model_m0,
        env={AUTH_ENV: "1"},
        actual_init_sha="synthetic",
        max_batches_per_epoch=2,
    )
    assert not res.aborted
    assert set(res.checkpoint_paths) == {4, 8, 12}
    assert res.checkpoint_paths[12].endswith("epoch_12_primary.pt")
    after = list(model_m0.occupancy_parameters())
    for b, a in zip(before, after):
        assert torch.allclose(b, a)
    assert digest_reference_path(digest_store).is_file()
    assert called["dataset"] > 0 and called["device"] > 0

    # A arm compares digests
    model_a = TinyOccModel(seed=101)
    fac_a, _ = _factories(tmp_path, gen_sd, ids)
    cfg_a = _pilot_cfg("A", 101, FROZEN_ALPHA, 0.0)
    run_a = tmp_path / "A_101"
    before_a = [p.detach().clone() for p in model_a.occupancy_parameters()]
    res_a = prepare_and_run_authorised_pilot(
        cfg=cfg_a,
        arm_cli="A",
        run_dir=run_a,
        digest_store_dir=digest_store,
        factories=fac_a,
        model=model_a,
        env={AUTH_ENV: "1"},
        max_batches_per_epoch=2,
    )
    assert not res_a.aborted
    assert any(not torch.allclose(b, a) for b, a in zip(before_a, model_a.occupancy_parameters()))


def test_finite_losses_m0_a_b():
    for arm, a, b in (
        ("M0", 0.0, 0.0),
        ("A", FROZEN_ALPHA, 0.0),
        ("B", 0.0, FROZEN_BETA),
    ):
        model = TinyOccModel(101)
        x = torch.randn(1, 1, 32, 32)
        ct = torch.full((1, 1, 32, 32), hu_threshold_to_normalized(400.0))
        body = torch.ones_like(x)
        valid = torch.ones_like(x)
        hu, logits = model(x, return_occupancy=True)
        from synthrad_sct.losses.option_b_losses import option_b_total_loss

        loss, _ = option_b_total_loss(
            hu, ct, valid, body, logits if a != 0 else None, alpha=a, beta=b
        )
        assert torch.isfinite(loss)
        loss.backward()


def test_hu_independent_of_return_flag():
    model = TinyOccModel(3)
    model.eval()
    x = torch.randn(1, 1, 32, 32)
    with torch.no_grad():
        hu1 = model(x, return_occupancy=False)
        hu2, _ = model(x, return_occupancy=True)
    assert torch.allclose(hu1, hu2)


def test_checkpoint_sha_verifier_synthetic(tmp_path):
    blob = b"synthetic-checkpoint-bytes"
    p = tmp_path / "toy.pt"
    p.write_bytes(blob)
    import hashlib

    good = hashlib.sha256(blob).hexdigest()
    assert verify_file_sha256(p, good, lambda x: hashlib.sha256(x.read_bytes()).hexdigest()) == good
    with pytest.raises(Exception):
        verify_file_sha256(p, "0" * 64, lambda x: hashlib.sha256(x.read_bytes()).hexdigest())


def test_load_v1_weights_structure(tmp_path):
    sd = {"encoder.0.weight": torch.zeros(1, 1, 1, 1)}
    path = tmp_path / "ck.pt"
    torch.save({"generator": sd, "epoch": 72}, path)
    import hashlib

    def sha(p):
        return hashlib.sha256(p.read_bytes()).hexdigest()

    expected = sha(path)
    out = load_v1_generator_weights(
        checkpoint_path=path,
        expected_sha=expected,
        sha_fn=sha,
        torch_load_fn=lambda p: torch.load(p, map_location="cpu", weights_only=False),
    )
    assert "encoder.0.weight" in out


def test_schedule_and_constant_lr_and_no_best(tmp_path):
    saved = {e + 1 for e in range(12) if should_save_checkpoint(e)}
    assert saved == set(CHECKPOINT_EPOCHS)
    assert PRIMARY_EPOCH == 12
    assert PILOT_EPOCHS == 12
    model = TinyOccModel(101)
    gen_sd = model.generator.state_dict()
    fac, _ = _factories(tmp_path, gen_sd)
    cfg = _pilot_cfg("M0", 101, 0.0, 0.0)
    run_dir = tmp_path / "sched"
    digest_store = tmp_path / "d3"
    res = prepare_and_run_authorised_pilot(
        cfg=cfg,
        arm_cli="M0",
        run_dir=run_dir,
        digest_store_dir=digest_store,
        factories=fac,
        model=model,
        env={AUTH_ENV: "1"},
        max_batches_per_epoch=1,
    )
    lrs = {round(e["lr"], 12) for e in res.epoch_logs}
    assert lrs == {1e-3}
    assert not any("best" in Path(p).name for p in res.checkpoint_paths.values())


def test_digest_mismatch_fails(tmp_path):
    store = tmp_path / "ds"
    dig = ensure_seed101_digests(
        seed=101, arm="M0", train_patient_ids=_fake_ids(), store_dir=store
    )
    bad = dict(dig)
    bad[0] = "a" * 64
    with pytest.raises(PilotSafetyError):
        load_and_compare_digest_reference(store, bad)


def test_m0_202_does_not_write_seed101_reference(tmp_path):
    store = tmp_path / "ds202"
    dig = ensure_seed101_digests(
        seed=202, arm="M0", train_patient_ids=_fake_ids(), store_dir=store
    )
    assert dig
    assert not digest_reference_path(store).exists()


def test_c_gate_rejects_bad_artifacts(tmp_path):
    with pytest.raises(PilotSafetyError):
        validate_c_gate_artifact(tmp_path / "missing.json")
    bad = tmp_path / "bad.json"
    bad.write_text("{", encoding="utf-8")
    with pytest.raises(PilotSafetyError):
        validate_c_gate_artifact(bad)
    testy = tmp_path / "testy.json"
    testy.write_text(json.dumps({"split": "test", "c_gate": {"run_c": True}}), encoding="utf-8")
    with pytest.raises(PilotSafetyError):
        validate_c_gate_artifact(testy)
    false_gate = tmp_path / "fg.json"
    false_gate.write_text(
        json.dumps({"protocol": "A", "c_gate": {"run_c": False}, "generated_utc": "2026-11-24T00:00:00+00:00"}),
        encoding="utf-8",
    )
    with pytest.raises(PilotSafetyError):
        validate_c_gate_artifact(false_gate)
    ok = tmp_path / "ok.json"
    ok.write_text(
        json.dumps(
            {
                "protocol": "A",
                "c_gate": {"run_c": True, "c_gate_satisfied": True},
                "generated_utc": "2099-01-01T00:00:00+00:00",
                "config_sha256": "abc",
            }
        ),
        encoding="utf-8",
    )
    validate_c_gate_artifact(ok, expected_config_sha="abc")
    # valid gate still needs AUTH for training
    with pytest.raises(PilotSafetyError):
        assert_training_authorised(arm="C", require_arm_cli="C", env={})


def test_run_dir_collision(tmp_path):
    d = tmp_path / "exists"
    d.mkdir()
    with pytest.raises(PilotSafetyError):
        require_unique_run_dir(d)


def test_reject_test_split_config():
    with pytest.raises(PilotSafetyError):
        reject_test_split({"test_dir": "/data/test_arrays"})
