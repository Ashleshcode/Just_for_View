"""Digest-reference ownership + canonical config-resolution hardening tests."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
import yaml

os.environ["CUDA_VISIBLE_DEVICES"] = ""

from synthrad_sct.config import config_hash, load_config
from synthrad_sct.data.patch_sampling import N_TRAIN_PATIENTS
from synthrad_sct.losses.option_b_losses import FROZEN_ALPHA, FROZEN_BETA
from synthrad_sct.training.occupancy_intensity_pilot import (
    PILOT_EPOCHS,
    resolve_option_b_pilot_config,
    validate_pilot_config,
)
from synthrad_sct.training.option_b_training_loop import (
    AUTH_ENV,
    DIGEST_SCHEMA_VERSION,
    PilotFactories,
    PilotSafetyError,
    assert_consumer_seed101_reference_ready,
    assert_training_authorised,
    digest_reference_path,
    ensure_seed101_digests,
    load_and_compare_digest_reference,
    prepare_and_run_authorised_pilot,
    validate_digest_reference_payload,
    write_digest_reference_atomic,
)
import importlib.util

_REPO = Path(__file__).resolve().parents[2]
_ENTRY = _REPO / "scripts" / "train_occupancy_intensity_pilot.py"
_spec = importlib.util.spec_from_file_location("train_ob_entry", _ENTRY)
entry = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(entry)

ARMS = {
    "M0_101": _REPO / "configs/occupancy_intensity_pilot/M0_101.yaml",
    "M0_202": _REPO / "configs/occupancy_intensity_pilot/M0_202.yaml",
    "A_101": _REPO / "configs/occupancy_intensity_pilot/A_101.yaml",
    "B_101": _REPO / "configs/occupancy_intensity_pilot/B_101.yaml",
    "C_101": _REPO / "configs/occupancy_intensity_pilot/C_101.yaml",
}


def _fake_ids():
    return [f"1HNA{i:03d}" for i in range(1, 65)] + [f"1HNC{i:03d}" for i in range(1, 47)]


def _hex(n: int) -> str:
    return f"{n:064x}"


def _complete_digests(seed_tag: int = 1) -> dict[int, str]:
    return {ep: _hex(seed_tag * 100 + ep) for ep in range(PILOT_EPOCHS)}


# ----- Part A: digest ownership -----


def test_m0_101_creates_complete_reference_once(tmp_path):
    ids = _fake_ids()
    assert len(ids) == N_TRAIN_PATIENTS
    store = tmp_path / "d"
    dig = ensure_seed101_digests(seed=101, arm="M0", train_patient_ids=ids, store_dir=store)
    assert set(dig) == set(range(12))
    raw = json.loads(digest_reference_path(store).read_text(encoding="utf-8"))
    validate_digest_reference_payload(raw)
    assert raw["created_by_arm"] == "M0"
    assert raw["run_identity"] == "M0_101"
    assert raw["complete"] is True


def test_a_before_m0_fails(tmp_path):
    with pytest.raises(PilotSafetyError, match="missing M0-101"):
        ensure_seed101_digests(
            seed=101, arm="A", train_patient_ids=_fake_ids(), store_dir=tmp_path / "d"
        )


def test_b_before_m0_fails(tmp_path):
    with pytest.raises(PilotSafetyError, match="missing M0-101"):
        ensure_seed101_digests(
            seed=101, arm="B", train_patient_ids=_fake_ids(), store_dir=tmp_path / "d"
        )


def test_a_and_b_compare_ok_after_m0(tmp_path):
    store = tmp_path / "d"
    ids = _fake_ids()
    ensure_seed101_digests(seed=101, arm="M0", train_patient_ids=ids, store_dir=store)
    ensure_seed101_digests(seed=101, arm="A", train_patient_ids=ids, store_dir=store)
    ensure_seed101_digests(seed=101, arm="B", train_patient_ids=ids, store_dir=store)


def test_a_cannot_create_even_with_complete_digests(tmp_path, monkeypatch):
    store = tmp_path / "d"
    # Spy: if write is called from A path, fail
    calls = {"write": 0}
    real_write = write_digest_reference_atomic

    def wrapped(*a, **k):
        calls["write"] += 1
        return real_write(*a, **k)

    monkeypatch.setattr(
        "synthrad_sct.training.option_b_training_loop.write_digest_reference_atomic", wrapped
    )
    with pytest.raises(PilotSafetyError):
        ensure_seed101_digests(seed=101, arm="A", train_patient_ids=_fake_ids(), store_dir=store)
    assert calls["write"] == 0
    assert not digest_reference_path(store).exists()


def test_second_m0_cannot_overwrite(tmp_path):
    store = tmp_path / "d"
    ids = _fake_ids()
    ensure_seed101_digests(seed=101, arm="M0", train_patient_ids=ids, store_dir=store)
    first = digest_reference_path(store).read_text(encoding="utf-8")
    with pytest.raises(PilotSafetyError, match="already exists"):
        ensure_seed101_digests(seed=101, arm="M0", train_patient_ids=ids, store_dir=store)
    assert digest_reference_path(store).read_text(encoding="utf-8") == first


def test_m0_202_neither_reads_nor_writes(tmp_path, monkeypatch):
    store = tmp_path / "d"
    ops = {"write": 0, "load": 0}

    def w(*a, **k):
        ops["write"] += 1
        raise AssertionError("M0-202 must not write")

    def l(*a, **k):
        ops["load"] += 1
        raise AssertionError("M0-202 must not read")

    monkeypatch.setattr(
        "synthrad_sct.training.option_b_training_loop.write_digest_reference_atomic", w
    )
    monkeypatch.setattr(
        "synthrad_sct.training.option_b_training_loop.load_and_compare_digest_reference", l
    )
    dig = ensure_seed101_digests(
        seed=202, arm="M0", train_patient_ids=_fake_ids(), store_dir=store
    )
    assert len(dig) == 12
    assert ops == {"write": 0, "load": 0}
    assert not digest_reference_path(store).exists()


def test_wrong_arm_seed101_rejected(tmp_path):
    with pytest.raises(PilotSafetyError):
        ensure_seed101_digests(
            seed=101, arm="FOO", train_patient_ids=_fake_ids(), store_dir=tmp_path / "d"
        )


def test_wrong_seed_for_seed101_protocol(tmp_path):
    with pytest.raises(PilotSafetyError, match="cannot participate"):
        ensure_seed101_digests(
            seed=303, arm="M0", train_patient_ids=_fake_ids(), store_dir=tmp_path / "d"
        )


def test_reject_partial_and_malformed_references(tmp_path):
    store = tmp_path / "d"
    store.mkdir()
    path = digest_reference_path(store)

    def write(obj):
        path.write_text(json.dumps(obj), encoding="utf-8")

    base = {
        "schema": DIGEST_SCHEMA_VERSION,
        "complete": True,
        "immutable": True,
        "seed": 101,
        "created_by_arm": "M0",
        "run_identity": "M0_101",
        "n_epochs": 12,
        "digests_by_epoch": {str(i): _hex(i) for i in range(12)},
    }
    # partial epochs
    bad = dict(base)
    bad["digests_by_epoch"] = {str(i): _hex(i) for i in range(11)}
    write(bad)
    with pytest.raises(PilotSafetyError):
        load_and_compare_digest_reference(store, _complete_digests())
    # complete=false
    bad = dict(base)
    bad["complete"] = False
    write(bad)
    with pytest.raises(PilotSafetyError):
        validate_digest_reference_payload(bad)
    # wrong version
    bad = dict(base)
    bad["schema"] = "v0"
    with pytest.raises(PilotSafetyError):
        validate_digest_reference_payload(bad)
    # wrong arm
    bad = dict(base)
    bad["created_by_arm"] = "A"
    with pytest.raises(PilotSafetyError):
        validate_digest_reference_payload(bad)
    # wrong seed
    bad = dict(base)
    bad["seed"] = 202
    with pytest.raises(PilotSafetyError):
        validate_digest_reference_payload(bad)
    # extra epoch
    bad = dict(base)
    bad["digests_by_epoch"] = {str(i): _hex(i) for i in range(13)}
    with pytest.raises(PilotSafetyError):
        validate_digest_reference_payload(bad)
    # mismatch
    write(base)
    local = _complete_digests()
    local[3] = _hex(999)
    with pytest.raises(PilotSafetyError, match="mismatch"):
        load_and_compare_digest_reference(store, local)


def test_concurrent_create_does_not_replace(tmp_path):
    store = tmp_path / "d"
    dig = _complete_digests(1)
    write_digest_reference_atomic(
        store, dig, meta={"created_by_arm": "M0", "seed": 101, "run_identity": "M0_101"}
    )
    first = digest_reference_path(store).read_bytes()
    with pytest.raises(PilotSafetyError, match="already exists"):
        write_digest_reference_atomic(
            store,
            _complete_digests(2),
            meta={"created_by_arm": "M0", "seed": 101, "run_identity": "M0_101"},
        )
    assert digest_reference_path(store).read_bytes() == first


def test_a_cannot_overwrite_via_write_api(tmp_path):
    store = tmp_path / "d"
    write_digest_reference_atomic(
        store,
        _complete_digests(),
        meta={"created_by_arm": "M0", "seed": 101, "run_identity": "M0_101"},
    )
    with pytest.raises(PilotSafetyError):
        write_digest_reference_atomic(
            store,
            _complete_digests(5),
            meta={"created_by_arm": "A", "seed": 101, "run_identity": "A_101"},
        )


def test_digest_hardening_does_not_bypass_auth():
    with pytest.raises(PilotSafetyError):
        assert_training_authorised(arm="M0", require_arm_cli="M0", env={})


def test_a_missing_reference_fails_before_checkpoint_factory(tmp_path, monkeypatch):
    """A-101 without M0 reference must fail before load_generator_state_dict."""
    import torch
    from torch import nn

    class TinyGen(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = nn.ModuleList([nn.Identity()])
            self.final = nn.Conv2d(1, 1, 1)

        def forward(self, x):
            return torch.tanh(self.final(x))

    class TinyOcc(nn.Module):
        def __init__(self):
            super().__init__()
            self.generator = TinyGen()
            self.occupancy_head = nn.Conv2d(1, 1, 1)

        def forward(self, x, return_occupancy=False):
            hu = self.generator(x)
            return (hu, self.occupancy_head(x)) if return_occupancy else hu

        def occupancy_parameters(self):
            return list(self.occupancy_head.parameters())

        def hu_parameters(self):
            return list(self.generator.parameters())

    called = {"load": 0, "device": 0, "batches": 0}

    def load_sd():
        called["load"] += 1
        return TinyGen().state_dict()

    fac = PilotFactories(
        open_train_batches=lambda epoch: (_ for _ in ()),
        load_generator_state_dict=load_sd,
        sha256_bytes_or_path=lambda x: "0" * 64,
        get_torch_device=lambda: (called.__setitem__("device", called["device"] + 1) or torch.device("cpu")),
        train_patient_ids=_fake_ids(),
    )
    cfg = {
        "occupancy_intensity_pilot": {
            "enabled": True,
            "arm": "A",
            "alpha": FROZEN_ALPHA,
            "beta": 0.0,
            "seed": 101,
            "epochs": 12,
            "checkpoint_epochs": [4, 8, 12],
            "primary_epoch": 12,
            "expected_init_sha256": "11b8c5fa0000000000000000000000000000000000000000000000000000491d",
            "c_gate_satisfied": True,
        },
        "training": {"epochs": 12, "batch_size": 1},
        "optimizer": {"learning_rate": 1e-3, "beta1": 0.5, "beta2": 0.999},
        "scheduler": {"type": "none"},
        "early_stopping": {"enabled": False},
        "loss": {"l1_weight": 100.0, "ssim_weight": 50.0, "dense_bone_l1": {"enabled": False}},
        "split": {"output": "outputs/splits/train_val_only.json"},
    }
    # Fix expected SHA to match validate_pilot_config frozen constant via resolve of A_101
    resolved = resolve_option_b_pilot_config(ARMS["A_101"])
    cfg = resolved.cfg
    with pytest.raises(PilotSafetyError, match="refuse before factories|missing M0-101"):
        prepare_and_run_authorised_pilot(
            cfg=cfg,
            arm_cli="A",
            run_dir=tmp_path / "A_101",
            digest_store_dir=tmp_path / "empty_store",
            factories=fac,
            model=TinyOcc(),
            env={AUTH_ENV: "1"},
        )
    assert called["load"] == 0
    assert called["device"] == 0
    with pytest.raises(PilotSafetyError):
        assert_consumer_seed101_reference_ready(
            arm="A", seed=101, store_dir=tmp_path / "empty_store"
        )


# ----- Part B: config resolution -----


@pytest.mark.parametrize("name", ["M0_101", "M0_202", "A_101", "B_101"])
def test_shipped_arm_configs_resolve(name):
    resolved = resolve_option_b_pilot_config(ARMS[name])
    assert resolved.summary["epochs"] == 12
    assert resolved.summary["scheduler_type"] == "none"
    assert resolved.summary["early_stopping_enabled"] is False
    assert resolved.summary["checkpoint_epochs"] == [4, 8, 12]
    assert resolved.summary["primary_epoch"] == 12
    assert resolved.summary["l1_weight"] == 100.0
    assert resolved.summary["ssim_weight"] == 50.0
    assert resolved.summary["dense_bone_l1_enabled"] is False
    # nested inheritance from native-patch base
    assert "patch_training" in resolved.cfg
    assert resolved.cfg["patch_training"]["patient_balanced"] is True


def test_a_b_coefficients_frozen():
    a = resolve_option_b_pilot_config(ARMS["A_101"])
    b = resolve_option_b_pilot_config(ARMS["B_101"])
    assert a.info["alpha"] == FROZEN_ALPHA and a.info["beta"] == 0.0
    assert b.info["alpha"] == 0.0 and b.info["beta"] == FROZEN_BETA


def test_c_config_blocked_until_gate_flag():
    with pytest.raises(Exception):
        resolve_option_b_pilot_config(ARMS["C_101"])


def test_dry_validate_and_resolve_parity(monkeypatch):
    """Entrypoint dry-validate uses the same resolve_option_b_pilot_config."""
    calls = {"n": 0}
    real = resolve_option_b_pilot_config

    def spy(path, cli_overrides=None):
        calls["n"] += 1
        return real(path, cli_overrides=cli_overrides)

    monkeypatch.setattr(entry, "resolve_option_b_pilot_config", spy)
    rc = entry.main(["--config", str(ARMS["M0_101"]), "--dry-validate-config"])
    assert rc == 0
    assert calls["n"] == 1
    # direct resolve equivalent summary
    r1 = real(ARMS["M0_101"])
    r2 = real(ARMS["M0_101"])
    assert r1.summary == r2.summary
    assert r1.config_sha256 == r2.config_sha256


def test_cli_override_applied_consistently(tmp_path):
    override = tmp_path / "split_seed42.json"
    override.write_text("{}", encoding="utf-8")
    r = resolve_option_b_pilot_config(ARMS["M0_101"], cli_overrides={"split": override})
    assert Path(r.cfg["split"]["output"]) == override
    # entry dry-validate with override
    rc = entry.main(
        ["--config", str(ARMS["A_101"]), "--dry-validate-config", "--split", str(override)]
    )
    assert rc == 0


def test_missing_base_and_cycle_and_malformed(tmp_path):
    missing = tmp_path / "bad.yaml"
    missing.write_text("_base: does_not_exist.yaml\noccupancy_intensity_pilot: {enabled: true}\n", encoding="utf-8")
    with pytest.raises(FileNotFoundError):
        load_config(missing)

    a = tmp_path / "a.yaml"
    b = tmp_path / "b.yaml"
    a.write_text("_base: b.yaml\nx: 1\n", encoding="utf-8")
    b.write_text("_base: a.yaml\ny: 2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="cyclic"):
        load_config(a)

    bad_root = tmp_path / "list.yaml"
    bad_root.write_text("- 1\n- 2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="mapping"):
        load_config(bad_root)

    malformed = tmp_path / "m.yaml"
    malformed.write_text(":\n  -", encoding="utf-8")
    with pytest.raises(Exception):
        load_config(malformed)


def test_incorrect_arm_seed_rejected(tmp_path):
    cfg = load_config(ARMS["A_101"])
    cfg["reproducibility"]["seed"] = 202
    cfg["training"]["seed"] = 202
    with pytest.raises(Exception):
        validate_pilot_config(cfg)


def test_config_validation_never_calls_factories(monkeypatch):
    bombs = []

    def boom(*a, **k):
        bombs.append(1)
        raise AssertionError("factory")

    monkeypatch.setattr("torch.cuda.is_available", boom, raising=False)
    # resolve should not touch torch cuda
    resolve_option_b_pilot_config(ARMS["B_101"])
    rc = entry.main(["--config", str(ARMS["B_101"]), "--dry-validate-config"])
    assert rc == 0
    assert bombs == []


def test_c_gate_contract_without_auth(tmp_path, monkeypatch):
    # Synthetic C-enabled config
    c = tmp_path / "C_ok.yaml"
    base = load_config(ARMS["A_101"])
    base["occupancy_intensity_pilot"]["arm"] = "C"
    base["occupancy_intensity_pilot"]["alpha"] = FROZEN_ALPHA
    base["occupancy_intensity_pilot"]["beta"] = FROZEN_BETA
    base["occupancy_intensity_pilot"]["c_gate_satisfied"] = True
    c.write_text(yaml.safe_dump(base), encoding="utf-8")
    # no artifact path → dry-validate returns 6 (contract), never auth
    monkeypatch.delenv(AUTH_ENV, raising=False)
    # Writing a fully merged YAML without _base — resolve_option_b uses load_config OK
    rc = entry.main(["--config", str(c), "--dry-validate-config"])
    assert rc == 6
    # with valid artifact still refuse training without AUTH
    art = tmp_path / "gate.json"
    art.write_text(
        json.dumps(
            {
                "protocol": "A",
                "c_gate": {"run_c": True, "c_gate_satisfied": True},
                "generated_utc": "2099-01-01T00:00:00+00:00",
            }
        ),
        encoding="utf-8",
    )
    rc2 = entry.main(
        ["--config", str(c), "--dry-validate-config", "--c-gate-artifact", str(art)]
    )
    assert rc2 == 0
    rc3 = entry.main(["--config", str(c), "--arm", "C", "--c-gate-artifact", str(art)])
    assert rc3 == 4  # REFUSING_TRAINING
