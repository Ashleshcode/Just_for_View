"""Real-data factories for the authorised Option B Protocol A validation evaluation.

Only reachable after the entrypoint's fail-closed gates (split/cohort/identity/
epoch/output-dir + ``OPTION_B_VALIDATION_EVAL_AUTHORISED=1``).

Hard invariants
---------------
* Only the 24 frozen **validation** patients (14 A + 10 C) are listed or loaded.
  ``split['test']`` is discarded unread (``load_split`` only compares ID strings for
  overlap); no test array/ID is ever used to open data.
* Centre D, non-val splits, missing / duplicate / unknown patients fail closed.
* Reference CT is read from the raw ``.mha`` (exact HU; no normalise/denormalise
  round trip at the 200/500/1000/1500 HU thresholds). MRI / mask / geometry come
  from the native-volume memmap cache (built on demand with
  ``build_native_volume_record``) and are cross-checked against the raw CT.
* ``OPTION_B_TRAINING_AUTHORISED`` is not read here.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
import torch

from synthrad_sct.data.manifest import resolve_data_path
from synthrad_sct.data.mha_io import read_mha
from synthrad_sct.data.native_volume_store import (
    build_native_volume_record,
    load_volume_memmap,
    save_volume_memmap,
)
from synthrad_sct.data.normalization import denormalize_ct
from synthrad_sct.data.splitting import load_split
from synthrad_sct.evaluation.option_b_protocol_a.constants import (
    ALLOWED_CENTERS,
    EXCLUDED_CENTERS,
    EXPECTED_CENTER_COUNTS,
    EXPECTED_N_VAL,
    PRIMARY_EPOCH,
)
from synthrad_sct.evaluation.option_b_protocol_a.pipeline import EvalFactories
from synthrad_sct.evaluation.option_b_protocol_a.safety import ProtocolAEvalSafetyError

CT_MIN_HU = -1024.0
CT_MAX_HU = 3071.0


# --------------------------------------------------------------------------- cohort


def list_validation_patients_from_files(
    split_path: str | Path,
    manifest_path: str | Path,
    *,
    index_path: str | Path | None = None,
    split_name: str = "val",
    expected_n: int = EXPECTED_N_VAL,
    expected_centers: Mapping[str, int] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Return ``(patients, cases)`` for exactly the frozen validation cohort.

    ``patients``: ``[{"patient_id", "center"}]`` in split order.
    ``cases``: manifest rows keyed by patient_id (for building native volumes).
    """
    expected_centers = dict(expected_centers or EXPECTED_CENTER_COUNTS)
    if str(split_name).strip().lower() not in {"val", "validation"}:
        raise ProtocolAEvalSafetyError(f"only the validation split is supported, got {split_name!r}")
    split_path, manifest_path = Path(split_path), Path(manifest_path)
    for label, p in (("split", split_path), ("manifest", manifest_path)):
        if not p.is_file():
            raise ProtocolAEvalSafetyError(f"missing {label} file: {p}")

    try:
        split = load_split(split_path)
    except (AssertionError, KeyError, ValueError) as exc:
        raise ProtocolAEvalSafetyError(f"invalid split file {split_path}: {exc}") from exc
    split.pop("test", None)  # never inspect / use sealed-test IDs
    val_ids = [str(x) for x in split.get("val", [])]
    train_ids = {str(x) for x in split.get("train", [])}
    if len(val_ids) != len(set(val_ids)):
        dup = sorted({x for x in val_ids if val_ids.count(x) > 1})
        raise ProtocolAEvalSafetyError(f"duplicate validation patient ids: {dup}")
    if len(val_ids) != int(expected_n):
        raise ProtocolAEvalSafetyError(f"validation split has {len(val_ids)} patients, expected {expected_n}")
    if set(val_ids) & train_ids:
        raise ProtocolAEvalSafetyError("validation/train overlap in split file")

    manifest = pd.read_csv(manifest_path)
    for col in ("patient_id", "center", "validation_status"):
        if col not in manifest.columns:
            raise ProtocolAEvalSafetyError(f"manifest missing column {col!r}")
    manifest["patient_id"] = manifest["patient_id"].astype(str)
    sub = manifest.loc[manifest["patient_id"].isin(val_ids)]
    if sub["patient_id"].duplicated().any():
        raise ProtocolAEvalSafetyError(
            f"duplicate manifest rows for: {sorted(sub.loc[sub['patient_id'].duplicated(), 'patient_id'])}"
        )
    missing = sorted(set(val_ids) - set(sub["patient_id"]))
    if missing:
        raise ProtocolAEvalSafetyError(f"validation patients missing from manifest: {missing}")

    cases: dict[str, dict[str, Any]] = {}
    patients: list[dict[str, Any]] = []
    by_id = sub.set_index("patient_id")
    for pid in val_ids:
        row = by_id.loc[pid].to_dict()
        center = str(row.get("center", "")).strip().upper()
        if center in EXCLUDED_CENTERS:
            raise ProtocolAEvalSafetyError(f"Centre {center} patient {pid} excluded from Protocol A validation")
        if center not in ALLOWED_CENTERS:
            raise ProtocolAEvalSafetyError(f"unknown centre {center!r} for patient {pid}")
        if str(row.get("validation_status", "")) != "valid":
            raise ProtocolAEvalSafetyError(
                f"patient {pid} validation_status={row.get('validation_status')!r}"
            )
        row["patient_id"] = pid
        cases[pid] = row
        patients.append({"patient_id": pid, "center": center})

    counts: dict[str, int] = {}
    for p in patients:
        counts[p["center"]] = counts.get(p["center"], 0) + 1
    if counts != expected_centers:
        raise ProtocolAEvalSafetyError(f"validation centre composition {counts} != {expected_centers}")

    if index_path is not None:
        idx_path = Path(index_path)
        if not idx_path.is_file():
            raise ProtocolAEvalSafetyError(f"missing index file: {idx_path}")
        records = json.loads(idx_path.read_text(encoding="utf-8"))
        want = set(val_ids)
        seen: dict[str, tuple[str, str]] = {}
        for rec in records:
            pid = str(rec.get("patient_id", ""))
            if pid in want and pid not in seen:  # other (incl. test) records never inspected
                seen[pid] = (str(rec.get("split", "")), str(rec.get("center", "")).upper())
        if set(seen) != want:
            raise ProtocolAEvalSafetyError(
                f"validation patients missing from index: {sorted(want - set(seen))}"
            )
        for pid, (sp, ce) in seen.items():
            if sp not in {"val", "validation"}:
                raise ProtocolAEvalSafetyError(f"index marks {pid} as split={sp!r}, expected val")
            if ce and ce != str(cases[pid]["center"]).strip().upper():
                raise ProtocolAEvalSafetyError(f"index/manifest centre mismatch for {pid}")
    return patients, cases


# --------------------------------------------------------------------------- model


def pick_device(name: str = "auto") -> torch.device:
    n = str(name).lower()
    if n == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if n.startswith("cuda") and not torch.cuda.is_available():
        raise ProtocolAEvalSafetyError("--device cuda requested but CUDA is unavailable")
    return torch.device(n)


def load_option_b_generator(
    checkpoint_path: str | Path,
    *,
    device: torch.device,
    expected_arm: str | None = None,
    expected_seed: int | None = None,
) -> torch.nn.Module:
    """UNetWithOccupancy + epoch-12 primary state dicts (same layout as the training loop)."""
    from synthrad_sct.models.unet import UNetGenerator
    from synthrad_sct.models.unet_with_occupancy import UNetWithOccupancy

    p = Path(checkpoint_path)
    if not p.is_file():
        raise ProtocolAEvalSafetyError(f"checkpoint missing: {p}")
    if p.name != "epoch_12_primary.pt":
        raise ProtocolAEvalSafetyError(f"only epoch_12_primary.pt is accepted, got {p.name}")
    payload = torch.load(p, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or "generator" not in payload or "occupancy_head" not in payload:
        raise ProtocolAEvalSafetyError("checkpoint payload missing generator/occupancy_head state")
    if int(payload.get("epoch", -1)) != PRIMARY_EPOCH or str(payload.get("role")) != "primary":
        raise ProtocolAEvalSafetyError(
            f"checkpoint epoch/role {payload.get('epoch')}/{payload.get('role')} is not epoch-12 primary"
        )
    if expected_arm is not None and str(payload.get("arm", "")).upper() != str(expected_arm).upper():
        raise ProtocolAEvalSafetyError(f"checkpoint arm {payload.get('arm')!r} != expected {expected_arm!r}")
    if expected_seed is not None and int(payload.get("seed", -1)) != int(expected_seed):
        raise ProtocolAEvalSafetyError(f"checkpoint seed {payload.get('seed')!r} != expected {expected_seed!r}")
    unet = UNetGenerator(1, 1, 64, 8)
    model = UNetWithOccupancy(unet, head_init_seed=int(payload.get("seed", 101)))
    model.generator.load_state_dict(payload["generator"], strict=True)
    model.occupancy_head.load_state_dict(payload["occupancy_head"], strict=True)
    model.to(device)
    model.eval()
    for prm in model.parameters():
        prm.requires_grad_(False)
    return model


# --------------------------------------------------------------------------- factories


def build_real_eval_factories(
    *,
    split_path: str | Path,
    index_path: str | Path,
    manifest_path: str | Path,
    cache_root: str | Path,
    arm_checkpoint: str | Path,
    arm: str,
    seed: int,
    device_name: str = "auto",
    m0_101_checkpoint: str | Path | None = None,
    m0_202_checkpoint: str | Path | None = None,
    peer_checkpoint: str | Path | None = None,
    peer_arm: str | None = None,
    project_root: str | Path | None = None,
) -> tuple[EvalFactories, dict[str, Any]]:
    """Construct real factories (validation cohort only). Returns ``(factories, info)``."""
    patients, cases = list_validation_patients_from_files(
        split_path, manifest_path, index_path=index_path
    )
    val_ids = {p["patient_id"] for p in patients}
    cache_root = Path(cache_root)
    root = Path(project_root) if project_root else Path(manifest_path).resolve().parents[2]
    device = pick_device(device_name)
    pre = {"ct_min_hu": CT_MIN_HU, "ct_max_hu": CT_MAX_HU}

    def _ensure_volume(pid: str):
        cdir = cache_root / pid
        if not (cdir / "native_volume_meta.json").is_file():
            case = dict(cases[pid])
            rec = build_native_volume_record(
                case,
                ct_min_hu=pre["ct_min_hu"],
                ct_max_hu=pre["ct_max_hu"],
                mri_normalization="robust_percentile",
                min_mask_fraction=0.01,
            )
            save_volume_memmap(rec, cache_root)
            del rec
        return load_volume_memmap(cdir, mmap_mode="r")

    def load_patient_arrays(pid: str) -> dict[str, Any]:
        pid = str(pid)
        if pid not in val_ids:
            raise ProtocolAEvalSafetyError(f"refusing non-validation patient id {pid!r}")
        rec = _ensure_volume(pid)
        ct_raw, _meta = read_mha(resolve_data_path(cases[pid]["ct_path"], root))
        ct_raw = np.asarray(ct_raw, dtype=np.float32)
        if tuple(ct_raw.shape) != tuple(rec.mr.shape):
            raise ProtocolAEvalSafetyError(
                f"{pid}: raw CT shape {ct_raw.shape} != cached MR shape {tuple(rec.mr.shape)}"
            )
        # cache sanity: the cached normalised CT must correspond to this raw CT
        recon = denormalize_ct(np.asarray(rec.ct), pre["ct_min_hu"], pre["ct_max_hu"])
        if not np.allclose(recon, np.clip(ct_raw, pre["ct_min_hu"], pre["ct_max_hu"]), atol=0.05):
            raise ProtocolAEvalSafetyError(f"{pid}: native cache CT inconsistent with raw CT (stale cache?)")
        del recon
        return {
            "mr": rec.mr,
            "ct": ct_raw,
            "mask": rec.mask,
            "geometry": rec.geometry,
            "mr_is_normalized": True,
            "mri_norm_params": rec.normalization,
        }

    def _loader(ckpt, a, s):
        return lambda: load_option_b_generator(ckpt, device=device, expected_arm=a, expected_seed=s)

    factories = EvalFactories(
        list_validation_patients=lambda: [dict(p) for p in patients],
        load_patient_arrays=load_patient_arrays,
        load_generator=_loader(arm_checkpoint, str(arm).upper(), int(seed)),
        get_device=lambda: device,
        load_m0_generator=(
            _loader(m0_101_checkpoint, "M0", 101) if m0_101_checkpoint is not None else None
        ),
        load_m0_202_generator=(
            _loader(m0_202_checkpoint, "M0", 202) if m0_202_checkpoint is not None else None
        ),
        load_peer_generator=(
            _loader(peer_checkpoint, str(peer_arm).upper(), 101)
            if peer_checkpoint is not None and peer_arm
            else None
        ),
        peer_arm_label=(str(peer_arm).upper() if peer_checkpoint is not None and peer_arm else None),
    )
    info = {
        "n_patients": len(patients),
        "patient_ids": [p["patient_id"] for p in patients],
        "device": str(device),
        "cache_root": str(cache_root),
        "project_root": str(root),
    }
    return factories, info
