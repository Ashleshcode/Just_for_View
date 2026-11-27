"""Fail-closed guards for the conservative bone-core refinement experiment."""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Mapping

from synthrad_sct.bone_core_refinement import constants as K


class BoneCoreSafetyError(RuntimeError):
    """Raised when any frozen-protocol or data-access guard fails."""


_FORBIDDEN_PATH = re.compile(r"(^|[\\/_\-.\s])(test|tests_split|holdout|hold_out|centre_d|center_d)([\\/_\-.\s]|$)", re.I)
_CENTRE_D_ID = re.compile(r"\dHND\d", re.I)

# Keys that legitimately differ between runs / folds and are not part of the frozen-config comparison.
RUN_SPECIFIC_KEYS = frozenset(
    {
        "run_id",
        "seed",
        "run_dir",
        "phase",
        "fold",
        "n_train_patients_run",
        "n_train_slices_run",
        "train_patients_sha256",
        "heldout_patients_sha256",
    }
)


def assert_path_allowed(path: str | Path, *, role: str = "input") -> Path:
    """Reject any path that names a test/holdout cohort or Centre D."""
    s = str(path)
    if _FORBIDDEN_PATH.search(s) or _CENTRE_D_ID.search(s):
        raise BoneCoreSafetyError(f"forbidden {role} path (test/holdout/Centre D): {s}")
    return Path(path)


def assert_patient_id_allowed(pid: str) -> str:
    pid = str(pid)
    if _CENTRE_D_ID.search(pid):
        raise BoneCoreSafetyError(f"Centre D patient id refused: {pid}")
    return pid


def sha256_file(path: str | Path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def verify_v1_checkpoint(path: str | Path = K.V1_CHECKPOINT, expected: str = K.V1_SHA256) -> str:
    p = Path(path)
    if p.name != "best_mae.pt":
        raise BoneCoreSafetyError(f"V1 checkpoint must be best_mae.pt, got {p.name}")
    if not p.is_file():
        raise BoneCoreSafetyError(f"V1 checkpoint missing: {p}")
    got = sha256_file(p)
    if got != expected:
        raise BoneCoreSafetyError(f"V1 checkpoint SHA mismatch: {got} != {expected}")
    return got


def load_train_val_split(
    split_path: str | Path = K.SPLIT_PATH,
    manifest_path: str | Path = K.MANIFEST_PATH,
) -> dict[str, Any]:
    """Return train/val IDs with centres; test IDs are only counted, never returned."""
    import pandas as pd

    data = json.loads(Path(split_path).read_text(encoding="utf-8"))
    test_ids = data.pop("test", None)
    if test_ids is None:
        raise BoneCoreSafetyError("split file has no test key; unexpected split format")
    n_test = len(test_ids)
    train, val = [str(x) for x in data["train"]], [str(x) for x in data["val"]]
    if set(train) & set(val) or set(train) & set(test_ids) or set(val) & set(test_ids):
        raise BoneCoreSafetyError("split overlap detected")
    del test_ids
    man = pd.read_csv(manifest_path)
    man["patient_id"] = man["patient_id"].astype(str)
    centre = dict(zip(man["patient_id"], man["center"].astype(str).str.upper()))
    for pid in train + val:
        assert_patient_id_allowed(pid)
        if centre.get(pid) not in K.ALLOWED_CENTERS:
            raise BoneCoreSafetyError(f"patient {pid} centre {centre.get(pid)!r} not in A/C")
    out = {
        "train": train,
        "val": val,
        "train_centers": dict(Counter(centre[p] for p in train)),
        "val_centers": dict(Counter(centre[p] for p in val)),
        "n_test_counted_only": n_test,
        "centre_of": {p: centre[p] for p in train + val},
    }
    assert_frozen_split_counts(out)
    return out


def assert_frozen_split_counts(split: Mapping[str, Any]) -> None:
    if len(split["train"]) != K.EXPECTED_TRAIN_N or dict(split["train_centers"]) != K.EXPECTED_TRAIN_CENTERS:
        raise BoneCoreSafetyError(
            f"train split {len(split['train'])} {dict(split['train_centers'])} != frozen "
            f"{K.EXPECTED_TRAIN_N} {K.EXPECTED_TRAIN_CENTERS}"
        )
    if len(split["val"]) != K.EXPECTED_VAL_N or dict(split["val_centers"]) != K.EXPECTED_VAL_CENTERS:
        raise BoneCoreSafetyError(
            f"val split {len(split['val'])} {dict(split['val_centers'])} != frozen "
            f"{K.EXPECTED_VAL_N} {K.EXPECTED_VAL_CENTERS}"
        )
    if int(split["n_test_counted_only"]) != K.EXPECTED_TEST_N:
        raise BoneCoreSafetyError(f"test count {split['n_test_counted_only']} != {K.EXPECTED_TEST_N}")


def filter_train_records(records: Iterable[Mapping[str, Any]], train_ids: Iterable[str]) -> list[dict[str, Any]]:
    """Keep only training-split slice records of ``train_ids``; every kept record is validated."""
    allowed = set(str(x) for x in train_ids)
    out: list[dict[str, Any]] = []
    for r in records:
        pid = str(r.get("patient_id", ""))
        if pid not in allowed:
            continue
        if str(r.get("split", "")) != "train":
            raise BoneCoreSafetyError(f"record for train patient {pid} marked split={r.get('split')!r}")
        rec = dict(r)
        p = Path(rec["path"])
        if not p.is_absolute():
            p = K.MAIN_REPO_ROOT / p
        rec["path"] = p.as_posix()
        assert_path_allowed(rec["path"], role="train slice")
        out.append(rec)
    if not out:
        raise BoneCoreSafetyError("no training records")
    return out


def assert_records_train_only(records: Iterable[Mapping[str, Any]], train_ids: Iterable[str]) -> None:
    allowed = set(str(x) for x in train_ids)
    for r in records:
        if str(r.get("patient_id")) not in allowed or str(r.get("split", "")) != "train":
            raise BoneCoreSafetyError(
                f"non-training record refused: patient={r.get('patient_id')!r} split={r.get('split')!r}"
            )
        assert_path_allowed(r["path"], role="calibration/train slice")


def parse_run_id(run_id: str) -> tuple[str, int, int | None]:
    """Return ``(phase, seed, fold)`` for a pre-registered run id.

    ``OOF-451..455`` -> ("oof", seed, fold 0..4); ``BCR-401..405`` -> ("final", seed, None).
    """
    run_id = str(run_id)
    if run_id in K.OOF_FOLD_IDS:
        seed = int(run_id.split("-")[1])
        return "oof", seed, K.OOF_SEEDS.index(seed)
    if run_id in K.RUN_IDS:
        return "final", int(run_id.split("-")[1]), None
    raise BoneCoreSafetyError(f"run id {run_id!r} not in pre-registered {K.OOF_FOLD_IDS + K.RUN_IDS}")


def validate_run_request(
    *,
    run_id: str,
    seed: int,
    config: Mapping[str, Any],
    frozen_config: Mapping[str, Any],
    run_dir: str | Path,
    observed_v1_sha: str,
    auth_value: str | None,
) -> None:
    """Fail-closed request validation executed before any dataset/checkpoint/CUDA factory."""
    if auth_value != K.TRAIN_AUTH_VALUE:
        raise BoneCoreSafetyError(f"{K.TRAIN_AUTH_ENV} missing or wrong (scoped child-process authorisation required)")
    phase, run_seed, _fold = parse_run_id(run_id)
    if int(seed) != run_seed:
        raise BoneCoreSafetyError(f"seed {seed} does not match run id {run_id}")
    if observed_v1_sha != K.V1_SHA256:
        raise BoneCoreSafetyError(f"unexpected V1 checkpoint SHA {observed_v1_sha}")
    if str(config.get("cohort", "")) != "train":
        raise BoneCoreSafetyError(f"training cohort must be 'train', got {config.get('cohort')!r}")
    for key in ("split_path", "index_path", "manifest_path", "v1_checkpoint"):
        assert_path_allowed(config[key], role=key)
    comparable = {k: v for k, v in config.items() if k not in RUN_SPECIFIC_KEYS}
    frozen = {k: v for k, v in frozen_config.items() if k not in RUN_SPECIFIC_KEYS}
    if json.dumps(comparable, sort_keys=True, default=str) != json.dumps(frozen, sort_keys=True, default=str):
        diff = sorted(k for k in set(comparable) | set(frozen) if comparable.get(k) != frozen.get(k))
        raise BoneCoreSafetyError(f"run config differs from frozen config in keys: {diff}")
    rd = assert_path_allowed(run_dir, role="run_dir")
    if rd.exists():
        raise BoneCoreSafetyError(f"run directory already exists (no overwrite/resume): {rd}")
