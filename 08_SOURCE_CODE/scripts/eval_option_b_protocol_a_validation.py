#!/usr/bin/env python
"""Option B Protocol A **validation-only** evaluation entrypoint.

Fail-closed by default. Real-data evaluation requires
``OPTION_B_VALIDATION_EVAL_AUTHORISED=1`` plus ``--split val`` and an explicit
arm/run identity. This script never grants that authorisation.

The sealed test split is permanently unsupported (already consumed for internal
test Protocol A on 2026-11-24).

Order of operations: (1) split/task/cohort/identity/epoch/output-dir gates →
(2) authorisation gate → (3) manifest/checkpoint-name preflight →
(4) ``--dry-validate-only`` stops here; otherwise (5) real validation factories
are built (24 val patients only) and the Protocol A pipeline runs.
``OPTION_B_TRAINING_AUTHORISED`` is never read.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
_MAIN_SRC = Path(r"<W1>\src")


def _prepare_sys_path() -> None:
    """Trial src first; drop the main-repo src so ``synthrad_sct`` resolves to the trial."""
    trial_src = str(_REPO / "src")
    kept = []
    for p in sys.path:
        try:
            if Path(p).resolve() == _MAIN_SRC.resolve() and _MAIN_SRC.resolve() != (_REPO / "src").resolve():
                continue
        except OSError:
            pass
        kept.append(p)
    sys.path[:] = [trial_src] + [p for p in kept if p != trial_src]


_prepare_sys_path()

from synthrad_sct.evaluation.option_b_protocol_a.constants import (  # noqa: E402
    EVAL_AUTH_ENV,
    EXPECTED_N_VAL,
    HIGH_HU_SUPPORT_RULE_STATUS,
    PRIMARY_EPOCH,
)
from synthrad_sct.evaluation.option_b_protocol_a.pipeline import (  # noqa: E402
    run_synthetic_or_authorised_eval,
)
from synthrad_sct.evaluation.option_b_protocol_a.real_data import (  # noqa: E402
    build_real_eval_factories,
)
from synthrad_sct.evaluation.option_b_protocol_a.run_metadata import (  # noqa: E402
    load_run_manifest_json,
    resolve_epoch12_checkpoint_path,
    validate_manifest_for_eval,
)
from synthrad_sct.evaluation.option_b_protocol_a.safety import (  # noqa: E402
    ProtocolAEvalSafetyError,
    assert_eval_authorised,
    assert_primary_epoch_checkpoint,
    assert_run_identity,
    assert_task_and_centers,
    assert_unique_output_dir,
    assert_validation_split_only,
)

DEFAULT_SPLIT = Path(r"<W1>\data\splits\split_seed42.json")
DEFAULT_INDEX = Path(r"<W1>\data\processed\index.json")
DEFAULT_MANIFEST = Path(r"<W1>\data\manifests\full_manifest.csv")
DEFAULT_CACHE = _REPO / "outputs" / "native_volume_cache"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Option B Protocol A validation evaluation (fail-closed)"
    )
    p.add_argument("--split", required=True, help="Must be val or validation")
    p.add_argument("--arm", required=True, help="M0/A/B/C")
    p.add_argument("--seed", required=True, type=int)
    p.add_argument("--run-dir", type=Path, required=True, help="Option B run directory")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument(
        "--dry-validate-only",
        action="store_true",
        help="Validate gates/manifest only; never open data/checkpoints/CUDA",
    )
    p.add_argument("--task", default="head_neck")
    p.add_argument("--declared-n", type=int, default=EXPECTED_N_VAL)
    p.add_argument("--declared-centers", default="A:14,C:10")
    p.add_argument(
        "--checkpoint-name",
        default="epoch_12_primary.pt",
        help="Must be the epoch-12 primary artefact",
    )
    # --- real-data wiring (only used after all gates pass) ---
    p.add_argument("--split-path", type=Path, default=DEFAULT_SPLIT, help="split_seed42.json")
    p.add_argument("--index-path", type=Path, default=DEFAULT_INDEX, help="processed/index.json")
    p.add_argument("--manifest-path", type=Path, default=DEFAULT_MANIFEST, help="full_manifest.csv")
    p.add_argument("--cache-root", type=Path, default=DEFAULT_CACHE, help="native volume cache")
    p.add_argument(
        "--m0-101-run-dir",
        type=Path,
        default=None,
        help="M0_101 run dir (epoch-12 generator for pairwise common support); required for A/B/C",
    )
    p.add_argument(
        "--m0-202-run-dir",
        type=Path,
        default=None,
        help="optional M0_202 run dir: scored on the same pairwise set (seed-variance control)",
    )
    p.add_argument(
        "--peer-run-dir",
        type=Path,
        default=None,
        help="optional peer arm run dir (A<->B) for the SUPPLEMENTARY all-three support table",
    )
    p.add_argument("--m0-101-patient-csv", type=Path, default=None)
    p.add_argument("--m0-202-patient-csv", type=Path, default=None)
    p.add_argument("--device", default="auto", help="auto|cpu|cuda")
    return p


def _parse_centers(s: str) -> dict[str, int]:
    out: dict[str, int] = {}
    for part in str(s).split(","):
        part = part.strip()
        if not part:
            continue
        k, v = part.split(":")
        out[str(k).strip().upper()] = int(v)
    return out


def _resolve_run_checkpoint(run_dir: Path, arm: str, seed: int) -> Path:
    manifest = load_run_manifest_json(Path(run_dir) / "run_manifest.json")
    validated = validate_manifest_for_eval(manifest)
    if validated["arm"] != arm.upper() or validated["seed"] != int(seed):
        raise ProtocolAEvalSafetyError(
            f"{run_dir}: manifest is {validated['arm']}_{validated['seed']}, expected {arm}_{seed}"
        )
    ckpt = resolve_epoch12_checkpoint_path(Path(run_dir), manifest)
    if not ckpt.is_file():
        raise ProtocolAEvalSafetyError(f"epoch-12 primary checkpoint missing: {ckpt}")
    return ckpt


def _load_patient_table(path: Path, *, arm: str, seed: int):
    import pandas as pd

    from synthrad_sct.evaluation.option_b_protocol_a.aggregation import (
        assert_validation_cohort_table,
    )

    df = pd.read_csv(path)
    for col in ("patient_id", "center", "arm", "seed"):
        if col not in df.columns:
            raise ProtocolAEvalSafetyError(f"{path}: missing column {col!r}")
    if df["patient_id"].astype(str).duplicated().any():
        raise ProtocolAEvalSafetyError(f"{path}: duplicate patient rows")
    if set(df["arm"].astype(str).str.upper()) != {arm.upper()} or set(df["seed"].astype(int)) != {int(seed)}:
        raise ProtocolAEvalSafetyError(f"{path}: not an {arm}_{seed} patient table")
    assert_validation_cohort_table(df)
    return df


def _run_authorised(args, identity: dict, ckpt: Path) -> int:
    """Build real validation factories and run the Protocol A pipeline."""
    from synthrad_sct.evaluation.option_b_protocol_a.artefacts import sha256_file

    arm = identity["arm"]
    seed = identity["seed"]
    try:
        m0_101_ckpt = m0_202_ckpt = peer_ckpt = None
        peer_arm = None
        if arm != "M0":
            if args.m0_101_run_dir is None:
                raise ProtocolAEvalSafetyError(
                    "--m0-101-run-dir is required for arms A/B/C (pairwise common support)"
                )
            m0_101_ckpt = _resolve_run_checkpoint(args.m0_101_run_dir, "M0", 101)
            if args.m0_202_run_dir is not None:
                m0_202_ckpt = _resolve_run_checkpoint(args.m0_202_run_dir, "M0", 202)
            if args.peer_run_dir is not None:
                if arm not in {"A", "B"}:
                    raise ProtocolAEvalSafetyError("--peer-run-dir only valid for arms A/B")
                peer_arm = "B" if arm == "A" else "A"
                peer_ckpt = _resolve_run_checkpoint(args.peer_run_dir, peer_arm, 101)
        elif any(
            x is not None
            for x in (args.m0_101_run_dir, args.m0_202_run_dir, args.peer_run_dir)
        ):
            raise ProtocolAEvalSafetyError("M0 arms take no companion run dirs")

        m0_101_df = m0_202_df = None
        if args.m0_101_patient_csv is not None:
            if arm == "M0":
                raise ProtocolAEvalSafetyError("M0 arms take no M0 patient CSV control")
            m0_101_df = _load_patient_table(args.m0_101_patient_csv, arm="M0", seed=101)
        if args.m0_202_patient_csv is not None:
            if arm == "M0":
                raise ProtocolAEvalSafetyError("M0 arms take no M0 patient CSV control")
            m0_202_df = _load_patient_table(args.m0_202_patient_csv, arm="M0", seed=202)
        run_g5 = bool(m0_101_df is not None and m0_202_df is not None)

        factories, info = build_real_eval_factories(
            split_path=args.split_path,
            index_path=args.index_path,
            manifest_path=args.manifest_path,
            cache_root=args.cache_root,
            arm_checkpoint=ckpt,
            arm=arm,
            seed=seed,
            device_name=args.device,
            m0_101_checkpoint=m0_101_ckpt,
            m0_202_checkpoint=m0_202_ckpt,
            peer_checkpoint=peer_ckpt,
            peer_arm=peer_arm,
        )
        provenance_extra = {
            "checkpoint": str(ckpt),
            "checkpoint_sha256": sha256_file(ckpt),
            "m0_101_checkpoint": str(m0_101_ckpt) if m0_101_ckpt else None,
            "m0_202_checkpoint": str(m0_202_ckpt) if m0_202_ckpt else None,
            "peer_checkpoint": str(peer_ckpt) if peer_ckpt else None,
            "split_path": str(args.split_path),
            "split_sha256": sha256_file(args.split_path),
            "manifest_path": str(args.manifest_path),
            "manifest_sha256": sha256_file(args.manifest_path),
            "index_path": str(args.index_path),
            "cache_root": str(args.cache_root),
            "validation_patient_ids": info["patient_ids"],
            "device": info["device"],
            "m0_101_patient_csv": str(args.m0_101_patient_csv) if args.m0_101_patient_csv else None,
            "m0_202_patient_csv": str(args.m0_202_patient_csv) if args.m0_202_patient_csv else None,
        }
        out_dir = Path(args.output_dir)
        out_dir.mkdir(parents=True, exist_ok=False)
        result = run_synthetic_or_authorised_eval(
            factories=factories,
            arm=arm,
            seed=seed,
            output_dir=out_dir,
            m0_101_patient_df=m0_101_df,
            m0_202_patient_df=m0_202_df,
            run_g5=run_g5,
            provenance_extra=provenance_extra,
        )
    except (ProtocolAEvalSafetyError, FileNotFoundError, KeyError, ValueError) as exc:
        print(f"REFUSING_PROTOCOL_A_EVAL: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 6

    print(
        "PROTOCOL_A_EVAL_COMPLETE "
        + json.dumps(
            {
                **identity,
                "output_dir": str(args.output_dir),
                "n_patients": int(len(result.patient_df)),
                "high_hu_support_status": (result.high_hu_support or {}).get("status"),
                "g5_ran": result.g5_decision is not None,
                "artefacts": sorted(result.artefact_hashes),
            },
            sort_keys=True,
            default=str,
        )
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    centers = _parse_centers(args.declared_centers)

    # 1) Split / task / cohort gates — before factories AND before requiring auth
    #    so forbidden splits fail closed even when auth is unset.
    try:
        assert_validation_split_only(args.split)
        assert_task_and_centers(
            task=args.task, centers=centers, n_patients=args.declared_n
        )
        rid = assert_run_identity(args.arm, args.seed)
        assert_primary_epoch_checkpoint(
            epoch=PRIMARY_EPOCH, checkpoint_name=args.checkpoint_name
        )
        assert_unique_output_dir(Path(args.output_dir))
    except ProtocolAEvalSafetyError as exc:
        print(f"REFUSING_PROTOCOL_A_EVAL: {exc}", file=sys.stderr)
        return 3

    identity = {
        "split": "validation",
        "arm": str(args.arm).upper(),
        "seed": int(args.seed),
        "run_identity": rid,
        "epoch": PRIMARY_EPOCH,
    }

    run_dir = Path(args.run_dir)
    manifest_path = run_dir / "run_manifest.json"

    def _resolve_ckpt() -> Path:
        if args.dry_validate_only and not manifest_path.is_file():
            return run_dir / "checkpoints" / "epoch_12_primary.pt"
        manifest = load_run_manifest_json(manifest_path)
        validated = validate_manifest_for_eval(manifest)
        if validated["arm"] != identity["arm"] or validated["seed"] != identity["seed"]:
            raise ProtocolAEvalSafetyError("CLI arm/seed mismatch vs run_manifest")
        return resolve_epoch12_checkpoint_path(run_dir, manifest)

    # Dry path: gates + manifest/checkpoint-name only; no auth, no factories/CUDA.
    if args.dry_validate_only:
        try:
            ckpt = _resolve_ckpt()
        except ProtocolAEvalSafetyError as exc:
            print(f"REFUSING_PROTOCOL_A_EVAL: {exc}", file=sys.stderr)
            return 4
        print(
            "PROTOCOL_A_EVAL_PREFLIGHT_OK "
            + json.dumps(
                {
                    **identity,
                    "output_dir": str(args.output_dir),
                    "checkpoint": str(ckpt),
                    "high_hu_support_rule_status": HIGH_HU_SUPPORT_RULE_STATUS,
                    "auth_env": EVAL_AUTH_ENV,
                    "dry_validate_only": True,
                },
                sort_keys=True,
            )
        )
        print("DRY_VALIDATE_ONLY: stopping before auth/dataset/checkpoint/CUDA factories")
        return 0

    # 2) Authorisation gate — before any real-path factory / heavy I/O
    try:
        assert_eval_authorised()
    except ProtocolAEvalSafetyError as exc:
        print(f"REFUSING_PROTOCOL_A_EVAL: {exc}", file=sys.stderr)
        return 4

    try:
        ckpt = _resolve_ckpt()
    except ProtocolAEvalSafetyError as exc:
        print(f"REFUSING_PROTOCOL_A_EVAL: {exc}", file=sys.stderr)
        return 4

    print(
        "PROTOCOL_A_EVAL_PREFLIGHT_OK "
        + json.dumps(
            {
                **identity,
                "output_dir": str(args.output_dir),
                "checkpoint": str(ckpt),
                "high_hu_support_rule_status": HIGH_HU_SUPPORT_RULE_STATUS,
                "auth_env": EVAL_AUTH_ENV,
                "dry_validate_only": False,
            },
            sort_keys=True,
        )
    )

    return _run_authorised(args, identity, ckpt)


if __name__ == "__main__":
    raise SystemExit(main())
