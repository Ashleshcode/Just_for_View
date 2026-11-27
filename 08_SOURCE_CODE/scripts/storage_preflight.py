#!/usr/bin/env python
"""Run storage preflight for training or bulk inference without launching the job."""

from __future__ import annotations

import argparse
import json
import sys

from synthrad_sct.config import load_config
from synthrad_sct.utils.storage_guard import preflight_expensive_job


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/pix2pix_256.yaml")
    p.add_argument("--job", choices=["training", "bulk_inference"], default="training")
    p.add_argument("--n-patients", type=int, default=24)
    args = p.parse_args()
    cfg = load_config(args.config)
    result = preflight_expensive_job(
        cfg=cfg,
        job=args.job,
        n_patients=args.n_patients if args.job == "bulk_inference" else None,
    )
    print(json.dumps(result.to_dict(), indent=2, default=str))
    if not result.ok:
        print("PREFLIGHT BLOCKED", file=sys.stderr)
        return 2
    if result.level == "warning":
        print("PREFLIGHT WARNING (would still allow launch)", file=sys.stderr)
    else:
        print("PREFLIGHT OK", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
