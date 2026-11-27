#!/usr/bin/env python
"""Reconstruct an sCT volume from per-slice NPZ predictions (utility)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from synthrad_sct.data.mha_io import write_mha
from synthrad_sct.data.normalization import denormalize_ct
from synthrad_sct.inference.volume_inference import stack_slices_to_volume


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--slices-dir", required=True, help="Directory of pred_slice_XXXX.npy")
    p.add_argument("--meta", required=True, help="JSON with geometry + original_volume_shape")
    p.add_argument("--output", required=True)
    args = p.parse_args()

    meta = json.loads(Path(args.meta).read_text(encoding="utf-8"))
    shape = tuple(meta["original_volume_shape"])
    preds = {}
    for path in sorted(Path(args.slices_dir).glob("pred_slice_*.npy")):
        z = int(path.stem.split("_")[-1])
        preds[z] = np.load(path)
    vol_norm = stack_slices_to_volume(preds, shape)
    vol_hu = denormalize_ct(vol_norm)
    write_mha(vol_hu, args.output, meta["geometry"])
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
